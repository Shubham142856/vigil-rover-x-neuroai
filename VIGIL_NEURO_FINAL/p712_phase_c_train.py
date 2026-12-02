"""Phase C (Step 5-6): Maneuver-conditioned supervised training on RTX 4050 CUDA.

Trains three models on the exact same episode-separated train_c.npz / val_c.npz:
  1. BioManeuverC (3 seeds): Frozen-mask FlyWire BioModular encoder run ONCE per
     observation history + batched candidate maneuver decoder predicting:
       - Discrete-time first-contact survival hazards q[5] -> cumulative R[5]
         (guaranteed monotonically nondecreasing across [0.1, 0.3, 0.6, 1.2, 2.4]s)
       - Maneuver longitudinal progress_m (2.4s)
       - Separate protected 6+42 risk head (supervised only on is_protected_6t rows)
  2. ConvManeuverMLP (3 seeds): Cheap conventional MLP baseline over identical
     24x24 observation history summary + 27-dim maneuver encoding.
  3. ProtectedActionControl (3 seeds): Existing 6+42 action-conditioned BioModular
     baseline trained strictly on prim6_* protected_body_contact rows in train_c.

Exports vectorized NumPy checkpoints compatible with encode_once + decode_batch
for sub-20ms 20 Hz closed-loop deployment.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:  # Pure-NumPy inference environment (.tools/rover-env)
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    DataLoader = None  # type: ignore
    TensorDataset = None  # type: ignore
    _HAS_TORCH = False

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "kaggle-p710-lattice"))

if _HAS_TORCH:
    from train_p710 import BioModularCUDA  # noqa: E402
else:
    BioModularCUDA = None  # type: ignore

MANEUVER_FEAT_DIM = 27
ACTIONS = ("forward", "slow", "brake", "left", "right")
SEEDS = (7, 17, 27)
BASE_BIO_NPZ = REPO_ROOT / "runs/p712-learning-gate/train_run/p712_weights.npz"


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _binary_ap_roc(y: np.ndarray, p: np.ndarray):
    pos = int(y.sum())
    neg = int(len(y) - pos)
    if pos == 0:
        return None, None
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    prec = tp / np.maximum(tp + fp, 1)
    ap = float(np.sum(prec[ys]) / pos)
    if neg == 0:
        return ap, None
    tpr = np.concatenate([[0.0], tp / pos])
    fpr = np.concatenate([[0.0], fp / neg])
    roc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    return ap, roc


def _brier_and_skill(y: np.ndarray, p: np.ndarray, prev: float):
    brier = float(np.mean((p - y.astype(np.float64)) ** 2))
    brier_prev = float(np.mean((prev - y.astype(np.float64)) ** 2))
    bss = float(1.0 - brier / brier_prev) if brier_prev > 1e-12 else 0.0
    return brier, bss


def _fit_norm_stats(X_tr: np.ndarray, M_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit train-only X feature mean/std while preserving natural [-1, 1] scale on maneuver simplex M."""
    xf = X_tr.astype(np.float32).reshape(-1, X_tr.shape[-1])
    x_mean = xf.mean(axis=0)
    x_std = np.maximum(xf.std(axis=0), 1e-4)
    x_mean[14] = 0.0
    x_std[14] = 1.0
    m_mean = np.zeros(M_tr.shape[-1], dtype=np.float32)
    m_std = np.ones(M_tr.shape[-1], dtype=np.float32)
    return x_mean.astype(np.float32), x_std.astype(np.float32), m_mean, m_std


_NN_BASE = nn.Module if _HAS_TORCH else object


class BioManeuverCUDA(_NN_BASE):
    """Connectome-constrained shared biological encoder + batched maneuver decoder."""

    def __init__(self, base: dict, key_prefix: str = "Full_Bio_Modular_s7", m_dim: int = MANEUVER_FEAT_DIM, x_dim: int = 24):
        super().__init__()
        p = f"{key_prefix}__"
        self.register_buffer("adj", torch.tensor(base[f"{p}adj"], dtype=torch.float32))
        self.register_buffer("sign", torch.tensor(base[f"{p}sign"], dtype=torch.float32))
        self.belief_skip_dim = int(base[f"{p}belief_skip_dim"].item())

        # Female FlyWire structural masks remain fixed; weights & time constants adapt.
        self.theta = nn.Parameter(torch.tensor(base[f"{p}theta"], dtype=torch.float32))
        self.tau_logit = nn.Parameter(torch.tensor(base[f"{p}tau_logit"], dtype=torch.float32))
        enc_w0 = torch.tensor(base[f"{p}enc_w"], dtype=torch.float32)
        if x_dim > enc_w0.shape[1]:
            extra = 0.05 * torch.randn(enc_w0.shape[0], x_dim - enc_w0.shape[1], dtype=torch.float32)
            enc_w0 = torch.cat([enc_w0, extra], dim=1)
        elif x_dim < enc_w0.shape[1]:
            enc_w0 = enc_w0[:, :x_dim]
        self.enc_w = nn.Parameter(enc_w0)
        self.enc_b = nn.Parameter(torch.tensor(base[f"{p}enc_b"], dtype=torch.float32))

        n_nodes = self.adj.shape[0]
        state_dim = n_nodes + self.belief_skip_dim
        self.man_enc = nn.Linear(m_dim, 48)
        self.dec_h = nn.Linear(state_dim + 48, 96)
        self.head_surv_logits = nn.Linear(96, 5)  # conditional first-contact hazard q_1..q_5
        self.head_prog = nn.Linear(96, 1)         # 2.4s maneuver progress_m
        self.head_prot = nn.Linear(96, 1)         # separate 6+42 protected risk logit

    def encode_state(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Compute reusable biological state embedding once per observation window."""
        w_eff = self.adj * self.sign * F.softplus(self.theta)
        alpha = 0.05 + 0.85 * torch.sigmoid(self.tau_logit)
        one_m = 1.0 - alpha
        drives = torch.einsum("btc,nc->btn", x_norm, self.enc_w) + self.enc_b
        z = torch.zeros(x_norm.shape[0], self.adj.shape[0], device=x_norm.device, dtype=x_norm.dtype)
        wt = w_eff.t()
        for t in range(x_norm.shape[1]):
            z = one_m * z + alpha * torch.tanh(drives[:, t, :] + z @ wt)
        return torch.cat([z, x_norm[:, -1, : self.belief_skip_dim]], dim=-1)

    def decode_maneuver(self, state_emb: torch.Tensor, m_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode discrete survival hazards, cumulative risks, progress, and protected logit."""
        me = F.relu(self.man_enc(m_norm))
        h = F.relu(self.dec_h(torch.cat([state_emb, me], dim=-1)))
        q = torch.clamp(torch.sigmoid(self.head_surv_logits(h)), 1e-5, 1.0 - 1e-5)
        r_cum = torch.clamp(1.0 - torch.cumprod(1.0 - q, dim=-1), 1e-5, 1.0 - 1e-5)
        # Physical 2.4s max range at 0.35 m/s is 0.84 m; bound progress head physically.
        prog = 0.90 * torch.tanh(self.head_prog(h).squeeze(-1))
        prot_logit = self.head_prot(h).squeeze(-1)
        return q, r_cum, prog, prot_logit

    def forward(self, x_norm: torch.Tensor, m_norm: torch.Tensor):
        e = self.encode_state(x_norm)
        return self.decode_maneuver(e, m_norm)

    def export(self, prefix: str) -> dict:
        p = f"{prefix}__"
        return {
            f"{p}arch": np.array(["bio_maneuver_c"]),
            f"{p}adj": self.adj.detach().cpu().numpy().astype(np.float32),
            f"{p}sign": self.sign.detach().cpu().numpy().astype(np.float32),
            f"{p}belief_skip_dim": np.array([self.belief_skip_dim], dtype=np.int64),
            f"{p}theta": self.theta.detach().cpu().numpy().astype(np.float32),
            f"{p}tau_logit": self.tau_logit.detach().cpu().numpy().astype(np.float32),
            f"{p}enc_w": self.enc_w.detach().cpu().numpy().astype(np.float32),
            f"{p}enc_b": self.enc_b.detach().cpu().numpy().astype(np.float32),
            f"{p}man_w": self.man_enc.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}man_b": self.man_enc.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}dec_w": self.dec_h.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}dec_b": self.dec_h.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}surv_w": self.head_surv_logits.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}surv_b": self.head_surv_logits.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}prog_w": self.head_prog.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}prog_b": self.head_prog.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}prot_w": self.head_prot.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}prot_b": self.head_prot.bias.detach().cpu().numpy().astype(np.float32),
        }


class ConvManeuverMLPCUDA(_NN_BASE):
    """Cheap conventional supervised baseline on identical 24x24 history summary + maneuver."""

    def __init__(self, x_dim: int = 24, m_dim: int = MANEUVER_FEAT_DIM):
        super().__init__()
        # Summarize last frame, mean over recent 6 frames, and first-difference trend
        self.state_enc = nn.Linear(x_dim * 3, 96)
        self.man_enc = nn.Linear(m_dim, 48)
        self.dec_h = nn.Linear(96 + 48, 96)
        self.head_surv_logits = nn.Linear(96, 5)
        self.head_prog = nn.Linear(96, 1)
        self.head_prot = nn.Linear(96, 1)

    def encode_state(self, x_norm: torch.Tensor) -> torch.Tensor:
        x_last = x_norm[:, -1, :]
        x_mean6 = x_norm[:, -6:, :].mean(dim=1)
        x_diff = x_last - x_norm[:, -6, :]
        return F.relu(self.state_enc(torch.cat([x_last, x_mean6, x_diff], dim=-1)))

    def decode_maneuver(self, state_emb: torch.Tensor, m_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        me = F.relu(self.man_enc(m_norm))
        h = F.relu(self.dec_h(torch.cat([state_emb, me], dim=-1)))
        q = torch.clamp(torch.sigmoid(self.head_surv_logits(h)), 1e-5, 1.0 - 1e-5)
        r_cum = torch.clamp(1.0 - torch.cumprod(1.0 - q, dim=-1), 1e-5, 1.0 - 1e-5)
        return q, r_cum, 0.90 * torch.tanh(self.head_prog(h).squeeze(-1)), self.head_prot(h).squeeze(-1)

    def forward(self, x_norm: torch.Tensor, m_norm: torch.Tensor):
        return self.decode_maneuver(self.encode_state(x_norm), m_norm)

    def export(self, prefix: str) -> dict:
        p = f"{prefix}__"
        return {
            f"{p}arch": np.array(["conv_maneuver_mlp"]),
            f"{p}state_w": self.state_enc.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}state_b": self.state_enc.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}man_w": self.man_enc.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}man_b": self.man_enc.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}dec_w": self.dec_h.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}dec_b": self.dec_h.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}surv_w": self.head_surv_logits.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}surv_b": self.head_surv_logits.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}prog_w": self.head_prog.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}prog_b": self.head_prog.bias.detach().cpu().numpy().astype(np.float32),
            f"{p}prot_w": self.head_prot.weight.detach().cpu().numpy().astype(np.float32),
            f"{p}prot_b": self.head_prot.bias.detach().cpu().numpy().astype(np.float32),
        }


def _train_one_maneuver_model(
    arch_kind: str,
    seed: int,
    base: dict,
    data_tr: dict,
    norm_stats: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    epochs: int,
    device: torch.device,
) -> Tuple[dict, dict]:
    """Train one BioManeuverCUDA or ConvManeuverMLPCUDA seed on train_c."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_mean, x_std, m_mean, m_std = norm_stats

    x_dim = int(data_tr["X"].shape[-1])
    if arch_kind == "bio":
        mod = BioManeuverCUDA(base, key_prefix=f"Full_Bio_Modular__s{seed}", x_dim=x_dim).to(device)
    else:
        mod = ConvManeuverMLPCUDA(x_dim=x_dim).to(device)

    x_norm = ((data_tr["X"].astype(np.float32) - x_mean[None, None, :]) / x_std[None, None, :])
    x_norm[:, :, 14] = 0.0
    m_norm = ((data_tr["M"].astype(np.float32) - m_mean[None, :]) / m_std[None, :])

    y_surv_q = torch.tensor(data_tr["surv_target_q"], dtype=torch.float32)
    y_surv_m = torch.tensor(data_tr["surv_mask"], dtype=torch.float32)
    y_cum = torch.tensor(data_tr["cum_new_contact_bins"], dtype=torch.float32)
    y_prog = torch.tensor(data_tr["maneuver_progress_m"], dtype=torch.float32)
    y_prot_mask = torch.tensor(data_tr["is_protected_6t"].astype(np.float32) * (~data_tr["contact_at_start"]).astype(np.float32), dtype=torch.float32)
    y_prot = torch.tensor(data_tr["new_body_contact"].astype(np.float32), dtype=torch.float32)

    ds = TensorDataset(torch.tensor(x_norm), torch.tensor(m_norm), y_surv_q, y_surv_m, y_cum, y_prog, y_prot_mask, y_prot)
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(mod.parameters(), lr=8e-4, weight_decay=1e-4)

    # Unweighted discrete-time survival BCE is a strictly proper scoring rule for calibrated probabilities.
    event_pos_w = 1.0

    best_loss = float("inf")
    best_export = None
    mod.train()
    for _ep in range(epochs):
        tot_loss = 0.0
        for bx, bm, bq, bmask, bcum, bprog, bpmask, bprot in loader:
            bx = bx.to(device); bm = bm.to(device)
            bq = bq.to(device); bmask = bmask.to(device)
            bcum = bcum.to(device); bprog = bprog.to(device)
            bpmask = bpmask.to(device); bprot = bprot.to(device)

            opt.zero_grad()
            q, r_cum, pred_prog, prot_logit = mod(bx, bm)

            # 1. Exact discrete-time survival NLL across [0.1, 0.3, 0.6, 1.2, 2.4] s (censored after 1st hit)
            weights_q = torch.where(bq > 0.5, event_pos_w, 1.0) * bmask
            bce_q = F.binary_cross_entropy(q, bq, reduction="none") * weights_q
            loss_surv = bce_q.sum() / bmask.sum().clamp(min=1.0)

            # 2. Cumulative survival risk consistency loss on valid (non-started-in-contact) rows
            valid_row = (bmask[:, 0] > 0.5).float()
            bce_cum = F.binary_cross_entropy(r_cum, bcum, reduction="none").mean(dim=1) * valid_row
            loss_cum = bce_cum.sum() / valid_row.sum().clamp(min=1.0)

            # 3. Longitudinal progress prediction & separate 6+42 protected target
            loss_prog = F.smooth_l1_loss(pred_prog, bprog, beta=0.05)
            bce_prot = F.binary_cross_entropy_with_logits(prot_logit, bprot, reduction="none") * bpmask
            loss_prot = bce_prot.sum() / bpmask.sum().clamp(min=1.0)

            loss = loss_surv + 0.7 * loss_cum + 1.0 * loss_prog + 0.5 * loss_prot
            loss.backward()
            if hasattr(mod, "theta") and mod.theta.grad is not None:
                mod.theta.grad *= mod.adj
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item()) * len(bx)

        ep_loss = tot_loss / len(ds)
        if ep_loss < best_loss:
            best_loss = ep_loss
            prefix = f"{'BioManeuverC' if arch_kind == 'bio' else 'ConvManeuverMLP'}_s{seed}"
            best_export = mod.export(prefix)

    return best_export, {"seed": seed, "train_loss": round(best_loss, 5)}


class PortableManeuverEnsemble:
    """Fast vectorized NumPy runtime: encodes 24x24 observation ONCE, scores M maneuvers in one batch."""

    def __init__(self, arrays: dict, arch_prefix: str = "BioManeuverC", seeds: Tuple[int, ...] = SEEDS):
        self.x_mean = arrays["x_mean"].astype(np.float64)
        self.x_std = np.maximum(arrays["x_std"].astype(np.float64), 1e-4)
        self.m_mean = arrays["m_mean"].astype(np.float64)
        self.m_std = np.maximum(arrays["m_std"].astype(np.float64), 1e-4)
        self.models = []
        for s in seeds:
            p = f"{arch_prefix}_s{s}__"
            arch = str(arrays[f"{p}arch"].item())
            m = {
                "arch": arch,
                "man_w": arrays[f"{p}man_w"].astype(np.float64),
                "man_b": arrays[f"{p}man_b"].astype(np.float64),
                "dec_w": arrays[f"{p}dec_w"].astype(np.float64),
                "dec_b": arrays[f"{p}dec_b"].astype(np.float64),
                "surv_w": arrays[f"{p}surv_w"].astype(np.float64),
                "surv_b": arrays[f"{p}surv_b"].astype(np.float64),
                "prog_w": arrays[f"{p}prog_w"].astype(np.float64),
                "prog_b": arrays[f"{p}prog_b"].astype(np.float64),
                "prot_w": arrays[f"{p}prot_w"].astype(np.float64),
                "prot_b": arrays[f"{p}prot_b"].astype(np.float64),
            }
            if arch == "bio_maneuver_c":
                w_eff = (arrays[f"{p}adj"].astype(np.float64) * arrays[f"{p}sign"].astype(np.float64)
                         * np.log1p(np.exp(np.clip(arrays[f"{p}theta"].astype(np.float64), -30, 30))))
                m.update({
                    "w_eff_t": w_eff.T,
                    "alpha": 0.05 + 0.85 / (1.0 + np.exp(-np.clip(arrays[f"{p}tau_logit"].astype(np.float64), -30, 30))),
                    "enc_w": arrays[f"{p}enc_w"].astype(np.float64),
                    "enc_b": arrays[f"{p}enc_b"].astype(np.float64),
                    "skip_dim": int(arrays[f"{p}belief_skip_dim"].item()),
                })
            else:
                m.update({
                    "state_w": arrays[f"{p}state_w"].astype(np.float64),
                    "state_b": arrays[f"{p}state_b"].astype(np.float64),
                })
            self.models.append(m)

    def encode_once(self, seq_24x24: np.ndarray) -> List[np.ndarray]:
        """Compute state embedding ONCE per decision tick across all ensemble seeds."""
        x_norm = (seq_24x24.astype(np.float64) - self.x_mean[None, :]) / self.x_std[None, :]
        x_norm[:, 14] = 0.0
        embs = []
        for m in self.models:
            if m["arch"] == "bio_maneuver_c":
                alpha = m["alpha"]
                one_m = 1.0 - alpha
                drives = x_norm @ m["enc_w"].T + m["enc_b"]
                w_eff_t = m["w_eff_t"]
                z = np.zeros(w_eff_t.shape[0], dtype=np.float64)
                for t in range(x_norm.shape[0]):
                    z = one_m * z + alpha * np.tanh(drives[t] + z @ w_eff_t)
                embs.append(np.concatenate([z, x_norm[-1, : m["skip_dim"]]]))
            else:
                cat = np.concatenate([x_norm[-1], x_norm[-6:].mean(axis=0), x_norm[-1] - x_norm[-6]])
                embs.append(np.maximum(0.0, cat @ m["state_w"].T + m["state_b"]))
        return embs

    def decode_batch(self, embs: List[np.ndarray], M_batch: np.ndarray) -> dict:
        """Predict [M, 5] monotonic cumulative risks, progress, and spread in one matrix pass."""
        m_norm = (M_batch.astype(np.float64) - self.m_mean[None, :]) / self.m_std[None, :]
        r_cum_all, prog_all, prot_all = [], [], []
        n_cand = len(m_norm)
        for m, emb in zip(self.models, embs):
            me = np.maximum(0.0, m_norm @ m["man_w"].T + m["man_b"])
            emb_tile = np.broadcast_to(emb[None, :], (n_cand, emb.shape[0]))
            h = np.maximum(0.0, np.concatenate([emb_tile, me], axis=1) @ m["dec_w"].T + m["dec_b"])
            logits = np.clip(h @ m["surv_w"].T + m["surv_b"], -30.0, 30.0)
            q = np.clip(1.0 / (1.0 + np.exp(-logits)), 1e-5, 1.0 - 1e-5)
            r_cum = np.clip(1.0 - np.cumprod(1.0 - q, axis=1), 1e-5, 1.0 - 1e-5)
            prog = 0.90 * np.tanh((h @ m["prog_w"].T + m["prog_b"]).ravel())
            prot_l = np.clip((h @ m["prot_w"].T + m["prot_b"]).ravel(), -30.0, 30.0)
            prot_p = 1.0 / (1.0 + np.exp(-prot_l))
            r_cum_all.append(r_cum)
            prog_all.append(prog)
            prot_all.append(prot_p)
        rc_stack = np.stack(r_cum_all, axis=0)
        return {
            "r_cum_mean": rc_stack.mean(axis=0),          # [M, 5] monotonic in [0.1..2.4s]
            "r24_mean": rc_stack[:, :, 4].mean(axis=0),   # [M]
            "r24_std": rc_stack[:, :, 4].std(axis=0),     # [M]
            "prog_mean": np.stack(prog_all, axis=0).mean(axis=0),
            "prot_mean": np.stack(prot_all, axis=0).mean(axis=0),
        }


def evaluate_maneuver_offline(
    weights_path: Path,
    data_val: dict,
    arch_prefix: str,
    train_x_hashes: set | None = None,
) -> dict:
    """Evaluate offline maneuver prediction separated cleanly from contact_at_start and duplicate histories."""
    arr = np.load(weights_path, allow_pickle=False)
    ens = PortableManeuverEnsemble(arr, arch_prefix=arch_prefix)

    n_rows = len(data_val["X"])
    r24 = np.zeros(n_rows, dtype=np.float64)
    r03 = np.zeros(n_rows, dtype=np.float64)
    r_cum_all = np.zeros((n_rows, 5), dtype=np.float64)
    prog_pred = np.zeros(n_rows, dtype=np.float64)

    groups: Dict[Tuple[int, int], List[int]] = {}
    for idx in range(n_rows):
        key = (int(data_val["episode_id"][idx]), int(data_val["tick"][idx]))
        groups.setdefault(key, []).append(idx)

    for _key, idxs in groups.items():
        ix = np.asarray(idxs, dtype=np.int64)
        embs = ens.encode_once(data_val["X"][ix[0]])
        dec = ens.decode_batch(embs, data_val["M"][ix])
        r_cum_all[ix] = dec["r_cum_mean"]
        r03[ix] = dec["r_cum_mean"][:, 1]
        r24[ix] = dec["r24_mean"]
        prog_pred[ix] = dec["prog_mean"]

    disjoint_hist = np.ones(n_rows, dtype=bool)
    if train_x_hashes is not None:
        disjoint_hist = np.asarray(
            [sha256(data_val["X"][i].tobytes()).digest() not in train_x_hashes for i in range(n_rows)],
            dtype=bool,
        )
    valid = (~data_val["contact_at_start"].astype(bool)) & disjoint_hist
    y_new = data_val["new_body_contact"].astype(bool)[valid]
    p24 = r24[valid]
    prev24 = float(np.mean(y_new))
    ap24, roc24 = _binary_ap_roc(y_new, p24)
    brier24, bss24 = _brier_and_skill(y_new, p24, prev24)

    rc_v = r_cum_all[valid]
    monotonic = bool(np.all(np.diff(rc_v, axis=1) >= -1e-9))

    mixed_ok, mixed_total, rand_rates = 0, 0, []
    for _key, idxs in groups.items():
        ix = np.asarray(idxs, dtype=np.int64)
        if not valid[ix[0]]:
            continue
        hits = data_val["new_body_contact"][ix].astype(bool)
        if hits.any() and not hits.all():
            mixed_total += 1
            rand_rates.append(float((~hits).sum()) / float(len(ix)))
            best_pos = int(np.argmin(r24[ix]))
            if not hits[best_pos]:
                mixed_ok += 1

    prot_mask = valid & data_val["is_protected_6t"].astype(bool)
    ap03_prot, _ = _binary_ap_roc(data_val["new_body_contact"].astype(bool)[prot_mask], r03[prot_mask])
    return {
        "valid_disjoint_rows": int(valid.sum()),
        "excluded_duplicate_hist_rows": int((~disjoint_hist).sum()),
        "new_contact_prevalence": round(prev24, 4),
        "horizon_24s_ap": round(float(ap24), 4) if ap24 is not None else None,
        "horizon_24s_roc": round(float(roc24), 4) if roc24 is not None else None,
        "horizon_24s_brier": round(float(brier24), 4),
        "horizon_24s_bss": round(float(bss24), 4),
        "horizon_03s_protected_ap": round(float(ap03_prot), 4) if ap03_prot is not None else None,
        "prog_mae_m": round(float(np.mean(np.abs(prog_pred[valid] - data_val["maneuver_progress_m"][valid]))), 4),
        "cumulative_risk_monotonic_all": monotonic,
        "mixed_new_contact_safe_first": f"{mixed_ok}/{mixed_total}",
        "mixed_expected_random": round(float(np.mean(rand_rates)), 4) if rand_rates else None,
    }


def _train_protected_action_control(
    base: dict,
    data_tr: dict,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    epochs: int,
    device: torch.device,
) -> Tuple[dict, List[dict]]:
    """Train matched 3-seed protected-action control strictly on prim6_* rows of train_c."""
    mask = data_tr["is_protected_6t"].astype(bool) & (~data_tr["contact_at_start"].astype(bool))
    X_sub = (data_tr["X"][mask].astype(np.float32) - x_mean[None, None, :]) / x_std[None, None, :]
    X_sub[:, :, 14] = 0.0
    A_sub = data_tr["a0"][mask].astype(np.int64)
    y_cont = data_tr["cum_new_contact_bins"][mask].astype(np.float32)
    y_prot = data_tr["new_body_contact"][mask].astype(np.float32)
    y_prog = data_tr["maneuver_progress_m"][mask].astype(np.float32)

    exported = {"feat_mean": x_mean.astype(np.float32), "feat_std": x_std.astype(np.float32)}
    logs = []
    pos_w = min(6.0, max(1.0, float((y_prot < 0.5).sum()) / max(float((y_prot > 0.5).sum()), 1.0) * 0.45))
    ds = TensorDataset(
        torch.tensor(X_sub), torch.tensor(A_sub, dtype=torch.long),
        torch.tensor(y_cont), torch.tensor(y_prot), torch.tensor(y_prog),
    )
    for s in SEEDS:
        torch.manual_seed(s)
        mod = BioModularCUDA(base, f"Full_Bio_Modular__s{s}").to(device)
        loader = DataLoader(ds, batch_size=128, shuffle=True)
        opt = torch.optim.AdamW(mod.parameters(), lr=8e-4, weight_decay=1e-4)
        best = float("inf")
        best_w = None
        mod.train()
        for _ in range(epochs):
            tot = 0.0
            for bx, ba, bc, bp, bpr in loader:
                bx = bx.to(device); ba = ba.to(device); bc = bc.to(device); bp = bp.to(device); bpr = bpr.to(device)
                opt.zero_grad()
                out_r, out_u = mod(bx, ba)
                q = torch.sigmoid(out_r[:, :5])
                rc = torch.clamp(1.0 - torch.cumprod(1.0 - q, dim=1), 1e-5, 1.0 - 1e-5)
                pw = torch.where(bp > 0.5, pos_w, 1.0)
                l_prot = (F.binary_cross_entropy_with_logits(out_r[:, 5], bp, reduction="none") * pw).mean()
                loss = F.binary_cross_entropy(rc, bc) + 1.2 * l_prot + F.smooth_l1_loss(out_u[:, 0], bpr, beta=0.05)
                loss.backward()
                mod.theta.grad *= mod.adj
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                tot += float(loss.item()) * len(bx)
            if tot / len(ds) < best:
                best = tot / len(ds)
                best_w = mod.export(f"Full_Bio_Modular__s{s}")
        exported.update(best_w)
        logs.append({"seed": s, "train_loss": round(best, 5)})
    return exported, logs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "runs/p712-phase-c")
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(args.data_dir / "train_c.npz", allow_pickle=False) as d:
        data_tr = {k: d[k] for k in d.files}
    with np.load(args.data_dir / "val_c.npz", allow_pickle=False) as d:
        data_va = {k: d[k] for k in d.files}
    base = dict(np.load(BASE_BIO_NPZ, allow_pickle=False))

    norm_stats = _fit_norm_stats(data_tr["X"], data_tr["M"])
    x_mean, x_std, m_mean, m_std = norm_stats
    train_hashes = {sha256(x.tobytes()).digest() for x in data_tr["X"]}

    exported = {"x_mean": x_mean, "x_std": x_std, "m_mean": m_mean, "m_std": m_std}
    logs = {"bio_maneuver_c": [], "conv_maneuver_mlp": []}
    for s in SEEDS:
        exp_b, log_b = _train_one_maneuver_model("bio", s, base, data_tr, norm_stats, args.epochs, device)
        exported.update(exp_b)
        logs["bio_maneuver_c"].append(log_b)
        exp_c, log_c = _train_one_maneuver_model("conv", s, base, data_tr, norm_stats, args.epochs, device)
        exported.update(exp_c)
        logs["conv_maneuver_mlp"].append(log_c)

    weights_path = args.data_dir / "phase_c_weights.npz"
    np.savez_compressed(weights_path, **exported)

    prot_exported, prot_logs = _train_protected_action_control(base, data_tr, x_mean, x_std, args.epochs, device)
    prot_weights_path = args.data_dir / "phase_c_protected_control_weights.npz"
    np.savez_compressed(prot_weights_path, **prot_exported)
    logs["prot_action_control"] = prot_logs

    val_bio = evaluate_maneuver_offline(weights_path, data_va, "BioManeuverC", train_x_hashes=train_hashes)
    val_conv = evaluate_maneuver_offline(weights_path, data_va, "ConvManeuverMLP", train_x_hashes=train_hashes)

    report = {
        "device": str(device),
        "epochs": args.epochs,
        "weights": str(weights_path.relative_to(REPO_ROOT)),
        "weights_sha256": _sha256_file(weights_path),
        "prot_control_weights": str(prot_weights_path.relative_to(REPO_ROOT)),
        "prot_control_weights_sha256": _sha256_file(prot_weights_path),
        "train_rows": int(len(data_tr["X"])),
        "val_rows": int(len(data_va["X"])),
        "train_logs": logs,
        "val_metrics": {
            "BioManeuverC": val_bio,
            "ConvManeuverMLP": val_conv,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (args.data_dir / "phase_c_train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
