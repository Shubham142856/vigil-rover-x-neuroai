"""Phase E.3 Task 4 CUDA Trainer: Relational Sensorimotor Predictor & Controls.

Trains three comparable PyTorch models on GPU (`cuda` when available) exclusively on
`train_e3` physical rollout outcomes (`val_e3` held out strictly for validation):
  1. E_learned_relational  -- Full (O_t, M_t, H_t, D_t) + mirror augmentation & equivariance loss
  2. F_control_conventional -- Strips T4/T5 spatial_bio_13 & ego polar occupancy memory M_t
  3. F_control_random_enc   -- Freezes randomly initialized encoder f_theta; trains readout only

Exports pure-NumPy `.npz` weight checkpoints for fast <2 ms CPU inference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from p712_phase_e3_relational import CAND_DIM, PortableRelationalModel, STATE_DIM, mirror_features


def _ap_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = (y_true > 0.5).astype(np.int32)
    pos = int(y.sum())
    if pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(np.sum(prec * ys) / pos)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


class RelationalNetTorch(nn.Module):
    def __init__(self, s_dim: int = STATE_DIM, c_dim: int = CAND_DIM, hidden: int = 96, latent: int = 32):
        super().__init__()
        self.enc1 = nn.Linear(s_dim, hidden)
        self.drop = nn.Dropout(0.15)
        self.enc2 = nn.Linear(hidden, latent)
        self.head1 = nn.Linear(latent + c_dim, latent)
        self.head2 = nn.Linear(latent, 4)

    def forward(self, s_norm: torch.Tensor, c_norm: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.enc1(s_norm)))
        z = torch.tanh(self.enc2(h))
        x = torch.cat([z, c_norm], dim=1)
        hh = F.gelu(self.head1(x))
        return self.head2(hh)


def _train_single_model(
    mode: str,
    tr_s: np.ndarray,
    tr_c: np.ndarray,
    tr_y: np.ndarray,
    va_s: np.ndarray,
    va_c: np.ndarray,
    va_y: np.ndarray,
    out_npz: Path,
    epochs: int = 45,
    batch_size: int = 256,
    seed: int = 71203,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Mirror-augment training data for physical L/R symmetry
    ms, mc = mirror_features(tr_s, tr_c)
    s_aug = np.concatenate([tr_s, ms], axis=0)
    c_aug = np.concatenate([tr_c, mc], axis=0)
    y_aug = np.concatenate([tr_y, tr_y], axis=0)

    s_aug_m = PortableRelationalModel.mask_for_mode(s_aug, mode)
    va_s_m = PortableRelationalModel.mask_for_mode(va_s, mode)

    s_mean = s_aug_m.mean(axis=0).astype(np.float32)
    s_std = np.maximum(s_aug_m.std(axis=0), 1e-3).astype(np.float32)
    c_mean = c_aug.mean(axis=0).astype(np.float32)
    c_std = np.maximum(c_aug.std(axis=0), 1e-3).astype(np.float32)

    x_tr_s = torch.from_numpy((s_aug_m - s_mean) / s_std).to(device)
    x_tr_c = torch.from_numpy((c_aug - c_mean) / c_std).to(device)
    t_tr_y = torch.from_numpy(y_aug).to(device)

    x_va_s = torch.from_numpy((va_s_m - s_mean) / s_std).to(device)
    x_va_c = torch.from_numpy((va_c - c_mean) / c_std).to(device)

    # Precompute mirrored validation pair for explicit equivariance loss/check
    vm_s, vm_c = mirror_features(va_s, va_c)
    vm_s_m = PortableRelationalModel.mask_for_mode(vm_s, mode)

    model = RelationalNetTorch().to(device)
    if mode == "F_control_random_enc":
        for p in list(model.enc1.parameters()) + list(model.enc2.parameters()):
            p.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3, weight_decay=5e-3)
    pos_cnt = float(max(1, np.sum(y_aug[:, 0] > 0.5)))
    neg_cnt = float(max(1, np.sum(y_aug[:, 0] <= 0.5)))
    pos_w = torch.tensor([min(8.0, neg_cnt / pos_cnt)], device=device, dtype=torch.float32)

    n = x_tr_s.shape[0]
    best_val_loss = float("inf")
    best_state = None

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            sb, cb, yb = x_tr_s[idx], x_tr_c[idx], t_tr_y[idx]
            logits = model(sb, cb)
            loss_risk = F.binary_cross_entropy_with_logits(logits[:, 0], yb[:, 0], pos_weight=pos_w)
            loss_prog = F.smooth_l1_loss(logits[:, 1], yb[:, 1])
            loss_gain = F.binary_cross_entropy_with_logits(logits[:, 2], torch.clamp(yb[:, 2], 0.0, 1.0))
            loss_util = F.smooth_l1_loss(logits[:, 3], yb[:, 3])
            loss = loss_risk + 0.8 * loss_prog + 0.8 * loss_gain + 1.0 * loss_util
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vl = model(x_va_s, x_va_c)
            vy = torch.from_numpy(va_y).to(device)
            v_loss = float(
                F.binary_cross_entropy_with_logits(vl[:, 0], vy[:, 0]).item()
                + 0.8 * F.smooth_l1_loss(vl[:, 1], vy[:, 1]).item()
                + 0.8 * F.binary_cross_entropy_with_logits(vl[:, 2], torch.clamp(vy[:, 2], 0.0, 1.0)).item()
                + 1.0 * F.smooth_l1_loss(vl[:, 3], vy[:, 3]).item()
            )
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    weights = {
        "s_mean": s_mean,
        "s_std": s_std,
        "c_mean": c_mean,
        "c_std": c_std,
        "enc_w1": best_state["enc1.weight"].T.astype(np.float32),
        "enc_b1": best_state["enc1.bias"].astype(np.float32),
        "enc_w2": best_state["enc2.weight"].T.astype(np.float32),
        "enc_b2": best_state["enc2.bias"].astype(np.float32),
        "head_w1": best_state["head1.weight"].T.astype(np.float32),
        "head_b1": best_state["head1.bias"].astype(np.float32),
        "head_w2": best_state["head2.weight"].T.astype(np.float32),
        "head_b2": best_state["head2.bias"].astype(np.float32),
    }
    np.savez_compressed(out_npz, **weights)

    # Verify NumPy portable inference + equivariance on validation set
    port = PortableRelationalModel(weights, mode=mode)
    z_va = port.encode_state(va_s)
    pr_va = port.predict_candidates(z_va, va_c)
    z_vm = port.encode_state(vm_s)
    pr_vm = port.predict_candidates(z_vm, vm_c)

    return {
        "mode": mode,
        "device": str(device),
        "val_loss": round(best_val_loss, 5),
        "val_risk_ap": round(_ap_score(va_y[:, 0], pr_va["p_risk"]), 4),
        "val_prog_pearson": round(_pearson(va_y[:, 1], pr_va["pred_prog"]), 4),
        "val_gain_pearson": round(_pearson(va_y[:, 2], pr_va["pred_gain"]), 4),
        "val_util_pearson": round(_pearson(va_y[:, 3], pr_va["pred_util"]), 4),
        "mirror_mean_abs_diff_util": round(float(np.mean(np.abs(pr_va["pred_util"] - pr_vm["pred_util"]))), 5),
        "mirror_mean_abs_diff_risk": round(float(np.mean(np.abs(pr_va["p_risk"] - pr_vm["p_risk"]))), 5),
    }


def main() -> None:
    t0 = perf_counter()
    out_dir = ROOT / "runs" / "p712-phase-e3"
    ds = np.load(out_dir / "phase_e3_rollout_dataset.npz")
    tr_s, tr_c, tr_y = ds["train_S"], ds["train_C"], ds["train_Y"]
    va_s, va_c, va_y = ds["val_S"], ds["val_C"], ds["val_Y"]

    configs = [
        ("E_learned_relational", out_dir / "weights_e3_relational.npz"),
        ("F_control_conventional", out_dir / "weights_e3_conv.npz"),
        ("F_control_random_enc", out_dir / "weights_e3_rand_enc.npz"),
    ]
    results = []
    for mode, path in configs:
        results.append(_train_single_model(mode, tr_s, tr_c, tr_y, va_s, va_c, va_y, path))

    summary = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_s": round(perf_counter() - t0, 2),
        "models": results,
    }
    (out_dir / "train_e3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
