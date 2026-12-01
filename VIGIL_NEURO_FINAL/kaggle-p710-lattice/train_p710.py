"""Task 8: Kaggle T4 GPU PyTorch CUDA fine-tuning of Full_Bio_Modular on multi-step trajectory targets.

Preserves exact FAFB v783 structural adjacency + Dale's Law signs and exports p710_weights.npz
compatible with _PortableP69Policy / _EnsembleP69Policy.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def _find_input_dir() -> Path:
    for p in (
        Path("/kaggle/input/vigil-rover-x-p710-bio-input"),
        Path("/kaggle/input/datasets/shubhamraikwar142/vigil-rover-x-p710-bio-input"),
        Path("runs/p710-gpu/input"),
    ):
        if (p / "train.npz").exists():
            return p
    for cand in Path("/kaggle/input").rglob("train.npz"):
        return cand.parent
    raise FileNotFoundError("Could not locate train.npz in Kaggle input")


class BioModularCUDA(nn.Module):
    def __init__(self, base: dict, key_prefix: str):
        super().__init__()
        p = f"{key_prefix}__"
        self.register_buffer("adj", torch.tensor(base[f"{p}adj"], dtype=torch.float32))
        self.register_buffer("sign", torch.tensor(base[f"{p}sign"], dtype=torch.float32))
        self.belief_skip_dim = int(base[f"{p}belief_skip_dim"].item())
        self.core_type = str(base[f"{p}core_type"].item())

        self.theta = nn.Parameter(torch.tensor(base[f"{p}theta"], dtype=torch.float32))
        self.tau_logit = nn.Parameter(torch.tensor(base[f"{p}tau_logit"], dtype=torch.float32))
        self.enc_w = nn.Parameter(torch.tensor(base[f"{p}enc_w"], dtype=torch.float32))
        self.enc_b = nn.Parameter(torch.tensor(base[f"{p}enc_b"], dtype=torch.float32))
        self.act_emb = nn.Parameter(torch.tensor(base[f"{p}act_emb"], dtype=torch.float32))

        self.hr0_w = nn.Parameter(torch.tensor(base[f"{p}hr0_w"], dtype=torch.float32))
        self.hr0_b = nn.Parameter(torch.tensor(base[f"{p}hr0_b"], dtype=torch.float32))
        self.hr2_w = nn.Parameter(torch.tensor(base[f"{p}hr2_w"], dtype=torch.float32))
        self.hr2_b = nn.Parameter(torch.tensor(base[f"{p}hr2_b"], dtype=torch.float32))
        self.hu0_w = nn.Parameter(torch.tensor(base[f"{p}hu0_w"], dtype=torch.float32))
        self.hu0_b = nn.Parameter(torch.tensor(base[f"{p}hu0_b"], dtype=torch.float32))
        self.hu2_w = nn.Parameter(torch.tensor(base[f"{p}hu2_w"], dtype=torch.float32))
        self.hu2_b = nn.Parameter(torch.tensor(base[f"{p}hu2_b"], dtype=torch.float32))

    def forward(self, x_norm: torch.Tensor, act_idx: torch.Tensor):
        w_eff = self.adj * self.sign * F.softplus(self.theta)
        alpha = 0.05 + 0.85 * torch.sigmoid(self.tau_logit)
        one_m = 1.0 - alpha
        drives = torch.einsum("btc,nc->btn", x_norm, self.enc_w) + self.enc_b
        z = torch.zeros(x_norm.shape[0], self.adj.shape[0], device=x_norm.device, dtype=x_norm.dtype)
        wt = w_eff.t()
        for t in range(x_norm.shape[1]):
            z = one_m * z + alpha * torch.tanh(drives[:, t, :] + z @ wt)
        ro_in = torch.cat([z, x_norm[:, -1, : self.belief_skip_dim], self.act_emb[act_idx]], dim=-1)
        hr0 = F.relu(F.linear(ro_in, self.hr0_w, self.hr0_b))
        out_r = F.linear(hr0, self.hr2_w, self.hr2_b)
        hu0 = F.relu(F.linear(ro_in, self.hu0_w, self.hu0_b))
        out_u = F.linear(hu0, self.hu2_w, self.hu2_b)
        return out_r, out_u

    def export(self, key_prefix: str) -> dict:
        p = f"{key_prefix}__"
        return {
            f"{p}core_type": np.array([self.core_type]),
            f"{p}adj": self.adj.detach().cpu().numpy().astype(np.float32),
            f"{p}sign": self.sign.detach().cpu().numpy().astype(np.float32),
            f"{p}belief_skip_dim": np.array([self.belief_skip_dim], dtype=np.int64),
            f"{p}theta": self.theta.detach().cpu().numpy().astype(np.float32),
            f"{p}tau_logit": self.tau_logit.detach().cpu().numpy().astype(np.float32),
            f"{p}enc_w": self.enc_w.detach().cpu().numpy().astype(np.float32),
            f"{p}enc_b": self.enc_b.detach().cpu().numpy().astype(np.float32),
            f"{p}act_emb": self.act_emb.detach().cpu().numpy().astype(np.float32),
            f"{p}hr0_w": self.hr0_w.detach().cpu().numpy().astype(np.float32),
            f"{p}hr0_b": self.hr0_b.detach().cpu().numpy().astype(np.float32),
            f"{p}hr2_w": self.hr2_w.detach().cpu().numpy().astype(np.float32),
            f"{p}hr2_b": self.hr2_b.detach().cpu().numpy().astype(np.float32),
            f"{p}hu0_w": self.hu0_w.detach().cpu().numpy().astype(np.float32),
            f"{p}hu0_b": self.hu0_b.detach().cpu().numpy().astype(np.float32),
            f"{p}hu2_w": self.hu2_w.detach().cpu().numpy().astype(np.float32),
            f"{p}hu2_b": self.hu2_b.detach().cpu().numpy().astype(np.float32),
        }


def main() -> None:
    t0 = time.time()
    in_dir = _find_input_dir()
    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("runs/p710-gpu/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, input: {in_dir}")

    base = dict(np.load(in_dir / "base_weights.npz", allow_pickle=True))
    feat_mean = base["feat_mean"].astype(np.float32)
    feat_std = np.maximum(base["feat_std"].astype(np.float32), 1e-4)

    def _load_split(name: str):
        with np.load(in_dir / f"{name}.npz") as d:
            x_n = (d["X"].astype(np.float32) - feat_mean[None, None, :]) / feat_std[None, None, :]
            return {
                "x": torch.tensor(x_n, dtype=torch.float32),
                "act": torch.tensor(d["action"], dtype=torch.long),
                "yh": torch.tensor(d["y_risk_horizons"], dtype=torch.float32),
                "yp": torch.tensor(d["y_risk_protected"], dtype=torch.float32),
                "yg": torch.tensor(d["y_progress_protected"], dtype=torch.float32),
                "yd": torch.tensor(d["y_signed_delta_u"], dtype=torch.float32),
            }

    tr, va, te = _load_split("train"), _load_split("val"), _load_split("test")
    tr_loader = DataLoader(TensorDataset(tr["x"], tr["act"], tr["yh"], tr["yp"], tr["yg"], tr["yd"]), batch_size=128, shuffle=True)

    exported = {"feat_mean": feat_mean, "feat_std": feat_std}
    seed_metrics = {}
    for seed in (7, 17, 27):
        torch.manual_seed(seed)
        kp = f"Full_Bio_Modular__s{seed}"
        mod = BioModularCUDA(base, kp).to(device)
        opt = torch.optim.AdamW([
            {"params": [mod.theta, mod.tau_logit, mod.enc_w, mod.enc_b, mod.act_emb], "lr": 3e-4},
            {"params": [mod.hr0_w, mod.hr0_b, mod.hr2_w, mod.hr2_b, mod.hu0_w, mod.hu0_b, mod.hu2_w, mod.hu2_b], "lr": 1.5e-3},
        ], weight_decay=1e-4)

        best_val = 1e9
        best_state = None
        for epoch in range(90):
            mod.train()
            for xb, ab, yh, yp, yg, yd in tr_loader:
                xb, ab, yh, yp, yg, yd = [t.to(device) for t in (xb, ab, yh, yp, yg, yd)]
                out_r, out_u = mod(xb, ab)
                q = torch.sigmoid(out_r[:, :5])
                r_cum = torch.clamp(1.0 - torch.cumprod(1.0 - q, dim=1), 1e-5, 1.0 - 1e-5)
                loss_haz = F.binary_cross_entropy(r_cum, yh)
                loss_prot = F.binary_cross_entropy_with_logits(out_r[:, 5], yp)
                loss_prog = F.smooth_l1_loss(out_u[:, 0], yg, beta=0.05)
                loss_du = F.smooth_l1_loss(out_u[:, 1], yd, beta=0.05)
                loss = loss_haz + 1.2 * loss_prot + 1.5 * loss_prog + 0.8 * loss_du
                opt.zero_grad()
                loss.backward()
                # Preserve exact structural FAFB connectome wiring mask
                if mod.theta.grad is not None:
                    mod.theta.grad *= mod.adj
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()

            mod.eval()
            with torch.no_grad():
                vr, vu = mod(va["x"].to(device), va["act"].to(device))
                vq = torch.sigmoid(vr[:, :5])
                vr_cum = torch.clamp(1.0 - torch.cumprod(1.0 - vq, dim=1), 1e-5, 1.0 - 1e-5)
                val_loss = float(
                    F.binary_cross_entropy(vr_cum, va["yh"].to(device))
                    + 1.2 * F.binary_cross_entropy_with_logits(vr[:, 5], va["yp"].to(device))
                    + 1.5 * F.smooth_l1_loss(vu[:, 0], va["yg"].to(device), beta=0.05)
                    + 0.8 * F.smooth_l1_loss(vu[:, 1], va["yd"].to(device), beta=0.05)
                )
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

        if best_state is not None:
            mod.load_state_dict(best_state)
        mod.eval()
        with torch.no_grad():
            tr_r, tr_u = mod(te["x"].to(device), te["act"].to(device))
            tq = torch.sigmoid(tr_r[:, :5])
            tcum = 1.0 - torch.cumprod(1.0 - tq, dim=1)
            r_prot = torch.sigmoid(tr_r[:, 5])
            y_bin = (te["yp"].to(device) >= 0.5).float()
            tp_acc = float(((r_prot >= 0.5).float() == y_bin).float().mean())
            seed_metrics[f"s{seed}"] = {
                "best_val_loss": round(best_val, 5),
                "test_risk_acc": round(tp_acc, 4),
                "test_risk_brier": round(float(torch.mean((r_prot - te["yp"].to(device)) ** 2)), 5),
                "test_cum04_mae": round(float(torch.mean(torch.abs(tcum[:, 4] - te["yh"][:, 4].to(device)))), 5),
                "test_prog_mae": round(float(torch.mean(torch.abs(tr_u[:, 0] - te["yg"].to(device)))), 5),
                "test_du_mae": round(float(torch.mean(torch.abs(tr_u[:, 1] - te["yd"].to(device)))), 5),
            }
        exported.update(mod.export(kp))

    np.savez_compressed(out_dir / "p710_weights.npz", **exported)
    summary = {
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_s": round(time.time() - t0, 2),
        "train_n": int(len(tr["x"])),
        "val_n": int(len(va["x"])),
        "test_n": int(len(te["x"])),
        "seeds": seed_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
