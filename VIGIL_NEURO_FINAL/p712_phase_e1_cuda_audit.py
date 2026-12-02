"""Phase E.1 Task 3: PyTorch CUDA matched 35-epoch ablation audit of Phase E recoverability head."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent


def avg_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    ys = y_true[order]
    n_pos = int(np.sum(ys))
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(np.sum(prec * ys) / n_pos)


def fit_eval_cuda_mlp(x_tr: np.ndarray, yrec_tr: np.ndarray, ydu_tr: np.ndarray, x_va: np.ndarray, yrec_va: np.ndarray, epochs: int = 35) -> float:
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-4)
    x_tr_n = ((x_tr - mu[None, :]) / sd[None, :]).astype(np.float32)
    x_va_n = ((x_va - mu[None, :]) / sd[None, :]).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    net = nn.Sequential(nn.Linear(x_tr_n.shape[1], 96), nn.ReLU(), nn.Linear(96, 2)).to(device)
    pos_rate = max(float(np.mean(yrec_tr)), 1e-3)
    pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device).clamp(max=6.0)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    mse = nn.SmoothL1Loss()
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)

    tx = torch.from_numpy(x_tr_n).to(device)
    tyr = torch.from_numpy(yrec_tr.astype(np.float32)).to(device)
    tyd = torch.from_numpy(ydu_tr.astype(np.float32)).to(device)
    vx = torch.from_numpy(x_va_n).to(device)

    best_ap = 0.0
    for _ep in range(epochs):
        net.train()
        perm = torch.randperm(tx.shape[0], device=device)
        for i in range(0, tx.shape[0], 256):
            idx = perm[i : i + 256]
            out = net(tx[idx])
            loss = bce(out[:, 0], tyr[idx]) + 2.5 * mse(torch.sigmoid(out[:, 1]), tyd[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p_val = torch.sigmoid(net(vx)[:, 0]).cpu().numpy()
        best_ap = max(best_ap, avg_precision(yrec_va, p_val))
    return round(best_ap, 4)


def main() -> None:
    d = np.load(ROOT / "runs" / "p712-phase-e" / "phase_e_train_val.npz")
    e_tr, m_tr, s_tr, yr_tr, yd_tr = d["train_emb"], d["train_m"], d["train_sc"], d["train_yrec"], d["train_ydu"]
    e_va, m_va, s_va, yr_va = d["val_emb"], d["val_m"], d["val_sc"], d["val_yrec"]

    rng = np.random.default_rng(777)
    rproj = rng.normal(0.0, 1.0 / math.sqrt(e_tr.shape[1]), size=(e_tr.shape[1], 340)).astype(np.float32)
    e_tr_rand = np.tanh(e_tr @ rproj)
    e_va_rand = np.tanh(e_va @ rproj)
    ptr = rng.permutation(len(e_tr))
    pva = rng.permutation(len(e_va))

    res = {
        "cuda_matched_35ep": {
            "scalars6_only": fit_eval_cuda_mlp(s_tr, yr_tr, yd_tr, s_va, yr_va),
            "maneuver27_plus_sc6": fit_eval_cuda_mlp(np.hstack([m_tr, s_tr]), yr_tr, yd_tr, np.hstack([m_va, s_va]), yr_va),
            "bio340_only_no_sc6": fit_eval_cuda_mlp(np.hstack([e_tr, m_tr]), yr_tr, yd_tr, np.hstack([e_va, m_va]), yr_va),
            "shuffled_emb_m27_sc6": fit_eval_cuda_mlp(np.hstack([e_tr[ptr], m_tr, s_tr]), yr_tr, yd_tr, np.hstack([e_va[pva], m_va, s_va]), yr_va),
            "random_proj340_m27_sc6": fit_eval_cuda_mlp(np.hstack([e_tr_rand, m_tr, s_tr]), yr_tr, yd_tr, np.hstack([e_va_rand, m_va, s_va]), yr_va),
            "full_bio340_m27_sc6": fit_eval_cuda_mlp(np.hstack([e_tr, m_tr, s_tr]), yr_tr, yd_tr, np.hstack([e_va, m_va, s_va]), yr_va),
        }
    }
    out_p = ROOT / "runs" / "p712-phase-e1" / "phase_e1_cuda_audit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
