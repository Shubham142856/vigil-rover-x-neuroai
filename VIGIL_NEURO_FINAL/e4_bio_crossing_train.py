"""Pure-NumPy Analytical-Backprop Trainer for Matched Crossing Predictors.

Trains directly on the physically executed wait/advance/resume rollout dataset using
identical architecture, mirror augmentation, regularization, and optimization budget
across Full_T4T5, Dir_Ablated, and Conv_Motion, across identifiable replicates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Tuple

import numpy as np

from e4_bio_crossing_features import (
    CAND_DIM,
    MODES,
    STATE_DIM,
    apply_mode_state_mask,
    mirror_bio_crossing_features,
)


def _gelu(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact tanh-approx GELU activation and derivative wrt pre-activation x."""
    c = 0.7978845608028654  # sqrt(2/pi)
    k = 0.044715
    x2 = x * x
    u = c * (x + k * x * x2)
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * k * x2)
    dt_dx = (1.0 - t * t) * du
    y = 0.5 * x * (1.0 + t)
    dy_dx = 0.5 * (1.0 + t) + 0.5 * x * dt_dx
    return y, dy_dx


def _huber_loss_and_grad(pred: np.ndarray, target: np.ndarray, delta: float = 0.25) -> Tuple[float, np.ndarray]:
    diff = pred - target
    abs_d = np.abs(diff)
    quad = abs_d <= delta
    loss = np.where(quad, 0.5 * diff * diff, delta * (abs_d - 0.5 * delta))
    grad = np.where(quad, diff, delta * np.sign(diff)) / max(len(pred), 1)
    return float(np.mean(loss)), grad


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
    if len(a) < 2:
        return 0.0
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


class PortableBioCrossingPredictor:
    """Portable <0.5 ms CPU predictor sharing identical architecture across all 3 modes."""

    def __init__(self, weights: dict, mode: str):
        self.mode = str(mode)
        self.s_mean = np.asarray(weights["s_mean"], dtype=np.float32)
        self.s_std = np.asarray(weights["s_std"], dtype=np.float32)
        self.c_mean = np.asarray(weights["c_mean"], dtype=np.float32)
        self.c_std = np.asarray(weights["c_std"], dtype=np.float32)
        self.enc_w1 = np.asarray(weights["enc_w1"], dtype=np.float64)
        self.enc_b1 = np.asarray(weights["enc_b1"], dtype=np.float64)
        self.enc_w2 = np.asarray(weights["enc_w2"], dtype=np.float64)
        self.enc_b2 = np.asarray(weights["enc_b2"], dtype=np.float64)
        self.head_w1 = np.asarray(weights["head_w1"], dtype=np.float64)
        self.head_b1 = np.asarray(weights["head_b1"], dtype=np.float64)
        self.head_w2 = np.asarray(weights["head_w2"], dtype=np.float64)
        self.head_b2 = np.asarray(weights["head_b2"], dtype=np.float64)

    def encode_state(self, s_vec: np.ndarray) -> np.ndarray:
        s_in = s_vec[None, :] if s_vec.ndim == 1 else s_vec
        s_in = apply_mode_state_mask(s_in, self.mode)
        sn = ((s_in - self.s_mean[None, :]) / np.maximum(self.s_std[None, :], 1e-3)).astype(np.float64)
        h1, _ = _gelu(sn @ self.enc_w1 + self.enc_b1[None, :])
        z = np.tanh(h1 @ self.enc_w2 + self.enc_b2[None, :])
        return z[0] if s_vec.ndim == 1 else z

    def predict_candidates(self, z_state: np.ndarray, cands: np.ndarray) -> Dict[str, np.ndarray]:
        n = cands.shape[0]
        zb = np.broadcast_to(z_state[None, :], (n, z_state.shape[0])) if z_state.ndim == 1 else z_state
        cn = ((cands - self.c_mean[None, :]) / np.maximum(self.c_std[None, :], 1e-3)).astype(np.float64)
        x = np.concatenate([zb, cn], axis=1)
        h, _ = _gelu(x @ self.head_w1 + self.head_b1[None, :])
        out = h @ self.head_w2 + self.head_b2[None, :]
        r_clip = np.clip(out[:, 0], -20.0, 20.0)
        return {
            "p_risk": (1.0 / (1.0 + np.exp(-r_clip))).astype(np.float32),
            "pred_prog": out[:, 1].astype(np.float32),
            "pred_util": out[:, 2].astype(np.float32),
        }


def _init_params(rng: np.random.Generator, hidden: int = 96, latent: int = 32) -> Dict[str, np.ndarray]:
    """Xavier/He-scaled orthogonal parameter initialization shared across modes."""
    return {
        "enc_w1": (rng.normal(0.0, math.sqrt(2.0 / STATE_DIM), size=(STATE_DIM, hidden))).astype(np.float64),
        "enc_b1": np.zeros(hidden, dtype=np.float64),
        "enc_w2": (rng.normal(0.0, math.sqrt(1.0 / hidden), size=(hidden, latent))).astype(np.float64),
        "enc_b2": np.zeros(latent, dtype=np.float64),
        "head_w1": (rng.normal(0.0, math.sqrt(2.0 / (latent + CAND_DIM)), size=(latent + CAND_DIM, latent))).astype(np.float64),
        "head_b1": np.zeros(latent, dtype=np.float64),
        "head_w2": (rng.normal(0.0, math.sqrt(1.0 / latent), size=(latent, 3))).astype(np.float64),
        "head_b2": np.zeros(3, dtype=np.float64),
    }


def forward_and_grads(
    params: Dict[str, np.ndarray],
    sn: np.ndarray,
    cn: np.ndarray,
    y: np.ndarray,
    pos_weight: float = 1.5,
) -> Tuple[float, Dict[str, np.ndarray], np.ndarray]:
    """Exact forward pass, loss, and analytical parameter gradients for finite-diff checks & training."""
    z1 = sn @ params["enc_w1"] + params["enc_b1"][None, :]
    h1, dh1 = _gelu(z1)
    z2 = h1 @ params["enc_w2"] + params["enc_b2"][None, :]
    z = np.tanh(z2)

    xh = np.concatenate([z, cn], axis=1)
    z3 = xh @ params["head_w1"] + params["head_b1"][None, :]
    h3, dh3 = _gelu(z3)
    out = h3 @ params["head_w2"] + params["head_b2"][None, :]

    n = float(max(len(y), 1))
    # Weighted BCE on risk + SmoothL1/Huber on prog and util
    logit = np.clip(out[:, 0], -20.0, 20.0)
    prob = 1.0 / (1.0 + np.exp(-logit))
    yr = y[:, 0]
    wt = np.where(yr > 0.5, pos_weight, 1.0)
    loss_r = float(np.mean(wt * (np.logaddexp(0.0, logit) - yr * logit)))
    g_out0 = (wt * (prob - yr)) / n

    loss_p, g_out1 = _huber_loss_and_grad(out[:, 1], y[:, 1], delta=0.25)
    loss_u, g_out2 = _huber_loss_and_grad(out[:, 2], y[:, 2], delta=0.25)

    total_loss = loss_r + 0.8 * loss_p + 1.2 * loss_u
    d_out = np.stack([g_out0, 0.8 * g_out1, 1.2 * g_out2], axis=1)

    grads: Dict[str, np.ndarray] = {}
    grads["head_w2"] = h3.T @ d_out
    grads["head_b2"] = np.sum(d_out, axis=0)

    d_h3 = d_out @ params["head_w2"].T
    d_z3 = d_h3 * dh3
    grads["head_w1"] = xh.T @ d_z3
    grads["head_b1"] = np.sum(d_z3, axis=0)

    d_xh = d_z3 @ params["head_w1"].T
    d_z = d_xh[:, : z.shape[1]]
    d_z2 = d_z * (1.0 - z * z)
    grads["enc_w2"] = h1.T @ d_z2
    grads["enc_b2"] = np.sum(d_z2, axis=0)

    d_h1 = d_z2 @ params["enc_w2"].T
    d_z1 = d_h1 * dh1
    grads["enc_w1"] = sn.T @ d_z1
    grads["enc_b1"] = np.sum(d_z1, axis=0)

    return total_loss, grads, out


def train_single_model(
    mode: str,
    tr_s: np.ndarray,
    tr_c: np.ndarray,
    tr_y: np.ndarray,
    va_s: np.ndarray,
    va_c: np.ndarray,
    va_y: np.ndarray,
    out_npz: Path,
    seed: int = 71203,
    replicate_idx: int = 0,
    epochs: int = 75,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-3,
) -> dict:
    """Train one NumPy AdamW checkpoint with identical augmentation & early stopping."""
    t0 = perf_counter()
    rng = np.random.default_rng(seed)

    # Identical L<->R mirror augmentation for every compared mode
    ms, mc = mirror_bio_crossing_features(tr_s, tr_c)
    s_aug = apply_mode_state_mask(np.concatenate([tr_s, ms], axis=0), mode)
    c_aug = np.concatenate([tr_c, mc], axis=0)
    y_aug = np.concatenate([tr_y, tr_y], axis=0).astype(np.float64)

    va_sm = apply_mode_state_mask(va_s, mode)
    s_mean = s_aug.mean(axis=0).astype(np.float32)
    s_std = np.maximum(s_aug.std(axis=0), 1e-3).astype(np.float32)
    c_mean = c_aug.mean(axis=0).astype(np.float32)
    c_std = np.maximum(c_aug.std(axis=0), 1e-3).astype(np.float32)

    sn_tr = ((s_aug - s_mean[None, :]) / s_std[None, :]).astype(np.float64)
    cn_tr = ((c_aug - c_mean[None, :]) / c_std[None, :]).astype(np.float64)
    sn_va = ((va_sm - s_mean[None, :]) / s_std[None, :]).astype(np.float64)
    cn_va = ((va_c - c_mean[None, :]) / c_std[None, :]).astype(np.float64)
    yv = va_y.astype(np.float64)

    pos_cnt = float(max(1, np.sum(y_aug[:, 0] > 0.5)))
    neg_cnt = float(max(1, np.sum(y_aug[:, 0] <= 0.5)))
    pos_w = float(min(3.5, max(1.0, neg_cnt / pos_cnt)))

    params = _init_params(rng)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    best_val_loss = float("inf")
    best_params = {k: p.copy() for k, p in params.items()}
    step_num = 0
    n = sn_tr.shape[0]

    for _ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            step_num += 1
            _, grads, _ = forward_and_grads(params, sn_tr[idx], cn_tr[idx], y_aug[idx], pos_weight=pos_w)
            bc1 = 1.0 - (0.9 ** step_num)
            bc2 = 1.0 - (0.999 ** step_num)
            for k in params:
                g = grads[k]
                if k.endswith(("w1", "w2")):
                    params[k] *= (1.0 - lr * weight_decay)
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                m_hat = m[k] / bc1
                v_hat = v[k] / bc2
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        v_loss, _, _ = forward_and_grads(params, sn_va, cn_va, yv, pos_weight=1.0)
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_params = {k: p.copy() for k, p in params.items()}

    weights = {
        "s_mean": s_mean,
        "s_std": s_std,
        "c_mean": c_mean,
        "c_std": c_std,
        **{k: arr.astype(np.float32) for k, arr in best_params.items()},
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **weights)

    pred = PortableBioCrossingPredictor(weights, mode=mode)
    zv = pred.encode_state(va_s)
    pv = pred.predict_candidates(zv, va_c)
    vm_s, vm_c = mirror_bio_crossing_features(va_s, va_c)
    zm = pred.encode_state(vm_s)
    pm = pred.predict_candidates(zm, vm_c)

    return {
        "mode": mode,
        "replicate_idx": int(replicate_idx),
        "seed": int(seed),
        "checkpoint": str(out_npz.name),
        "elapsed_s": round(perf_counter() - t0, 3),
        "best_val_loss": round(float(best_val_loss), 5),
        "val_risk_ap": round(_ap_score(va_y[:, 0], pv["p_risk"]), 4),
        "val_prog_pearson": round(_pearson(va_y[:, 1], pv["pred_prog"]), 4),
        "val_util_pearson": round(_pearson(va_y[:, 2], pv["pred_util"]), 4),
        "mirror_abs_diff_risk": round(float(np.mean(np.abs(pv["p_risk"] - pm["p_risk"]))), 5),
        "mirror_abs_diff_util": round(float(np.mean(np.abs(pv["pred_util"] - pm["pred_util"]))), 5),
    }


def train_all_replicates(dataset_npz: Path, ckpt_dir: Path, replicate_seeds: Tuple[int, ...] = (71203, 71204, 71205)) -> dict:
    """Train matched Full_T4T5, Dir_Ablated, and Conv_Motion models across all replicates."""
    ds = np.load(dataset_npz, allow_pickle=False)
    tr_c, tr_y = ds["train_C"], ds["train_Y"]
    va_c, va_y = ds["val_C"], ds["val_Y"]

    records: List[dict] = []
    for rep_idx, sd in enumerate(replicate_seeds):
        for mode in MODES:
            tr_s = ds[f"train_S_{mode}"]
            va_s = ds[f"val_S_{mode}"]
            path = ckpt_dir / f"weights_{mode}_rep{rep_idx}.npz"
            rep = train_single_model(mode, tr_s, tr_c, tr_y, va_s, va_c, va_y, path, seed=sd, replicate_idx=rep_idx)
            records.append(rep)

    by_mode: Dict[str, dict] = {}
    for mode in MODES:
        rows = [r for r in records if r["mode"] == mode]
        by_mode[mode] = {
            "val_risk_ap_mean": round(float(np.mean([r["val_risk_ap"] for r in rows])), 4),
            "val_util_pearson_mean": round(float(np.mean([r["val_util_pearson"] for r in rows])), 4),
            "val_prog_pearson_mean": round(float(np.mean([r["val_prog_pearson"] for r in rows])), 4),
            "mirror_abs_diff_util_mean": round(float(np.mean([r["mirror_abs_diff_util"] for r in rows])), 5),
        }

    summary = {"replicate_seeds": list(replicate_seeds), "replicates": records, "by_mode_mean": by_mode}
    (ckpt_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
