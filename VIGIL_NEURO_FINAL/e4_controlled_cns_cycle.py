"""Controlled Integrated MaleCNS vs Baseline Cycle (Gates 6, 7, and 8).

Runs ONE disciplined, matched scientific cycle without touching any frozen baseline files,
checkpoints, or SEALED_SEEDS (871072..871095):
  1. Stage 6 Matched Training (25 epochs, [171]+[18] predictive dataset, L<->R mirror
     augmentation, train-only Platt calibration):
       - Planner_Only (Frozen Arm D on P0-1 + P0_2b_LocalClear)
       - Conventional_MLP (Conv optical flow + Conventional Kalman)
       - Bio_Full_MLP (T4/T5 optical flow + Bio-conditioned Kalman)
       - Bio_Dir_Ablated_MLP (Visual direction + signed track velocity masked)
       - MaleCNS_Mode2 (5,177-node functional connectome, RTX 4050 CUDA BPTT)
       - MaleCNS_Mode3 (2,664-node realtime connectome, RTX 4050 CUDA BPTT)
       - MaleCNS_UntrainedGains (Mode 2 topology with frozen g_ij=1.0 gains)
       - MaleCNS_Rewired (Mode 2 degree-preserving rewired control, seed=42)
  2. Stage 7 Pathway Ablations & Restoration (dataset + closed-loop PyBullet val):
       - Acute silencing of vnc_ascending_feedback, t4t5_directional_motion,
         lc4_lplc2_looming, central_complex_heading, recurrent_temporal_memory,
         dynamic_predictive_belief, plus input-level predictive channel ablation,
         followed by verified restoration to baseline outputs.
  3. Stage 8 Acceptance, Real-Time 1-Worker 50 ms Audit, and Single Held-Out Test Pass:
       - Evaluates dev val(36) + controls(12) + chicane(16), runs a 1-worker 48 ms
         serial timing audit, and executes ONE clean non-tuned pass over test(48).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS
import e4_bio_crossing_eval as ev
from e4_bio_crossing_features import (
    CAND_DIM,
    ConvOpticalFlowEstimator,
    MotionHistoryBuffer,
    STATE_DIM,
    assemble_state_by_mode,
    extract_prefix_candidate_features,
    extract_shared_base_state,
)
from e4_bio_crossing_train import _ap_score, _gelu, _huber_loss_and_grad, _pearson
from e4_bio_crossing_worlds import (
    SEALED_SEEDS,
    build_bio_crossing_benchmark_splits,
    build_crossing_env,
    offline_eval_crossing_state,
)
from e4_clean_rollout_collector import (
    CONT_PREFIX_TICKS,
    apply_predictive_dir_ablation,
    mirror_predictive_features,
)
from e4_experiment_p02_occupancy import P02_ARMS, P710_WEIGHTS, _patch_occupancy_env, chicane_layout
from e4_g41_protocol import comparison_candidates
from ground_range_estimator import estimate_ground_contact_clearance
from malecns_batch_learn import (
    DEFAULT_CACHE_DIR,
    MaleCNSRateBackend,
    _brier_score,
    _ece_score,
    _fit_platt_calibrator,
)
import p710_matched_eval as pm
from p712_phase_e3_geometry import compute_candidate_voi_stats, compute_goal_corridor_roi
from predictive_belief_interface import (
    PRED_CAND_DIM,
    PRED_STATE_DIM,
    PredictiveTrackerConfig,
    SharedPredictiveBeliefEngine,
)
from safety_arbitrator_v2 import ObservationIntegrityMonitor, fuse_biological_visual_threat
from spatial_belief_v2 import FactorizedSpatialBelief


DEFAULT_CLEAN_DATASET = ROOT / "runs" / "p02-clean-dataset-verified" / "bio_crossing_clean_dataset.npz"
P02_LOCAL_CLEAR = next(c for c in P02_ARMS if c.name == "P0_2b_LocalClear")

ARMS_ORDER = (
    "Planner_Only",
    "Conventional_MLP",
    "Bio_Full_MLP",
    "Bio_Dir_Ablated_MLP",
    "MaleCNS_Mode2",
    "MaleCNS_Mode3",
    "MaleCNS_UntrainedGains",
    "MaleCNS_Rewired",
)

STAGE7_ABLATIONS = (
    "vnc_ascending_feedback",
    "t4t5_directional_motion",
    "lc4_lplc2_looming",
    "central_complex_heading",
    "recurrent_temporal_memory",
    "dynamic_predictive_belief",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _resolve_path(p: Path) -> Path:
    return (p if p.is_absolute() else (ROOT / p)).resolve()


# ---------------------------------------------------------------------------
# Matched Portable Predictive GELU MLP ([171] + [18], identical train & cal)
# ---------------------------------------------------------------------------


class PortablePredictiveMLP:
    """Matched GELU MLP baseline for generic (state_dim=171, cand_dim=18) inputs."""

    def __init__(self, weights: dict, dir_ablated: bool = False):
        self.dir_ablated = bool(dir_ablated)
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
        self.cal_a = float(np.asarray(weights.get("cal_a", [1.0])).ravel()[0])
        self.cal_b = float(np.asarray(weights.get("cal_b", [0.0])).ravel()[0])

    @classmethod
    def from_npz(cls, npz_path: Path, dir_ablated: bool = False) -> "PortablePredictiveMLP":
        with np.load(npz_path, allow_pickle=False) as w:
            return cls({k: w[k] for k in w.files}, dir_ablated=dir_ablated)

    def reset(self) -> None:
        pass

    def score_candidates(self, state_vec: np.ndarray, cand_matrix: np.ndarray) -> Dict[str, np.ndarray]:
        s = np.asarray(state_vec, dtype=np.float32)
        s_in = s[None, :] if s.ndim == 1 else s
        if self.dir_ablated:
            s_in = apply_predictive_dir_ablation(s_in)
        sn = ((s_in - self.s_mean[None, :]) / np.maximum(self.s_std[None, :], 1e-3)).astype(np.float64)
        h1, _ = _gelu(sn @ self.enc_w1 + self.enc_b1[None, :])
        z_state = np.tanh(h1 @ self.enc_w2 + self.enc_b2[None, :])

        c = np.asarray(cand_matrix, dtype=np.float32)
        if c.ndim == 1:
            c = c[None, :]
        n = len(c)
        zb = np.repeat(z_state, n, axis=0) if z_state.shape[0] == 1 else z_state
        cn = ((c - self.c_mean[None, :]) / np.maximum(self.c_std[None, :], 1e-3)).astype(np.float64)
        x = np.concatenate([zb, cn], axis=1)
        h, _ = _gelu(x @ self.head_w1 + self.head_b1[None, :])
        out = h @ self.head_w2 + self.head_b2[None, :]

        raw_log = np.clip(out[:, 0], -20.0, 20.0)
        cal_log = np.clip(self.cal_a * raw_log + self.cal_b, -20.0, 20.0)
        return {
            "logit_risk": raw_log.astype(np.float32),
            "p_risk": (1.0 / (1.0 + np.exp(-raw_log))).astype(np.float32),
            "p_risk_cal": (1.0 / (1.0 + np.exp(-cal_log))).astype(np.float32),
            "pred_prog": out[:, 1].astype(np.float32),
            "pred_util": out[:, 2].astype(np.float32),
        }


def _mlp_init_params(rng: np.random.Generator, s_dim: int, c_dim: int, hidden: int = 96, latent: int = 32) -> Dict[str, np.ndarray]:
    return {
        "enc_w1": rng.normal(0.0, math.sqrt(2.0 / s_dim), size=(s_dim, hidden)).astype(np.float64),
        "enc_b1": np.zeros(hidden, dtype=np.float64),
        "enc_w2": rng.normal(0.0, math.sqrt(1.0 / hidden), size=(hidden, latent)).astype(np.float64),
        "enc_b2": np.zeros(latent, dtype=np.float64),
        "head_w1": rng.normal(0.0, math.sqrt(2.0 / (latent + c_dim)), size=(latent + c_dim, latent)).astype(np.float64),
        "head_b1": np.zeros(latent, dtype=np.float64),
        "head_w2": rng.normal(0.0, math.sqrt(1.0 / latent), size=(latent, 3)).astype(np.float64),
        "head_b2": np.zeros(3, dtype=np.float64),
    }


def _mlp_forward_grads(params: Dict[str, np.ndarray], sn: np.ndarray, cn: np.ndarray, y: np.ndarray, pos_weight: float) -> Tuple[float, Dict[str, np.ndarray], np.ndarray]:
    z1 = sn @ params["enc_w1"] + params["enc_b1"][None, :]
    h1, dh1 = _gelu(z1)
    z2 = h1 @ params["enc_w2"] + params["enc_b2"][None, :]
    z = np.tanh(z2)

    xh = np.concatenate([z, cn], axis=1)
    z3 = xh @ params["head_w1"] + params["head_b1"][None, :]
    h3, dh3 = _gelu(z3)
    out = h3 @ params["head_w2"] + params["head_b2"][None, :]

    n = float(max(len(y), 1))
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


def train_predictive_mlp(
    arm_name: str,
    dataset_npz: Path,
    mode_key: str,
    cand_key: str,
    out_dir: Path,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-3,
    seed: int = 71203,
) -> dict:
    """Train matched GELU MLP for `epochs` with mirror augmentation & train-only Platt calibration."""
    t0 = perf_counter()
    dataset_npz = _resolve_path(dataset_npz)
    out_dir = _resolve_path(out_dir)
    with np.load(dataset_npz, allow_pickle=False) as ds:
        tr_s = ds[f"train_S_{mode_key}"].astype(np.float32)
        tr_c = ds[f"train_{cand_key}"].astype(np.float32)
        tr_y = ds["train_Y"].astype(np.float32)
        va_s = ds[f"val_S_{mode_key}"].astype(np.float32)
        va_c = ds[f"val_{cand_key}"].astype(np.float32)
        va_y = ds["val_Y"].astype(np.float32)

    ms, mc = mirror_predictive_features(tr_s, tr_c)
    if mode_key == "Dir_Ablated":
        ms = apply_predictive_dir_ablation(ms)
    s_aug = np.concatenate([tr_s, ms], axis=0)
    c_aug = np.concatenate([tr_c, mc], axis=0)
    y_aug = np.concatenate([tr_y, tr_y], axis=0).astype(np.float64)

    s_mean = s_aug.mean(axis=0).astype(np.float32)
    s_std = np.maximum(s_aug.std(axis=0), 1e-3).astype(np.float32)
    c_mean = c_aug.mean(axis=0).astype(np.float32)
    c_std = np.maximum(c_aug.std(axis=0), 1e-3).astype(np.float32)

    sn_tr = ((s_aug - s_mean[None, :]) / s_std[None, :]).astype(np.float64)
    cn_tr = ((c_aug - c_mean[None, :]) / c_std[None, :]).astype(np.float64)
    sn_va = ((va_s - s_mean[None, :]) / s_std[None, :]).astype(np.float64)
    cn_va = ((va_c - c_mean[None, :]) / c_std[None, :]).astype(np.float64)
    yv = va_y.astype(np.float64)

    pos_cnt = float(max(1, np.sum(y_aug[:, 0] > 0.5)))
    neg_cnt = float(max(1, np.sum(y_aug[:, 0] <= 0.5)))
    pos_w = float(min(3.5, max(1.0, neg_cnt / pos_cnt)))

    rng = np.random.default_rng(seed)
    params = _mlp_init_params(rng, sn_tr.shape[1], cn_tr.shape[1])
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    best_val_loss = float("inf")
    best_params = {k: p.copy() for k, p in params.items()}
    step_num = 0
    history = []

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(sn_tr))
        tr_losses = []
        for i in range(0, len(sn_tr), batch_size):
            idx = perm[i : i + batch_size]
            step_num += 1
            tl, grads, _ = _mlp_forward_grads(params, sn_tr[idx], cn_tr[idx], y_aug[idx], pos_weight=pos_w)
            tr_losses.append(tl)
            bc1 = 1.0 - (0.9 ** step_num)
            bc2 = 1.0 - (0.999 ** step_num)
            for k in params:
                g = grads[k]
                if k.endswith(("w1", "w2")):
                    params[k] *= (1.0 - lr * weight_decay)
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                params[k] -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

        vl, _, vout = _mlp_forward_grads(params, sn_va, cn_va, yv, pos_weight=1.0)
        if vl < best_val_loss:
            best_val_loss = vl
            best_params = {k: p.copy() for k, p in params.items()}
        vp_raw = 1.0 / (1.0 + np.exp(-np.clip(vout[:, 0], -20.0, 20.0)))
        history.append({
            "epoch": ep,
            "train_loss": round(float(np.mean(tr_losses)), 5),
            "val_loss": round(float(vl), 5),
            "val_risk_ap": round(_ap_score(va_y[:, 0], vp_raw), 4),
            "val_brier_raw": round(_brier_score(va_y[:, 0], vp_raw), 4),
            "val_ece_raw": round(_ece_score(va_y[:, 0], vp_raw), 4),
            "val_prog_pearson": round(_pearson(va_y[:, 1], vout[:, 1]), 4),
            "val_util_pearson": round(_pearson(va_y[:, 2], vout[:, 2]), 4),
        })

    # Fit train-only Platt logistic calibrator on restored best checkpoint
    _, _, tout_best = _mlp_forward_grads(best_params, sn_tr, cn_tr, y_aug, pos_weight=1.0)
    cal_a, cal_b = _fit_platt_calibrator(tout_best[:, 0], y_aug[:, 0])
    _, _, vout_best = _mlp_forward_grads(best_params, sn_va, cn_va, yv, pos_weight=1.0)
    vlog = np.clip(vout_best[:, 0], -20.0, 20.0)
    vp_raw_best = 1.0 / (1.0 + np.exp(-vlog))
    vp_cal_best = 1.0 / (1.0 + np.exp(-np.clip(cal_a * vlog + cal_b, -20.0, 20.0)))

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = {
        "s_mean": s_mean,
        "s_std": s_std,
        "c_mean": c_mean,
        "c_std": c_std,
        "cal_a": np.array([cal_a], dtype=np.float32),
        "cal_b": np.array([cal_b], dtype=np.float32),
        **{k: arr.astype(np.float32) for k, arr in best_params.items()},
    }
    ckpt_path = out_dir / "mlp_weights.npz"
    np.savez_compressed(ckpt_path, **weights)

    n_params = int(sum(arr.size for arr in best_params.values()))
    summary = {
        "arm": arm_name,
        "device": "cpu_numpy",
        "state_dim": int(tr_s.shape[1]),
        "cand_dim": int(tr_c.shape[1]),
        "mode_key": mode_key,
        "cand_key": cand_key,
        "epochs": epochs,
        "n_trainable_params": n_params,
        "elapsed_s": round(perf_counter() - t0, 3),
        "best_val_loss": round(float(best_val_loss), 5),
        "val_risk_ap": round(_ap_score(va_y[:, 0], vp_cal_best), 4),
        "val_brier_raw": round(_brier_score(va_y[:, 0], vp_raw_best), 4),
        "val_ece_raw": round(_ece_score(va_y[:, 0], vp_raw_best), 4),
        "val_brier_cal": round(_brier_score(va_y[:, 0], vp_cal_best), 4),
        "val_ece_cal": round(_ece_score(va_y[:, 0], vp_cal_best), 4),
        "val_prog_pearson": round(_pearson(va_y[:, 1], vout_best[:, 1]), 4),
        "val_util_pearson": round(_pearson(va_y[:, 2], vout_best[:, 2]), 4),
        "cal_a": round(cal_a, 4),
        "cal_b": round(cal_b, 4),
        "ckpt_path": ckpt_path.relative_to(ROOT).as_posix(),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Unified Predictive Closed-Loop Executive (Same Eq. 6 Rule Across All Arms)
# ---------------------------------------------------------------------------


def _select_diverse_top_k(scored_base: List[tuple], top_k: int = 12) -> List[tuple]:
    """Select geometrically diverse safe candidates while preserving key maneuvers and hold_brake."""
    by_name = {item[1]: item for item in scored_base}
    selected = []
    seen_names = set()

    def _add(item):
        if item[1] not in seen_names:
            seen_names.add(item[1])
            selected.append(item)

    if "hold_brake" in by_name:
        _add(by_name["hold_brake"])

    # Preserve best forward, slow, left-bypass/turn, right-bypass/turn maneuvers if feasible
    preds = [
        lambda nm: nm.startswith("g41_forward_"),
        lambda nm: nm.startswith("g41_slow_"),
        lambda nm: "left" in nm,
        lambda nm: "right" in nm,
    ]
    ranked = sorted(scored_base, key=lambda x: (-x[0], x[1]))
    for pred in preds:
        for item in ranked:
            if pred(item[1]):
                _add(item)
                break
    for item in ranked:
        if len(selected) >= top_k:
            break
        _add(item)
    return selected


class PredictiveCrossingExecutive:
    """Shared P0-1 + P0_2b_LocalClear + Predictive Belief executive for all comparison arms."""

    def __init__(self, arm_name: str, ckpt_path: Optional[Path] = None, ablate_group: Optional[str] = None):
        self.arm_name = str(arm_name)
        self.ablate_group = ablate_group
        self.is_planner_only = arm_name == "Planner_Only"
        self.is_conv = arm_name == "Conventional_MLP"
        self.is_dir_abl = arm_name == "Bio_Dir_Ablated_MLP"

        if self.is_planner_only:
            self.predictor = None
        elif arm_name in ("Conventional_MLP", "Bio_Full_MLP", "Bio_Dir_Ablated_MLP"):
            assert ckpt_path is not None
            self.predictor = PortablePredictiveMLP.from_npz(ckpt_path, dir_ablated=self.is_dir_abl)
        elif arm_name in ("MaleCNS_Mode2", "MaleCNS_UntrainedGains", "MaleCNS_Rewired"):
            assert ckpt_path is not None
            self.predictor = MaleCNSRateBackend(
                subgraph_name="mode2_functional_reduced",
                cache_dir=DEFAULT_CACHE_DIR,
                weights_npz=ckpt_path,
                bptt_steps=3,
                device="cpu",
                ablate=ablate_group,
                rewired_seed=42 if arm_name == "MaleCNS_Rewired" else None,
            )
        elif arm_name == "MaleCNS_Mode3":
            assert ckpt_path is not None
            self.predictor = MaleCNSRateBackend(
                subgraph_name="mode3_realtime_sub",
                cache_dir=DEFAULT_CACHE_DIR,
                weights_npz=ckpt_path,
                bptt_steps=3,
                device="cpu",
                ablate=ablate_group,
            )
        else:
            raise ValueError(f"Unknown arm {arm_name!r}")

        self.active_cmds: List[str] = []
        self.plan_name: str = "init"
        self.ticks_since_replan: int = 0
        self.learned_calls: int = 0
        self.deadline_fallbacks: int = 0
        self.voi_skipped_budget: int = 0

    def reset(self) -> None:
        self.active_cmds = []
        self.plan_name = "init"
        self.ticks_since_replan = 0
        self.learned_calls = 0
        self.deadline_fallbacks = 0
        self.voi_skipped_budget = 0
        if self.predictor is not None:
            self.predictor.reset()

    def _fast_safe_reflex(self, occ_map, now_val: float, goal_xy: Tuple[float, float]) -> Tuple[str, str]:
        """Sub-millisecond safe geometric fallback when remaining cycle budget is exhausted."""
        reflex = [
            ("hold_brake", ("brake",) * 4),
            ("fwd_4", ("forward",) * 4),
            ("slow_4", ("slow",) * 4),
            ("left_4", ("left",) * 4),
            ("right_4", ("right",) * 4),
        ]
        ev = occ_map.evaluate_batch(reflex, now=now_val)
        safe = [(nm, seq, r) for nm, seq, r in ev if r["safe"]]
        if not safe:
            return "brake", "deadline_fallback_brake"
        gx, gy = goal_xy
        best = max(
            safe,
            key=lambda it: (
                -math.hypot(gx - float(it[2]["terminal_x_m"]), gy - float(it[2]["terminal_y_m"]))
                - (0.04 if it[0] == "hold_brake" else 0.0)
            ),
        )
        return best[1][0], f"deadline_fallback_{best[0]}"

    def step(
        self,
        obs: dict,
        eng: SharedPredictiveBeliefEngine,
        eng_out: dict,
        bs: dict,
        ir,
        hist: MotionHistoryBuffer,
        ipm: dict,
        goal_xy: Tuple[float, float],
        deadline_ms: float = float("inf"),
    ) -> Tuple[str, str, dict]:
        t0 = perf_counter()
        eff_budget = float(deadline_ms)
        now_val = float(obs["time_s"])
        vo = eng_out["vis_out"]

        # 1. Inviolable Stage-0 safety guard (independent of learned heads or MaleCNS)
        if bool(obs.get("whisker_left", False)) or bool(obs.get("whisker_right", False)):
            self.active_cmds = []
            return "brake", "stage0_whisker", {"predictor_ms": 0.0, "plan_ms": (perf_counter() - t0) * 1e3}
        if not ir.camera_healthy:
            self.active_cmds = []
            return "brake", "stage0_camera_unhealthy", {"predictor_ms": 0.0, "plan_ms": (perf_counter() - t0) * 1e3}

        threat, threat_why, _ = fuse_biological_visual_threat(
            vo,
            obs,
            ir,
            speed_m_s=float(eng.occ_map.speed),
            u_dyn_front=float(max(0.0, eng_out["tk16"][5])) if not self.is_dir_abl else 0.0,
        )
        if threat:
            self.active_cmds = []
            return "brake", f"stage0_{threat_why}", {"predictor_ms": 0.0, "plan_ms": (perf_counter() - t0) * 1e3}

        # 2. Active macro-plan fast path when ahead is safe and no dynamic threat demands replanning
        min_dyn_front_d = float(eng_out["tk16"][0])
        is_fresh = bool(eng_out["is_fresh"])
        dyn_urgent = (min_dyn_front_d < 1.15) or (float(vo.get("residual_lplc2", 0.0)) >= 0.08)
        if self.active_cmds and self.ticks_since_replan < 6 and not (is_fresh and dyn_urgent):
            chk = eng.occ_map.evaluate_batch([("chk", tuple(self.active_cmds[: min(6, len(self.active_cmds))]))], now=now_val)[0][2]
            if chk["safe"]:
                act = self.active_cmds.pop(0)
                self.ticks_since_replan += 1
                return act, f"hold_plan:{self.plan_name}", {"predictor_ms": 0.0, "plan_ms": (perf_counter() - t0) * 1e3}

        # Check remaining budget before expensive occupancy/VOI/neural search
        rem_ms = eff_budget - (perf_counter() - t0) * 1e3
        if math.isfinite(eff_budget) and rem_ms <= 8.0:
            self.deadline_fallbacks += 1
            self.active_cmds = []
            act, why = self._fast_safe_reflex(eng.occ_map, now_val, goal_xy)
            return act, why, {"predictor_ms": 0.0, "plan_ms": (perf_counter() - t0) * 1e3}

        roi = compute_goal_corridor_roi(eng.occ_map, goal_xy, now=now_val)
        gk = roi["gk"]
        cand_triples = list(comparison_candidates("D", gk["yaw_r"], gk["alpha_goal"]))
        ev_all = eng.occ_map.evaluate_batch([(nm, cmds) for nm, cmds, _ in cand_triples], now=now_val)

        # Keep geometrically safe candidates (+ always allow hold_brake if safe)
        safe_entries = []
        for (nm, cmds, sc), (_, _, res) in zip(cand_triples, ev_all):
            if res["safe"]:
                safe_entries.append((nm, cmds, sc, res))
        if not safe_entries:
            self.active_cmds = []
            return "brake", "no_safe_cand", {"predictor_ms": 0.0, "plan_ms": (perf_counter() - t0) * 1e3}

        # Geometric score J_geom (Eq. 10 static geometry component)
        d0 = float(gk["d_goal"])
        gx, gy = goal_xy
        j_geom_items = []
        for nm, cmds, sc, res in safe_entries:
            d_end = math.hypot(gx - float(res["terminal_x_m"]), gy - float(res["terminal_y_m"]))
            t_goal = math.atan2(gy - float(res["terminal_y_m"]), gx - float(res["terminal_x_m"])) if d_end > 1e-6 else float(res["terminal_yaw_rad"])
            dyaw = abs(math.atan2(math.sin(t_goal - float(res["terminal_yaw_rad"])), math.cos(t_goal - float(res["terminal_yaw_rad"]))))
            clear = float(res["min_clearance_m"])
            u_unk = float(res["unknown_hits"]) / max(float(res["rollout_samples"]), 1.0)
            n_turn = sum(1 for a in cmds if a in ("left", "right"))
            j_g = (
                1.55 * (d0 - d_end)
                - 0.22 * dyaw
                + 0.42 * min(0.25, clear)
                - 0.35 * u_unk
                - (0.008 * len(cmds) + 0.012 * n_turn)
                - (0.08 if cmds[0] == "brake" else 0.0)
            )
            j_geom_items.append((j_g, nm, cmds, sc, res))

        # Bounded active-sensing VOI computed over top-20 geometric candidates only when forward isn't clear & budget suffices
        voi_reserve_ms = 22.0 if "Mode2" in self.arm_name else 12.0
        rem_ms = eff_budget - (perf_counter() - t0) * 1e3
        voi_map: Dict[str, dict] = {}
        if not roi["forward_clear"]:
            if (not math.isfinite(eff_budget)) or rem_ms > voi_reserve_ms:
                top_for_voi = sorted(j_geom_items, key=lambda x: (-x[0], x[1]))[:20]
                voi_map = compute_candidate_voi_stats([(x[1], x[2], x[4]) for x in top_for_voi], eng.occ_map, roi, ir)
            else:
                self.voi_skipped_budget += 1

        scored_base = []
        for j_g, nm, cmds, sc, res in j_geom_items:
            vc = voi_map.get(nm, {})
            voi = float(vc.get("voi", 0.0))
            sense_cost = 0.04 * sum(1 for a in cmds[:10] if a in ("left", "right")) if nm.startswith("view_") else 0.0
            is_view = nm.startswith("view_")
            j_b = j_g + (0.85 * voi - (0.35 * sense_cost if is_view else 0.0) if not roi["forward_clear"] else 0.0)
            scored_base.append((float(j_b), nm, cmds, sc, res))

        # Select top-K diverse candidates and evaluate trained predictor
        top_k = _select_diverse_top_k(scored_base, top_k=12)

        rem_ms = eff_budget - (perf_counter() - t0) * 1e3
        if math.isfinite(eff_budget) and rem_ms <= (14.0 if "Mode2" in self.arm_name else 5.0):
            self.deadline_fallbacks += 1
            best = max(top_k, key=lambda x: (x[0], x[1]))
            self.plan_name = best[1]
            self.active_cmds = list(best[2][1:8])
            self.ticks_since_replan = 0
            return best[2][0], f"geom_budget:{best[1]}", {"predictor_ms": 0.0, "plan_ms": (perf_counter() - t0) * 1e3}

        tp0 = perf_counter()
        # Extract shared [171] state vector + [K, 18] space-time candidate features
        pref_eval = eng.occ_map.evaluate_batch([(nm, cmds[:CONT_PREFIX_TICKS]) for _, nm, cmds, _, _ in top_k], now=now_val)
        st4 = eng.batch_predict_spacetime_risk(
            [(nm, cmds, r[2]) for (_, nm, cmds, _, _), r in zip(top_k, pref_eval)],
            now=now_val,
            horizon=CONT_PREFIX_TICKS,
        )
        c14 = extract_prefix_candidate_features(
            [(nm, cmds, r[2]) for (_, nm, cmds, _, _), r in zip(top_k, pref_eval)],
            eng.occ_map,
            roi,
        )
        c18 = np.concatenate(
            [c14, np.stack([st4[:, 0], st4[:, 1], st4[:, 2], np.minimum(1.0, st4[:, 3] / 2.0)], axis=1)],
            axis=1,
        ).astype(np.float32)

        shared = extract_shared_base_state(obs, eng.occ_map, roi, vo, ipm, ir)
        mode_tag = "Conv_Motion" if self.is_conv else "Full_T4T5"
        s155 = assemble_state_by_mode(shared, hist, is_fresh_now=is_fresh)[mode_tag]
        s171 = np.concatenate([s155, eng_out["tk16"]]).astype(np.float32)

        assert self.predictor is not None
        preds = self.predictor.score_candidates(s171, c18)
        self.learned_calls += 1
        pred_ms = (perf_counter() - tp0) * 1e3

        p_risk = preds.get("p_risk_cal", preds["p_risk"])
        p_prog = preds["pred_prog"]
        p_util = preds["pred_util"]

        best_idx = 0
        best_j = -1e9
        for i, (j_b, nm, cmds, _sc, _res) in enumerate(top_k):
            # Eq. 6 + Eq. 10 combined objective identical across every learned arm
            j_tot = j_b - 2.40 * float(p_risk[i]) + 0.45 * float(p_prog[i]) + 1.25 * float(p_util[i])
            if j_tot > best_j:
                best_j = j_tot
                best_idx = i

        _jb, best_nm, best_cmds, _sc, _res = top_k[best_idx]
        self.plan_name = best_nm
        self.active_cmds = list(best_cmds[1:8])
        self.ticks_since_replan = 0
        return best_cmds[0], f"{self.arm_name}:{best_nm}", {"predictor_ms": pred_ms, "plan_ms": (perf_counter() - t0) * 1e3}


# ---------------------------------------------------------------------------
# Closed-Loop Episode Evaluator & Forensics
# ---------------------------------------------------------------------------


def eval_arm_episode(
    spec: dict,
    arm_name: str,
    ckpt_path: Optional[Path] = None,
    ablate_group: Optional[str] = None,
    deadline_ms: float = float("inf"),
) -> dict:
    """Evaluate one closed-loop episode under matched P0-1 + P0_2b_LocalClear perception."""
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError(f"Sealed seed {spec['seed']} is strictly forbidden")

    if arm_name == "Planner_Only":
        with _patch_occupancy_env(P02_LOCAL_CLEAR):
            res = ev.run_bio_crossing_episode(spec, arm_label="Planner_Only", mode=None, ckpt_path=None, deadline_ms=deadline_ms)
        return {
            "name": spec["name"],
            "split": spec["split"],
            "layout_family": spec["layout_family"],
            "pair_id": spec["pair_id"],
            "regime": spec["regime"],
            "arm": arm_name,
            "ablate_group": ablate_group or "none",
            "goal_reached": bool(res["goal_reached"]),
            "cf_goal": bool(res["goal_reached"] and res["contacts"] == 0),
            "contacts": int(res["contacts"]),
            "contact_episode": bool(res["contact_episode"]),
            "contact_partners": list(res.get("contact_partners") or []),
            "time_to_goal_ticks": res["time_to_goal_ticks"],
            "ticks_run": int(res["ticks_run"]),
            "final_dist_to_goal_m": float(res["final_dist_to_goal_m"]),
            "delay_after_clearance_ticks": int(res["delay_after_clearance_ticks"]),
            "needless_stops": int(res["needless_stops"]),
            "learned_calls": 0,
            "deadline_fallbacks": 0,
            "voi_skipped_budget": 0,
            "p50_total_ms": None,
            "p95_total_ms": float(res["p95_total_ms"]),
            "max_total_ms": float(res["max_total_ms"]),
            "missed_50ms": int(res["missed_50ms"]),
            "eng_mean_ms": None,
            "pred_mean_ms": None,
            "plan_mean_ms": None,
            "actions": list(res["actions"]),
        }

    cfg_mode = "conventional_kalman" if arm_name == "Conventional_MLP" else "bio_motion_conditioned"
    eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode=cfg_mode, horizon_ticks=CONT_PREFIX_TICKS))
    eng.occ_map.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    hist = MotionHistoryBuffer()
    conv_flow = ConvOpticalFlowEstimator()
    exec_ctl = PredictiveCrossingExecutive(arm_name=arm_name, ckpt_path=ckpt_path, ablate_group=ablate_group)

    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    goal_tol = float(spec["goal_tol_m"])
    horizon = int(spec["horizon"])
    has_dynamic = bool(spec.get("dynamic") is not None or not spec.get("custom_layout", True))

    acts: List[str] = []
    speeds: List[float] = []
    corr_hist: List[bool] = []
    first_clear_tick: Optional[int] = None
    first_contact_tick: Optional[int] = None
    contact_partners: set[str] = set()
    total_ms: List[float] = []
    eng_ms: List[float] = []
    pred_ms: List[float] = []
    plan_ms: List[float] = []

    import pybullet as pb

    prev = "brake"
    last_cap = None
    conv_13 = np.zeros(13, dtype=np.float32)
    prev_dyn_xy = None
    goal_reached = False
    time_to_goal: Optional[int] = None

    with build_crossing_env(spec) as sim:
        dyn_ids = {o.body_id for o in getattr(sim, "_dynamic_objs", [])}
        orig_contacts = pb.getContactPoints
        for t in range(horizon):
            t0 = perf_counter()
            obs = sim.observe()
            if not ORACLE_KEYS.isdisjoint(obs):
                raise AssertionError(f"Oracle keys exposed in {spec['name']} t={t}")

            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh = bool(ir.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh:
                conv_13 = conv_flow.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=0.0)
                last_cap = cap

            bs = sb2.update(
                obs,
                delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                action_cmd=prev,
            )
            eng_out = eng.step(obs, prev, bs, ir, dt=0.05)
            eng_ms.append(float(eng_out["timing_ms"]["total_ms"]))

            vo = eng_out["vis_out"]
            hist.update(
                cap_s=cap,
                camera_healthy=bool(ir.camera_healthy),
                bio_13=np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None,
                conv_13=conv_13 if last_cap is not None else None,
                gyro_z=float(ir.imu_gyro_z),
                speed=float(eng.occ_map.speed),
            )
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0)
                if ir.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )

            act, _why, pt = exec_ctl.step(
                obs=obs,
                eng=eng,
                eng_out=eng_out,
                bs=bs,
                ir=ir,
                hist=hist,
                ipm=ipm,
                goal_xy=goal_xy,
                deadline_ms=deadline_ms,
            )
            total_ms.append((perf_counter() - t0) * 1e3)
            pred_ms.append(float(pt["predictor_ms"]))
            plan_ms.append(float(pt["plan_ms"]))

            eval_truth = offline_eval_crossing_state(sim, spec, prev_pos=prev_dyn_xy)
            if eval_truth["dyn_actors"]:
                prev_dyn_xy = (eval_truth["dyn_actors"][0]["x"], eval_truth["dyn_actors"][0]["y"])
            corr_occ = bool(eval_truth["corridor_occupied_eval"])
            corr_hist.append(corr_occ)
            if has_dynamic and (not corr_occ) and first_clear_tick is None:
                first_clear_tick = t

            if dyn_ids:
                def _wrap_cp(*args, **kwargs):
                    pts = orig_contacts(*args, **kwargs)
                    if pts and len(args) >= 2 and args[0] == sim.rover and args[1] in sim.solids:
                        contact_partners.add("moving" if args[1] in dyn_ids else "static")
                    return pts

                pb.getContactPoints = _wrap_cp
                try:
                    sim.step(act)
                finally:
                    pb.getContactPoints = orig_contacts
            else:
                sim.step(act)
                if sim.evaluator()["body_contact"]:
                    contact_partners.add("static")

            ev_s = sim.evaluator()
            acts.append(act)
            speeds.append(float(ev_s["speed_m_s"]))
            if first_contact_tick is None and int(ev_s["body_contact_events"]) > 0:
                first_contact_tick = t
            dist = math.hypot(goal_xy[0] - float(ev_s["x_m"]), goal_xy[1] - float(ev_s["y_m"]))
            prev = act
            if dist <= goal_tol and int(ev_s["body_contact_events"]) == 0:
                goal_reached = True
                time_to_goal = t + 1
                break

        ev_end = sim.evaluator()
        final_dist = math.hypot(goal_xy[0] - float(ev_end["x_m"]), goal_xy[1] - float(ev_end["y_m"]))

    needless_stops = 0
    delay_after_clear = 0
    yielded = any(a == "brake" for a in acts)
    for ti, (ai, cocc, sp) in enumerate(zip(acts, corr_hist, speeds)):
        if (not cocc) and (ai == "brake" or (yielded and sp < 0.03 and ai != "forward")):
            if first_clear_tick is not None and ti >= first_clear_tick:
                delay_after_clear += 1
        if (not cocc) and ai == "brake":
            needless_stops += 1

    contacts_n = int(ev_end["body_contact_events"])
    return {
        "name": spec["name"],
        "split": spec["split"],
        "layout_family": spec["layout_family"],
        "pair_id": spec["pair_id"],
        "regime": spec["regime"],
        "arm": arm_name,
        "ablate_group": ablate_group or "none",
        "goal_reached": bool(goal_reached),
        "cf_goal": bool(goal_reached and contacts_n == 0),
        "contacts": contacts_n,
        "contact_episode": contacts_n > 0,
        "contact_partners": sorted(contact_partners),
        "time_to_goal_ticks": time_to_goal,
        "ticks_run": len(acts),
        "final_dist_to_goal_m": round(float(final_dist), 4),
        "delay_after_clearance_ticks": int(delay_after_clear),
        "needless_stops": int(needless_stops),
        "learned_calls": int(exec_ctl.learned_calls),
        "deadline_fallbacks": int(exec_ctl.deadline_fallbacks),
        "voi_skipped_budget": int(exec_ctl.voi_skipped_budget),
        "p50_total_ms": round(float(np.percentile(total_ms, 50)), 3) if total_ms else 0.0,
        "p95_total_ms": round(float(np.percentile(total_ms, 95)), 3) if total_ms else 0.0,
        "max_total_ms": round(float(np.max(total_ms)), 3) if total_ms else 0.0,
        "missed_50ms": int(sum(1 for x in total_ms if x > 50.0)),
        "eng_mean_ms": round(float(np.mean(eng_ms)), 3) if eng_ms else 0.0,
        "pred_mean_ms": round(float(np.mean([p for p in pred_ms if p > 0])), 3) if any(p > 0 for p in pred_ms) else 0.0,
        "plan_mean_ms": round(float(np.mean(plan_ms)), 3) if plan_ms else 0.0,
        "actions": acts,
    }


def _eval_arm_worker(job: Tuple[dict, str, Optional[str], Optional[str], float]) -> dict:
    spec, arm_name, ckpt_str, ablate_grp, dl = job
    return eval_arm_episode(
        spec=spec,
        arm_name=arm_name,
        ckpt_path=Path(ckpt_str) if ckpt_str else None,
        ablate_group=ablate_grp,
        deadline_ms=dl,
    )


def _chicane_worker(idx: int) -> dict:
    layout = chicane_layout(idx)
    with _patch_occupancy_env(P02_LOCAL_CLEAR):
        rec = pm.run_matched_episode(
            "chicane_slalom",
            "lattice_sensor_only",
            77000 + idx,
            P710_WEIGHTS,
            "untouched",
            "holdout",
            80,
            layout,
        )
    rec["idx"] = idx
    return rec


def _summarize_rows(rows: List[dict]) -> dict:
    n = max(len(rows), 1)
    cf = sum(1 for r in rows if r["cf_goal"])
    ce = sum(1 for r in rows if r["contact_episode"])
    tc = sum(int(r["contacts"]) for r in rows)
    mv = sum(1 for r in rows if "moving" in r["contact_partners"])
    st = sum(1 for r in rows if "static" in r["contact_partners"])
    ttg = [r["time_to_goal_ticks"] for r in rows if r["time_to_goal_ticks"] is not None]
    return {
        "n": len(rows),
        "cf_goals": cf,
        "cf_goal_rate": round(cf / n, 4),
        "contact_episodes": ce,
        "total_contacts": tc,
        "moving_contact_eps": mv,
        "static_contact_eps": st,
        "mean_delay_after_clear_t": round(float(np.mean([r["delay_after_clearance_ticks"] for r in rows])), 2),
        "mean_needless_stops": round(float(np.mean([r["needless_stops"] for r in rows])), 2),
        "mean_final_dist_m": round(float(np.mean([r["final_dist_to_goal_m"] for r in rows])), 3),
        "mean_ttg_ticks": None if not ttg else round(float(np.mean(ttg)), 2),
        "mean_p95_ms": round(float(np.mean([r["p95_total_ms"] for r in rows])), 3),
        "max_total_ms": round(float(max((r["max_total_ms"] for r in rows), default=0.0)), 3),
        "total_missed_50ms": sum(int(r["missed_50ms"]) for r in rows),
    }


def _paired_bootstrap(rows_a: List[dict], rows_b: List[dict], metric: str = "cf_goal") -> dict:
    """Cluster-paired bootstrap on pair_id for arm_a minus arm_b."""
    mb = {r["name"]: r for r in rows_b}
    pairs: Dict[str, List[float]] = {}
    wins = losses = ties = 0
    for ra in rows_a:
        rb = mb[ra["name"]]
        va = 1.0 if (isinstance(ra[metric], bool) and ra[metric]) else float(ra[metric])
        vb = 1.0 if (isinstance(rb[metric], bool) and rb[metric]) else float(rb[metric])
        diff = va - vb
        pairs.setdefault(ra["pair_id"], []).append(diff)
        if ra["cf_goal"] and not rb["cf_goal"]:
            wins += 1
        elif rb["cf_goal"] and not ra["cf_goal"]:
            losses += 1
        else:
            ties += 1
    means = np.array([float(np.mean(v)) for v in pairs.values()], dtype=np.float64)
    rng = np.random.default_rng(71299)
    n_p = max(len(means), 1)
    boots = np.mean(means[rng.integers(0, n_p, size=(2000, n_p))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_pairs": int(len(pairs)),
        "mean_diff": round(float(np.mean(means)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "cf_wins": int(wins),
        "cf_losses": int(losses),
        "cf_ties": int(ties),
    }


def _action_diffs_vs(rows_a: List[dict], rows_ref: List[dict]) -> dict:
    """Record exact first-changed-action forensics relative to reference arm."""
    mref = {r["name"]: r for r in rows_ref}
    diffs = []
    for ra in rows_a:
        rb = mref[ra["name"]]
        a1 = ra["actions"]
        a2 = rb["actions"]
        first_t = None
        for ti, (x, y) in enumerate(zip(a1, a2)):
            if x != y:
                first_t = ti
                break
        if first_t is None and len(a1) != len(a2):
            first_t = min(len(a1), len(a2))
        if first_t is not None:
            diffs.append({
                "name": ra["name"],
                "first_changed_tick": first_t,
                "arm_action": a1[first_t] if first_t < len(a1) else "<end>",
                "ref_action": a2[first_t] if first_t < len(a2) else "<end>",
                "arm_cf_goal": ra["cf_goal"],
                "ref_cf_goal": rb["cf_goal"],
                "arm_contacts": ra["contacts"],
                "ref_contacts": rb["contacts"],
            })
    return {"diff_episodes": len(diffs), "episodes": diffs[:16]}


# ---------------------------------------------------------------------------
# Stage 7 Validation-Dataset Pathway Ablation & Restoration Audit
# ---------------------------------------------------------------------------


def run_stage7_dataset_audit(mode2_ckpt: Path, dataset_npz: Path) -> dict:
    """Measure acute connectome lesion impacts on val predictions + exact restoration check."""
    with np.load(dataset_npz, allow_pickle=False) as ds:
        va_s = ds["val_S_Full_T4T5"].astype(np.float32)
        va_c = ds["val_C"].astype(np.float32)
        va_y = ds["val_Y"].astype(np.float32)

    backend = MaleCNSRateBackend(
        subgraph_name="mode2_functional_reduced",
        cache_dir=DEFAULT_CACHE_DIR,
        weights_npz=mode2_ckpt,
        bptt_steps=3,
        device="cpu",
    )

    def _eval_arr(s_arr: np.ndarray, c_arr: np.ndarray) -> Tuple[dict, np.ndarray]:
        probs, logits, progs, utils = [], [], [], []
        bs = 128
        for j in range(0, len(s_arr), bs):
            sn = ((s_arr[j : j + bs] - backend.s_mean[None, :]) / np.maximum(backend.s_std[None, :], 1e-3)).astype(np.float32)
            cn = ((c_arr[j : j + bs] - backend.c_mean[None, :]) / np.maximum(backend.c_std[None, :], 1e-3)).astype(np.float32)
            _, _, pr = backend.net.forward_and_grads(sn, cn, y_batch=None)
            lg = np.asarray(pr["logit_risk"], dtype=np.float32)
            lcal = np.clip(backend.cal_a * lg + backend.cal_b, -20.0, 20.0)
            logits.append(lg)
            probs.append(1.0 / (1.0 + np.exp(-lcal)))
            progs.append(np.asarray(pr["pred_prog"], dtype=np.float32))
            utils.append(np.asarray(pr["pred_util"], dtype=np.float32))
        p_all = np.concatenate(probs)
        l_all = np.concatenate(logits)
        pg_all = np.concatenate(progs)
        ut_all = np.concatenate(utils)
        return {
            "val_risk_ap": round(_ap_score(va_y[:, 0], p_all), 4),
            "val_brier_cal": round(_brier_score(va_y[:, 0], p_all), 4),
            "val_ece_cal": round(_ece_score(va_y[:, 0], p_all), 4),
            "val_prog_pearson": round(_pearson(va_y[:, 1], pg_all), 4),
            "val_util_pearson": round(_pearson(va_y[:, 2], ut_all), 4),
        }, l_all

    base_metrics, base_logits = _eval_arr(va_s, va_c)
    results: Dict[str, dict] = {"baseline_none": {**base_metrics, "mean_abs_logit_delta": 0.0}}

    for grp in STAGE7_ABLATIONS:
        backend.set_ablation(grp)
        m_ab, l_ab = _eval_arr(va_s, va_c)
        results[f"lesion_{grp}"] = {
            **m_ab,
            "mean_abs_logit_delta": round(float(np.mean(np.abs(l_ab - base_logits))), 5),
        }

    # Test input-level predictive ablation explicitly separated from circuit ablation
    backend.set_ablation(None)
    s_no_pred = va_s.copy()
    s_no_pred[:, STATE_DIM:] = 0.0
    c_no_pred = va_c.copy()
    c_no_pred[:, CAND_DIM:] = 0.0
    m_ip, l_ip = _eval_arr(s_no_pred, c_no_pred)
    results["input_zero_predictive_belief"] = {
        **m_ip,
        "mean_abs_logit_delta": round(float(np.mean(np.abs(l_ip - base_logits))), 5),
    }

    # Restoration check: prove set_ablation(None) restores exact numerical equivalence
    backend.set_ablation(None)
    m_rest, l_rest = _eval_arr(va_s, va_c)
    rest_max_diff = float(np.max(np.abs(l_rest - base_logits)))
    results["restored_none"] = {**m_rest, "max_abs_logit_diff": round(rest_max_diff, 8)}
    return results


# ---------------------------------------------------------------------------
# End-to-End Orchestration
# ---------------------------------------------------------------------------


def run_controlled_cycle(
    dataset_npz: Path,
    out_dir: Optional[Path] = None,
    epochs: int = 25,
    workers: int = 6,
) -> dict:
    """Execute one full controlled integration + learning + ablation + test cycle."""
    t_start = perf_counter()
    dataset_npz = _resolve_path(dataset_npz)
    if not dataset_npz.exists():
        raise FileNotFoundError(f"Missing verified dataset {dataset_npz}")

    run_dir = _resolve_path(out_dir) if out_dir else (ROOT / "runs" / f"controlled-cns-cycle-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}")
    ckpt_root = run_dir / "ckpts"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    splits = build_bio_crossing_benchmark_splits()
    for sp_name in ("train", "val", "test", "controls"):
        seeds = {int(s["seed"]) for s in splits[sp_name]}
        assert seeds.isdisjoint(SEALED_SEEDS), f"SEALED_SEEDS found in {sp_name}"

    print("[Stage 6.1] Training matched GELU MLPs (25 epochs each)...", flush=True)
    train_summaries: Dict[str, dict] = {}
    ckpt_map: Dict[str, Optional[Path]] = {"Planner_Only": None}

    mlp_specs = [
        ("Conventional_MLP", "Conv_Motion", "C_conv"),
        ("Bio_Full_MLP", "Full_T4T5", "C"),
        ("Bio_Dir_Ablated_MLP", "Dir_Ablated", "C"),
    ]
    for arm_nm, mk, ck in mlp_specs:
        cdir = ckpt_root / arm_nm
        train_summaries[arm_nm] = train_predictive_mlp(arm_nm, dataset_npz, mk, ck, cdir, epochs=epochs, batch_size=128, seed=71203)
        ckpt_map[arm_nm] = cdir / "mlp_weights.npz"
        print(json.dumps({k: v for k, v in train_summaries[arm_nm].items() if k != "history"}), flush=True)

    print("[Stage 6.2] Training MaleCNS connectomes on RTX 4050 CUDA (25 epochs each)...", flush=True)
    malecns_ps1 = ROOT / "malecns-python.ps1"
    cns_specs = [
        ("MaleCNS_Mode2", "mode2_functional_reduced", []),
        ("MaleCNS_Mode3", "mode3_realtime_sub", []),
        ("MaleCNS_UntrainedGains", "mode2_functional_reduced", ["--freeze-gains"]),
        ("MaleCNS_Rewired", "mode2_functional_reduced", ["--rewired-seed", "42"]),
    ]
    for arm_nm, sub_nm, extra in cns_specs:
        cdir = ckpt_root / arm_nm
        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(malecns_ps1),
            str(PKG / "malecns_batch_learn.py"),
            "--subgraph",
            sub_nm,
            "--dataset",
            str(dataset_npz),
            "--out-dir",
            str(cdir),
            "--device",
            "cuda",
            "--batch-size",
            "128",
            "--epochs",
            str(epochs),
            "--bptt-steps",
            "3",
            "--lr",
            "3e-3",
            "--mode-key",
            "Full_T4T5",
            "--cand-key",
            "C",
            "--mirror-aug",
            "--seed",
            "71203",
            *extra,
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
        train_summaries[arm_nm] = json.loads((cdir / "summary.json").read_text(encoding="utf-8"))
        ckpt_map[arm_nm] = cdir / "malecns_gains.npz"
        print(f"  trained {arm_nm}: val_loss={train_summaries[arm_nm]['best_val_loss']} cal_ece={train_summaries[arm_nm]['val_ece_cal']} elapsed={train_summaries[arm_nm]['elapsed_s']}s", flush=True)

    print("[Stage 7.1] Running dataset circuit lesion + restoration audit on converged MaleCNS_Mode2...", flush=True)
    stage7_dataset = run_stage7_dataset_audit(ckpt_map["MaleCNS_Mode2"], dataset_npz)

    print("[Stage 6.3] Evaluating 8 matched arms on dev val(36) + controls(12) + chicane(16)...", flush=True)
    dev_specs = list(splits["val"]) + list(splits["controls"])
    dev_jobs = [
        (spec, arm, str(ckpt_map[arm]) if ckpt_map[arm] else None, None, float("inf"))
        for arm in ARMS_ORDER
        for spec in dev_specs
    ]
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        dev_rows_all = list(ex.map(_eval_arm_worker, dev_jobs))
        chic_rows = list(ex.map(_chicane_worker, range(16)))

    dev_by_arm: Dict[str, List[dict]] = {arm: [] for arm in ARMS_ORDER}
    for row in dev_rows_all:
        dev_by_arm[row["arm"]].append(row)

    dev_summary: Dict[str, dict] = {}
    for arm in ARMS_ORDER:
        rs = dev_by_arm[arm]
        dev_summary[arm] = {
            "val_36": _summarize_rows([r for r in rs if r["split"] == "val"]),
            "controls_12": _summarize_rows([r for r in rs if r["split"] == "controls"]),
            "va_alcove_ped": _summarize_rows([r for r in rs if r["layout_family"] == "va_alcove_ped"]),
            "va_funnel_cross": _summarize_rows([r for r in rs if r["layout_family"] == "va_funnel_cross"]),
            "va_static_ctrl": _summarize_rows([r for r in rs if r["layout_family"] == "va_static_ctrl"]),
            "diff_vs_planner_only": _action_diffs_vs(rs, dev_by_arm["Planner_Only"]),
            "paired_val_vs_planner_only": _paired_bootstrap(
                [r for r in rs if r["split"] == "val"],
                [r for r in dev_by_arm["Planner_Only"] if r["split"] == "val"],
            ),
            "paired_val_vs_bio_mlp": _paired_bootstrap(
                [r for r in rs if r["split"] == "val"],
                [r for r in dev_by_arm["Bio_Full_MLP"] if r["split"] == "val"],
            ),
        }

    chic_summary = {
        "n": len(chic_rows),
        "cf_goals": sum(1 for r in chic_rows if r["collision_free_goal_completion"]),
        "b1_clear": sum(1 for r in chic_rows if r.get("cleared_b1")),
        "b2_clear": sum(1 for r in chic_rows if r.get("cleared_b2")),
        "contacts": sum(int(r["body_collisions"]) for r in chic_rows),
    }

    print("[Stage 7.2] Evaluating closed-loop circuit lesions on MaleCNS_Mode2 (val=36)...", flush=True)
    ab_jobs = [
        (spec, "MaleCNS_Mode2", str(ckpt_map["MaleCNS_Mode2"]), grp, float("inf"))
        for grp in STAGE7_ABLATIONS
        for spec in splits["val"]
    ]
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        ab_rows_all = list(ex.map(_eval_arm_worker, ab_jobs))

    stage7_closed_loop: Dict[str, dict] = {}
    base_val_rows = [r for r in dev_by_arm["MaleCNS_Mode2"] if r["split"] == "val"]
    for grp in STAGE7_ABLATIONS:
        grp_rows = [r for r in ab_rows_all if r["ablate_group"] == grp]
        stage7_closed_loop[grp] = {
            "val_36": _summarize_rows(grp_rows),
            "paired_vs_intact_mode2": _paired_bootstrap(grp_rows, base_val_rows),
            "diff_vs_intact_mode2": _action_diffs_vs(grp_rows, base_val_rows),
        }
    # Restoration check on 4 representative dynamic val episodes
    rest_rows = [
        eval_arm_episode(spec, "MaleCNS_Mode2", ckpt_path=ckpt_map["MaleCNS_Mode2"], ablate_group=None, deadline_ms=float("inf"))
        for spec in splits["val"][:4]
    ]
    rest_match = all(r["actions"] == base_val_rows[i]["actions"] for i, r in enumerate(rest_rows))

    print("[Stage 8.1] Running 1-worker serial real-time 48ms deadline audit (12 val crossings)...", flush=True)
    rt_specs = [s for s in splits["val"] if bool(s.get("dynamic") is not None or not s.get("custom_layout", True))][:12]
    rt_audit: Dict[str, dict] = {}
    for arm in ("Planner_Only", "Bio_Full_MLP", "MaleCNS_Mode3", "MaleCNS_Mode2"):
        rt_rows = [
            eval_arm_episode(spec, arm, ckpt_path=ckpt_map[arm], deadline_ms=48.0)
            for spec in rt_specs
        ]
        rt_audit[arm] = {
            **_summarize_rows(rt_rows),
            "mean_p50_ms": None if any(r["p50_total_ms"] is None for r in rt_rows) else round(float(np.mean([r["p50_total_ms"] for r in rt_rows])), 3),
            "mean_eng_ms": None if any(r["eng_mean_ms"] is None for r in rt_rows) else round(float(np.mean([r["eng_mean_ms"] for r in rt_rows])), 3),
            "mean_pred_ms": None if any(r["pred_mean_ms"] is None for r in rt_rows) else round(float(np.mean([r["pred_mean_ms"] for r in rt_rows])), 3),
            "mean_plan_ms": None if any(r["plan_mean_ms"] is None for r in rt_rows) else round(float(np.mean([r["plan_mean_ms"] for r in rt_rows])), 3),
            "deadline_fallbacks": sum(int(r["deadline_fallbacks"]) for r in rt_rows),
            "voi_skipped_budget": sum(int(r["voi_skipped_budget"]) for r in rt_rows),
            "meets_hard_50ms": sum(int(r["missed_50ms"]) for r in rt_rows) == 0,
        }

    print("[Stage 8.2] Executing SINGLE clean held-out test(48) pass across 8 arms...", flush=True)
    test_jobs = [
        (spec, arm, str(ckpt_map[arm]) if ckpt_map[arm] else None, None, float("inf"))
        for arm in ARMS_ORDER
        for spec in splits["test"]
    ]
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        test_rows_all = list(ex.map(_eval_arm_worker, test_jobs))

    test_by_arm: Dict[str, List[dict]] = {arm: [] for arm in ARMS_ORDER}
    for row in test_rows_all:
        test_by_arm[row["arm"]].append(row)

    test_summary: Dict[str, dict] = {}
    for arm in ARMS_ORDER:
        rs = test_by_arm[arm]
        test_summary[arm] = {
            "test_48": _summarize_rows(rs),
            "te_blind_bay_cross": _summarize_rows([r for r in rs if r["layout_family"] == "te_blind_bay_cross"]),
            "te_chicane_ped_cross": _summarize_rows([r for r in rs if r["layout_family"] == "te_chicane_ped_cross"]),
            "te_open_dock_cross": _summarize_rows([r for r in rs if r["layout_family"] == "te_open_dock_cross"]),
            "diff_vs_planner_only": _action_diffs_vs(rs, test_by_arm["Planner_Only"]),
            "paired_test_vs_planner_only": _paired_bootstrap(rs, test_by_arm["Planner_Only"]),
            "paired_test_vs_bio_mlp": _paired_bootstrap(rs, test_by_arm["Bio_Full_MLP"]),
        }

    full_summary = {
        "run_dir": run_dir.relative_to(ROOT).as_posix(),
        "dataset_npz": dataset_npz.relative_to(ROOT).as_posix(),
        "epochs": epochs,
        "sealed_seeds_excluded": True,
        "elapsed_s": round(perf_counter() - t_start, 2),
        "training": {
            arm: {k: v for k, v in s.items() if k != "history"}
            for arm, s in train_summaries.items()
        },
        "stage7_dataset_audit": stage7_dataset,
        "stage7_restoration_actions_exact": bool(rest_match),
        "chicane_16_p02b": chic_summary,
        "dev_eval": dev_summary,
        "stage7_closed_loop": stage7_closed_loop,
        "realtime_1worker_48ms": rt_audit,
        "heldout_test_48_single_pass": test_summary,
    }
    (run_dir / "summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    (run_dir / "per_episode_dev.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "actions"} for r in dev_rows_all], indent=2),
        encoding="utf-8",
    )
    (run_dir / "per_episode_test.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "actions"} for r in test_rows_all], indent=2),
        encoding="utf-8",
    )
    txt_lines = [
        f"RUN_DIR: {full_summary['run_dir']}",
        f"ELAPSED_S: {full_summary['elapsed_s']}",
        f"CHICANE_16: {json.dumps(chic_summary)}",
        f"RESTORATION_EXACT: {rest_match}",
        "",
        "=== DEV VAL(36) ===",
    ]
    for arm in ARMS_ORDER:
        txt_lines.append(f"  {arm:24s}: {json.dumps(dev_summary[arm]['val_36'])}")
    txt_lines.append("\n=== HELD-OUT TEST(48) SINGLE PASS ===")
    for arm in ARMS_ORDER:
        txt_lines.append(f"  {arm:24s}: {json.dumps(test_summary[arm]['test_48'])}")
    txt_lines.append("\n=== REALTIME 1-WORKER 48ms ===")
    for arm, d in rt_audit.items():
        txt_lines.append(f"  {arm:24s}: {json.dumps(d)}")
    (run_dir / "summary.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    (run_dir / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")

    hashes = {
        p.relative_to(ROOT).as_posix(): _sha256_file(p)
        for p in sorted(run_dir.rglob("*"))
        if p.is_file() and p.name != "SHA256.json"
    }
    (run_dir / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("\n".join(txt_lines), flush=True)
    return full_summary


def refresh_telemetry_and_realtime(run_dir: Path, workers: int = 6) -> dict:
    """Re-run pure instrumentation (moving vs static contact partners, delay, and 1-worker 48ms timing)
    using frozen checkpoints in `run_dir/ckpts` without altering weights, hyperparams, or policies.
    """
    run_dir = _resolve_path(run_dir)
    old_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    old_dev = json.loads((run_dir / "per_episode_dev.json").read_text(encoding="utf-8"))
    old_test = json.loads((run_dir / "per_episode_test.json").read_text(encoding="utf-8"))

    splits = build_bio_crossing_benchmark_splits()
    ckpt_root = run_dir / "ckpts"
    ckpt_map: Dict[str, Optional[Path]] = {"Planner_Only": None}
    for arm in ARMS_ORDER[1:]:
        ext = "mlp_weights.npz" if "MLP" in arm else "malecns_gains.npz"
        ckpt_map[arm] = ckpt_root / arm / ext

    learned_arms = ARMS_ORDER[1:]
    val_jobs = [
        (spec, arm, str(ckpt_map[arm]), None, float("inf"))
        for arm in learned_arms
        for spec in splits["val"]
    ]
    ab_jobs = [
        (spec, "MaleCNS_Mode2", str(ckpt_map["MaleCNS_Mode2"]), grp, float("inf"))
        for grp in STAGE7_ABLATIONS
        for spec in splits["val"]
    ]
    test_jobs = [
        (spec, arm, str(ckpt_map[arm]), None, float("inf"))
        for arm in learned_arms
        for spec in splits["test"]
    ]

    print("[Refresh 1/3] Correcting dev val(36) & Stage 7 telemetry on frozen checkpoints...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        val_rows_new = list(ex.map(_eval_arm_worker, val_jobs))
        ab_rows_new = list(ex.map(_eval_arm_worker, ab_jobs))

    print("[Refresh 2/3] Running Stage 8.1 1-worker serial 48ms audit (12 val crossings)...", flush=True)
    rt_specs = [s for s in splits["val"] if bool(s.get("dynamic") is not None or not s.get("custom_layout", True))][:12]
    rt_audit: Dict[str, dict] = {}
    for arm in ("Planner_Only", "Bio_Full_MLP", "MaleCNS_Mode3", "MaleCNS_Mode2"):
        rt_rows = [
            eval_arm_episode(spec, arm, ckpt_path=ckpt_map[arm], deadline_ms=48.0)
            for spec in rt_specs
        ]
        rt_audit[arm] = {
            **_summarize_rows(rt_rows),
            "mean_p50_ms": None if any(r["p50_total_ms"] is None for r in rt_rows) else round(float(np.mean([r["p50_total_ms"] for r in rt_rows])), 3),
            "mean_eng_ms": None if any(r["eng_mean_ms"] is None for r in rt_rows) else round(float(np.mean([r["eng_mean_ms"] for r in rt_rows])), 3),
            "mean_pred_ms": None if any(r["pred_mean_ms"] is None for r in rt_rows) else round(float(np.mean([r["pred_mean_ms"] for r in rt_rows])), 3),
            "mean_plan_ms": None if any(r["plan_mean_ms"] is None for r in rt_rows) else round(float(np.mean([r["plan_mean_ms"] for r in rt_rows])), 3),
            "deadline_fallbacks": sum(int(r["deadline_fallbacks"]) for r in rt_rows),
            "voi_skipped_budget": sum(int(r["voi_skipped_budget"]) for r in rt_rows),
            "meets_hard_50ms": sum(int(r["missed_50ms"]) for r in rt_rows) == 0,
        }

    print("[Refresh 3/3] Correcting single held-out test(48) contact partner & delay telemetry...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        test_rows_new = list(ex.map(_eval_arm_worker, test_jobs))

    # Preserve Planner_Only rows untouched from initial pass and record any rare boundary tie diffs transparently
    po_dev = [r for r in old_dev if r["arm"] == "Planner_Only"]
    ctrl_learned = [r for r in old_dev if r["arm"] != "Planner_Only" and r["split"] == "controls"]
    dev_map_old = {(r["arm"], r["name"]): r for r in old_dev}
    dev_diffs = []
    for r in val_rows_new:
        o = dev_map_old[(r["arm"], r["name"])]
        if bool(r["cf_goal"]) != bool(o["cf_goal"]) or int(r["contacts"]) != int(o["contacts"]):
            dev_diffs.append({
                "arm": r["arm"],
                "name": r["name"],
                "old_cf_goal": bool(o["cf_goal"]),
                "new_cf_goal": bool(r["cf_goal"]),
                "old_contacts": int(o["contacts"]),
                "new_contacts": int(r["contacts"]),
            })

    po_test = [r for r in old_test if r["arm"] == "Planner_Only"]
    test_map_old = {(r["arm"], r["name"]): r for r in old_test}
    test_diffs = []
    for r in test_rows_new:
        o = test_map_old[(r["arm"], r["name"])]
        if bool(r["cf_goal"]) != bool(o["cf_goal"]) or int(r["contacts"]) != int(o["contacts"]):
            test_diffs.append({
                "arm": r["arm"],
                "name": r["name"],
                "old_cf_goal": bool(o["cf_goal"]),
                "new_cf_goal": bool(r["cf_goal"]),
                "old_contacts": int(o["contacts"]),
                "new_contacts": int(r["contacts"]),
            })

    # Rebuild dev_summary summaries cleanly
    val_by_arm_new: Dict[str, List[dict]] = {arm: [] for arm in ARMS_ORDER}
    for r in po_dev:
        if r["split"] == "val":
            val_by_arm_new["Planner_Only"].append(r)
    for r in val_rows_new:
        val_by_arm_new[r["arm"]].append(r)

    for arm in learned_arms:
        rs = val_by_arm_new[arm]
        old_summary["dev_eval"][arm]["val_36"] = _summarize_rows(rs)
        old_summary["dev_eval"][arm]["va_alcove_ped"] = _summarize_rows([r for r in rs if r["layout_family"] == "va_alcove_ped"])
        old_summary["dev_eval"][arm]["va_funnel_cross"] = _summarize_rows([r for r in rs if r["layout_family"] == "va_funnel_cross"])
        old_summary["dev_eval"][arm]["va_static_ctrl"] = _summarize_rows([r for r in rs if r["layout_family"] == "va_static_ctrl"])

    for grp in STAGE7_ABLATIONS:
        grp_rows = [r for r in ab_rows_new if r["ablate_group"] == grp]
        old_summary["stage7_closed_loop"][grp]["val_36"] = _summarize_rows(grp_rows)

    test_by_arm_new: Dict[str, List[dict]] = {arm: [] for arm in ARMS_ORDER}
    test_by_arm_new["Planner_Only"] = po_test
    for r in test_rows_new:
        test_by_arm_new[r["arm"]].append(r)

    for arm in learned_arms:
        rs = test_by_arm_new[arm]
        old_summary["heldout_test_48_single_pass"][arm]["test_48"] = _summarize_rows(rs)
        old_summary["heldout_test_48_single_pass"][arm]["te_blind_bay_cross"] = _summarize_rows([r for r in rs if r["layout_family"] == "te_blind_bay_cross"])
        old_summary["heldout_test_48_single_pass"][arm]["te_chicane_ped_cross"] = _summarize_rows([r for r in rs if r["layout_family"] == "te_chicane_ped_cross"])
        old_summary["heldout_test_48_single_pass"][arm]["te_open_dock_cross"] = _summarize_rows([r for r in rs if r["layout_family"] == "te_open_dock_cross"])

    old_summary["realtime_1worker_48ms"] = rt_audit
    old_summary["telemetry_verified_exact"] = (not dev_diffs and not test_diffs)
    old_summary["telemetry_recheck_diffs"] = {"dev": dev_diffs, "test": test_diffs}
    (run_dir / "summary.json").write_text(json.dumps(old_summary, indent=2), encoding="utf-8")

    # Strip actions and save updated dev & test episode tables
    merged_dev = po_dev + ctrl_learned + [{k: v for k, v in r.items() if k != "actions"} for r in val_rows_new]
    merged_test = po_test + [{k: v for k, v in r.items() if k != "actions"} for r in test_rows_new]
    (run_dir / "per_episode_dev.json").write_text(json.dumps(merged_dev, indent=2), encoding="utf-8")
    (run_dir / "per_episode_test.json").write_text(json.dumps(merged_test, indent=2), encoding="utf-8")

    txt_lines = [
        f"RUN_DIR: {old_summary['run_dir']}",
        f"ELAPSED_S: {old_summary['elapsed_s']}",
        f"CHICANE_16: {json.dumps(old_summary['chicane_16_p02b'])}",
        f"RESTORATION_EXACT: {old_summary['stage7_restoration_actions_exact']}",
        "",
        "=== DEV VAL(36) ===",
    ]
    for arm in ARMS_ORDER:
        txt_lines.append(f"  {arm:24s}: {json.dumps(old_summary['dev_eval'][arm]['val_36'])}")
    txt_lines.append("\n=== HELD-OUT TEST(48) SINGLE PASS ===")
    for arm in ARMS_ORDER:
        txt_lines.append(f"  {arm:24s}: {json.dumps(old_summary['heldout_test_48_single_pass'][arm]['test_48'])}")
    txt_lines.append("\n=== REALTIME 1-WORKER 48ms ===")
    for arm, d in rt_audit.items():
        txt_lines.append(f"  {arm:24s}: {json.dumps(d)}")
    (run_dir / "summary.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    hashes = {
        p.relative_to(ROOT).as_posix(): _sha256_file(p)
        for p in sorted(run_dir.rglob("*"))
        if p.is_file() and p.name != "SHA256.json"
    }
    (run_dir / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("\n".join(txt_lines), flush=True)
    return old_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_CLEAN_DATASET)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--refresh-telemetry-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.refresh_telemetry_dir is not None:
        refresh_telemetry_and_realtime(args.refresh_telemetry_dir, workers=args.workers)
        return
    run_controlled_cycle(
        dataset_npz=args.dataset,
        out_dir=args.out_dir,
        epochs=args.epochs,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
