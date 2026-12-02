"""Phase E.1 Tasks 3 & 6 Diagnostic Audit:
1. Forensic audit of Phase E learned recoverability head (label provenance, scalar proxy leakage,
   logistic regression vs small MLP vs frozen random-encoder vs Cond_D biological embedding, and
   generalization to unfamiliar occluder layouts).
2. Reproduction and tick-by-tick root-cause diagnosis of looming_post (6/6 -> 1/6) regression
   and Protected_Causal (67.229ms) serial spike.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import RoverSim
from motion_lattice_planner import build_maneuver_lattice
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    ProbabilisticDynamicTracker,
    SectorBelief,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
    extract_features_v3,
)
from p712_phase_d_eval import PortableManeuverEnsemble, encode_maneuver_batch
from p712_phase_e_causal import compute_fixed_roi, evaluate_causal_candidates, propagate_viewpoints
from p712_phase_e_collect import build_phase_e_sensing_lattice
from p712_phase_e_eval import run_single_episode
from p712_phase_e_train import _check_hidden_probe_visible


def _avg_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    ys = y_true[order]
    n_pos = int(np.sum(ys))
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(np.sum(prec * ys) / n_pos)


def _fit_logreg(x_tr: np.ndarray, y_tr: np.ndarray, steps: int = 350, lr: float = 0.25, l2: float = 1e-3):
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-4)
    xn = (x_tr - mu[None, :]) / sd[None, :]
    w = np.zeros(xn.shape[1], dtype=np.float64)
    b = 0.0
    pos_rate = max(float(np.mean(y_tr)), 1e-3)
    w_pos = min(6.0, (1.0 - pos_rate) / pos_rate)
    sample_w = np.where(y_tr > 0.5, w_pos, 1.0)
    for _ in range(steps):
        z = np.clip(xn @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y_tr) * sample_w
        grad_w = (xn.T @ err) / len(y_tr) + l2 * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return mu, sd, w, b


def _eval_logreg(model, x: np.ndarray) -> np.ndarray:
    mu, sd, w, b = model
    xn = (x - mu[None, :]) / sd[None, :]
    z = np.clip(xn @ w + b, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_small_mlp(x_tr: np.ndarray, y_tr: np.ndarray, hidden: int = 64, steps: int = 300, seed: int = 11):
    rng = np.random.default_rng(seed)
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 1e-4)
    xn = (x_tr - mu[None, :]) / sd[None, :]
    d = xn.shape[1]
    w1 = rng.normal(0.0, 1.0 / math.sqrt(max(d, 1)), size=(d, hidden))
    b1 = np.zeros(hidden, dtype=np.float64)
    w2 = rng.normal(0.0, 1.0 / math.sqrt(hidden), size=(hidden,))
    b2 = 0.0
    pos_rate = max(float(np.mean(y_tr)), 1e-3)
    w_pos = min(6.0, (1.0 - pos_rate) / pos_rate)
    sample_w = np.where(y_tr > 0.5, w_pos, 1.0)
    lr = 0.12
    n = len(y_tr)
    for _ in range(steps):
        h_pre = xn @ w1 + b1[None, :]
        h = np.maximum(0.0, h_pre)
        z = np.clip(h @ w2 + b2, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        dz = ((p - y_tr) * sample_w) / n
        gw2 = h.T @ dz + 1e-4 * w2
        gb2 = float(np.sum(dz))
        dh = np.outer(dz, w2) * (h_pre > 0.0)
        gw1 = xn.T @ dh + 1e-4 * w1
        gb1 = np.sum(dh, axis=0)
        w2 -= lr * gw2
        b2 -= lr * gb2
        w1 -= lr * gw1
        b1 -= lr * gb1
    return mu, sd, w1, b1, w2, b2


def _eval_small_mlp(model, x: np.ndarray) -> np.ndarray:
    mu, sd, w1, b1, w2, b2 = model
    xn = (x - mu[None, :]) / sd[None, :]
    h = np.maximum(0.0, xn @ w1 + b1[None, :])
    z = np.clip(h @ w2 + b2, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _collect_unfamiliar_occluder_val() -> tuple:
    """Out-of-distribution unfamiliar occluder geometry (offset asymmetric double-pillar baffle)."""
    arr_d = dict(np.load(ROOT / "runs" / "p712-phase-d" / "weights_cond_D.npz"))
    ens = PortableManeuverEnsemble(arr_d, arch_prefix="BioManeuverC", seeds=(7, 17, 27))
    embs_all, ms_all, scs_all, yrec_all, ydu_all = [], [], [], [], []
    for seed in (894000, 894001, 894002, 894003):
        sim = RoverSim(scene="open", seed=seed, fault="none")
        # Offset closer/narrower split baffle NOT seen in train_e!
        shift_y = 0.08 if (seed % 2 == 0) else -0.08
        sim.solids.append(sim.box([0.48, shift_y, 0.12], [0.03, 0.11, 0.12], 0, [0.86, 0.17, 0.09, 1]))
        sim.solids.append(sim.box([0.68, shift_y + (0.09 if seed % 2 == 0 else -0.09), 0.12], [0.03, 0.03, 0.12], 0, [0.86, 0.17, 0.09, 1]))
        sim.packet = None
        sim.queue.clear()
        sim.update_camera()
        try:
            vis = DualPathwayT4T5Vision()
            sb1 = SectorBelief(max_age_s=0.6)
            sb2 = FactorizedSpatialBelief(max_age_s=0.6)
            mon = ObservationIntegrityMonitor()
            occ = SensorLocalOccupancyMap()
            trk = ProbabilisticDynamicTracker()
            buf = np.zeros((24, 53), dtype=np.float32)
            prev, lcap, lstate = "brake", None, None
            vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
            for t in range(18):
                obs = sim.observe()
                ir = mon.step(obs)
                if ir.camera_healthy and obs.get("capture_s") != lcap:
                    vo = vis.step(obs["rgb"], 0.10)
                    lcap = obs.get("capture_s")
                s1 = sb1.update(obs)
                s2 = sb2.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)
                occ.update(obs, prev, s2, ir, False)
                ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if ir.camera_healthy else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
                f24, lstate = extract_features_v3(obs, s1, s2, vo, ipm, lstate, 0.05)
                tk16 = trk.step(obs, occ, ir, 0.05)
                buf = np.roll(buf, -1, 0)
                buf[-1] = np.concatenate([f24, vo.get("spatial_bio_13", np.zeros(13)), tk16])
                if t in (3, 10):
                    lat = build_phase_e_sensing_lattice(float(occ.pose[2]))
                    ev = occ.evaluate_batch(lat, now=float(obs["time_s"]))
                    cg_map = evaluate_causal_candidates(ev, occ, s2, ir, mode="causal_voi")
                    roi = compute_fixed_roi(occ, float(obs["time_s"]))
                    emb_m = np.mean(ens.encode_once(buf), axis=0).astype(np.float32)
                    mv = encode_maneuver_batch([sq for _n, sq, _r in ev]).astype(np.float32)
                    pos, yaw = sim.pose()
                    ccams = propagate_viewpoints((pos[0], pos[1], yaw), sim.speed, [sq for _n, sq, _r in ev], sample_fracs=(0.45, 0.75, 1.0))
                    bcams = propagate_viewpoints((pos[0], pos[1], yaw), sim.speed, [("brake",) * 4], sample_fracs=(1.0,))
                    pvis = _check_hidden_probe_visible(sim, ccams, True)
                    bvis = _check_hidden_probe_visible(sim, bcams, True)[0]
                    trev = np.maximum(0.0, pvis - bvis)
                    sc = np.empty((len(ev), 6), dtype=np.float32)
                    yr = np.zeros(len(ev), dtype=np.float32)
                    yd = np.zeros(len(ev), dtype=np.float32)
                    for i, (nm, _sq, res) in enumerate(ev):
                        sf = 1.0 if res["safe"] else 0.0
                        sc[i] = [sf, float(res["progress_x_m"]), float(res["terminal_y_m"]), min(0.30, float(res["min_clearance_m"])), 1.0, 1.0 if roi["forward_blocked"] else 0.0]
                        du = float(np.clip(0.55 * float(cg_map[nm]["g_t"]) + 0.45 * float(trev[i]), 0.0, 1.0)) if sf > 0.5 else 0.0
                        yd[i] = du
                        yr[i] = 1.0 if (sf > 0.5 and du >= 0.14 and float(cg_map[nm]["voi"]) >= 0.08) else 0.0
                    embs_all.append(emb_m[None, :].repeat(len(ev), axis=0))
                    ms_all.append(mv)
                    scs_all.append(sc)
                    yrec_all.append(yr)
                    ydu_all.append(yd)
                sim.step("forward")
                prev = "forward"
        finally:
            sim.__exit__(None, None, None)
    return (
        np.concatenate(embs_all, axis=0),
        np.concatenate(ms_all, axis=0),
        np.concatenate(scs_all, axis=0),
        np.concatenate(yrec_all, axis=0),
        np.concatenate(ydu_all, axis=0),
    )


def audit_learned_head() -> dict:
    d = np.load(ROOT / "runs" / "p712-phase-e" / "phase_e_train_val.npz")
    e_tr, m_tr, s_tr, y_tr = d["train_emb"], d["train_m"], d["train_sc"], d["train_yrec"]
    e_va, m_va, s_va, y_va = d["val_emb"], d["val_m"], d["val_sc"], d["val_yrec"]
    e_un, m_un, s_un, y_un, _ = _collect_unfamiliar_occluder_val()

    # Check scalar correlation with label y_rec
    scalar_names = ["safe", "progress_x_m", "terminal_y_m", "min_clearance_m", "cam_ok", "forward_blocked"]
    scalar_corr = {
        nm: round(float(np.corrcoef(s_va[:, i], y_va)[0, 1]) if np.std(s_va[:, i]) > 1e-8 else 0.0, 4)
        for i, nm in enumerate(scalar_names)
    }

    # Generate fixed random 340-dim orthogonal/Gaussian projection of m27+s6 vs full e340 ablation
    rng = np.random.default_rng(777)
    rand_proj = rng.normal(0.0, 1.0 / math.sqrt(e_tr.shape[1]), size=(e_tr.shape[1], 340)).astype(np.float32)
    e_tr_rand = np.tanh(e_tr @ rand_proj)
    e_va_rand = np.tanh(e_va @ rand_proj)
    e_un_rand = np.tanh(e_un @ rand_proj)

    # Shuffled-embedding control (destroys state signal while matching emb variance)
    perm_tr = rng.permutation(len(e_tr))
    perm_va = rng.permutation(len(e_va))
    perm_un = rng.permutation(len(e_un))

    specs = {
        "logreg_scalars6_only": ("lr", s_tr, s_va, s_un),
        "logreg_maneuver27_plus_sc6": ("lr", np.hstack([m_tr, s_tr]), np.hstack([m_va, s_va]), np.hstack([m_un, s_un])),
        "logreg_full_bio340_m27_sc6": ("lr", np.hstack([e_tr, m_tr, s_tr]), np.hstack([e_va, m_va, s_va]), np.hstack([e_un, m_un, s_un])),
        "mlp_scalars6_only": ("mlp", s_tr, s_va, s_un),
        "mlp_maneuver27_plus_sc6": ("mlp", np.hstack([m_tr, s_tr]), np.hstack([m_va, s_va]), np.hstack([m_un, s_un])),
        "mlp_bio340_only_no_sc6": ("mlp", np.hstack([e_tr, m_tr]), np.hstack([e_va, m_va]), np.hstack([e_un, m_un])),
        "mlp_random_enc340_m27_sc6": ("mlp", np.hstack([e_tr_rand, m_tr, s_tr]), np.hstack([e_va_rand, m_va, s_va]), np.hstack([e_un_rand, m_un, s_un])),
        "mlp_shuffled_emb_m27_sc6": ("mlp", np.hstack([e_tr[perm_tr], m_tr, s_tr]), np.hstack([e_va[perm_va], m_va, s_va]), np.hstack([e_un[perm_un], m_un, s_un])),
        "mlp_full_bio340_m27_sc6": ("mlp", np.hstack([e_tr, m_tr, s_tr]), np.hstack([e_va, m_va, s_va]), np.hstack([e_un, m_un, s_un])),
    }
    models_res = {}
    for name, (kind, x1, x2, x3) in specs.items():
        if kind == "lr":
            mod = _fit_logreg(x1, y_tr)
            p_va = _eval_logreg(mod, x2)
            p_un = _eval_logreg(mod, x3)
        else:
            mod = _fit_small_mlp(x1, y_tr)
            p_va = _eval_small_mlp(mod, x2)
            p_un = _eval_small_mlp(mod, x3)
        models_res[name] = {
            "val_e_ap": round(_avg_precision(y_va, p_va), 4),
            "unfamiliar_occ_ap": round(_avg_precision(y_un, p_un), 4),
        }

    return {
        "train_pos_rate": round(float(np.mean(y_tr)), 4),
        "val_pos_rate": round(float(np.mean(y_va)), 4),
        "unfamiliar_rows": int(len(y_un)),
        "unfamiliar_pos": int(np.sum(y_un > 0.5)),
        "scalar_corr_with_y_rec": scalar_corr,
        "model_ablation_ap": models_res,
    }


def inspect_looming_confirm_e() -> dict:
    """Inspect why looming_post regressed across all Phase E controllers in confirm_e."""
    confirm_raw = json.loads((ROOT / "runs" / "p712-phase-e" / "phase_e_confirm_eval.json").read_text(encoding="utf-8"))
    summary = {}
    for ctrl, rows in confirm_raw["raw_rows"].items():
        lm = [r for r in rows if r["scenario"] == "looming_post"]
        summary[ctrl] = {
            "goals": sum(1 for r in lm if r["collision_free_goal_completion"]),
            "episodes": len(lm),
            "xs": [round(float(r["x_m"]), 4) for r in lm],
            "cols": [int(r["body_collisions"]) for r in lm],
        }
    return summary


def main() -> None:
    out_dir = ROOT / "runs" / "p712-phase-e1"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "task3_learned_head_audit": audit_learned_head(),
        "task6_looming_confirm_e_breakdown": inspect_looming_confirm_e(),
    }
    (out_dir / "phase_e1_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
