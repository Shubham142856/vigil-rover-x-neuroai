"""Counterfactual Physically-Executed Wait / Advance / Resume Dataset Generator.

At decision ticks along train & val crossing/static episodes, snapshots exact PyBullet
+ sensor state and physically executes candidate prefixes (K = 10 ticks = 0.50 s)
followed by a 20-tick forward resume probe. Records strictly aligned multi-modal states
(Full_T4T5, Dir_Ablated, Conv_Motion) and zero-oracle rollout outcomes.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

from e4_bio_crossing_features import (
    CAND_DIM,
    ConvOpticalFlowEstimator,
    MODES,
    MotionHistoryBuffer,
    PREFIX_TICKS,
    STATE_DIM,
    assemble_state_by_mode,
    extract_prefix_candidate_features,
    extract_shared_base_state,
)
from e4_bio_crossing_worlds import (
    build_bio_crossing_benchmark_splits,
    build_crossing_env,
    offline_eval_crossing_state,
)
from e4_g41_planner import ExperimentalG41Planner
from e4_g41_protocol import comparison_candidates
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
)
from p712_phase_e3_geometry import compute_goal_corridor_roi

# Select balanced representative candidates spanning wait, slow/fast advance, turns, and bypasses
TRAIN_CAND_NAMES = (
    "hold_brake",
    "g41_slow_20",
    "g41_forward_20",
    "g41_forward_80",
    "turn_left_4",
    "turn_right_4",
    "ext_bypass_left_8_f36_right8_f12",
    "ext_bypass_right_8_f36_left8_f12",
)


def _select_training_candidates(yaw_rad: float, alpha_goal: float) -> List[Tuple[str, Tuple[str, ...]]]:
    """Filter frozen Arm D comparison candidates down to the balanced wait/advance/turn set."""
    all_c = comparison_candidates("D", yaw_rad, alpha_goal)
    wanted = set(TRAIN_CAND_NAMES)
    out = [(nm, cmds) for nm, cmds, _sc in all_c if nm in wanted]
    return out


def _rollout_prefix_with_resume(
    sim,
    goal_xy: Tuple[float, float],
    exec_seq: Tuple[str, ...],
    prefix_ticks: int = PREFIX_TICKS,
    resume_ticks: int = 20,
) -> Tuple[float, float, float]:
    """Execute verified [0..prefix_ticks] action prefix + immediate forward resume in PyBullet.

    Returns:
        (y_risk in {0.0, 1.0}, y_prog in m, y_util continuous utility score)
    """
    ev0 = sim.evaluator()
    base_contacts = int(ev0["body_contact_events"])
    d0 = math.hypot(goal_xy[0] - float(ev0["x_m"]), goal_xy[1] - float(ev0["y_m"]))

    pref = tuple(exec_seq[:prefix_ticks])
    # Pad short prefixes like 6-tick brake with remaining brakes up to K=10 before attempting resume
    if len(pref) < prefix_ticks and pref and pref[0] == "brake":
        pref = pref + ("brake",) * (prefix_ticks - len(pref))
    probe_seq = pref + ("forward",) * resume_ticks

    collided = False
    for act in probe_seq:
        sim.step(act)
        ev_now = sim.evaluator()
        if int(ev_now["body_contact_events"]) > base_contacts:
            collided = True
            break

    ev_end = sim.evaluator()
    d_end = math.hypot(goal_xy[0] - float(ev_end["x_m"]), goal_xy[1] - float(ev_end["y_m"]))
    prog = float(d0 - d_end)
    risk = 1.0 if collided else 0.0
    # Wait penalty reflects delay cost on safe advance; collision strongly penalized
    brake_frac = float(sum(1 for a in pref if a == "brake")) / max(len(pref), 1)
    util = (-0.85 if collided else prog - 0.06 * brake_frac)
    return risk, prog, float(util)


def _collect_episode_samples(args: Tuple[dict, int]) -> dict:
    """Deterministically collect aligned counterfactual state x candidate outcome rows for one episode."""
    spec, ep_idx = args
    vis = DualPathwayT4T5Vision()
    conv = ConvOpticalFlowEstimator()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    hist = MotionHistoryBuffer()
    base_planner = ExperimentalG41Planner(arm="D")

    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    horizon = int(spec["horizon"])
    sample_ticks = {10, 18, 26, 36, 48, 60, 74}

    s_bio: List[np.ndarray] = []
    s_abl: List[np.ndarray] = []
    s_conv: List[np.ndarray] = []
    c_rows: List[np.ndarray] = []
    y_rows: List[np.ndarray] = []
    meta_rows: List[dict] = []

    prev = "brake"
    last_cap = None
    vo = {
        "raw_lplc2": 0.0,
        "residual_lplc2": 0.0,
        "residual_lc4": 0.0,
        "lateral_imbalance": 0.0,
        "spatial_bio_13": np.zeros(13, dtype=np.float32),
    }
    conv_13 = np.zeros(13, dtype=np.float32)

    with build_crossing_env(spec) as sim:
        sid = None
        for t in range(min(horizon, 88)):
            obs = sim.observe()
            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh = bool(ir.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                conv_13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                last_cap = cap
            bs = sb2.update(
                obs,
                delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                action_cmd=prev,
            )
            occ.update(obs, prev, bs, ir, compute_metrics=False)
            hist.update(
                cap_s=cap,
                camera_healthy=bool(ir.camera_healthy),
                bio_13=np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None,
                conv_13=conv_13 if last_cap is not None else None,
                gyro_z=float(ir.imu_gyro_z),
                speed=float(occ.speed),
            )
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
                if ir.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            ev_now = sim.evaluator()
            if int(ev_now["body_contact_events"]) > 0:
                break

            if t in sample_ticks:
                roi = compute_goal_corridor_roi(occ, goal_xy, now=float(obs["time_s"]))
                gk = roi["gk"]
                cands = _select_training_candidates(gk["yaw_r"], gk["alpha_goal"])
                eval_pairs = occ.evaluate_batch([(nm, cmds[:PREFIX_TICKS]) for nm, cmds in cands], now=float(obs["time_s"]))
                # Re-attach original full sequence for alignment check in feature extractor
                evaluated_full = [(nm, dict(cands)[nm], res) for nm, _psq, res in eval_pairs]
                c_mat = extract_prefix_candidate_features(evaluated_full, occ, roi)

                shared = extract_shared_base_state(obs, occ, roi, vo, ipm, ir)
                state_map = assemble_state_by_mode(shared, hist, is_fresh_now=is_fresh)

                snap = sim.snapshot_state()
                sid = pb.saveState(physicsClientId=sim.client)
                eval_truth = offline_eval_crossing_state(sim, spec)

                for idx, (nm, exec_sq, _res) in enumerate(evaluated_full):
                    pb.restoreState(stateId=sid, physicsClientId=sim.client)
                    sim.restore_state(snap)
                    rk, pg, ut = _rollout_prefix_with_resume(sim, goal_xy, exec_sq)
                    s_bio.append(state_map["Full_T4T5"])
                    s_abl.append(state_map["Dir_Ablated"])
                    s_conv.append(state_map["Conv_Motion"])
                    c_rows.append(c_mat[idx])
                    y_rows.append(np.array([rk, pg, ut], dtype=np.float32))
                    meta_rows.append({
                        "ep_idx": ep_idx,
                        "name": spec["name"],
                        "layout_family": spec["layout_family"],
                        "pair_id": spec["pair_id"],
                        "regime": spec["regime"],
                        "tick": t,
                        "cand": nm,
                        "corridor_occupied_eval": bool(eval_truth["corridor_occupied_eval"]),
                    })

                pb.restoreState(stateId=sid, physicsClientId=sim.client)
                sim.restore_state(snap)
                pb.removeState(sid, physicsClientId=sim.client)
                sid = None

            act, _ = base_planner.step(obs, occ, bs, ir, vo, goal_xy, prev_action=prev, ipm_out=ipm)
            sim.step(act)
            prev = act
            if math.hypot(goal_xy[0] - float(sim.evaluator()["x_m"]), goal_xy[1] - float(sim.evaluator()["y_m"])) <= float(spec["goal_tol_m"]):
                break

    n = len(y_rows)
    if n == 0:
        return {
            "S_bio": np.zeros((0, STATE_DIM), dtype=np.float32),
            "S_abl": np.zeros((0, STATE_DIM), dtype=np.float32),
            "S_conv": np.zeros((0, STATE_DIM), dtype=np.float32),
            "C": np.zeros((0, CAND_DIM), dtype=np.float32),
            "Y": np.zeros((0, 3), dtype=np.float32),
            "meta": [],
        }
    return {
        "S_bio": np.stack(s_bio, axis=0),
        "S_abl": np.stack(s_abl, axis=0),
        "S_conv": np.stack(s_conv, axis=0),
        "C": np.stack(c_rows, axis=0),
        "Y": np.stack(y_rows, axis=0),
        "meta": meta_rows,
    }


def collect_split_dataset(split_specs: List[dict], workers: int = 8) -> dict:
    """Collect stacked arrays across all episodes in one split using ProcessPoolExecutor."""
    jobs = [(sp, idx) for idx, sp in enumerate(split_specs)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(_collect_episode_samples, jobs))

    s_bio = np.concatenate([c["S_bio"] for c in chunks], axis=0)
    s_abl = np.concatenate([c["S_abl"] for c in chunks], axis=0)
    s_conv = np.concatenate([c["S_conv"] for c in chunks], axis=0)
    c_arr = np.concatenate([c["C"] for c in chunks], axis=0)
    y_arr = np.concatenate([c["Y"] for c in chunks], axis=0)
    meta: List[dict] = []
    for c in chunks:
        meta.extend(c["meta"])
    return {
        "S_Full_T4T5": s_bio,
        "S_Dir_Ablated": s_abl,
        "S_Conv_Motion": s_conv,
        "C": c_arr,
        "Y": y_arr,
        "meta": meta,
    }


def build_and_save_datasets(out_dir: Path, workers: int = 8) -> dict:
    """Generate and persist disjoint train + val counterfactual rollout datasets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = build_bio_crossing_benchmark_splits()
    tr = collect_split_dataset(splits["train"], workers=workers)
    va = collect_split_dataset(splits["val"], workers=workers)

    npz_path = out_dir / "bio_crossing_dataset.npz"
    np.savez_compressed(
        npz_path,
        train_S_Full_T4T5=tr["S_Full_T4T5"],
        train_S_Dir_Ablated=tr["S_Dir_Ablated"],
        train_S_Conv_Motion=tr["S_Conv_Motion"],
        train_C=tr["C"],
        train_Y=tr["Y"],
        val_S_Full_T4T5=va["S_Full_T4T5"],
        val_S_Dir_Ablated=va["S_Dir_Ablated"],
        val_S_Conv_Motion=va["S_Conv_Motion"],
        val_C=va["C"],
        val_Y=va["Y"],
    )
    summary = {
        "dataset_npz": str(npz_path),
        "train_rows": int(len(tr["Y"])),
        "val_rows": int(len(va["Y"])),
        "train_risk_rate": round(float(np.mean(tr["Y"][:, 0])), 4),
        "val_risk_rate": round(float(np.mean(va["Y"][:, 0])), 4),
        "train_families": sorted({m["layout_family"] for m in tr["meta"]}),
        "val_families": sorted({m["layout_family"] for m in va["meta"]}),
    }
    return summary
