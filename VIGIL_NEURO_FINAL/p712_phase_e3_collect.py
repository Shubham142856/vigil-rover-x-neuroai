"""Phase E.3 Task 4 Data Collector: Real PyBullet Rollout Labels on `train_e3` & `val_e3`.

Collects real physical outcome labels (`y_risk`, `y_prog`, `y_gain`, `y_util`) by branching
from saved simulator states at diverse decision ticks during `train_e3` (36 eps) and `val_e3` (12 eps).
Strictly never accesses `confirm_e3` or sealed `final`. Saves compact `.npz` dataset with
pair/family/seed metadata for zero-leakage CUDA training.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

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
from p712_phase_e3_geometry import (
    GeneralizedNavigationPlanner,
    build_general_lattice,
    compute_candidate_voi_stats,
    compute_goal_corridor_roi,
    goal_kinematics,
)
from p712_phase_e3_relational import extract_candidate_features, extract_relational_state
from p712_phase_e3_worlds import PhaseE3Sim, build_e3_manifests, make_phase_e3_world


def _collect_episode_worker(spec: dict) -> dict:
    """Collect real physical branched rollouts from one `train_e3` or `val_e3` episode."""
    seed = int(spec["seed"])
    rng = np.random.default_rng(seed + (11 if spec["variant"].startswith("left") else 29))
    planner = GeneralizedNavigationPlanner(mode="C_explicit_voi")
    vis = DualPathwayT4T5Vision()
    sb1 = SectorBelief(max_age_s=0.6)
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
    tracker = ProbabilisticDynamicTracker()

    prev = "brake"
    last_cap = None
    vo = {"spatial_bio_13": np.zeros(13, dtype=np.float32)}
    lstate = None

    sample_ticks = (4, 8, 12, 16, 22, 28, 36, 44, 52)
    rows_s: List[np.ndarray] = []
    rows_c: List[np.ndarray] = []
    rows_y: List[List[float]] = []

    with make_phase_e3_world(spec) as sim:
        goal_xy = tuple(sim.goal_xy)
        for t in range(60):
            obs = sim.observe()
            irep = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            if irep.camera_healthy and cap is not None and cap != last_cap:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                last_cap = cap
            s1 = sb1.update(obs)
            s2 = sb2.update(
                obs, delta_yaw_rad=irep.delta_yaw_rad,
                heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                res_motion_cols=vo.get("col_flow"), action_cmd=prev,
            )
            occ.update(obs, prev, s2, irep, compute_metrics=False)
            ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
            _f24, lstate = extract_features_v3(obs, s1, s2, vo, ipm, lstate, 0.05)
            tk16 = tracker.step(obs, occ, irep, 0.05)

            if t in sample_ticks:
                now = float(obs["time_s"])
                roi0 = compute_goal_corridor_roi(occ, goal_xy, now=now)
                u_before = float(roi0["u_task_roi"])
                gk0 = roi0["gk"]
                s_vec = extract_relational_state(obs, occ, roi0, vo, ipm, tk16, irep)

                cands_all = build_general_lattice(gk0["yaw_r"], gk0["alpha_goal"], include_active=True)
                ev_all = occ.evaluate_batch(cands_all, now=now)
                cand_feats = extract_candidate_features(ev_all, occ, roi0)

                # Subsample 9 diverse candidates including unsafe/borderline & viewpoint shifts
                safe_indices = [i for i, (_n, _s, r) in enumerate(ev_all) if r["safe"]]
                unsafe_indices = [i for i, (_n, _s, r) in enumerate(ev_all) if not r["safe"]]
                chosen: List[int] = []
                if safe_indices:
                    chosen.extend(rng.choice(safe_indices, size=min(5, len(safe_indices)), replace=False).tolist())
                if unsafe_indices:
                    chosen.extend(rng.choice(unsafe_indices, size=min(4, len(unsafe_indices)), replace=False).tolist())

                # Branch exact PyBullet simulation state cleanly for ground-truth physical outcomes
                pb_state = pb.saveState(physicsClientId=sim.client)
                sim_snap = (
                    sim.tick, sim.speed, sim.turn, sim.events, sim.touch,
                    deepcopy(sim.queue), deepcopy(sim.packet), sim.last_center, sim.growth,
                    deepcopy(sim.dynamic_actors),
                )
                occ_snap = deepcopy(occ)
                sb2_snap = deepcopy(sb2)
                mon_snap = deepcopy(mon)
                vis_snap = deepcopy(vis)
                last_cap_snap = last_cap
                vo_snap = deepcopy(vo)
                prev_snap = prev

                for ci in chosen:
                    _nm, sq, _res = ev_all[ci]
                    pb.restoreState(pb_state, physicsClientId=sim.client)
                    (sim.tick, sim.speed, sim.turn, sim.events, sim.touch,
                     q_cp, p_cp, sim.last_center, sim.growth, da_cp) = deepcopy(sim_snap)
                    sim.queue, sim.packet, sim.dynamic_actors = q_cp, p_cp, da_cp

                    occ_b = deepcopy(occ_snap)
                    sb2_b = deepcopy(sb2_snap)
                    mon_b = deepcopy(mon_snap)
                    vis_b = deepcopy(vis_snap)
                    cap_b = last_cap_snap
                    vo_b = deepcopy(vo_snap)
                    p_b = prev_snap
                    ev_start_col = int(sim.events)

                    # Execute candidate trajectory + 6-tick physical braking tail in real simulator
                    for act_b in tuple(sq) + ("brake",) * 6:
                        obs_b = sim.step(act_b)
                        irep_b = mon_b.step(obs_b, imu_enabled=True)
                        cp = obs_b.get("capture_s")
                        if irep_b.camera_healthy and cp is not None and cp != cap_b:
                            vo_b = vis_b.step(obs_b["rgb"], dt=0.10, gyro_z_rad_s=irep_b.imu_gyro_z, gyro_y_rad_s=irep_b.imu_gyro_y)
                            cap_b = cp
                        s2_b = sb2_b.update(obs_b, delta_yaw_rad=irep_b.delta_yaw_rad, heading_unc_delta_rad=irep_b.heading_uncertainty_delta_rad, res_motion_cols=vo_b.get("col_flow"), action_cmd=p_b)
                        occ_b.update(obs_b, p_b, s2_b, irep_b, compute_metrics=False)
                        p_b = act_b
                        if int(sim.events) > ev_start_col:
                            break

                    ev_b = sim.evaluator()
                    collided = float(int(ev_b["body_contact_events"]) > ev_start_col)
                    pos_end, _ = sim.pose()
                    d_end_true = math.hypot(goal_xy[0] - float(pos_end[0]), goal_xy[1] - float(pos_end[1]))
                    y_prog = float(np.clip((gk0["d_goal"] - d_end_true) / 0.65, -0.5, 1.0)) if collided == 0.0 else -0.5
                    # Measured observation recovery: reduction in downstream ROI unknown entropy using same initial ROI coords
                    now_b = float(sim.tick) / 20.0
                    roi_after = compute_goal_corridor_roi(occ_b, goal_xy, now=now_b)
                    # Evaluate downstream ROI reduction relative to initial uncertainty
                    y_gain = float(np.clip((u_before - float(roi_after["u_task_roi"])) / max(u_before, 0.25), 0.0, 1.0)) if collided == 0.0 else 0.0
                    # Net navigation utility balancing physical safety, goal progress, and information recovery
                    y_util = float((1.0 - collided) * (0.65 * max(0.0, y_prog) + 0.35 * y_gain) - 0.8 * collided)

                    rows_s.append(s_vec.copy())
                    rows_c.append(cand_feats[ci].copy())
                    rows_y.append([collided, y_prog, y_gain, y_util])

                # Restore exact episode trajectory state before advancing main rollout
                pb.restoreState(pb_state, physicsClientId=sim.client)
                pb.removeState(pb_state, physicsClientId=sim.client)
                (sim.tick, sim.speed, sim.turn, sim.events, sim.touch,
                 sim.queue, sim.packet, sim.last_center, sim.growth, sim.dynamic_actors) = sim_snap

            # Step with stochastic epsilon-greedy active planner to visit varied physical poses
            act, _rsn = planner.step(obs, occ, s2.copy() if isinstance(s2, dict) else s2, irep, vo, goal_xy, prev_action=prev, ipm_out=ipm)
            if t >= 10 and rng.random() < 0.12 and prev not in ("brake",):
                act = str(rng.choice(["left", "right", "forward"]))
            sim.step(act)
            prev = act
            if int(sim.events) > 0:
                break

    return {
        "pair_id": spec["pair_id"],
        "family": spec["family"],
        "seed": spec["seed"],
        "S": np.stack(rows_s, axis=0) if rows_s else np.zeros((0, 73), dtype=np.float32),
        "C": np.stack(rows_c, axis=0) if rows_c else np.zeros((0, 12), dtype=np.float32),
        "Y": np.asarray(rows_y, dtype=np.float32) if rows_y else np.zeros((0, 4), dtype=np.float32),
    }


def collect_dataset(workers: int = 4) -> dict:
    manifests = build_e3_manifests()
    out_dir = ROOT / "runs" / "p712-phase-e3"
    out_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        tr_parts = list(pool.map(_collect_episode_worker, manifests["train_e3"]))
        va_parts = list(pool.map(_collect_episode_worker, manifests["val_e3"]))

    def _pack(parts: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s = np.concatenate([p["S"] for p in parts], axis=0)
        c = np.concatenate([p["C"] for p in parts], axis=0)
        y = np.concatenate([p["Y"] for p in parts], axis=0)
        pids = np.concatenate([np.full(len(p["Y"]), p["pair_id"]) for p in parts], axis=0)
        return s, c, y, pids

    tr_s, tr_c, tr_y, tr_pid = _pack(tr_parts)
    va_s, va_c, va_y, va_pid = _pack(va_parts)

    npz_path = out_dir / "phase_e3_rollout_dataset.npz"
    np.savez_compressed(
        npz_path,
        train_S=tr_s, train_C=tr_c, train_Y=tr_y, train_pair_id=tr_pid,
        val_S=va_s, val_C=va_c, val_Y=va_y, val_pair_id=va_pid,
    )
    meta = {
        "train_rows": int(len(tr_y)),
        "val_rows": int(len(va_y)),
        "train_pos_risk": int(np.sum(tr_y[:, 0] > 0.5)),
        "val_pos_risk": int(np.sum(va_y[:, 0] > 0.5)),
        "train_mean_gain": round(float(np.mean(tr_y[:, 2])), 4),
        "val_mean_gain": round(float(np.mean(va_y[:, 2])), 4),
        "unique_train_pairs": len(set(tr_pid.tolist())),
        "unique_val_pairs": len(set(va_pid.tolist())),
        "pair_leakage_overlap": len(set(tr_pid.tolist()) & set(va_pid.tolist())),
    }
    (out_dir / "rollout_dataset_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    res = collect_dataset(workers=4)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
