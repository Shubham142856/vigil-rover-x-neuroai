"""Task 8: Collect trajectory-calibrated training dataset strictly from non-chicane worlds.

NO chicane_slalom worlds and NO dev/holdout seeds (74000..77015) are touched.
All neural input features come strictly from onboard sensors (24x24 feat_v3 history);
targets measure committed multi-step trajectory safety, progress, and uncertainty reduction.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pybullet as pb

from blindspot_dataset import ORACLE_KEYS, SectorBelief
from closed_loop_benchmark import build_scenario
from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p69_matched_eval import ACTIONS, load_replay_assets
from p69_targeted_dataset import build_p69_world
from pilot_dataset_v3 import extract_features_v3
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision


def _collect_episode(task: Tuple[str, int, str, int], *, branch_observer=None, decision_steps=None) -> Tuple[List[np.ndarray], List[int], List[np.ndarray], List[float], List[float], List[float]]:
    scenario, seed, env_mode, max_steps = task
    bel1 = SectorBelief(max_age_s=0.45)
    bel2 = FactorizedSpatialBelief(max_age_s=0.60)
    occ = SensorLocalOccupancyMap()
    pl = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
    mon = ObservationIntegrityMonitor(max_freeze_probes=2)
    vis = DualPathwayT4T5Vision()

    hist: List[np.ndarray] = []
    lstate = None
    last_cap = None
    prev_t = 0.0
    prev_action = "brake"
    vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}

    Xs, acts, y_haz, y_prot, y_prog, y_du = [], [], [], [], [], []
    if env_mode == "p69" or scenario == "blind_alcove_emergence":
        ctx = build_p69_world(scenario, seed)
    else:
        ctx = build_scenario(scenario, seed, env_mode=env_mode)
    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            if not ORACLE_KEYS.isdisjoint(obs):
                raise AssertionError("Oracle leak in training rollout")
            dt = max(0.05, obs["time_s"] - prev_t)
            prev_t = obs["time_s"]
            rep = mon.step(obs, imu_enabled=True)
            s1 = bel1.update(obs)
            if obs["capture_s"] != last_cap:
                dt_b = 0.1 if last_cap is None else max(0.05, obs["capture_s"] - last_cap)
                vis_out = vis.step(obs["rgb"], dt_b, rep.imu_gyro_z, rep.imu_gyro_y)
                ipm_out = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0) if rep.camera_healthy else {
                    "obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False
                }
                last_cap = obs["capture_s"]

            s2 = bel2.update(
                obs,
                delta_yaw_rad=rep.delta_yaw_rad,
                heading_unc_delta_rad=rep.heading_uncertainty_delta_rad,
                compass_conc=bel2.compass_conc,
                action_cmd=prev_action,
                visual_motion_stable=bool(rep.camera_healthy and abs(float(vis_out.get("residual_lc4", 0.0))) < 0.18),
            )
            f_v3, lstate = extract_features_v3(obs, s1, s2, vis_out, ipm_out, lstate, dt)
            f_v3[14] = 0.0
            hist.append(f_v3)
            occ.update(obs, prev_action, s2, rep, compute_metrics=False)

            sample = (step >= 8 and step % 2 == 0 and rep.camera_healthy
                      if decision_steps is None else step in decision_steps)
            if sample:
                seq = np.zeros((24, 24), dtype=np.float32)
                recent = hist[-24:]
                seq[-len(recent):] = np.stack(recent)

                # Evaluate committed multi-step trajectory outcomes grouped by initial action a0
                lat = build_maneuver_lattice(float(occ.pose[2]), goal_yaw_rad=0.0)
                ev_list = occ.evaluate_batch(lat, now=float(obs["time_s"]))
                by_a0: Dict[str, List[dict]] = {a: [] for a in ACTIONS}
                for _n, seq_c, res in ev_list:
                    by_a0[seq_c[0]].append(res)

                for a_idx, a_name in enumerate(ACTIONS):
                    branches = by_a0.get(a_name, [])
                    safe_b = [b for b in branches if b["safe"]]
                    if a_name == "brake":
                        # Braking keeps zero incremental movement collision hazard unless already in bilateral whisker contact
                        haz = 1.0 if (obs["whisker_left"] and obs["whisker_right"]) else 0.0
                        prot = haz
                        prog = 0.0
                        du = -0.05
                    elif safe_b:
                        best_p = max(float(b["progress_x_m"]) for b in safe_b)
                        best_c = max(float(b["min_clearance_m"]) for b in safe_b)
                        best_info = max(int(b["info_gain_cells"]) for b in safe_b)
                        # Soft risk calibrated by tight margin rather than false single-step paranoia
                        haz = 0.08 if best_c >= 0.05 else 0.25
                        prot = haz
                        prog = float(np.clip(best_p, -0.1, 0.55))
                        du = float(np.clip(best_info / 180.0 - 0.10, -0.35, 0.70))
                    else:
                        haz = 0.92
                        prot = 0.95
                        prog = -0.05
                        du = -0.25
                    Xs.append(seq)
                    acts.append(a_idx)
                    y_haz.append(np.full(5, haz, dtype=np.float32))
                    y_prot.append(prot)
                    y_prog.append(prog)
                    y_du.append(du)
                if branch_observer is not None:
                    branch_observer(step, sim, bel2)

            action, _ = pl.step(obs, occ, s2, rep, vis_out, prev_action=prev_action, ipm_out=ipm_out)
            prev_action = action
            obs = sim.step(action)
    return Xs, acts, y_haz, y_prot, y_prog, y_du


def episode_tasks():
    # Strictly NON-chicane scenarios & disjoint training seeds (< 72000)
    tasks = []
    seed = 70000
    g08_sc = ("open_healthy", "looming_post", "freeze_outage_clear", "blocked_outage", "occluded_hazard")
    r05_sc = ("warehouse_forklift_cross", "ramp_descent", "lab_glass_wall", "night_mode", "corridor_pedestrian", "outdoor_pothole")
    for sc in g08_sc:
        for _ in range(4):
            tasks.append((sc, seed, "rover_sim", 64))
            seed += 1
    for sc in r05_sc:
        for _ in range(4):
            tasks.append((sc, seed, "real_world", 64))
            seed += 1
    for k in range(16):
        tasks.append(("blind_alcove_emergence", 71000 + k, "untouched", 64))

    return tasks


def build_training_dataset(out_dir: Path, weights_in: Path, workers: int = 4) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = episode_tasks()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_collect_episode, tasks))

    Xs, acts, y_haz, y_prot, y_prog, y_du = [], [], [], [], [], []
    for px, pa, ph, ppr, ppg, pdu in parts:
        Xs.extend(px)
        acts.extend(pa)
        y_haz.extend(ph)
        y_prot.extend(ppr)
        y_prog.extend(ppg)
        y_du.extend(pdu)

    X_arr = np.stack(Xs).astype(np.float32)
    act_arr = np.asarray(acts, dtype=np.int64)
    yh_arr = np.stack(y_haz).astype(np.float32)
    yp_arr = np.asarray(y_prot, dtype=np.float32)
    yg_arr = np.asarray(y_prog, dtype=np.float32)
    yd_arr = np.asarray(y_du, dtype=np.float32)

    # Split chronologically by sample block (80% train / 10% val / 10% test)
    n = len(X_arr)
    rng = np.random.default_rng(710)
    perm = rng.permutation(n)
    i1, i2 = int(0.8 * n), int(0.9 * n)
    for sp, sl in (("train", perm[:i1]), ("val", perm[i1:i2]), ("test", perm[i2:])):
        np.savez_compressed(
            out_dir / f"{sp}.npz",
            X=X_arr[sl],
            action=act_arr[sl],
            y_risk_horizons=yh_arr[sl],
            y_risk_protected=yp_arr[sl],
            y_progress_protected=yg_arr[sl],
            y_signed_delta_u=yd_arr[sl],
        )

    # Copy base p700 weights into input bundle so Kaggle GPU fine-tunes seamlessly
    with np.load(weights_in, allow_pickle=True) as d:
        np.savez_compressed(out_dir / "base_weights.npz", **{k: d[k] for k in d.files})

    meta = {
        "title": "Vigil Rover X P710 Trajectory Bio Input",
        "id": "shubhamraikwar142/vigil-rover-x-p710-bio-input",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary = {
        "episodes": len(tasks),
        "total_samples": int(n),
        "train_samples": int(i1),
        "val_samples": int(i2 - i1),
        "test_samples": int(n - i2),
        "excluded_scenarios": ["chicane_slalom", "chicane_layouts_all"],
        "seed_ranges": ["70000..70043", "71000..71015"],
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("runs/p710-gpu/input"))
    p.add_argument("--weights", type=Path, default=Path("runs/p700-threat-loop/gpu/p700_weights.npz"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    s = build_training_dataset(a.out_dir, a.weights, a.workers)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
