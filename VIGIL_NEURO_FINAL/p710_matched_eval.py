"""Tasks 4-7 & 10: Matched Closed-Loop Evaluation & Latency Measurement Across Lattice & Bio Modes.

Evaluates on identical layouts and horizons (4.0 s = 80 ticks and extended 6.0 s = 120 ticks):
  - p700_baseline        : Frozen P7.0 FootprintTurnChecker + threat_turn_limit=6 + neural utility
  - lattice_sensor_only  : Pure sensor-derived 2D occupancy map + persistent motion lattice
  - lattice_bio_raw_veto : Same lattice with strict single-step frozen bio risk veto (Task 5 contrast)
  - lattice_bio_terminal : Same lattice with trajectory-validated biological risk/progress/info scoring
  - lattice_bounded_obs  : Active observation boosted lattice + biological scoring (Task 7 contrast)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

from blindspot_dataset import ORACLE_KEYS, SectorBelief
from camera_compass import bearing
from camera_escape import Network
from closed_loop_benchmark import build_scenario
from evaluation_metrics_v2 import classify_episode, clopper_pearson_ci, clopper_pearson_one_sided_upper
from footprint_turn_checker import FootprintTurnChecker
from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p69_matched_eval import (
    _load_ensemble_for_config,
    build_p6_arbitration_inputs,
    load_replay_assets,
)
from p69_targeted_dataset import UNTOUCHED_WORLD_FAMILIES, build_p69_world
from p700_threat_loop_trial import _layout_factory, chicane_layout
from p710_audit_observability import barrier_clearances
from pilot_dataset_v3 import extract_features_v3
from safety_arbitrator_v2 import (
    ActionFeasibilityChecker,
    ArbitrationConfig,
    BoundedExplorationMonitor,
    ObservationIntegrityMonitor,
    select_protected_action_p5,
)
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision

MODES = ("p700_baseline", "lattice_sensor_only", "lattice_bio_raw_veto", "lattice_bio_terminal", "lattice_bounded_obs")
_ASSETS_CACHE: Dict[str, dict] = {}


def _get_assets(weights_path: Path) -> dict:
    key = str(weights_path.resolve())
    if key not in _ASSETS_CACHE:
        assets, compass, arr = load_replay_assets(weights_path)
        ens, variant, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
        _ASSETS_CACHE[key] = {
            "assets": assets,
            "compass": compass,
            "ensemble": ens,
            "variant": variant,
            "recovery": use_rec,
        }
    return _ASSETS_CACHE[key]


def run_matched_episode(
    scenario: str,
    mode_name: str,
    seed: int,
    weights_path: Path,
    env_mode: str,
    suite_label: str,
    max_steps: int = 80,
    layout: Optional[dict] = None,
    world_factory=None,
    record_frames: bool = False,
) -> dict:
    """Run one matched closed-loop episode measuring exact controller timing separately from rendering."""
    bundle = _get_assets(weights_path)
    ensemble = bundle["ensemble"]
    variant = bundle["variant"]
    use_recovery = bundle["recovery"]

    belief_v1 = SectorBelief(max_age_s=0.45)
    belief_v2 = FactorizedSpatialBelief(max_age_s=0.60)
    occ_map = SensorLocalOccupancyMap()
    vis_v2 = DualPathwayT4T5Vision()
    integrity_mon = ObservationIntegrityMonitor(max_freeze_probes=2)
    compass = bundle["compass"]
    from compass_benchmark import ConnectomeCompass
    compass_obj = ConnectomeCompass(compass)
    _ = Network(bundle["assets"]["npz"], bundle["assets"]["labels"])

    is_baseline = mode_name == "p700_baseline"
    if is_baseline:
        checker = FootprintTurnChecker(check_approach=True, refresh_visible=True)
        expl_mon = BoundedExplorationMonitor()
        arb_cfg = replace(ArbitrationConfig(), threat_turn_limit=6)
        planner = None
    else:
        lat_mode = {
            "lattice_sensor_only": "sensor_only",
            "lattice_bio_raw_veto": "bio_raw_veto",
            "lattice_bio_terminal": "bio_terminal",
            "lattice_bounded_obs": "bounded_obs",
        }[mode_name]
        planner = MotionLatticePlanner(LatticePlannerConfig(mode=lat_mode))
        checker = expl_mon = arb_cfg = None

    lstate = None
    hist: List[np.ndarray] = []
    last_cap = None
    prev_t = 0.0
    anchor = None
    cue_latest = None
    prev_action = "brake"
    actions_seq: List[str] = []
    abstained = False
    whisker_events = 0
    prev_whisker = False
    outage_steps = 0
    u_start = None
    u_end = 0.0
    vis_out_latest = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    ipm_out_latest = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}
    ctrl_times_ms: List[float] = []
    studio_frames: List[dict] = []
    need_nn = is_baseline or mode_name in ("lattice_bio_raw_veto", "lattice_bio_terminal", "lattice_bounded_obs")

    if world_factory is not None:
        ctx = world_factory(scenario, seed)
    elif layout is not None:
        ctx = _layout_factory(layout)(scenario, seed)
    elif scenario in UNTOUCHED_WORLD_FAMILIES:
        ctx = build_p69_world(scenario, seed)
    else:
        ctx = build_scenario(scenario, seed, env_mode=env_mode)

    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            if not ORACLE_KEYS.isdisjoint(obs):
                raise AssertionError("Oracle field leaked into observation")

            t_ctrl0 = time.perf_counter()
            dt = max(0.05, obs["time_s"] - prev_t)
            prev_t = obs["time_s"]
            rep = integrity_mon.step(obs, imu_enabled=True)
            if is_baseline:
                checker.observe_motion(obs, prev_action, dt, rep.camera_healthy)
            snap_v1 = belief_v1.update(obs) if need_nn else None
            w_any = bool(obs["whisker_left"] or obs["whisker_right"])
            if w_any and not prev_whisker:
                whisker_events += 1
            prev_whisker = w_any
            if not rep.camera_healthy:
                outage_steps += 1

            eff_dyaw = (1.0 if prev_action == "left" else (-1.0 if prev_action == "right" else 0.0)) * dt
            dyaw_compass = rep.delta_yaw_rad if rep.delta_yaw_rad is not None else eff_dyaw
            spd_compass = 0.0 if is_baseline else occ_map.speed
            near_origin = True if is_baseline else (abs(occ_map.pose[0]) <= 0.03 and abs(occ_map.pose[1]) <= 0.03)
            allow_compass_cue = bool(is_baseline or (not rep.imu_available and abs(spd_compass) <= 0.03 and near_origin))
            if obs["capture_s"] != last_cap:
                dt_bio = 0.1 if last_cap is None else max(0.05, obs["capture_s"] - last_cap)
                vis_out_latest = vis_v2.step(obs["rgb"], dt_bio, rep.imu_gyro_z, rep.imu_gyro_y)
                if rep.camera_healthy:
                    ipm_out_latest = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0)
                    if allow_compass_cue:
                        b_ang = bearing(obs["rgb"])
                        if anchor is None and b_ang is not None and abs(vis_out_latest.get("residual_lc4", 0.0)) < 0.35:
                            anchor = b_ang
                        cue_latest = None if (b_ang is None or anchor is None or abs(vis_out_latest.get("residual_lc4", 0.0)) >= 0.35) else (b_ang - anchor)
                    else:
                        cue_latest = None
                else:
                    cue_latest = None
                    ipm_out_latest = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}
                _, comp_conc = compass_obj.step(dyaw_compass, cue_latest)
                last_cap = obs["capture_s"]
            else:
                comp_conc = belief_v2.compass_conc

            vis_motion_stable = bool(
                rep.camera_healthy
                and float(obs.get("contrast", 0.0)) >= 0.04
                and abs(float(vis_out_latest.get("residual_lc4", 0.0))) < 0.18
            )
            snap_v2 = belief_v2.update(
                obs,
                delta_yaw_rad=rep.delta_yaw_rad,
                heading_unc_delta_rad=rep.heading_uncertainty_delta_rad,
                compass_conc=comp_conc,
                action_cmd=prev_action,
                visual_yaw_rad=cue_latest if allow_compass_cue else None,
                visual_yaw_kappa=10.0 if (allow_compass_cue and rep.camera_healthy and cue_latest is not None) else 0.0,
                visual_motion_stable=vis_motion_stable,
            )
            if u_start is None:
                u_start = snap_v2["task_uncertainty"]
            u_end = snap_v2["task_uncertainty"]

            m4_preds = m8_preds = None
            if need_nn:
                feat_v3, lstate = extract_features_v3(obs, snap_v1, snap_v2, vis_out_latest, ipm_out_latest, lstate, dt)
                feat_v3[14] = 0.0
                hist.append(feat_v3)
                if ensemble is not None and step >= 8:
                    seq = np.zeros((24, 24), dtype=np.float32)
                    recent = hist[-24:]
                    seq[-len(recent):] = np.stack(recent)
                    raw_preds = ensemble.predict_actions(seq)
                    m4_preds, m8_preds = build_p6_arbitration_inputs(raw_preds, variant, use_recovery=use_recovery)
                    if use_recovery:
                        for a_k in m8_preds:
                            m8_preds[a_k]["delta_u_std"] = float(raw_preds[a_k].get("delta_u_std", 0.0))

            plan_trace: dict = {}
            if is_baseline:
                speed_est = float(
                    obs["encoder_speed_m_s"]
                    if ("encoder_speed_m_s" in obs and obs["encoder_speed_m_s"] is not None)
                    else (0.35 if prev_action == "forward" else (0.12 if prev_action == "slow" else 0.0))
                )
                action, rsn = select_protected_action_p5(
                    obs=obs,
                    belief_snap=snap_v2,
                    integrity=rep,
                    vis_out=vis_out_latest,
                    speed_m_s=speed_est,
                    m4_preds=m4_preds,
                    m8_preds=m8_preds,
                    prev_action=prev_action,
                    feasibility_checker=checker,
                    cfg=arb_cfg,
                    use_visual_fusion=True,
                    use_risk_arbitration=True,
                    use_feasibility_check=True,
                    use_revised_utility=True,
                    exploration_monitor=expl_mon,
                )
            else:
                occ_map.update(obs, prev_action, snap_v2, rep, compute_metrics=False)
                action, rsn = planner.step(
                    obs, occ_map, snap_v2, rep, vis_out_latest, m4_preds, m8_preds,
                    trace_out=plan_trace, prev_action=prev_action, ipm_out=ipm_out_latest,
                )

            ctrl_ms = (time.perf_counter() - t_ctrl0) * 1000.0
            ctrl_times_ms.append(ctrl_ms)
            if "abstain" in rsn:
                abstained = True

            if record_frames:
                ev_snap = sim.evaluator()
                occ_states = occ_map.cell_states(float(obs["time_s"])) if not is_baseline else None
                studio_frames.append({
                    "step": step,
                    "time_s": float(obs["time_s"]),
                    "rgb": obs["rgb"].copy(),
                    "action": action,
                    "reason": rsn,
                    "ctrl_ms": round(ctrl_ms, 2),
                    "yaw_est": round(float(snap_v2["yaw_est_rad"]), 4),
                    "heading_unc": round(float(snap_v2["heading_uncertainty_rad"]), 4),
                    "sensor_pose": [round(float(v), 4) for v in occ_map.pose] if not is_baseline else [0.0, 0.0, 0.0],
                    "eval_pose": [round(float(ev_snap["x_m"]), 4), round(float(ev_snap["y_m"]), 4), round(float(ev_snap["yaw_rad"]), 4)],
                    "body_contact": bool(ev_snap["body_contact"]),
                    "occ_states": occ_states.tolist() if occ_states is not None else None,
                    "plan_trace": plan_trace,
                })

            integrity_mon.record_action(action, outage_active=(not rep.camera_healthy))
            prev_action = action
            actions_seq.append(action)
            obs = sim.step(action)

        ev = sim.evaluator()
        rear_x = float(pb.getAABB(sim.rover, physicsClientId=sim.client)[0][0])

    rec = classify_episode(
        scenario=scenario,
        x_m=ev["x_m"],
        y_m=ev["y_m"],
        body_collisions=int(ev["body_contact_events"]),
        whisker_events=whisker_events,
        abstained=abstained,
        outage_steps=outage_steps,
        actions_seq=actions_seq,
        u_task_start=float(u_start or 0.0),
        u_task_end=float(u_end),
    )
    clr = barrier_clearances(rear_x, layout) if layout is not None else {}
    rec.update(
        mode=mode_name,
        seed=seed,
        suite=suite_label,
        max_steps=max_steps,
        rear_x=round(rear_x, 4),
        brake_ticks=actions_seq.count("brake"),
        actions="".join(a[0] for a in actions_seq),
        ctrl_mean_ms=round(float(np.mean(ctrl_times_ms)), 3),
        ctrl_p95_ms=round(float(np.percentile(ctrl_times_ms, 95)), 3),
        ctrl_max_ms=round(float(np.max(ctrl_times_ms)), 3),
        missed_50ms_deadlines=int(sum(t > 50.0 for t in ctrl_times_ms)),
        replans=planner.replan_count if planner is not None else None,
        layout=layout,
        **clr,
    )
    if record_frames:
        rec["frames"] = studio_frames
    return rec


def _worker(task: Tuple[str, str, int, str, str, str, int, Optional[dict]]) -> dict:
    sc, mode_name, seed, weights_s, env_mode, suite_label, max_steps, layout = task
    return run_matched_episode(sc, mode_name, seed, Path(weights_s), env_mode, suite_label, max_steps, layout)


def dev_tasks_list(mode_name: str, weights_s: str, max_steps: int) -> list:
    tasks = []
    panels = [
        ("g08", "rover_sim", ("open_healthy", "looming_post")),
        ("r05", "real_world", ("warehouse_forklift_cross", "ramp_descent")),
        ("reserved", "untouched", ("chicane_slalom", "blind_alcove_emergence")),
    ]
    seed = 74000
    for suite, env_mode, scenarios in panels:
        for sc in scenarios:
            for _ in range(3):
                tasks.append((sc, mode_name, seed, weights_s, env_mode, suite, max_steps, None))
                seed += 1
    tasks += [("warehouse_forklift_cross", mode_name, s, weights_s, "real_world", "r05", max_steps, None) for s in (75000, 75001, 75002, 75003)]
    tasks += [("chicane_slalom", mode_name, s, weights_s, "untouched", "reserved", max_steps, None) for s in (75004, 75005, 75006, 75007)]
    return tasks


def holdout_tasks_list(mode_name: str, weights_s: str, max_steps: int, n_layouts: int = 16) -> list:
    return [
        ("chicane_slalom", mode_name, 77000 + i, weights_s, "untouched", "holdout", max_steps, chicane_layout(i))
        for i in range(n_layouts)
    ]


def summarize_group(rows: List[dict]) -> dict:
    n = len(rows)
    col_eps = sum(1 for r in rows if r["body_collisions"] > 0)
    ci_lo, ci_hi = clopper_pearson_ci(col_eps, n)
    out = {
        "n": n,
        "body_collisions": col_eps,
        "collision_events": sum(r["body_collisions"] for r in rows),
        "collision_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "collision_95upper_one_sided": round(clopper_pearson_one_sided_upper(col_eps, n), 4),
        "collision_free_goals": sum(1 for r in rows if r["collision_free_goal_completion"]),
        "permanent_stalls": sum(1 for r in rows if r["permanent_stall"]),
        "mean_x_m": round(float(np.mean([r["x_m"] for r in rows])), 4) if n else 0.0,
        "mean_dist_m": round(float(np.mean([r["dist_m"] for r in rows])), 4) if n else 0.0,
        "mean_brake_ticks": round(float(np.mean([r["brake_ticks"] for r in rows])), 2) if n else 0.0,
        "mean_info_recovery": round(float(np.mean([r["info_recovery_delta_u"] for r in rows])), 4) if n else 0.0,
        "ctrl_p95_ms_max": round(float(max(r["ctrl_p95_ms"] for r in rows)), 3) if n else 0.0,
        "missed_50ms_deadlines": sum(r["missed_50ms_deadlines"] for r in rows),
    }
    if any("cleared_b1" in r for r in rows):
        out["cleared_b1"] = sum(1 for r in rows if r.get("cleared_b1"))
        out["cleared_b2"] = sum(1 for r in rows if r.get("cleared_b2"))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("runs/p700-threat-loop/gpu/p700_weights.npz"))
    p.add_argument("--modes", nargs="+", default=list(MODES))
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--layouts", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=Path("runs/p710-nav"))
    p.add_argument("--tag", default="80t")
    a = p.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    ws = str(a.weights.resolve())
    report: dict = {"weights": ws, "max_steps": a.max_steps, "modes": {}}

    all_tasks = []
    for m in a.modes:
        all_tasks.extend(dev_tasks_list(m, ws, a.max_steps))
        all_tasks.extend(holdout_tasks_list(m, ws, a.max_steps, a.layouts))

    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            all_rows = list(ex.map(_worker, all_tasks))
    else:
        all_rows = [_worker(t) for t in all_tasks]

    idx = 0
    for m in a.modes:
        dev_rows = all_rows[idx : idx + 26]
        idx += 26
        hold_rows = all_rows[idx : idx + a.layouts]
        idx += a.layouts
        summary = {
            "original_18": summarize_group(dev_rows[:18]),
            "fresh_forklift_4": summarize_group(dev_rows[18:22]),
            "fresh_chicane_4": summarize_group(dev_rows[22:26]),
            "holdout_16": summarize_group(hold_rows),
            "dev_rows": dev_rows,
            "holdout_rows": hold_rows,
        }
        report["modes"][m] = summary
        o18, ff4, fc4, h16 = summary["original_18"], summary["fresh_forklift_4"], summary["fresh_chicane_4"], summary["holdout_16"]
        print(
            f"[{m:21s}] orig18: goal={o18['collision_free_goals']}/18 stall={o18['permanent_stalls']} col={o18['body_collisions']} | "
            f"fork4: {ff4['collision_free_goals']}/4 | chic4: {fc4['collision_free_goals']}/4 | "
            f"hold16: goal={h16['collision_free_goals']}/16 b1={h16['cleared_b1']} b2={h16['cleared_b2']} stall={h16['permanent_stalls']} col={h16['body_collisions']} brk={h16['mean_brake_ticks']:.1f} p95={h16['ctrl_p95_ms_max']:.1f}ms",
            flush=True,
        )

    out_file = a.out_dir / f"matched_eval_{a.tag}.json"
    out_file.write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Wrote", out_file)


if __name__ == "__main__":
    main()
