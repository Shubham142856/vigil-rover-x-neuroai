"""Hour 4 matched closed-loop causal comparison for P7.12.

Compares sensor_only, fixed untrained bio, historical p710_weights, and trained
p712_weights on eligible development episodes (validation + calibration, plus
explicitly tagged train_diagnostic seeds), separating checkpoint load, prediction
consumption, ranking change, executed action change, and restored-state outcome.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from blindspot_dataset import ORACLE_KEYS, SectorBelief
from camera_compass import bearing
from camera_escape import Network
from closed_loop_benchmark import build_scenario
from compass_benchmark import ConnectomeCompass
from evaluation_metrics_v2 import classify_episode
from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p69_matched_eval import _load_ensemble_for_config, build_p6_arbitration_inputs, load_replay_assets
from p69_targeted_dataset import UNTOUCHED_WORLD_FAMILIES, build_p69_world
from p710_collect_bio_dataset import ACTIONS
from p712_dataset import write_json
from p712_learning_gate import sha256_file
from pilot_dataset_v3 import extract_features_v3, rollout_multi_horizon_branches
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision


def _build_dev_episodes(manifest_json: Path, include_diag: bool = True) -> List[dict]:
    """Select eligible development episodes, strictly keeping 'final' sealed."""
    loaded = json.loads(manifest_json.read_text(encoding="utf-8"))
    eps = []
    for r in loaded["episodes"]:
        if r["split"] == "validation":
            eps.append({**r, "max_steps": 80, "eval_group": "validation"})
        elif r["split"] == "calibration":
            # Forklift crossings occur around ticks 70..115, so evaluate full 120-tick horizon.
            eps.append({**r, "max_steps": 120, "eval_group": "calibration"})
        elif include_diag and r["split"] == "train" and int(r["seed"]) in (871000, 871002):
            eps.append({**r, "max_steps": 80, "eval_group": "train_diagnostic"})
    return eps


def run_instrumented_episode(task: Tuple[str, str, int, str, str, int, str, Optional[str]]) -> dict:
    """Run one matched closed-loop episode with 3-level neural attribution & causal first-change check."""
    mode_name, scenario, seed, backend, eval_group, max_steps, lat_mode, weights_s = task
    ensemble = variant = None
    use_recovery = False
    assets, compass, arr = load_replay_assets(Path(weights_s) if weights_s else Path("runs/p710-gpu/p710_weights.npz"))
    if weights_s:
        ensemble, variant, use_recovery = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
    compass_obj = ConnectomeCompass(compass)
    _ = Network(assets["npz"], assets["labels"])

    bel1 = SectorBelief(max_age_s=0.45)
    bel2 = FactorizedSpatialBelief(max_age_s=0.60)
    occ = SensorLocalOccupancyMap()
    vis = DualPathwayT4T5Vision()
    mon = ObservationIntegrityMonitor(max_freeze_probes=2)
    planner = MotionLatticePlanner(LatticePlannerConfig(mode=lat_mode))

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
    vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}

    neural_calls = 0
    first_rank_change_tick: Optional[int] = None
    first_action_change_tick: Optional[int] = None
    first_action_causal: Optional[dict] = None
    ctrl_times_ms: List[float] = []

    ctx = build_p69_world(scenario, seed) if (backend == "p69" or scenario in UNTOUCHED_WORLD_FAMILIES) else build_scenario(scenario, seed, env_mode=backend)
    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            if not ORACLE_KEYS.isdisjoint(obs):
                raise AssertionError("Oracle leak in observation")
            t0 = time.perf_counter()
            dt = max(0.05, obs["time_s"] - prev_t)
            prev_t = obs["time_s"]
            rep = mon.step(obs, imu_enabled=True)
            snap_v1 = bel1.update(obs)
            w_any = bool(obs["whisker_left"] or obs["whisker_right"])
            if w_any and not prev_whisker:
                whisker_events += 1
            prev_whisker = w_any
            if not rep.camera_healthy:
                outage_steps += 1

            eff_dyaw = (1.0 if prev_action == "left" else (-1.0 if prev_action == "right" else 0.0)) * dt
            dyaw_compass = rep.delta_yaw_rad if rep.delta_yaw_rad is not None else eff_dyaw
            near_origin = abs(occ.pose[0]) <= 0.03 and abs(occ.pose[1]) <= 0.03
            allow_cue = bool(not rep.imu_available and abs(occ.speed) <= 0.03 and near_origin)
            if obs["capture_s"] != last_cap:
                dt_b = 0.1 if last_cap is None else max(0.05, obs["capture_s"] - last_cap)
                vis_out = vis.step(obs["rgb"], dt_b, rep.imu_gyro_z, rep.imu_gyro_y)
                if rep.camera_healthy:
                    ipm_out = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0)
                    if allow_cue:
                        b_ang = bearing(obs["rgb"])
                        if anchor is None and b_ang is not None and abs(vis_out.get("residual_lc4", 0.0)) < 0.35:
                            anchor = b_ang
                        cue_latest = None if (b_ang is None or anchor is None or abs(vis_out.get("residual_lc4", 0.0)) >= 0.35) else (b_ang - anchor)
                    else:
                        cue_latest = None
                else:
                    cue_latest = None
                    ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}
                _, comp_conc = compass_obj.step(dyaw_compass, cue_latest)
                last_cap = obs["capture_s"]
            else:
                comp_conc = bel2.compass_conc

            vis_stable = bool(rep.camera_healthy and float(obs.get("contrast", 0.0)) >= 0.04 and abs(float(vis_out.get("residual_lc4", 0.0))) < 0.18)
            snap_v2 = bel2.update(
                obs,
                delta_yaw_rad=rep.delta_yaw_rad,
                heading_unc_delta_rad=rep.heading_uncertainty_delta_rad,
                compass_conc=comp_conc,
                action_cmd=prev_action,
                visual_yaw_rad=cue_latest if allow_cue else None,
                visual_yaw_kappa=10.0 if (allow_cue and rep.camera_healthy and cue_latest is not None) else 0.0,
                visual_motion_stable=vis_stable,
            )
            if u_start is None:
                u_start = snap_v2["task_uncertainty"]
            u_end = snap_v2["task_uncertainty"]

            m4_preds = m8_preds = None
            if ensemble is not None:
                feat_v3, lstate = extract_features_v3(obs, snap_v1, snap_v2, vis_out, ipm_out, lstate, dt)
                feat_v3[14] = 0.0
                hist.append(feat_v3)
                if step >= 8:
                    seq = np.zeros((24, 24), dtype=np.float32)
                    recent = hist[-24:]
                    seq[-len(recent):] = np.stack(recent)
                    raw_preds = ensemble.predict_actions(seq)
                    neural_calls += 1
                    m4_preds, m8_preds = build_p6_arbitration_inputs(raw_preds, variant, use_recovery=use_recovery)
                    if use_recovery:
                        for a_k in m8_preds:
                            m8_preds[a_k]["delta_u_std"] = float(raw_preds[a_k].get("delta_u_std", 0.0))

            occ.update(obs, prev_action, snap_v2, rep, compute_metrics=False)

            # Shadow sensor-only planner clone to detect ranking/action differences on identical state.
            shadow_action = None
            if ensemble is not None and step >= 8 and (first_rank_change_tick is None or first_action_change_tick is None):
                shadow = deepcopy(planner)
                shadow.cfg = replace(shadow.cfg, mode="sensor_only")
                shadow_action, _ = shadow.step(obs, occ, snap_v2, rep, vis_out, None, None, prev_action=prev_action, ipm_out=ipm_out)
                if first_rank_change_tick is None:
                    lat = build_maneuver_lattice(float(occ.pose[2]), goal_yaw_rad=0.0)
                    ev_list = occ.evaluate_batch(lat, now=float(obs["time_s"]))
                    best_d = max((float(r["progress_x_m"]) for _, sc_, r in ev_list if r["safe"] and sc_[0] in ("forward", "slow")), default=0.0)
                    u_t = float(snap_v2["task_uncertainty"])
                    s_top = max(ev_list, key=lambda it: shadow._score_candidate(it[0], it[1], it[2], u_t, False, best_d, None, None)[1])[0]
                    b_top = max(ev_list, key=lambda it: planner._score_candidate(it[0], it[1], it[2], u_t, False, best_d, m4_preds, m8_preds)[1])[0]
                    if s_top != b_top:
                        first_rank_change_tick = step

            action, rsn = planner.step(obs, occ, snap_v2, rep, vis_out, m4_preds, m8_preds, prev_action=prev_action, ipm_out=ipm_out)
            ctrl_times_ms.append((time.perf_counter() - t0) * 1000.0)

            if first_action_change_tick is None and shadow_action is not None and action != shadow_action:
                first_action_change_tick = step
                # Causal check from identical restored simulator state (outside controller timing).
                branches = rollout_multi_horizon_branches(sim, [shadow_action, action], bel2, sensor_only_heading=True)
                sc_res, bc_res = branches[shadow_action], branches[action]
                first_action_causal = {
                    "tick": step,
                    "sensor_action": shadow_action,
                    "candidate_action": action,
                    "sensor_protected_contact": bool(sc_res["protected_body_contact"]),
                    "candidate_protected_contact": bool(bc_res["protected_body_contact"]),
                    "sensor_protected_progress_m": round(float(sc_res["protected_progress_m"]), 4),
                    "candidate_protected_progress_m": round(float(bc_res["protected_progress_m"]), 4),
                    "outcome_delta": (
                        "improved_avoided_contact" if (sc_res["protected_body_contact"] and not bc_res["protected_body_contact"])
                        else ("worsened_added_contact" if (not sc_res["protected_body_contact"] and bc_res["protected_body_contact"])
                              else "same_contact_status")
                    ),
                }

            if "abstain" in rsn:
                abstained = True
            mon.record_action(action, outage_active=(not rep.camera_healthy))
            prev_action = action
            actions_seq.append(action)
            obs = sim.step(action)

        ev = sim.evaluator()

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
    rec.update(
        mode=mode_name,
        eval_group=eval_group,
        seed=seed,
        max_steps=max_steps,
        brake_ticks=actions_seq.count("brake"),
        neural_calls=neural_calls,
        planner_consumed_predictions=bool(neural_calls > 0 and lat_mode != "sensor_only"),
        first_rank_change_tick=first_rank_change_tick,
        first_action_change_tick=first_action_change_tick,
        first_action_causal=first_action_causal,
        ctrl_p95_ms=round(float(np.percentile(ctrl_times_ms, 95)), 3),
    )
    return rec


def trace_concrete_failure(out_dir: Path, seed: int = 871068) -> dict:
    """Reproduce failure on unseen calibration seed 871068 plus training diagnostic 70036."""
    _, _, arr_p712 = load_replay_assets(Path("runs/p712-learning-gate/train_run/p712_weights.npz"))
    ens_p712, var_p712, rec_p712 = _load_ensemble_for_config(arr_p712, "P69_Full_Bio_Modular", (7, 17, 27))
    _, _, arr_p710 = load_replay_assets(Path("runs/p710-gpu/p710_weights.npz"))
    ens_p710, _, _ = _load_ensemble_for_config(arr_p710, "P69_Full_Bio_Modular", (7, 17, 27))
    assets, compass, _ = load_replay_assets(Path("runs/p710-gpu/p710_weights.npz"))
    _ = Network(assets["npz"], assets["labels"])

    def _run_trace(lat_mode: str, ens) -> dict:
        bel1, bel2 = SectorBelief(max_age_s=0.45), FactorizedSpatialBelief(max_age_s=0.60)
        occ, vis, mon = SensorLocalOccupancyMap(), DualPathwayT4T5Vision(), ObservationIntegrityMonitor(max_freeze_probes=2)
        comp = ConnectomeCompass(compass)
        pl = MotionLatticePlanner(LatticePlannerConfig(mode=lat_mode))
        lstate, hist, last_cap, prev_t = None, [], None, 0.0
        anchor, cue_latest, prev_action = None, None, "brake"
        vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}
        timeline = []
        first_col_tick = None

        with build_scenario("warehouse_forklift_cross", seed, env_mode="real_world") as sim:
            obs = sim.observe()
            for step in range(120):
                dt = max(0.05, obs["time_s"] - prev_t)
                prev_t = obs["time_s"]
                rep = mon.step(obs, imu_enabled=True)
                snap1 = bel1.update(obs)
                eff_dy = (1.0 if prev_action == "left" else (-1.0 if prev_action == "right" else 0.0)) * dt
                dy_c = rep.delta_yaw_rad if rep.delta_yaw_rad is not None else eff_dy
                allow_c = bool(not rep.imu_available and abs(occ.speed) <= 0.03 and abs(occ.pose[0]) <= 0.03 and abs(occ.pose[1]) <= 0.03)
                if obs["capture_s"] != last_cap:
                    dt_b = 0.1 if last_cap is None else max(0.05, obs["capture_s"] - last_cap)
                    vis_out = vis.step(obs["rgb"], dt_b, rep.imu_gyro_z, rep.imu_gyro_y)
                    ipm_out = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0) if rep.camera_healthy else {
                        "obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}
                    cue_latest = None
                    if rep.camera_healthy and allow_c:
                        b_ang = bearing(obs["rgb"])
                        if anchor is None and b_ang is not None and abs(vis_out.get("residual_lc4", 0.0)) < 0.35:
                            anchor = b_ang
                        if b_ang is not None and anchor is not None and abs(vis_out.get("residual_lc4", 0.0)) < 0.35:
                            cue_latest = b_ang - anchor
                    _, comp_conc = comp.step(dy_c, cue_latest)
                    last_cap = obs["capture_s"]
                else:
                    comp_conc = bel2.compass_conc
                vis_st = bool(rep.camera_healthy and float(obs.get("contrast", 0.0)) >= 0.04 and abs(float(vis_out.get("residual_lc4", 0.0))) < 0.18)
                snap2 = bel2.update(obs, delta_yaw_rad=rep.delta_yaw_rad, heading_unc_delta_rad=rep.heading_uncertainty_delta_rad,
                                    compass_conc=comp_conc, action_cmd=prev_action, visual_yaw_rad=cue_latest if allow_c else None,
                                    visual_yaw_kappa=10.0 if (allow_c and rep.camera_healthy and cue_latest is not None) else 0.0,
                                    visual_motion_stable=vis_st)
                m4 = m8 = raw_p = None
                if ens is not None:
                    fv3, lstate = extract_features_v3(obs, snap1, snap2, vis_out, ipm_out, lstate, dt)
                    fv3[14] = 0.0
                    hist.append(fv3)
                    if step >= 8:
                        seq = np.zeros((24, 24), dtype=np.float32)
                        rec = hist[-24:]
                        seq[-len(rec):] = np.stack(rec)
                        raw_p = ens.predict_actions(seq)
                        m4, m8 = build_p6_arbitration_inputs(raw_p, var_p712, use_recovery=rec_p712)
                        for ak in m8:
                            m8[ak]["delta_u_std"] = float(raw_p[ak].get("delta_u_std", 0.0))
                occ.update(obs, prev_action, snap2, rep, compute_metrics=False)
                action, rsn = pl.step(obs, occ, snap2, rep, vis_out, m4, m8, prev_action=prev_action, ipm_out=ipm_out)
                ev = sim.evaluator()
                if ev["body_contact_events"] > 0 and first_col_tick is None:
                    first_col_tick = step
                # Capture counterfactual ground truth around collision or divergence ticks.
                cf_contacts = None
                if step in (25, 26) or (first_col_tick is None and step >= 60 and step % 10 == 0):
                    br = rollout_multi_horizon_branches(sim, list(ACTIONS), bel2, sensor_only_heading=True)
                    cf_contacts = {k: bool(v["protected_body_contact"]) for k, v in br.items()}
                timeline.append({
                    "tick": step,
                    "x_m": round(float(ev["x_m"]), 4),
                    "y_m": round(float(ev["y_m"]), 4),
                    "body_contact_events": int(ev["body_contact_events"]),
                    "action": action,
                    "reason": rsn,
                    "r_prot": {a: round(float(raw_p[a]["r_prot"]), 4) for a in raw_p} if raw_p else None,
                    "cf_protected_contacts": cf_contacts,
                })
                mon.record_action(action, outage_active=(not rep.camera_healthy))
                prev_action = action
                obs = sim.step(action)
        return {"first_collision_tick": first_col_tick, "final_x_m": timeline[-1]["x_m"], "timeline": timeline}

    tr_sensor = _run_trace("sensor_only", None)
    tr_p712 = _run_trace("bio_terminal", ens_p712)
    col_t = tr_p712["first_collision_tick"] or 119
    window = [row for row in tr_p712["timeline"] if max(0, col_t - 15) <= row["tick"] <= min(119, col_t + 2)]
    div_window = [row for row in tr_p712["timeline"] if 24 <= row["tick"] <= 30]

    # Reproduce training trace 70036 predictions from development-trace-70036.npz.
    trace_70036 = []
    with np.load("runs/p712-fallback/development-trace-70036.npz", allow_pickle=False) as d7:
        for tick in sorted({int(t) for t in d7["tick"].tolist()}):
            ix = np.where(d7["tick"] == tick)[0]
            ix = ix[np.argsort(d7["action"][ix])]
            seq = d7["X"][ix[0]]
            p12 = ens_p712.predict_actions(seq)
            p10 = ens_p710.predict_actions(seq)
            trace_70036.append({
                "tick": tick,
                "true_protected_contact": {k: bool(d7["protected_body_contact"][i]) for k, i in zip(ACTIONS, ix)},
                "p712_r_prot": {k: round(float(p12[k]["r_prot"]), 4) for k in ACTIONS},
                "p710_r_prot": {k: round(float(p10[k]["r_prot"]), 4) for k in ACTIONS},
            })

    rep = {
        "unseen_calibration_failure": {
            "scenario": "warehouse_forklift_cross",
            "seed": seed,
            "sensor_only_first_collision_tick": tr_sensor["first_collision_tick"],
            "sensor_only_final_x_m": tr_sensor["final_x_m"],
            "p712_first_collision_tick": tr_p712["first_collision_tick"],
            "p712_final_x_m": tr_p712["final_x_m"],
            "divergence_window_ticks_24_30": div_window,
            "pre_collision_window": window,
            "sensor_only_matching_window": [r for r in tr_sensor["timeline"] if max(0, col_t - 15) <= r["tick"] <= min(119, col_t + 2)],
        },
        "training_diagnostic_70036": trace_70036,
    }
    write_json(out_dir / "failure_trace.json", rep)
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", nargs="?", default="compare", choices=("compare", "trace-failure"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/p712-learning-gate"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    if args.cmd == "trace-failure":
        rep = trace_concrete_failure(args.out_dir, seed=871068)
        u = rep["unseen_calibration_failure"]
        print(json.dumps({
            "out": str(args.out_dir / "failure_trace.json"),
            "sensor_only_first_col": u["sensor_only_first_collision_tick"],
            "p712_first_col": u["p712_first_collision_tick"],
            "p712_pre_col_tail": u["pre_collision_window"][-5:],
            "trace_70036_ticks": len(rep["training_diagnostic_70036"]),
        }, indent=2))
        return
    t0 = time.perf_counter()
    manifest_json = Path("runs/p712-fallback/manifest.json")
    eps = _build_dev_episodes(manifest_json, include_diag=True)

    modes = [
        ("lattice_sensor_only", "sensor_only", None),
        ("lattice_bio_untrained", "bio_terminal", "runs/p712-learning-gate/train_run/untrained_weights.npz"),
        ("lattice_bio_historical", "bio_terminal", "runs/p710-gpu/p710_weights.npz"),
        ("lattice_bio_p712", "bio_terminal", "runs/p712-learning-gate/train_run/p712_weights.npz"),
    ]
    tasks = [
        (m_name, e["scenario"], int(e["seed"]), e["backend"], e["eval_group"], int(e["max_steps"]), l_mode, w_path)
        for m_name, l_mode, w_path in modes
        for e in eps
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_instrumented_episode, tasks))

    summary = {}
    for m_name, _, w_path in modes:
        summary[m_name] = {"weights_sha256": sha256_file(Path(w_path)) if w_path else None}
        for grp in ("validation", "calibration", "train_diagnostic"):
            sub = [r for r in rows if r["mode"] == m_name and r["eval_group"] == grp]
            summary[m_name][grp] = {
                "episodes": len(sub),
                "goals": sum(int(r["collision_free_goal_completion"]) for r in sub),
                "body_collisions": sum(int(r["body_collisions"]) for r in sub),
                "permanent_stalls": sum(int(r["permanent_stall"]) for r in sub),
                "mean_brake_ticks": round(float(np.mean([r["brake_ticks"] for r in sub])), 2),
                "mean_progress_m": round(float(np.mean([r["x_m"] for r in sub])), 4),
                "episodes_with_rank_change": sum(r["first_rank_change_tick"] is not None for r in sub),
                "episodes_with_action_change": sum(r["first_action_change_tick"] is not None for r in sub),
                "causal_action_changes": [r["first_action_causal"] for r in sub if r["first_action_causal"] is not None],
            }

    report = {
        "final_partition_sealed": True,
        "workers_used": args.workers,
        "timing_note": "Throughput run with multiple workers; run --workers 1 for 50 ms deadline gate if proposed.",
        "summary": summary,
        "episodes": rows,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    out_path = args.out_dir / "closed_loop_comparison.json"
    write_json(out_path, report)
    print(json.dumps({"out": str(out_path), "summary": summary, "elapsed_s": report["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
