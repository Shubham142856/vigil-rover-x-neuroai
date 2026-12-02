"""E.4-G2 Task 7 & Replay Exporter: Uncontended 1-Worker 50 ms Timing, 52.857 ms Overrun Audit & Replays."""
from __future__ import annotations

import json
import math
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g2_planner import ExperimentalE4G2Planner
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
from p712_phase_e3_eval import _load_models
from p712_phase_e3_geometry import (
    GeneralizedNavigationPlanner,
    build_general_lattice,
    compute_candidate_voi_stats,
    compute_goal_corridor_roi,
)
from p712_phase_e3_relational import extract_candidate_features, extract_relational_state
from p712_phase_e3_worlds import make_phase_e3_world

CONDITIONS = ("A_orig_orig", "B_orig_suppress", "C_ext_orig", "D_ext_suppress")


def run_serial_timed_episode(condition: str, spec: dict, deadline_ms: float = 50.0) -> dict:
    """Execute one uncontended serial episode logging total step ms & planner-only ms."""
    horizon = int(spec.get("horizon", 200))
    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
    planner = ExperimentalE4G2Planner(condition=condition, total_budget_ms=deadline_ms)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    total_ms: List[float] = []
    planner_ms: List[float] = []
    fallback_ticks = 0
    abstain_ticks = 0

    with make_phase_e3_world(spec) as sim:
        goal_xy = tuple(sim.goal_xy)
        for _t in range(horizon):
            t0 = perf_counter()
            obs = sim.observe()
            irep = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            if irep.camera_healthy and cap is not None and cap != last_cap:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                last_cap = cap
            s2 = sb2.update(
                obs,
                delta_yaw_rad=irep.delta_yaw_rad,
                heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                res_motion_cols=vo.get("col_flow"),
                action_cmd=prev,
            )
            occ.update(obs, prev, s2, irep, compute_metrics=False)
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
                if irep.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            tp0 = perf_counter()
            act, reason = planner.step(
                obs, occ, s2, irep, vo, goal_xy, prev_action=prev, ipm_out=ipm, deadline_ms=deadline_ms
            )
            tp1 = perf_counter()
            dt = (tp1 - t0) * 1000.0
            total_ms.append(dt)
            planner_ms.append((tp1 - tp0) * 1000.0)
            if "deadline_fallback" in reason:
                fallback_ticks += 1
            if "deadline_abstain" in reason:
                abstain_ticks += 1

            sim.step(act)
            prev = act
            if sim.evaluator()["goal_reached"]:
                break
        ev = sim.evaluator()

    return {
        "seed": int(spec["seed"]),
        "variant": spec["variant"],
        "family": spec["family"],
        "ticks": len(total_ms),
        "goal": bool(ev["goal_reached"]),
        "collisions": int(ev["body_contact_events"]),
        "p95_ms": round(float(np.percentile(total_ms, 95)), 3) if total_ms else 0.0,
        "mean_ms": round(float(np.mean(total_ms)), 3) if total_ms else 0.0,
        "max_ms": round(float(np.max(total_ms)), 3) if total_ms else 0.0,
        "planner_max_ms": round(float(np.max(planner_ms)), 3) if planner_ms else 0.0,
        "missed_50ms": int(sum(1 for x in total_ms if x > 50.0)),
        "deadline_fallback_ticks": fallback_ticks,
        "deadline_abstain_ticks": abstain_ticks,
    }


def investigate_52ms_overrun(confirm_specs: List[dict]) -> dict:
    """Read-only stage-by-stage timing audit of frozen E_learned_relational on seed 912100_left (G1 52.857 ms overrun)."""
    g1_timing = json.loads((ROOT / "runs" / "e4-g1" / "timing_50ms_serial.json").read_text())
    e_ep_g1 = [
        r for r in g1_timing["E_learned_relational"]["per_episode"]
        if r["seed"] == 912100 and r["variant"] == "left_open_right_blocked"
    ][0]

    target_spec = [sp for sp in confirm_specs if int(sp["seed"]) == 912100 and sp["variant"] == "left_open_right_blocked"][0]
    models = _load_models(ROOT / "runs" / "p712-phase-e3")
    rmod = models["E_learned_relational"]

    vis = DualPathwayT4T5Vision()
    sb1 = SectorBelief(max_age_s=0.6)
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
    tracker = ProbabilisticDynamicTracker()
    planner = GeneralizedNavigationPlanner(mode="E_learned_relational", total_budget_ms=50.0)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
    lstate = None
    per_tick = []

    with make_phase_e3_world(target_spec) as sim:
        goal_xy = tuple(sim.goal_xy)
        for t in range(int(target_spec.get("horizon", 200))):
            # Replicate exact G1/E3 loop boundaries where t0 precedes _step_perception
            t0 = perf_counter()
            obs = sim.observe()
            t_obs = perf_counter()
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
            ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if irep.camera_healthy else {
                "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0,
            }
            _f24, lstate = extract_features_v3(obs, s1, s2, vo, ipm, lstate, 0.05)
            tk16 = tracker.step(obs, occ, irep, 0.05)
            t_perc = perf_counter()

            # Read-only shadow micro-benchmark of planner sub-stages when planner will replan
            def _eval_rel(evaluated, o_m, r_m, v_m):
                s_v = extract_relational_state(obs, o_m, r_m, vo, ipm, tk16, irep)
                c_m = extract_candidate_features(evaluated, o_m, r_m, v_m)
                z_s = rmod.encode_state(s_v)
                pr = rmod.predict_candidates(z_s, c_m)
                return {
                    nm: {"p_risk": float(pr["p_risk"][i]), "pred_prog": float(pr["pred_prog"][i]), "pred_gain": float(pr["pred_gain"][i]), "pred_util": float(pr["pred_util"][i])}
                    for i, (nm, _s, _r) in enumerate(evaluated)
                }

            tp0 = perf_counter()
            act, reason = planner.step(
                obs, occ, s2, irep, vo, goal_xy, prev_action=prev, ipm_out=ipm, learned_evaluator=_eval_rel, deadline_ms=50.0
            )
            tp1 = perf_counter()

            per_tick.append({
                "tick": t,
                "action": act,
                "reason": reason,
                "total_loop_ms": round((tp1 - t0) * 1000.0, 3),
                "observe_ms": round((t_obs - t0) * 1000.0, 3),
                "perception_ms": round((t_perc - t_obs) * 1000.0, 3),
                "planner_step_ms": round((tp1 - tp0) * 1000.0, 3),
                "deadline_fallback_fired": "deadline_fallback" in reason,
            })
            sim.step(act)
            prev = act
            if sim.evaluator()["goal_reached"]:
                break

        # Isolate cost of individual replan sub-stages cleanly at final tick state
        now = float(obs["time_s"])
        ts0 = perf_counter()
        roi = compute_goal_corridor_roi(occ, goal_xy, now=now)
        ts1 = perf_counter()
        cands = build_general_lattice(roi["gk"]["yaw_r"], roi["gk"]["alpha_goal"], include_active=True)
        ev_b = occ.evaluate_batch(cands, now=now)
        ts2 = perf_counter()
        _vm = compute_candidate_voi_stats(ev_b, occ, roi, irep)
        ts3 = perf_counter()
        s_v = extract_relational_state(obs, occ, roi, vo, ipm, tk16, irep)
        c_m = extract_candidate_features(ev_b, occ, roi, _vm)
        z_s = rmod.encode_state(s_v)
        _ = rmod.predict_candidates(z_s, c_m)
        ts4 = perf_counter()

    top_ticks = sorted(per_tick, key=lambda r: r["total_loop_ms"], reverse=True)[:5]
    return {
        "g1_recorded_overrun_episode": e_ep_g1,
        "reproduced_serial_stage_breakdown": {
            "top_5_slowest_ticks": top_ticks,
            "max_observe_ms": max(r["observe_ms"] for r in per_tick),
            "max_perception_ms": max(r["perception_ms"] for r in per_tick),
            "max_planner_step_ms": max(r["planner_step_ms"] for r in per_tick),
            "p95_total_ms": round(float(np.percentile([r["total_loop_ms"] for r in per_tick], 95)), 3),
        },
        "isolated_replan_stage_ms": {
            "compute_goal_corridor_roi_ms": round((ts1 - ts0) * 1000.0, 3),
            "lattice_and_occ_evaluate_batch_ms": round((ts2 - ts1) * 1000.0, 3),
            "compute_candidate_voi_stats_raycast_ms": round((ts3 - ts2) * 1000.0, 3),
            "relational_model_eval_ms": round((ts4 - ts3) * 1000.0, 3),
        },
        "exact_code_root_causes": [
            "1. Clock Scope Mismatch: e4_g1_timing_and_replays.py started t0 BEFORE sim.observe()+_step_perception(), while GeneralizedNavigationPlanner.step starts its internal t0 at line 335 AFTER perception. Thus pre-planner work consumed wall budget before planner.step even entered line 335, while deadline_ms=50.0 inside planner.step measured 0ms of perception latency.",
            "2. Pre-Raycast Guard Placement (p712_phase_e3_geometry.py line 391): The only deadline_fallback branch sits at line 391 (before compute_goal_corridor_roi at line 415, occ_map.evaluate_batch at line 419, and compute_candidate_voi_stats raycasting at line 421). Once line 391 passes with remaining budget > 2.0 ms, the subsequent raycast + neural pass (~13-20 ms + any OS/PyBullet render spike) CANNOT trigger deadline_fallback.",
            "3. Post-Raycast Guard Scope (line 424): Line 424 (`if learned_evaluator is not None and rem_ms > 2.0`) only skips the learned neural head when remaining budget drops <= 2.0 ms after raycasting; it returns normal planner selection rather than emitting `e3:deadline_fallback`.",
        ],
        "frozen_e_learned_relational_unmodified": True,
    }


def export_replays(confirm_specs: List[dict], out_replays: Path) -> dict:
    """Export actual PyBullet visual frame sequences (.npz) and per-tick JSON traces for showcase cases."""
    out_replays.mkdir(parents=True, exist_ok=True)
    spec_map = {(int(sp["seed"]), sp["variant"]): sp for sp in confirm_specs}
    showcase = [
        ("priority_912102_right", 912102, "right_open_left_blocked", ("A_orig_orig", "C_ext_orig")),
        ("priority_912104_left", 912104, "left_open_right_blocked", ("A_orig_orig", "D_ext_suppress")),
        ("suppression_loss_912000_right", 912000, "right_open_left_blocked", ("A_orig_orig", "B_orig_suppress")),
        ("suppression_win_912001_right", 912001, "right_open_left_blocked", ("A_orig_orig", "B_orig_suppress")),
        ("moving_hazard_912204_left", 912204, "left_open_right_blocked", ("A_orig_orig", "D_ext_suppress")),
    ]

    index = {}
    for label, seed, var, conds in showcase:
        sp = spec_map[(seed, var)]
        index[label] = {}
        for cond in conds:
            vis = DualPathwayT4T5Vision()
            sb2 = FactorizedSpatialBelief(max_age_s=0.6)
            mon = ObservationIntegrityMonitor()
            occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
            planner = ExperimentalE4G2Planner(condition=cond)
            occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
            prev = "brake"
            last_cap = None
            vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
            frames = []
            trace = []
            with make_phase_e3_world(sp) as sim:
                goal_xy = tuple(sim.goal_xy)
                for t in range(int(sp.get("horizon", 200))):
                    obs = sim.observe()
                    irep = mon.step(obs, imu_enabled=True)
                    cap = obs.get("capture_s")
                    if irep.camera_healthy and cap is not None and cap != last_cap:
                        vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                        last_cap = cap
                    s2 = sb2.update(
                        obs, delta_yaw_rad=irep.delta_yaw_rad,
                        heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                        res_motion_cols=vo.get("col_flow"), action_cmd=prev,
                    )
                    occ.update(obs, prev, s2, irep, compute_metrics=False)
                    ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if irep.camera_healthy else {
                        "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0,
                    }
                    n0 = len(planner.interruption_log)
                    act, reason = planner.step(obs, occ, s2, irep, vo, goal_xy, prev_action=prev, ipm_out=ipm, deadline_ms=float("inf"))
                    evs = [asdict(e) for e in planner.interruption_log[n0:]]
                    sim.step(act)
                    pos, yaw = sim.pose()
                    if t % 2 == 0 or sim.evaluator()["goal_reached"]:
                        frames.append(obs["rgb"].copy())
                    trace.append({
                        "tick": t, "action": act, "reason": reason,
                        "plan": planner.base.plan_name,
                        "pose": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(yaw), 4)],
                        "events": evs,
                    })
                    prev = act
                    if sim.evaluator()["goal_reached"]:
                        break
                ev = sim.evaluator()
            stem = f"{label}_{cond}"
            npz_path = out_replays / f"{stem}_frames.npz"
            json_path = out_replays / f"{stem}_trace.json"
            np.savez_compressed(npz_path, frames=np.stack(frames, axis=0))
            json_path.write_text(json.dumps({
                "label": label, "condition": cond, "seed": seed, "variant": var,
                "goal": bool(ev["goal_reached"]), "collisions": int(ev["body_contact_events"]),
                "along_goal_m": round(float(ev["along_goal_m"]), 4),
                "ticks": len(trace), "trace": trace,
            }, indent=2))
            index[label][cond] = {
                "frames_npz": f"replays/{stem}_frames.npz",
                "trace_json": f"replays/{stem}_trace.json",
                "goal": bool(ev["goal_reached"]),
                "collisions": int(ev["body_contact_events"]),
                "along_goal_m": round(float(ev["along_goal_m"]), 4),
                "ticks": len(trace),
                "saved_frames": len(frames),
            }
    (out_replays / "replays_index.json").write_text(json.dumps(index, indent=2))
    return index


def main():
    out_dir = ROOT / "runs" / "e4-g2"
    confirm = json.loads((ROOT / "runs" / "p712-phase-e3" / "e3_manifests.json").read_text())["confirm_e3"]

    print("Task 7a: Running uncontended 1-worker 50.0 ms serial timing across Conditions A..D...")
    timing_summary = {}
    for cond in CONDITIONS:
        rows = [run_serial_timed_episode(cond, sp, deadline_ms=50.0) for sp in confirm]
        timing_summary[cond] = {
            "episodes": len(rows),
            "total_ticks": sum(r["ticks"] for r in rows),
            "goals": sum(1 for r in rows if r["goal"]),
            "collisions": sum(r["collisions"] for r in rows),
            "worst_episode_p95_ms": max(r["p95_ms"] for r in rows),
            "max_tick_ms": max(r["max_ms"] for r in rows),
            "max_planner_step_ms": max(r["planner_max_ms"] for r in rows),
            "mean_tick_ms": round(float(np.mean([r["mean_ms"] for r in rows])), 3),
            "missed_50ms_total": sum(r["missed_50ms"] for r in rows),
            "deadline_fallback_ticks_total": sum(r["deadline_fallback_ticks"] for r in rows),
            "deadline_abstain_ticks_total": sum(r["deadline_abstain_ticks"] for r in rows),
            "per_episode": rows,
        }
        s = timing_summary[cond]
        print(
            f"  {cond:15s} | worst_p95={s['worst_episode_p95_ms']:6.3f}ms "
            f"| max_tick={s['max_tick_ms']:6.3f}ms | planner_max={s['max_planner_step_ms']:6.3f}ms "
            f"| missed_50ms={s['missed_50ms_total']} | fb={s['deadline_fallback_ticks_total']} | goals={s['goals']}/30"
        )
    (out_dir / "timing_50ms_serial.json").write_text(json.dumps(timing_summary, indent=2))

    print("Task 7b: Running 52.857 ms / 0 fallback overrun investigation on frozen E_learned_relational...")
    overrun = investigate_52ms_overrun(confirm)
    (out_dir / "overrun_52ms_investigation.json").write_text(json.dumps(overrun, indent=2))
    print("  Top tick on 912100_left:", overrun["reproduced_serial_stage_breakdown"]["top_5_slowest_ticks"][0])
    print("  Isolated replan stages:", overrun["isolated_replan_stage_ms"])

    print("Exporting synchronized visual replays (.npz + .json)...")
    rep = export_replays(confirm, out_dir / "replays")
    print(f"Exported {len(rep)} comparative visual replay pairs cleanly.")


if __name__ == "__main__":
    main()
