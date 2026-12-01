"""Tasks 1 & 2: P7.0 Decision/Clearance Audit and Sensor-Only Chicane Observability Probe."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

from ground_range_estimator import CAM_HEIGHT_M, CAM_OFFSET_X_M, CAM_TILT_DOWN_RAD
from rover_sim import RoverSim
from t4_t5_vision import DEFAULT_CX, DEFAULT_CY, DEFAULT_FX, DEFAULT_FY

GRAY_DARK = [0.22, 0.24, 0.27, 1.0]
RED = [0.86, 0.17, 0.09, 1.0]


def detect_column_ground_points(
    obs: dict,
    pose_xyy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    pitch_rad: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Project onboard camera obstacle columns onto ground plane in local odometric coordinates.

    Handles both red chromatic barriers and dark/achromatic horizon-protruding obstacles
    without using simulator oracle geometry.
    """
    rgb = obs["rgb"].astype(np.float64)
    h, w, _ = rgb.shape
    r, g, b = rgb.transpose(2, 0, 1)
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    sky_ref = float(np.percentile(gray[:14, :], 75))
    floor_ref = float(np.median(gray[h - 12 :, :]))

    red_mask = (r > 55.0) & (r > 1.65 * g) & (r > 1.65 * b)
    # Require horizon contrast relative to sky AND visible separation from median floor
    horizon_dark = (gray[16:46, :] < 0.72 * max(sky_ref, 40.0)).mean(axis=0) > 0.22
    dark_mask = (gray < 0.78 * max(floor_ref, 35.0)) & (np.abs(gray - floor_ref) > 14.0)

    x_pose, y_pose, yaw = pose_xyy
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    occ = red_mask | (dark_mask & horizon_dark[None, :])
    seeds_slice = occ[14:54, :]
    has_seed = np.any(seeds_slice, axis=0)
    first_seed = np.argmax(seeds_slice, axis=0) + 14  # valid where has_seed is True

    # Vectorized contiguous-downward extent allowing up to 2-pixel gaps (gap > 2 stops scan before h-1)
    # gap3[v, u] == True means rows v, v+1, v+2 (all in range 0..h-2) are all False
    occ_body = occ[: h - 1, :]
    gap3 = np.zeros((h - 1, w), dtype=bool)
    if h >= 4:
        gap3[: h - 3, :] = ~(occ_body[: h - 3, :] | occ_body[1 : h - 2, :] | occ_body[2 : h - 1, :])

    rows = np.arange(h - 1, dtype=np.int32)[:, None]
    after_seed = has_seed[None, :] & (rows >= first_seed[None, :])
    gap_after = after_seed & gap3
    has_gap = np.any(gap_after, axis=0)
    first_gap = np.where(has_gap, np.argmax(gap_after, axis=0), h - 1)

    valid_bot_rows = after_seed & (rows < first_gap[None, :]) & occ_body
    # Last True row in valid_bot_rows (or first_seed if somehow none)
    rev_idx = (h - 2) - np.argmax(valid_bot_rows[::-1, :], axis=0)
    v_bot_arr = np.where(np.any(valid_bot_rows, axis=0), rev_idx, first_seed)

    bottom_occ_red = np.any(red_mask[h - 3 :, :], axis=0)
    bottom_occ_any = np.any(occ[h - 3 :, :], axis=0)

    free_mask = (~has_seed) & (~bottom_occ_red)
    clipped_mask = ((~has_seed) & bottom_occ_red) | (has_seed & (v_bot_arr >= h - 3) & bottom_occ_any)

    hit_mask = has_seed & (~clipped_mask) & (v_bot_arr > int(DEFAULT_CY))
    hit_cols = np.flatnonzero(hit_mask).astype(np.int32)
    if len(hit_cols):
        v_h = v_bot_arr[hit_cols].astype(np.float64)
        alpha_eff = CAM_TILT_DOWN_RAD + float(pitch_rad) + np.arctan2(v_h - DEFAULT_CY, DEFAULT_FY)
        ok_a = alpha_eff > 0.03
        hit_cols = hit_cols[ok_a]
        alpha_eff = alpha_eff[ok_a]
        if len(hit_cols):
            z_cam = CAM_HEIGHT_M / np.tan(alpha_eff)
            ok_z = (z_cam >= 0.12) & (z_cam <= 2.2)
            hit_cols = hit_cols[ok_z]
            z_cam = z_cam[ok_z]
            if len(hit_cols):
                lx = np.maximum(0.14, z_cam + CAM_OFFSET_X_M - 0.015)
                ly = z_cam * (DEFAULT_CX - hit_cols.astype(np.float64)) / DEFAULT_FX
                wx = x_pose + lx * cos_y - ly * sin_y
                wy = y_pose + lx * sin_y + ly * cos_y
                pts_xy = np.column_stack((wx, wy))
                hit_depth = lx
            else:
                pts_xy = np.zeros((0, 2), dtype=np.float64)
                hit_depth = np.zeros(0, dtype=np.float64)
        else:
            pts_xy = np.zeros((0, 2), dtype=np.float64)
            hit_depth = np.zeros(0, dtype=np.float64)
    else:
        pts_xy = np.zeros((0, 2), dtype=np.float64)
        hit_depth = np.zeros(0, dtype=np.float64)

    return {
        "hit_cols": hit_cols,
        "points_xy": pts_xy,
        "hit_depth_m": hit_depth,
        "clipped_cols": np.flatnonzero(clipped_mask).astype(np.int32),
        "free_cols": np.flatnonzero(free_mask).astype(np.int32),
    }


def barrier_clearances(x_rear: float, layout: dict) -> dict:
    """Evaluator-only check whether rover rear passed far x-edge of Barrier 1 and Barrier 2."""
    b1_far = float(layout["b1"][0]) + 0.025
    b2_far = float(layout["b2"][0]) + 0.025
    return {
        "b1_far_x": round(b1_far, 4),
        "b2_far_x": round(b2_far, 4),
        "cleared_b1": bool(x_rear > b1_far),
        "cleared_b2": bool(x_rear > b2_far),
    }


def run_task1_audit(weights_path: Path = Path("runs/p700-threat-loop/gpu/p700_weights.npz")) -> dict:
    """Task 1: Reconcile bypass budget, brake rejections, and dual-barrier clearance on P7.0 holdout."""
    from footprint_turn_checker import FootprintTurnChecker
    from p69_matched_eval import run_p69_episode
    from p700_threat_loop_trial import _assets, _layout_factory, chicane_layout
    from safety_arbitrator_v2 import ArbitrationConfig

    os.environ["P700_WEIGHTS"] = str(weights_path.resolve())
    assets = _assets()

    bypass_rows = json.loads(Path("runs/p700-threat-loop/bypass_check.json").read_text())
    budget_stats = {
        "sampled_states": 0,
        "displayed_best_fits_with_extra_and_tail": 0,
        "displayed_best_fits_with_tail_only": 0,
        "note": "bypass_check.first_move_matches checks any usable branch matching action[0], not full sequence execution",
    }
    for r in bypass_rows:
        for st in r["states"]:
            budget_stats["sampled_states"] += 1
            rem = 80 - int(st["step"])
            best = st.get("best")
            if best:
                if (int(best["segments"]) * 6 + 6 + 18) <= rem:
                    budget_stats["displayed_best_fits_with_extra_and_tail"] += 1
                if (int(best["segments"]) * 6 + 18) <= rem:
                    budget_stats["displayed_best_fits_with_tail_only"] += 1

    brake_reasons: Counter = Counter()
    cand_outcomes: Counter = Counter()
    clearance_rows = []
    for idx in range(16):
        lay = chicane_layout(idx)
        trace: List[dict] = []
        end_rear_x = 0.0

        def obs_cb(sim, *_args):
            nonlocal end_rear_x
            end_rear_x = float(pb.getAABB(sim.rover, physicsClientId=sim.client)[0][0])

        row = run_p69_episode(
            "chicane_slalom",
            assets["config"],
            77000 + idx,
            assets["assets"],
            assets["compass"],
            "untouched",
            assets["ensemble"],
            assets["variant"],
            assets["recovery"],
            "holdout",
            decision_observer=obs_cb,
            decision_trace=trace,
            turn_checker=FootprintTurnChecker(check_approach=True, refresh_visible=True),
            arbitration_config=replace(ArbitrationConfig(), threat_turn_limit=6),
            world_factory=_layout_factory(lay),
        )
        # Step 79's action runs after decision_observer(step=79); compute final x_m - 0.10 for rear bound check
        final_rear_x = float(row["x_m"]) - 0.10
        clr = barrier_clearances(final_rear_x, lay)
        clearance_rows.append({"index": idx, "x_m": round(float(row["x_m"]), 4), "final_rear_x": round(final_rear_x, 4), **clr})
        for d in trace:
            if d["action"] == "brake":
                brake_reasons[d["reason"].split("(")[0]] += 1
                for a in ("forward", "slow", "left", "right"):
                    c = d["candidates"].get(a, {})
                    if not c.get("feasible", True):
                        cand_outcomes[f"{a}:{c.get('feasibility_reason', '?')}"] += 1
                    elif c.get("risk", 0.0) > 0.55:
                        cand_outcomes[f"{a}:risk>0.55"] += 1
                    elif "utility" in c:
                        cand_outcomes[f"{a}:lost_utility"] += 1
                    elif "cooldown" in c:
                        cand_outcomes[f"{a}:cooldown"] += 1
                    elif "threat_loop" in d["reason"] and a in ("left", "right"):
                        cand_outcomes[f"{a}:threat_loop_ban"] += 1
                    else:
                        cand_outcomes[f"{a}:other"] += 1

    return {
        "weights_path": str(weights_path),
        "bypass_budget_audit": budget_stats,
        "total_brake_ticks": int(sum(brake_reasons.values())),
        "brake_reasons": dict(brake_reasons.most_common()),
        "candidate_outcomes_on_brakes": dict(cand_outcomes.most_common()),
        "cleared_b1_count": sum(1 for r in clearance_rows if r["cleared_b1"]),
        "cleared_b2_count": sum(1 for r in clearance_rows if r["cleared_b2"]),
        "per_layout_clearances": clearance_rows,
    }


def _build_custom_chicane(b1: List[float], b2: List[float], color: List[float], seed: int = 100) -> RoverSim:
    sim = RoverSim(scene="open", seed=seed, fault="none", fault_start_s=0.45, fault_end_s=0.95)
    for x, y, half_y in (b1, b2):
        sim.solids.append(sim.box([x, y, 0.12], [0.025, half_y, 0.12], 0, color))
    sim.packet = None
    sim.queue.clear()
    sim.update_camera()
    return sim


def run_task2_observability() -> dict:
    """Task 2: Measure onboard camera + heading observability across mirrored, resized, shifted, and gray barriers."""
    variants = [
        ("nom_left", [0.40, +0.03, 0.035], [0.70, -0.09, 0.045], RED),
        ("nom_mirrored", [0.40, -0.03, 0.035], [0.70, +0.09, 0.045], RED),
        ("wider_b1", [0.40, +0.02, 0.060], [0.72, -0.10, 0.045], RED),
        ("closer_b1", [0.34, +0.04, 0.030], [0.66, -0.09, 0.040], RED),
        ("farther_pair", [0.48, -0.03, 0.040], [0.79, +0.10, 0.045], RED),
        ("gray_ambiguous", [0.40, +0.03, 0.040], [0.70, -0.09, 0.045], GRAY_DARK),
        ("gray_mirrored_wide", [0.42, -0.04, 0.055], [0.72, +0.09, 0.045], GRAY_DARK),
    ]
    rows = []
    for name, b1, b2, color in variants:
        with _build_custom_chicane(b1, b2, color) as sim:
            obs0 = sim.observe()
            det0 = detect_column_ground_points(obs0)
            pts0 = det0["points_xy"]
            b1_hits0 = int(np.sum((np.abs(pts0[:, 0] - b1[0]) < 0.09) & (np.abs(pts0[:, 1] - b1[1]) <= b1[2] + 0.06))) if len(pts0) else 0
            b2_hits0 = int(np.sum((np.abs(pts0[:, 0] - b2[0]) < 0.14) & (np.abs(pts0[:, 1] - b2[1]) <= b2[2] + 0.08))) if len(pts0) else 0

            # Active observation scan (small 4-tick turn away from b1 side) to check whether b2 & open gap reveal cleanly
            scan_dir = "right" if b1[1] >= 0 else "left"
            yaw = 0.0
            for _ in range(5):
                obs1 = sim.step(scan_dir)
                yaw += -0.05 if scan_dir == "right" else 0.05
            # Wait 1 tick on even frame boundary so camera refreshes cleanly
            if obs1["frame_age_s"] and obs1["frame_age_s"] > 0.01:
                obs1 = sim.step("brake")
            det1 = detect_column_ground_points(obs1, pose_xyy=(0.0, 0.0, yaw))
            pts1 = det1["points_xy"]
            b2_hits1 = int(np.sum((np.abs(pts1[:, 0] - b2[0]) < 0.14) & (np.abs(pts1[:, 1] - b2[1]) <= b2[2] + 0.08))) if len(pts1) else 0

            # Measure accuracy on b1 range & lateral edges using onboard points near b1
            b1_pts = pts0[(np.abs(pts0[:, 0] - b1[0]) < 0.09)] if len(pts0) else np.zeros((0, 2))
            b1_range_err_m = float(np.median(b1_pts[:, 0]) - (b1[0] - 0.025)) if len(b1_pts) else None
            rows.append({
                "variant": name,
                "b1": b1,
                "b2": b2,
                "color": "gray" if color is GRAY_DARK else "red",
                "t0_total_hit_cols": int(len(pts0)),
                "t0_free_cols": int(len(det0["free_cols"])),
                "t0_b1_detected_pts": b1_hits0,
                "t0_b2_detected_pts": b2_hits0,
                "t0_b1_front_err_m": None if b1_range_err_m is None else round(b1_range_err_m, 4),
                "after_scan_b2_detected_pts": b2_hits1,
            })
    return {"variants": rows}


def run_task3_comparison() -> dict:
    """Task 3: Compare 1D FactorizedSpatialBelief vs 2D SensorLocalOccupancyMap representations."""
    from blindspot_dataset import ORACLE_KEYS
    from closed_loop_benchmark import build_scenario
    from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
    from p700_threat_loop_trial import _layout_factory, chicane_layout
    from safety_arbitrator_v2 import ObservationIntegrityMonitor
    from sensor_occupancy_map import SensorLocalOccupancyMap
    from spatial_belief_v2 import FactorizedSpatialBelief
    from t4_t5_vision import DualPathwayT4T5Vision

    cases = [
        ("chicane_layout0", "chicane_slalom", 77000, chicane_layout(0)),
        ("chicane_layout3", "chicane_slalom", 77003, chicane_layout(3)),
        ("gray_chicane", "custom_gray", 101, None),
        ("forklift_75000", "warehouse_forklift_cross", 75000, None),
        ("glass_wall_74013", "lab_glass_wall", 74013, None),
    ]
    rows = []
    for label, sc, seed, lay in cases:
        if sc == "custom_gray":
            ctx = _build_custom_chicane([0.40, +0.03, 0.040], [0.70, -0.09, 0.045], GRAY_DARK, seed=seed)
        elif lay is not None:
            ctx = _layout_factory(lay)(sc, seed)
        else:
            ctx = build_scenario(sc, seed, env_mode="v2")

        bel1d = FactorizedSpatialBelief(max_age_s=0.60)
        occ2d = SensorLocalOccupancyMap()
        pl = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
        mon = ObservationIntegrityMonitor(max_freeze_probes=2)
        vis = DualPathwayT4T5Vision()
        prev_a = "brake"
        last_cap = None
        vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        step_metrics_1d = []
        step_metrics_2d = []
        oracle_ok = True
        with ctx as sim:
            for st in range(40):
                obs = sim.observe()
                if not ORACLE_KEYS.isdisjoint(obs):
                    oracle_ok = False
                rep = mon.step(obs, imu_enabled=True)
                if obs["capture_s"] != last_cap:
                    dt_b = 0.05 if last_cap is None else max(0.05, obs["capture_s"] - last_cap)
                    vis_out = vis.step(obs["rgb"], dt_b, rep.imu_gyro_z, rep.imu_gyro_y)
                    last_cap = obs["capture_s"]
                snap = bel1d.update(
                    obs,
                    delta_yaw_rad=rep.delta_yaw_rad,
                    heading_unc_delta_rad=rep.heading_uncertainty_delta_rad,
                    compass_conc=0.8,
                    action_cmd=prev_a,
                    visual_motion_stable=True,
                )
                m2d = occ2d.update(obs, prev_a, snap, rep, compute_metrics=True)
                a, _ = pl.step(obs, occ2d, snap, rep, vis_out, prev_action=prev_a)
                if st in (0, 15, 39):
                    n_sec = max(len(snap.get("occupancy_probs", [])), 1)
                    occ_sec_frac = float(sum(1 for v in snap["occupancy_probs"] if v >= 0.5)) / n_sec
                    unk_sec_frac = float(snap.get("unknown_or_stale_fraction", 0.0))
                    free_sec_frac = float(snap.get("free_fraction", 0.0))
                    ages_1d = [a for a in snap.get("sector_ages_s", []) if a < 1e4]
                    step_metrics_1d.append({
                        "step": st,
                        "sectors": n_sec,
                        "free_sector_frac": round(free_sec_frac, 4),
                        "occupied_sector_frac": round(occ_sec_frac, 4),
                        "unknown_sector_frac": round(unk_sec_frac, 4),
                        "mean_sector_age_s": round(float(np.mean(ages_1d)), 4) if ages_1d else None,
                        "task_uncertainty": round(float(snap["task_uncertainty"]), 4),
                        "near_blocked_sectors_count": int(sum(1 for b in snap.get("near_blocked_sectors", []) if b)),
                    })
                    step_metrics_2d.append({
                        "step": st,
                        "free_cells": m2d["free_cells"],
                        "occupied_cells": m2d["occupied_cells"],
                        "unknown_cells": m2d["unknown_cells"],
                        "roi_free_fraction": round(m2d["roi_free_fraction"], 4),
                        "roi_occupied_fraction": round(m2d["roi_occupied_fraction"], 4),
                        "roi_unknown_fraction": round(m2d["roi_unknown_fraction"], 4),
                        "mean_observed_age_s": None if m2d["mean_observed_age_s"] is None else round(m2d["mean_observed_age_s"], 4),
                        "roi_entropy_bits": round(m2d["roi_entropy_bits"], 4),
                    })
                sim.step(a)
                prev_a = a
        rows.append({
            "case": label,
            "scenario": sc,
            "oracle_free": oracle_ok,
            "grid_resolution_m": occ2d.res_m,
            "grid_shape": [occ2d.nx, occ2d.ny],
            "belief_1d_snapshots": step_metrics_1d,
            "occ_map_2d_snapshots": step_metrics_2d,
        })
    return {"cases": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("runs/p710-nav"))
    p.add_argument("--skip-task1", action="store_true")
    p.add_argument("--task3", action="store_true")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if not a.skip_task1:
        t1 = run_task1_audit()
        (a.out_dir / "task1_audit.json").write_text(json.dumps(t1, indent=2))
        print("Task 1 total_brake_ticks:", t1["total_brake_ticks"], "cleared_b1:", t1["cleared_b1_count"], "cleared_b2:", t1["cleared_b2_count"])
    t2 = run_task2_observability()
    (a.out_dir / "task2_observability.json").write_text(json.dumps(t2, indent=2))
    print("Task 2 observability rows:", len(t2["variants"]))
    for r in t2["variants"]:
        print(" ", r)
    if a.task3:
        t3 = run_task3_comparison()
        (a.out_dir / "task3_representation_comparison.json").write_text(json.dumps(t3, indent=2))
        print("Task 3 cases:", len(t3["cases"]))
        for c in t3["cases"]:
            print(" ", c["case"], "1D_final=", c["belief_1d_snapshots"][-1], "2D_final=", c["occ_map_2d_snapshots"][-1])


if __name__ == "__main__":
    main()
