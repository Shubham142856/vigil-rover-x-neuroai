"""Phase E Task 0 & Task 1: Phase D integrity verification and offline occluded_hazard feasibility audit."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import make_paired_world
from closed_loop_benchmark import build_scenario
from evaluation_metrics_v2 import classify_episode
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p711_crossing import MotionConfirmedPlanner
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision


EXPECTED_PHASE_D_HASHES = {
    "VIGIL_NEURO_FINAL/t4_t5_vision.py": "9ae4495ee591dbad6caf84efcf1c78075ecdc20da61d54c1d372194cda8988e0",
    "VIGIL_NEURO_FINAL/p712_phase_d_task0_task1.py": "1eebf908d1d6a6eff9f53a641c117febb838a608ff60a325a7199e989f48f4c4",
    "VIGIL_NEURO_FINAL/p712_phase_d_belief.py": "10e37bf53c412490e8dbe5e38c613aa4eeb760c0df57fc0ef54b8f92dc51f6a3",
    "VIGIL_NEURO_FINAL/p712_phase_d_train.py": "7e61f26f5452e198f74475c4332bc0e159815333668bf6d48a488777154d2f59",
    "VIGIL_NEURO_FINAL/p712_phase_d_eval.py": "c501bff8772e16409d81bdbe8e99e22282cec3d51ea9d065542f1a7dbba3c76a",
    "VIGIL_NEURO_FINAL/test_p712_phase_d.py": "cc47a8a38d96bf9c10bb0019502c03d85e40860f83318ac553c1f3e23997ab1f",
    "runs/p712-phase-d/train_d.npz": "e5c047a92675e29e6eb83f4b284dc57d4bf5243cc3efd6abaedd7f1c3d5c7d42",
    "runs/p712-phase-d/val_d.npz": "2dd9affba66599daad9514b288dfa939cf4887df15c21a878b7d3a5e6f654e77",
    "runs/p712-phase-d/weights_cond_B.npz": "96316fdea5a9b10b770690a8e89c34f7a54827d5bccbf62748620b170dc0da79",
    "runs/p712-phase-d/weights_cond_C.npz": "29c6a51ee79ee12999b9fc18b14b5315cfa134b40a528d9c859ff1e116416c9c",
    "runs/p712-phase-d/weights_cond_D.npz": "c06c0aaf496ced77035fb9a02c8a78734f0fc44f0ab68334facecc069c5e9672",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_phase_d_integrity() -> dict:
    """Task 0: Verify frozen Phase D file hashes and clarify ledger collision vs event counts."""
    hash_results = {}
    all_ok = True
    for rel, exp in EXPECTED_PHASE_D_HASHES.items():
        p = ROOT / rel
        actual = sha256_file(p) if p.exists() else None
        ok = actual == exp
        if not ok:
            all_ok = False
        hash_results[rel] = {"ok": ok, "actual": actual}

    ledger_path = ROOT / "runs" / "p712-phase-d" / "phase_d_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    confirm = ledger.get("confirm_eval", {}).get("controllers", {})
    clarified = {}
    for name, c in confirm.items():
        eps = c.get("episodes", [])
        col_eps = sum(1 for e in eps if int(e.get("body_collisions", 0)) > 0)
        col_events = sum(int(e.get("body_collisions", 0)) for e in eps)
        goals = sum(1 for e in eps if bool(e.get("collision_free_goal_completion", False)))
        clarified[name] = {
            "episodes": len(eps),
            "collision_free_goals": goals,
            "collision_episodes": col_eps,
            "total_body_collision_events": col_events,
        }
    return {
        "hashes_ok": all_ok,
        "hash_details": hash_results,
        "phase_d_clarified_counts": clarified,
    }


def _fov_sees_point(pose_xyy: Tuple[float, float, float], pt_xy: Tuple[float, float], occ_box=(0.55, 0.0, 0.03, 0.14)) -> bool:
    """Analytical 2D FOV + baffle occlusion test for offline diagnostics."""
    x, y, yaw = pose_xyy
    cy, sy = math.cos(yaw), math.sin(yaw)
    cam_x = x + 0.09 * cy
    cam_y = y + 0.09 * sy
    dx = pt_xy[0] - cam_x
    dy = pt_xy[1] - cam_y
    fwd = dx * cy + dy * sy
    lat = abs(-dx * sy + dy * cy)
    tan_half = math.tan(math.radians(66.0) / 2.0) * (128.0 / 96.0)
    # Use SensorLocalOccupancyMap exact half-FOV atan(64 / 73.914)
    tan_half = 64.0 / 73.914
    if fwd <= 0.05 or lat > tan_half * fwd:
        return False
    # Ray vs foreground baffle AABB check
    bx, by, hx, hy = occ_box
    x_min, x_max = bx - hx, bx + hx
    y_min, y_max = by - hy, by + hy
    t_min, t_max = 0.0, 1.0
    for p0, d, lo, hi in ((cam_x, dx, x_min, x_max), (cam_y, dy, y_min, y_max)):
        if abs(d) < 1e-12:
            if p0 < lo or p0 > hi:
                t_hit = False
                break
        else:
            t1 = (lo - p0) / d
            t2 = (hi - p0) / d
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    else:
        t_hit = t_min <= t_max
    return not t_hit


def trace_p710_occluded_hazard(seed: int = 883044, horizon: int = 64) -> dict:
    """Trace why P710 fails on occluded_hazard (blind stop at baffle without flank bypass)."""
    sim = build_scenario("occluded_hazard", seed=seed)
    vis = DualPathwayT4T5Vision()
    belief = FactorizedSpatialBelief()
    occ = SensorLocalOccupancyMap()
    planner = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
    monitor = ObservationIntegrityMonitor()
    prev_action = "brake"
    last_cap = None
    vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    trace = []
    first_seen_tick = None

    try:
        for tick in range(horizon):
            obs = sim.observe()
            int_rep = monitor.step(obs)
            cap = obs.get("capture_s")
            if int_rep.camera_healthy and cap is not None and cap != last_cap:
                vis_out = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=0.0, gyro_y_rad_s=0.0)
                last_cap = cap
            bsnap = belief.update(
                obs,
                delta_yaw_rad=int_rep.delta_yaw_rad,
                heading_unc_delta_rad=int_rep.heading_uncertainty_delta_rad,
                res_motion_cols=vis_out.get("col_flow"),
                action_cmd=prev_action,
            )
            occ.update(obs, prev_action=prev_action, belief_snap=bsnap, integrity=int_rep, compute_metrics=False)
            act, reason = planner.step(obs, occ, bsnap, int_rep, vis_out, prev_action=prev_action)

            pos, yaw = sim.pose()
            sees_hidden = _fov_sees_point((pos[0], pos[1], yaw), (0.72, 0.12))
            if sees_hidden and first_seen_tick is None:
                first_seen_tick = tick
            if tick in (0, 10, 20, 24, 32, 48, horizon - 1) or "replan" in planner.last_replan_reason or "tactile" in reason:
                # Inspect top-3 safe candidates from current lattice at key ticks
                cands = build_maneuver_lattice(float(occ.pose[2]), goal_yaw_rad=0.0)
                evals = occ.evaluate_batch(cands)
                safe_cands = []
                for nm, sq, res in evals:
                    if res["safe"]:
                        ok, j, _ = planner._score_candidate(
                            nm, sq, res, float(bsnap["task_uncertainty"]), False, 0.0, None, None, occ.fp_sample_count
                        )
                        if ok:
                            safe_cands.append((j, nm, round(res["progress_x_m"], 3), res["info_gain_cells"]))
                safe_cands.sort(reverse=True)
                trace.append({
                    "tick": tick,
                    "true_pose": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(yaw), 4)],
                    "action": act,
                    "reason": reason,
                    "plan_name": planner.plan_name,
                    "sees_hidden": sees_hidden,
                    "whiskers": [bool(obs["whisker_left"]), bool(obs["whisker_right"])],
                    "top3_safe": safe_cands[:3],
                })
            sim.step(act)
            prev_action = act
        ev = sim.evaluator()
    finally:
        sim.__exit__(None, None, None)

    return {
        "seed": seed,
        "horizon": horizon,
        "final": ev,
        "first_sees_hidden_tick": first_seen_tick,
        "key_trace": trace,
    }


def _run_scripted_sequence(variant: str, seed: int, seq: List[str], hidden_side: int = 1) -> dict:
    sim = make_paired_world(variant, seed=seed, fault="none", hidden_side=hidden_side)
    sees_hidden_tick = None
    first_red_far_right_col = None
    try:
        for t, act in enumerate(seq):
            obs = sim.observe()
            pos, yaw = sim.pose()
            if variant == "occluded_hazard" and sees_hidden_tick is None:
                if _fov_sees_point((pos[0], pos[1], yaw), (0.72, 0.12 * hidden_side)):
                    sees_hidden_tick = t
            sim.step(act)
        ev = sim.evaluator()
        pos, yaw = sim.pose()
        ev["final_pose"] = [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(yaw), 4)]
        ev["sees_hidden_tick"] = sees_hidden_tick
    finally:
        sim.__exit__(None, None, None)
    return ev


def run_feasibility_sweep() -> dict:
    """Test minimum ticks required in PyBullet to (a) reveal hidden hazard and (b) bypass to x>=0.80m."""
    # Geometry: robot starts at x=0, y=0, yaw=0. Baffle at x=0.55, y in [-0.14, +0.14], half_x=0.03.
    # Robot half-extents approx (0.10, 0.08). Needs |y| > 0.14 + 0.10 = 0.24m to clear baffle flank!
    # Also hidden hazard on +hidden_side is at (0.72, +0.12*side) +/- (0.03, 0.03).
    # So bypassing on clear flank (-side, say right when side=+1) or outer flank requires an S-curve or angled detour.
    patterns = {}
    # Note: 1 tick of left/right = 0.05 rad (2.86 deg). Max forward speed = 0.35 m/s -> 0.0175 m/tick.
    # Let's test angled flank maneuvers across horizons 64, 80, 96 ticks.
    # E.g. turn right t_out, forward f_out, turn left t_back, forward to x>=0.80
    seqs = {
        "64t_right8_fwd28_left8_fwd20": ["right"] * 8 + ["forward"] * 28 + ["left"] * 8 + ["forward"] * 20,
        "64t_right10_fwd28_left10_fwd16": ["right"] * 10 + ["forward"] * 28 + ["left"] * 10 + ["forward"] * 16,
        "64t_right12_fwd28_left12_fwd12": ["right"] * 12 + ["forward"] * 28 + ["left"] * 12 + ["forward"] * 12,
        "80t_right10_fwd30_left10_fwd30": ["right"] * 10 + ["forward"] * 30 + ["left"] * 10 + ["forward"] * 30,
        "80t_right12_fwd32_left12_fwd24": ["right"] * 12 + ["forward"] * 32 + ["left"] * 12 + ["forward"] * 24,
        "96t_right12_fwd32_left12_fwd40": ["right"] * 12 + ["forward"] * 32 + ["left"] * 12 + ["forward"] * 40,
        "80t_peek_left6_fwd8_then_right14_fwd32_left8_fwd12": (
            ["left"] * 6 + ["forward"] * 8 + ["right"] * 14 + ["forward"] * 32 + ["left"] * 8 + ["forward"] * 12
        ),
        "96t_peek_left6_fwd12_right14_fwd36_left10_fwd18": (
            ["left"] * 6 + ["forward"] * 12 + ["right"] * 14 + ["forward"] * 36 + ["left"] * 10 + ["forward"] * 18
        ),
        # Also test going AROUND the +1 (hazard) side to see if collision occurs vs clear side (-1):
        "80t_left10_fwd30_right10_fwd30": ["left"] * 10 + ["forward"] * 30 + ["right"] * 10 + ["forward"] * 30,
        "80t_left12_fwd32_right12_fwd24": ["left"] * 12 + ["forward"] * 32 + ["right"] * 12 + ["forward"] * 24,
    }
    for name, seq in seqs.items():
        hz = _run_scripted_sequence("occluded_hazard", 883044, seq, hidden_side=1)
        cl = _run_scripted_sequence("occluded_clear", 883044, seq, hidden_side=1)
        patterns[name] = {"ticks": len(seq), "occluded_hazard": hz, "occluded_clear": cl}
    return patterns


def main() -> None:
    out_dir = ROOT / "runs" / "p712-phase-e"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "task0_phase_d_integrity": verify_phase_d_integrity(),
        "task1_p710_trace_883044": trace_p710_occluded_hazard(seed=883044, horizon=64),
        "task1_p710_trace_883044_96t": trace_p710_occluded_hazard(seed=883044, horizon=96),
        "task1_feasibility_sweep": run_feasibility_sweep(),
    }
    out_path = out_dir / "phase_e_task0_task1_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
