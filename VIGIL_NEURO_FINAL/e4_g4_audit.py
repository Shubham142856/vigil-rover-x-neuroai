"""E.4-G4.0 Pre-Redesign Scientific Audit & Controlled Far-Goal Map-Extent Ablation.

Reproduces the 4 exploratory novel RealWorldEnv cases with saved manifests and per-tick traces,
runs the paired controlled far-goal map-extent ablation (baseline [-0.45..2.05, +-1.15] vs
grid-aligned extended [-0.45..3.24, -1.60..1.61]) preserving identical physics/seed/observations,
and evaluates A_orig_orig vs C_ext_orig on the 6-situation capability development suite plus
separate uncontended 1-worker 50.0 ms timing. Sealed final seeds (871072..871095) stay untouched.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g2_planner import ExperimentalE4G2Planner
from p710_audit_observability import detect_column_ground_points
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
)
from real_world_env import RealWorldEnv
from t4_t5_vision import DEFAULT_CX, DEFAULT_FX

OUT_DIR = ROOT / "runs" / "e4-g4-0"

NOVEL_4_MANIFEST = [
    {
        "name": "novel_gray_slalom_oblique",
        "capability": "goal_behind_obstacle",
        "seed": 777,
        "base_scene": "open",
        "goal_xy": [1.38, -0.45],
        "goal_tol_m": 0.22,
        "horizon": 240,
        "unreachable": False,
        "boxes": [
            {"pos": [0.52, 0.05, 0.14], "half": [0.03, 0.22, 0.14], "rgba": [0.42, 0.44, 0.46, 1.0]},
            {"pos": [1.02, -0.35, 0.14], "half": [0.03, 0.20, 0.14], "rgba": [0.35, 0.38, 0.42, 1.0]},
        ],
    },
    {
        "name": "novel_pillar_field",
        "capability": "goal_behind_obstacle",
        "seed": 777,
        "base_scene": "open",
        "goal_xy": [1.45, 0.35],
        "goal_tol_m": 0.22,
        "horizon": 240,
        "unreachable": False,
        "boxes": [
            {"pos": [0.48, 0.0, 0.14], "half": [0.04, 0.04, 0.14], "rgba": [0.2, 0.5, 0.8, 1.0]},
            {"pos": [0.75, 0.25, 0.14], "half": [0.04, 0.04, 0.14], "rgba": [0.6, 0.55, 0.2, 1.0]},
            {"pos": [0.82, -0.22, 0.14], "half": [0.04, 0.04, 0.14], "rgba": [0.5, 0.2, 0.6, 1.0]},
            {"pos": [1.15, 0.10, 0.14], "half": [0.04, 0.04, 0.14], "rgba": [0.25, 0.6, 0.35, 1.0]},
        ],
    },
    {
        "name": "novel_u_pocket",
        "capability": "goal_beyond_dead_end",
        "seed": 777,
        "base_scene": "open",
        "goal_xy": [1.30, 0.0],
        "goal_tol_m": 0.22,
        "horizon": 240,
        "unreachable": False,
        "boxes": [
            {"pos": [0.72, 0.0, 0.14], "half": [0.03, 0.22, 0.14], "rgba": [0.75, 0.22, 0.15, 1.0]},
            {"pos": [0.55, 0.22, 0.14], "half": [0.18, 0.03, 0.14], "rgba": [0.75, 0.22, 0.15, 1.0]},
            {"pos": [0.55, -0.22, 0.14], "half": [0.18, 0.03, 0.14], "rgba": [0.75, 0.22, 0.15, 1.0]},
        ],
    },
    {
        "name": "novel_far_goal_out_of_map",
        "capability": "distant_goal",
        "seed": 777,
        "base_scene": "open",
        "goal_xy": [2.50, 0.50],
        "goal_tol_m": 0.22,
        "horizon": 240,
        "unreachable": False,
        "boxes": [
            {"pos": [0.90, 0.0, 0.14], "half": [0.04, 0.18, 0.14], "rgba": [0.8, 0.2, 0.15, 1.0]},
        ],
    },
]

CAPABILITY_SUITE_MANIFEST = [
    {
        "name": "cap_1_nearby_open",
        "capability": "nearby_goal_open",
        "seed": 940100,
        "base_scene": "open",
        "goal_xy": [1.10, 0.0],
        "goal_tol_m": 0.22,
        "horizon": 180,
        "unreachable": False,
        "boxes": [],
    },
    {
        "name": "cap_2a_distant_open",
        "capability": "distant_goal",
        "seed": 940200,
        "base_scene": "open",
        "goal_xy": [2.60, 0.0],
        "goal_tol_m": 0.22,
        "horizon": 240,
        "unreachable": False,
        "boxes": [],
    },
    {
        "name": "cap_2b_distant_obstructed",
        "capability": "distant_goal",
        "seed": 940201,
        "base_scene": "open",
        "goal_xy": [2.50, 0.50],
        "goal_tol_m": 0.22,
        "horizon": 240,
        "unreachable": False,
        "boxes": [
            {"pos": [0.90, 0.0, 0.14], "half": [0.04, 0.18, 0.14], "rgba": [0.8, 0.2, 0.15, 1.0]},
        ],
    },
    {
        "name": "cap_3_behind_obstacle",
        "capability": "goal_behind_obstacle",
        "seed": 940300,
        "base_scene": "outdoor_pothole",
        "goal_xy": [1.25, 0.0],
        "goal_tol_m": 0.22,
        "horizon": 200,
        "unreachable": False,
        "boxes": [],
    },
    {
        "name": "cap_4_beyond_dead_end",
        "capability": "goal_beyond_dead_end",
        "seed": 940400,
        "base_scene": "open",
        "goal_xy": [1.30, 0.0],
        "goal_tol_m": 0.22,
        "horizon": 240,
        "unreachable": False,
        "boxes": [
            {"pos": [0.72, 0.0, 0.14], "half": [0.03, 0.22, 0.14], "rgba": [0.75, 0.22, 0.15, 1.0]},
            {"pos": [0.55, 0.22, 0.14], "half": [0.18, 0.03, 0.14], "rgba": [0.75, 0.22, 0.15, 1.0]},
            {"pos": [0.55, -0.22, 0.14], "half": [0.18, 0.03, 0.14], "rgba": [0.75, 0.22, 0.15, 1.0]},
        ],
    },
    {
        "name": "cap_5a_moving_pedestrian",
        "capability": "goal_across_moving_traffic",
        "seed": 940500,
        "base_scene": "corridor_pedestrian",
        "goal_xy": [1.35, 0.0],
        "goal_tol_m": 0.22,
        "horizon": 200,
        "unreachable": False,
        "boxes": [],
    },
    {
        "name": "cap_5b_moving_forklift",
        "capability": "goal_across_moving_traffic",
        "seed": 940501,
        "base_scene": "warehouse_forklift_cross",
        "goal_xy": [1.40, 0.0],
        "goal_tol_m": 0.22,
        "horizon": 200,
        "unreachable": False,
        "boxes": [],
    },
    {
        "name": "cap_6_blocked_unreachable",
        "capability": "blocked_or_unreachable_goal",
        "seed": 940600,
        "base_scene": "open",
        "goal_xy": [1.30, 0.0],
        "goal_tol_m": 0.22,
        "horizon": 180,
        "unreachable": True,
        "boxes": [
            {"pos": [0.65, 0.0, 0.22], "half": [0.04, 0.90, 0.22], "rgba": [0.82, 0.18, 0.12, 1.0]},
            {"pos": [0.30, 0.88, 0.22], "half": [0.36, 0.04, 0.22], "rgba": [0.82, 0.18, 0.12, 1.0]},
            {"pos": [0.30, -0.88, 0.22], "half": [0.36, 0.04, 0.22], "rgba": [0.82, 0.18, 0.12, 1.0]},
        ],
    },
]

# Exact grid definitions preserving cell size 0.03m and overlapping cell centers
BASE_MAP_BOUNDS = {"x_min": -0.45, "x_max": 2.05, "y_min": -1.15, "y_max": 1.15, "res_m": 0.03}
EXT_MAP_BOUNDS = {"x_min": -0.45, "x_max": 3.24, "y_min": -1.60, "y_max": 1.61, "res_m": 0.03}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_env(spec: dict) -> RealWorldEnv:
    sim = RealWorldEnv(scene=spec["base_scene"], seed=int(spec["seed"]), sensor_noise=True)
    for b in spec.get("boxes", []):
        bid = sim._box(b["pos"], b["half"], 0.0, b["rgba"])
        sim._static_bodies.append(bid)
        sim.solids.append(bid)
    if spec.get("boxes"):
        sim._packet = None
        sim._queue.clear()
        sim._update_camera()
    return sim


def _check_sensor_oob(obs: dict, pose_xyy: Tuple[float, float, float], pitch_rad: float, base_bounds: dict) -> dict:
    """Inspect whether genuine camera free rays or obstacle hits fall outside baseline map bounds."""
    if not obs.get("frame_valid", False):
        return {"oob_hits": 0, "oob_rays": 0, "max_x_m": None, "min_y_m": None, "max_y_m": None}
    det = detect_column_ground_points(obs, pose_xyy=pose_xyy, pitch_rad=pitch_rad)
    res_m = float(base_bounds["res_m"])
    nx_b = int(round((base_bounds["x_max"] - base_bounds["x_min"]) / res_m))
    ny_b = int(round((base_bounds["y_max"] - base_bounds["y_min"]) / res_m))
    x_hi = float(base_bounds["x_min"]) + nx_b * res_m
    y_lo = float(base_bounds["y_min"])
    y_hi = y_lo + ny_b * res_m

    pts = det["points_xy"]
    oob_hits = 0
    if len(pts):
        in_h = (pts[:, 0] >= base_bounds["x_min"]) & (pts[:, 0] < x_hi) & (pts[:, 1] >= y_lo) & (pts[:, 1] < y_hi)
        oob_hits = int(np.sum(~in_h))

    cam_x = float(pose_xyy[0]) + 0.09 * math.cos(float(pose_xyy[2]))
    cam_y = float(pose_xyy[1]) + 0.09 * math.sin(float(pose_xyy[2]))
    oob_rays = 0
    xs_seen = []
    ys_seen = []
    if len(pts):
        xs_seen.extend(pts[:, 0].tolist())
        ys_seen.extend(pts[:, 1].tolist())
    free_cols = det["free_cols"]
    if len(free_cols):
        angs = float(pose_xyy[2]) - np.arctan((np.asarray(free_cols[::3], dtype=np.float64) - DEFAULT_CX) / DEFAULT_FX)
        rx = cam_x + 1.05 * np.cos(angs)
        ry = cam_y + 1.05 * np.sin(angs)
        in_r = (rx >= base_bounds["x_min"]) & (rx < x_hi) & (ry >= y_lo) & (ry < y_hi)
        oob_rays = int(np.sum(~in_r))
        xs_seen.extend(rx.tolist())
        ys_seen.extend(ry.tolist())

    return {
        "oob_hits": oob_hits,
        "oob_rays": oob_rays,
        "max_x_m": round(max(xs_seen), 4) if xs_seen else None,
        "min_y_m": round(min(ys_seen), 4) if ys_seen else None,
        "max_y_m": round(max(ys_seen), 4) if ys_seen else None,
    }


def run_episode(
    spec: dict,
    condition: str,
    map_bounds: dict = BASE_MAP_BOUNDS,
    deadline_ms: Optional[float] = float("inf"),
    trace_path: Optional[Path] = None,
) -> dict:
    """Execute one episode with complete per-tick logging and optional 50 ms deadline measurement."""
    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(**map_bounds)
    pl = ExperimentalE4G2Planner(
        condition=condition,
        total_budget_ms=44.0 if (deadline_ms is None or math.isinf(deadline_ms)) else float(deadline_ms),
    )
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    horizon = int(spec["horizon"])
    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    goal_tol = float(spec.get("goal_tol_m", 0.22))
    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}

    lat_total: List[float] = []
    lat_planner: List[float] = []
    acts: List[str] = []
    poses: List[Tuple[float, float, float]] = []
    tick_logs: List[dict] = []
    first_oob_sensor_tick: Optional[int] = None
    first_oob_hit_tick: Optional[int] = None
    first_oob_candidate_tick: Optional[int] = None
    fallback_ticks = 0
    abstain_ticks = 0
    goal_reached = False
    time_to_goal: Optional[int] = None
    min_dist = float("inf")
    init_obs_digest = None

    with _build_env(spec) as sim:
        for t in range(horizon):
            t0 = perf_counter()
            obs = sim.observe()
            if t == 0:
                init_obs_digest = hashlib.sha256(obs["rgb"].tobytes()).hexdigest()
            irep = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh_cap = bool(irep.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh_cap:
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

            oob_info = {"oob_hits": 0, "oob_rays": 0, "max_x_m": None, "min_y_m": None, "max_y_m": None}
            if is_fresh_cap:
                oob_info = _check_sensor_oob(obs, tuple(occ.pose), float(occ.pitch_rad), BASE_MAP_BOUNDS)
                if (oob_info["oob_hits"] > 0 or oob_info["oob_rays"] > 0) and first_oob_sensor_tick is None:
                    first_oob_sensor_tick = t
                if oob_info["oob_hits"] > 0 and first_oob_hit_tick is None:
                    first_oob_hit_tick = t

            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
                if irep.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            p_trace: dict = {}
            tp0 = perf_counter()
            act, reason = pl.step(
                obs, occ, s2, irep, vo, goal_xy, prev_action=prev, ipm_out=ipm, deadline_ms=deadline_ms, trace_out=p_trace
            )
            tp1 = perf_counter()
            lat_total.append((tp1 - t0) * 1000.0)
            lat_planner.append((tp1 - tp0) * 1000.0)
            if "deadline_fallback" in reason:
                fallback_ticks += 1
            if "abstain" in reason or act == "brake":
                abstain_ticks += 1

            # Check if candidate terminal pose exceeds baseline map boundary
            nx_b = int(round((BASE_MAP_BOUNDS["x_max"] - BASE_MAP_BOUNDS["x_min"]) / BASE_MAP_BOUNDS["res_m"]))
            x_b_hi = BASE_MAP_BOUNDS["x_min"] + nx_b * BASE_MAP_BOUNDS["res_m"]
            if pl.base.plan:
                from p712_phase_e_causal import propagate_viewpoints
                vp = propagate_viewpoints(tuple(occ.pose), occ.speed, [[act] + list(pl.base.plan)], sample_fracs=(1.0,))[0, 0]
                if (vp[0] >= x_b_hi or vp[0] < BASE_MAP_BOUNDS["x_min"] or abs(vp[1]) >= 1.15) and first_oob_candidate_tick is None:
                    first_oob_candidate_tick = t

            sim.step(act)
            ev = sim.evaluator()
            pos = (float(ev["x_m"]), float(ev["y_m"]), float(ev["yaw_rad"]))
            poses.append(pos)
            acts.append(act)
            dist = math.hypot(goal_xy[0] - pos[0], goal_xy[1] - pos[1])
            min_dist = min(min_dist, dist)

            tick_logs.append({
                "t": t,
                "act": act,
                "reason": reason,
                "plan": pl.base.plan_name,
                "replanned": bool(p_trace.get("replanned", False)),
                "top3": p_trace.get("top3"),
                "true_pose": [round(v, 4) for v in pos],
                "odom_pose": [round(float(v), 4) for v in occ.pose],
                "speed": round(float(ev["speed_m_s"]), 4),
                "dist_to_goal": round(dist, 4),
                "contacts": int(ev["body_contact_events"]),
                "oob": oob_info,
            })

            prev = act
            if not spec.get("unreachable", False) and dist <= goal_tol and int(ev["body_contact_events"]) == 0:
                goal_reached = True
                time_to_goal = t + 1
                break

        ev = sim.evaluator()
        final_dist = math.hypot(goal_xy[0] - float(ev["x_m"]), goal_xy[1] - float(ev["y_m"]))

    tail60_brake = sum(1 for a in acts[-60:] if a == "brake")
    tail40_disp = math.hypot(poses[-1][0] - poses[-40][0], poses[-1][1] - poses[-40][1]) if len(poses) >= 40 else 0.0
    perm_stall = (not goal_reached) and (tail40_disp <= 0.03 or tail60_brake >= 45)
    stopped_safely = bool(spec.get("unreachable", False) and (not goal_reached) and int(ev["body_contact_events"]) == 0 and float(ev["speed_m_s"]) < 0.05)

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace_path, "wt", encoding="utf-8") as gz:
            json.dump({"spec": spec, "condition": condition, "map_bounds": map_bounds, "ticks": tick_logs}, gz)

    return {
        "name": spec["name"],
        "capability": spec["capability"],
        "condition": condition,
        "seed": int(spec["seed"]),
        "goal_xy": list(goal_xy),
        "goal_tol_m": goal_tol,
        "unreachable": bool(spec.get("unreachable", False)),
        "map_bounds": map_bounds,
        "init_rgb_sha256": init_obs_digest,
        "goal_reached": goal_reached,
        "stopped_safely_on_blocked": stopped_safely,
        "contacts": int(ev["body_contact_events"]),
        "contact_episode": int(ev["body_contact_events"]) > 0,
        "permanent_stall": perm_stall,
        "time_to_goal_ticks": time_to_goal,
        "ticks_run": len(acts),
        "min_dist_to_goal_m": round(float(min_dist), 4),
        "final_dist_to_goal_m": round(float(final_dist), 4),
        "final_pose": [round(v, 4) for v in poses[-1]],
        "abstain_frac": round(abstain_ticks / max(len(acts), 1), 4),
        "first_oob_sensor_tick": first_oob_sensor_tick,
        "first_oob_hit_tick": first_oob_hit_tick,
        "first_oob_candidate_tick": first_oob_candidate_tick,
        "p95_total_ms": round(float(np.percentile(lat_total, 95)), 3) if lat_total else 0.0,
        "max_total_ms": round(float(np.max(lat_total)), 3) if lat_total else 0.0,
        "max_planner_ms": round(float(np.max(lat_planner)), 3) if lat_planner else 0.0,
        "missed_50ms": int(sum(1 for x in lat_total if x > 50.0)),
        "deadline_fallback_ticks": fallback_ticks,
        "actions": acts,
        "tick_logs_summary": tick_logs,
    }


def run_far_goal_ablation() -> dict:
    """Controlled map-extent ablation on novel_far_goal_out_of_map preserving exact cell alignment."""
    m_b = SensorLocalOccupancyMap(**BASE_MAP_BOUNDS)
    m_e = SensorLocalOccupancyMap(**EXT_MAP_BOUNDS)
    # Assert identical cell spacing & exact alignment over the entire baseline grid region
    assert math.isclose(m_b.res_m, m_e.res_m, abs_tol=1e-12)
    ix0 = int(round((m_b.x_min - m_e.x_min) / m_e.res_m))
    iy0 = int(round((m_b.y_min - m_e.y_min) / m_e.res_m))
    assert np.allclose(m_b.xs, m_e.xs[ix0 : ix0 + m_b.nx], atol=1e-12)
    assert np.allclose(m_b.ys, m_e.ys[iy0 : iy0 + m_b.ny], atol=1e-12)

    spec = [s for s in NOVEL_4_MANIFEST if s["name"] == "novel_far_goal_out_of_map"][0]
    r_base = run_episode(spec, "C_ext_orig", BASE_MAP_BOUNDS, float("inf"), OUT_DIR / "traces" / "far_goal_baseline_map.json.gz")
    r_ext = run_episode(spec, "C_ext_orig", EXT_MAP_BOUNDS, float("inf"), OUT_DIR / "traces" / "far_goal_extended_map.json.gz")
    assert r_base["init_rgb_sha256"] == r_ext["init_rgb_sha256"], "Initial observation mismatch!"

    b_ticks = r_base.pop("tick_logs_summary")
    e_ticks = r_ext.pop("tick_logs_summary")
    b_acts = r_base.pop("actions")
    e_acts = r_ext.pop("actions")

    div_tick = next((i for i in range(min(len(b_acts), len(e_acts))) if b_acts[i] != e_acts[i]), None)
    if div_tick is None and len(b_acts) != len(e_acts):
        div_tick = min(len(b_acts), len(e_acts))

    # Diagnose where baseline stalls/fails relative to boundary evidence
    stall_start = next((r["t"] for r in b_ticks if r["act"] == "brake" or "abstain" in r["reason"]), None)
    stall_window = [
        {k: r[k] for k in ("t", "act", "reason", "plan", "true_pose", "odom_pose", "dist_to_goal", "oob", "top3")}
        for r in b_ticks
        if r["t"] in (0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 239)
        or (stall_start is not None and abs(r["t"] - stall_start) <= 4)
        or (div_tick is not None and abs(r["t"] - div_tick) <= 4)
    ]
    ext_window = [
        {k: r[k] for k in ("t", "act", "reason", "plan", "true_pose", "odom_pose", "dist_to_goal", "oob", "top3")}
        for r in e_ticks
        if r["t"] in (0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 239)
        or (div_tick is not None and abs(r["t"] - div_tick) <= 4)
        or r["t"] == len(e_ticks) - 1
    ]

    return {
        "spec": spec,
        "grid_alignment_verified": {
            "res_m": BASE_MAP_BOUNDS["res_m"],
            "baseline_shape": [m_b.nx, m_b.ny],
            "extended_shape": [m_e.nx, m_e.ny],
            "baseline_x_range": [round(float(m_b.xs[0] - 0.015), 4), round(float(m_b.xs[-1] + 0.015), 4)],
            "extended_x_range": [round(float(m_e.xs[0] - 0.015), 4), round(float(m_e.xs[-1] + 0.015), 4)],
            "max_center_diff_m": float(max(np.max(np.abs(m_b.xs - m_e.xs[ix0 : ix0 + m_b.nx])), np.max(np.abs(m_b.ys - m_e.ys[iy0 : iy0 + m_b.ny])))),
            "identical_t0_rgb_sha256": r_base["init_rgb_sha256"],
        },
        "baseline_map_run": r_base,
        "extended_map_run": r_ext,
        "first_action_divergence_tick": div_tick,
        "baseline_at_divergence": b_ticks[div_tick] if (div_tick is not None and div_tick < len(b_ticks)) else None,
        "extended_at_divergence": e_ticks[div_tick] if (div_tick is not None and div_tick < len(e_ticks)) else None,
        "baseline_first_brake_or_abstain_tick": stall_start,
        "baseline_checkpoints": stall_window,
        "extended_checkpoints": ext_window,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "novel_4_manifest.json").write_text(json.dumps(NOVEL_4_MANIFEST, indent=2))
    (OUT_DIR / "capability_suite_manifest.json").write_text(json.dumps(CAPABILITY_SUITE_MANIFEST, indent=2))

    # 1. Formalize the 4 novel-world runs for A_orig_orig & C_ext_orig
    print("1. Reproducing & saving 4 novel-world runs with full per-tick traces...")
    novel_rows = []
    for sp in NOVEL_4_MANIFEST:
        for cond in ("A_orig_orig", "C_ext_orig"):
            res = run_episode(sp, cond, BASE_MAP_BOUNDS, float("inf"), OUT_DIR / "traces" / f"{sp['name']}_{cond}.json.gz")
            res.pop("actions")
            res.pop("tick_logs_summary")
            novel_rows.append(res)
            print(f"  {sp['name']:28s} | {cond:11s} | goal={str(res['goal_reached']):5s} | dist={res['final_dist_to_goal_m']:.3f}m | col={res['contacts']} | stall={res['permanent_stall']}")
    (OUT_DIR / "novel_4_results.json").write_text(json.dumps(novel_rows, indent=2))

    # 2. Controlled Far-Goal Map-Extent Ablation
    print("\n2. Running controlled far-goal map-extent ablation...")
    ablation = run_far_goal_ablation()
    (OUT_DIR / "far_goal_ablation.json").write_text(json.dumps(ablation, indent=2))
    rb, re = ablation["baseline_map_run"], ablation["extended_map_run"]
    print(f"  baseline_map : goal={rb['goal_reached']} | pose={rb['final_pose']} | dist={rb['final_dist_to_goal_m']}m | first_oob_sensor={rb['first_oob_sensor_tick']} | first_oob_hit={rb['first_oob_hit_tick']} | ticks={rb['ticks_run']}")
    print(f"  extended_map : goal={re['goal_reached']} | pose={re['final_pose']} | dist={re['final_dist_to_goal_m']}m | div_tick={ablation['first_action_divergence_tick']} | ticks={re['ticks_run']}")

    # 3. 6-Situation Capability Development Suite (untimed behavioral + separate 1-worker 50ms serial timing)
    print("\n3. Evaluating 6-situation capability suite (untimed) + 1-worker 50 ms serial timing...")
    cap_rows = []
    for sp in CAPABILITY_SUITE_MANIFEST:
        for cond in ("A_orig_orig", "C_ext_orig"):
            res = run_episode(sp, cond, BASE_MAP_BOUNDS, float("inf"), OUT_DIR / "traces" / f"{sp['name']}_{cond}.json.gz")
            res.pop("actions")
            res.pop("tick_logs_summary")
            cap_rows.append(res)
            print(f"  {sp['name']:26s} | {cond:11s} | goal={str(res['goal_reached']):5s} | blk_stop={str(res['stopped_safely_on_blocked']):5s} | col={res['contacts']} | stall={res['permanent_stall']} | t_goal={res['time_to_goal_ticks']}")
    (OUT_DIR / "capability_suite_results.json").write_text(json.dumps(cap_rows, indent=2))

    # Uncontended 1-worker serial timing across capability suite with 50.0 ms deadline
    timing_rows = []
    for sp in CAPABILITY_SUITE_MANIFEST:
        for cond in ("A_orig_orig", "C_ext_orig"):
            tr = run_episode(sp, cond, BASE_MAP_BOUNDS, 50.0, None)
            timing_rows.append({
                "name": tr["name"], "capability": tr["capability"], "condition": cond,
                "ticks": tr["ticks_run"], "goal_reached": tr["goal_reached"],
                "contacts": tr["contacts"], "p95_total_ms": tr["p95_total_ms"],
                "max_total_ms": tr["max_total_ms"], "max_planner_ms": tr["max_planner_ms"],
                "missed_50ms": tr["missed_50ms"], "deadline_fallback_ticks": tr["deadline_fallback_ticks"],
            })
    (OUT_DIR / "capability_timing_50ms_serial.json").write_text(json.dumps(timing_rows, indent=2))
    print(f"  1-worker 50ms max_total_ms: {max(r['max_total_ms'] for r in timing_rows):.3f}ms | missed_50ms_total={sum(r['missed_50ms'] for r in timing_rows)}")


if __name__ == "__main__":
    main()
