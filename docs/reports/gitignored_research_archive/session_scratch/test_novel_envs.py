import math
import sys
from pathlib import Path
import numpy as np
import pybullet as pb

ROOT = Path(r"D:\rover")
sys.path.insert(0, str(ROOT / "VIGIL_NEURO_FINAL"))

from real_world_env import RealWorldEnv
from e4_g2_planner import ExperimentalE4G2Planner
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
)


def make_custom_world(kind: str, seed: int = 777):
    sim = RealWorldEnv(scene="open", seed=seed, sensor_noise=True)
    if kind == "novel_gray_slalom_oblique":
        # Non-red neutral gray staggered walls + oblique goal (1.35, -0.45)
        for pos, half, col in (
            ([0.52, 0.05, 0.14], [0.03, 0.22, 0.14], [0.42, 0.44, 0.46, 1.0]),
            ([1.02, -0.35, 0.14], [0.03, 0.20, 0.14], [0.35, 0.38, 0.42, 1.0]),
        ):
            b = sim._box(pos, half, 0.0, col)
            sim._static_bodies.append(b)
            sim.solids.append(b)
        goal = (1.38, -0.45)
    elif kind == "novel_pillar_field":
        # Unseen 5-pillar forest of mixed colors, oblique goal (1.45, +0.35)
        for pos, half, col in (
            ([0.48, 0.0, 0.14], [0.04, 0.04, 0.14], [0.2, 0.5, 0.8, 1.0]),
            ([0.75, 0.25, 0.14], [0.04, 0.04, 0.14], [0.6, 0.55, 0.2, 1.0]),
            ([0.82, -0.22, 0.14], [0.04, 0.04, 0.14], [0.5, 0.2, 0.6, 1.0]),
            ([1.15, 0.10, 0.14], [0.04, 0.04, 0.14], [0.25, 0.6, 0.35, 1.0]),
        ):
            b = sim._box(pos, half, 0.0, col)
            sim._static_bodies.append(b)
            sim.solids.append(b)
        goal = (1.45, 0.35)
    elif kind == "novel_u_pocket":
        # Deep U-shaped pocket trapping naive forward movement, exit open around left
        for pos, half, col in (
            ([0.72, 0.0, 0.14], [0.03, 0.22, 0.14], [0.75, 0.22, 0.15, 1.0]),
            ([0.55, 0.22, 0.14], [0.18, 0.03, 0.14], [0.75, 0.22, 0.15, 1.0]),
            ([0.55, -0.22, 0.14], [0.18, 0.03, 0.14], [0.75, 0.22, 0.15, 1.0]),
        ):
            b = sim._box(pos, half, 0.0, col)
            sim._static_bodies.append(b)
            sim.solids.append(b)
        goal = (1.30, 0.0)
    elif kind == "novel_far_goal_out_of_map":
        # Goal outside x_max=2.05m map bounds
        b = sim._box([0.90, 0.0, 0.14], [0.04, 0.18, 0.14], 0.0, [0.8, 0.2, 0.15, 1.0])
        sim._static_bodies.append(b)
        sim.solids.append(b)
        goal = (2.50, 0.50)
    else:
        raise ValueError(kind)
    sim._packet = None
    sim._queue.clear()
    sim._update_camera()
    return sim, goal


def eval_custom(kind: str, cond: str):
    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
    pl = ExperimentalE4G2Planner(cond)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    prev = "brake"
    lc = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    sim, goal = make_custom_world(kind)
    try:
        for t in range(240):
            obs = sim.observe()
            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            if ir.camera_healthy and cap is not None and cap != lc:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                lc = cap
            s2 = sb2.update(
                obs, delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                res_motion_cols=vo.get("col_flow"), action_cmd=prev,
            )
            occ.update(obs, prev, s2, ir, compute_metrics=False)
            ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if ir.camera_healthy else {
                "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0,
            }
            act, _ = pl.step(obs, occ, s2, ir, vo, goal, prev_action=prev, ipm_out=ipm, deadline_ms=float("inf"))
            sim.step(act)
            prev = act
            ev = sim.evaluator()
            dist = math.hypot(goal[0] - ev["x_m"], goal[1] - ev["y_m"])
            if dist <= 0.22 and ev["body_contact_events"] == 0:
                return True, round(dist, 3), (round(ev["x_m"], 2), round(ev["y_m"], 2)), ev["body_contact_events"], t + 1
        ev = sim.evaluator()
        dist = math.hypot(goal[0] - ev["x_m"], goal[1] - ev["y_m"])
        return False, round(dist, 3), (round(ev["x_m"], 2), round(ev["y_m"], 2)), ev["body_contact_events"], 240
    finally:
        sim.close()


for k in ("novel_gray_slalom_oblique", "novel_pillar_field", "novel_u_pocket", "novel_far_goal_out_of_map"):
    print(f"{k:28s} | A={eval_custom(k, 'A_orig_orig')} | C={eval_custom(k, 'C_ext_orig')}")
