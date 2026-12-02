import glob
import json
import sys
from pathlib import Path
import numpy as np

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

# 1. Verify replays .npz files have genuine rendered PyBullet images (not blank or constant)
npzs = sorted((ROOT / "runs" / "e4-g2" / "replays").glob("*.npz"))
print(f"Replay NPZ count: {len(npzs)}")
for p in npzs:
    arr = np.load(p)["frames"]
    print(f"  {p.name:56s} shape={arr.shape} dtype={arr.dtype} std={float(np.std(arr)):.2f}")

# 2. Live check of RealWorldEnv scenes (R05 + core realistic environments with sensor_noise=True)
scenes = (
    "open",
    "corridor",
    "warehouse_bay",
    "outdoor_path",
    "corridor_pedestrian",
    "warehouse_forklift_cross",
    "outdoor_pothole",
    "lab_glass_wall",
    "ramp_descent",
    "night_mode",
)

def run_rw(sc: str, cond: str, seed: int = 101):
    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
    pl = ExperimentalE4G2Planner(cond)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    prev = "brake"
    lc = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    with RealWorldEnv(scene=sc, seed=seed, sensor_noise=True) as sim:
        for t in range(200):
            obs = sim.observe()
            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            if ir.camera_healthy and cap is not None and cap != lc:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=ir.imu_gyro_y)
                lc = cap
            s2 = sb2.update(
                obs,
                delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                res_motion_cols=vo.get("col_flow"),
                action_cmd=prev,
            )
            occ.update(obs, prev, s2, ir, compute_metrics=False)
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
                if ir.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            act, _ = pl.step(obs, occ, s2, ir, vo, (1.25, 0.0), prev_action=prev, ipm_out=ipm, deadline_ms=float("inf"))
            sim.step(act)
            prev = act
            ev = sim.evaluator()
            if ev["x_m"] >= 1.17 and abs(ev["y_m"]) <= 0.34 and ev["body_contact_events"] == 0:
                return ev, t + 1, True
        return sim.evaluator(), 200, False

print("\nRealWorldEnv (sensor_noise=True, goal_x=1.25m, horizon=200):")
for sc in scenes:
    try:
        rA, tA, gA = run_rw(sc, "A_orig_orig")
        rC, tC, gC = run_rw(sc, "C_ext_orig")
        print(
            f"  {sc:25s} | A: goal={str(gA):5s} x={rA['x_m']:5.2f} y={rA['y_m']:+5.2f} col={rA['body_contact_events']} t={tA:3d} "
            f"| C: goal={str(gC):5s} x={rC['x_m']:5.2f} y={rC['y_m']:+5.2f} col={rC['body_contact_events']} t={tC:3d}"
        )
    except Exception as exc:
        print(f"  {sc:25s} | ERROR: {type(exc).__name__}: {exc}")
