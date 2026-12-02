"""Live 3D PyBullet GUI Visualizer for VIGIL Rover X in `RealWorldEnv`.

Launches authentic `RealWorldEnv` physics, noisy sensors, terrain bumps, motor lag, and dynamic
lighting in an interactive PyBullet 3D GUI viewport without modifying any frozen files.
"""
from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Sequence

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
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
)
from real_world_env import RealWorldEnv

DEFAULT_WORKING_DEMO = (
    "outdoor_pothole",
    "outdoor_path",
    "corridor",
    "night_mode",
)


@contextmanager
def _connect_real_world_gui(scene: str, seed: int, gui: bool = True, sensor_noise: bool = True):
    """Connect `RealWorldEnv` to `pb.GUI` cleanly without altering `real_world_env.py`."""
    orig_connect = pb.connect
    if gui:
        def _gui_connect(mode, *args, **kwargs):
            return orig_connect(pb.GUI if mode == pb.DIRECT else mode, *args, **kwargs)
        pb.connect = _gui_connect
    try:
        env = RealWorldEnv(scene=scene, seed=seed, sensor_noise=sensor_noise)
    finally:
        pb.connect = orig_connect

    if gui:
        pb.configureDebugVisualizer(pb.COV_ENABLE_GUI, 1, physicsClientId=env.client)
        pb.configureDebugVisualizer(pb.COV_ENABLE_SHADOWS, 1, physicsClientId=env.client)
        pb.resetDebugVisualizerCamera(
            cameraDistance=1.45,
            cameraYaw=48.0,
            cameraPitch=-32.0,
            cameraTargetPosition=[0.45, 0.0, 0.08],
            physicsClientId=env.client,
        )
    try:
        yield env
    finally:
        try:
            if pb.isConnected(env.client):
                env.close()
        except Exception:
            pass


def run_visual_episode(
    scene: str,
    condition: str = "C_ext_orig",
    seed: int = 101,
    goal_x: float = 1.25,
    horizon: int = 200,
    fps: float = 20.0,
    gui: bool = True,
    hold_secs: float = 2.5,
) -> dict:
    """Run one autonomous `RealWorldEnv` navigation episode with optional real-time 3D GUI."""
    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
    planner = ExperimentalE4G2Planner(condition=condition)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    dt_sleep = (1.0 / fps) if (gui and fps > 0.0) else 0.0
    hud_id = -1
    goal_reached = False
    ticks_run = 0

    with _connect_real_world_gui(scene=scene, seed=seed, gui=gui, sensor_noise=True) as sim:
        if gui:
            # Draw target goal cross-line strictly in OpenGL debug layer (outside software camera render)
            pb.addUserDebugLine(
                [goal_x, -0.34, 0.01], [goal_x, 0.34, 0.01],
                lineColorRGB=[0.1, 0.9, 0.2], lineWidth=3.0, physicsClientId=sim.client,
            )

        for t in range(horizon):
            if gui and not pb.isConnected(sim.client):
                break
            t_start = time.perf_counter()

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
            act, reason = planner.step(
                obs, occ, s2, irep, vo, (goal_x, 0.0), prev_action=prev, ipm_out=ipm, deadline_ms=float("inf")
            )
            sim.step(act)
            prev = act
            ev = sim.evaluator()
            ticks_run = t + 1

            if gui and pb.isConnected(sim.client):
                pb.resetDebugVisualizerCamera(
                    cameraDistance=1.35,
                    cameraYaw=48.0,
                    cameraPitch=-30.0,
                    cameraTargetPosition=[float(ev["x_m"]) + 0.25, float(ev["y_m"]), 0.08],
                    physicsClientId=sim.client,
                )
                status = (
                    f"{scene} [{condition}] | t={t} | act={act} | plan={planner.base.plan_name} | "
                    f"x={ev['x_m']:.2f}m y={ev['y_m']:+.2f}m | v={ev['speed_m_s']:.2f}m/s | col={ev['body_contact_events']}"
                )
                hud_id = pb.addUserDebugText(
                    status,
                    [float(ev["x_m"]) - 0.15, float(ev["y_m"]), 0.45],
                    textColorRGB=[1.0, 1.0, 1.0],
                    textSize=1.1,
                    replaceItemUniqueId=hud_id,
                    physicsClientId=sim.client,
                )

            goal_reached = bool(
                ev["x_m"] >= goal_x - 0.08 and abs(ev["y_m"]) <= 0.34 and ev["body_contact_events"] == 0
            )
            if goal_reached:
                break

            if dt_sleep > 0.0:
                rem = dt_sleep - (time.perf_counter() - t_start)
                if rem > 0.0:
                    time.sleep(rem)

        final_ev = sim.evaluator()
        if gui and hold_secs > 0.0 and pb.isConnected(sim.client):
            verdict = "GOAL REACHED" if goal_reached else f"ENDED (col={final_ev['body_contact_events']})"
            pb.addUserDebugText(
                f"{verdict} | x={final_ev['x_m']:.2f}m y={final_ev['y_m']:+.2f}m | col={final_ev['body_contact_events']}",
                [float(final_ev["x_m"]) - 0.10, float(final_ev["y_m"]), 0.60],
                textColorRGB=[0.2, 1.0, 0.3] if goal_reached else [1.0, 0.3, 0.2],
                textSize=1.4,
                physicsClientId=sim.client,
            )
            t_end = time.perf_counter() + hold_secs
            while time.perf_counter() < t_end and pb.isConnected(sim.client):
                time.sleep(0.05)

    return {
        "scene": scene,
        "condition": condition,
        "seed": seed,
        "goal_reached": goal_reached,
        "x_m": round(float(final_ev["x_m"]), 4),
        "y_m": round(float(final_ev["y_m"]), 4),
        "collisions": int(final_ev["body_contact_events"]),
        "ticks": ticks_run,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Open RealWorldEnv live 3D autonomous rover simulation.")
    parser.add_argument("--scene", default="demo", help="RealWorldEnv scene name or 'demo' to showcase 4 scenes.")
    parser.add_argument("--condition", default="C_ext_orig", choices=("A_orig_orig", "B_orig_suppress", "C_ext_orig", "D_ext_suppress"))
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--goal-x", type=float, default=1.25)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--hold-secs", type=float, default=4.0, help="Seconds to keep the 3D window open after each run.")
    parser.add_argument("--headless-test", action="store_true", help="Run without GUI window for automated verification.")
    args = parser.parse_args(argv)

    scenes = DEFAULT_WORKING_DEMO if args.scene == "demo" else (args.scene,)
    gui = not args.headless_test
    for idx, sc in enumerate(scenes):
        hold = args.hold_secs if idx < len(scenes) - 1 else max(args.hold_secs, 30.0 if gui else 0.0)
        res = run_visual_episode(
            scene=sc,
            condition=args.condition,
            seed=args.seed,
            goal_x=args.goal_x,
            horizon=args.horizon,
            fps=args.fps,
            gui=gui,
            hold_secs=hold,
        )
        print(
            f"[RealWorldEnv] scene={res['scene']} | cond={res['condition']} | "
            f"goal={res['goal_reached']} | x={res['x_m']}m y={res['y_m']}m | "
            f"col={res['collisions']} | ticks={res['ticks']}"
        )


if __name__ == "__main__":
    main()
