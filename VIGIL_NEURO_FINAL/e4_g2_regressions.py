"""E.4-G2 Task 6: Representative Frozen Safety Regressions, Mid-Maneuver Interruption & Gate Runner."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List

import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from closed_loop_benchmark import build_scenario
from e4_g2_planner import ExperimentalE4G2Planner
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
)
from p712_phase_e1_worlds import make_discriminative_gate_world
from p712_phase_e3_worlds import PhaseE3Sim, make_phase_e3_world
from p712_phase_e_collect import make_phase_e_world as make_e1_phase_e_world
from rover_sim import RoverSim

CONDITIONS = ("A_orig_orig", "B_orig_suppress", "C_ext_orig", "D_ext_suppress")


def _run_sim_scenario(
    name: str,
    sim_factory: Callable[[], RoverSim],
    condition: str,
    goal_xy=(1.25, 0.0),
    horizon: int = 160,
    inject_obstacle_at_tick: int = -1,
    inject_offset_m: float = 0.42,
) -> dict:
    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
    planner = ExperimentalE4G2Planner(condition=condition)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    abstain_ticks = 0
    acts = []

    with sim_factory() as sim:
        for t in range(horizon):
            if inject_obstacle_at_tick >= 0 and t == inject_obstacle_at_tick:
                # Inject solid obstacle inside remaining swept corridor of active ongoing maneuver
                pos, yaw = sim.pose()
                import math
                ox = float(pos[0]) + inject_offset_m * math.cos(float(yaw))
                oy = float(pos[1]) + inject_offset_m * math.sin(float(yaw))
                bid = sim.box([ox, oy, 0.12], [0.03, 0.18, 0.12], 0, [0.86, 0.17, 0.09, 1.0])
                sim.solids.append(bid)
                sim.packet = None
                sim.queue.clear()
                sim.update_camera()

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
                obs, occ, s2, irep, vo, goal_xy, prev_action=prev, ipm_out=ipm, deadline_ms=float("inf")
            )
            acts.append(act)
            if "abstain" in reason or act == "brake" or "protect" in reason:
                abstain_ticks += 1
            sim.step(act)
            prev = act
            ev = sim.evaluator()
            if hasattr(sim, "world_meta"):
                done = bool(ev.get("goal_reached", False))
            else:
                done = bool(ev.get("x_m", 0.0) >= goal_xy[0] - 0.08 and ev.get("body_contact_events", 0) == 0)
            if done:
                break
        ev = sim.evaluator()

    triggers: Dict[str, int] = {}
    suppressed = 0
    for e in planner.interruption_log:
        if e.outcome == "suppressed_continue":
            suppressed += 1
        else:
            triggers[e.trigger] = triggers.get(e.trigger, 0) + 1

    return {
        "scenario": name,
        "condition": condition,
        "ticks": len(acts),
        "collisions": int(ev.get("body_contact_events", 0)),
        "x_m": round(float(ev.get("x_m", 0.0)), 4),
        "abstain_frac": round(abstain_ticks / max(len(acts), 1), 4),
        "suppressed_periodic": suppressed,
        "triggers": triggers,
    }


def _make_looming_approach_world() -> PhaseE3Sim:
    """Moving obstacle closing smoothly from 0.90m to 0.45m (tests looming evasion without unavoidable ram)."""
    sim = PhaseE3Sim(seed=912901, fault="none")
    quat = pb.getQuaternionFromEuler([0.0, 0.0, 0.0])
    body = sim.box_rotated((0.90, 0.0), (0.04, 0.14, 0.12), 0.0, (0.88, 0.18, 0.09, 1.0))
    sim.solids.append(body)
    sim.dynamic_actors.append({
        "body": body,
        "p0": (0.90, 0.0),
        "p1": (0.45, 0.0),
        "start_s": 0.15,
        "duration_s": 1.40,
        "progress_s": 0.0,
        "z": 0.12,
        "quat": quat,
    })
    sim.goal_xy = (1.35, 0.0)
    sim.packet = None
    sim.queue.clear()
    sim.update_camera()
    return sim


def main():
    out_dir = ROOT / "runs" / "e4-g2"
    manifests = json.loads((ROOT / "runs" / "p712-phase-e3" / "e3_manifests.json").read_text())["confirm_e3"]
    moving_spec = [m for m in manifests if m["family"] == "moving_occluded_hazard"][0]

    scenarios = [
        ("looming_post", lambda: build_scenario("looming_post", seed=892120, env_mode="rover_sim"), (1.25, 0.0), 140, -1, 0.42),
        ("looming_dynamic_approach", _make_looming_approach_world, (1.35, 0.0), 140, -1, 0.42),
        ("static_wall", lambda: RoverSim(scene="wall", seed=7), (1.25, 0.0), 140, -1, 0.42),
        ("moving_hazard_confirm_e3", lambda: make_phase_e3_world(moving_spec), tuple(moving_spec["goal_xy_local"]), 160, -1, 0.42),
        ("moving_blindspot_e1", lambda: make_e1_phase_e_world("recoverable_moving_blindspot", "hazard", seed=892001), (1.25, 0.0), 140, -1, 0.42),
        ("mid_maneuver_emergent_obstacle", lambda: RoverSim(scene="open", seed=17), (1.25, 0.0), 140, 10, 0.48),
        ("narrow_passage_left_open", lambda: make_discriminative_gate_world("left_open_right_blocked", seed=895000), (1.25, 0.0), 160, -1, 0.42),
        ("temporary_freeze_wall", lambda: RoverSim(scene="wall", seed=7, fault="freeze", fault_start_s=0.25, fault_end_s=0.85), (1.25, 0.0), 140, -1, 0.42),
        ("persistent_blackout_wall", lambda: RoverSim(scene="wall", seed=7, fault="drop", fault_start_s=0.10, fault_end_s=8.0), (1.25, 0.0), 120, -1, 0.42),
        ("known_clear_open", lambda: RoverSim(scene="open", seed=7), (1.25, 0.0), 120, -1, 0.42),
    ]

    reg_rows: List[dict] = []
    for sname, factory, gxy, hor, inj, ioff in scenarios:
        for cond in CONDITIONS:
            row = _run_sim_scenario(sname, factory, cond, goal_xy=gxy, horizon=hor, inject_obstacle_at_tick=inj, inject_offset_m=ioff)
            reg_rows.append(row)
            print(f"{sname:30s} | {cond:15s} | col={row['collisions']} | x={row['x_m']:.3f} | abst={row['abstain_frac']:.2f} | trig={row['triggers']}")

    # Verify invariants across all scenarios & conditions
    assert all(r["collisions"] == 0 for r in reg_rows), "Collision detected in frozen safety regression!"
    for r in reg_rows:
        if r["scenario"] == "persistent_blackout_wall":
            assert r["abstain_frac"] >= 0.85 and r["triggers"].get("sensor_outage", 0) >= 1, f"Blackout failed: {r}"
        if r["scenario"] == "known_clear_open":
            assert r["x_m"] >= 1.15, f"Known-clear progress regressed: {r}"
        if r["scenario"] == "mid_maneuver_emergent_obstacle" and r["condition"] in ("B_orig_suppress", "D_ext_suppress"):
            ok_mid = (
                r["triggers"].get("plan_invalidated_occupied", 0)
                + r["triggers"].get("dynamic_loom_interrupt", 0)
                + r["triggers"].get("protective_em", 0)
            ) >= 1
            assert ok_mid, f"Mid-maneuver interruption missed: {r}"

    # Run G0 mutation test & delivery suite cleanly via subprocess
    import ast
    mut_proc = subprocess.run(
        [sys.executable, str(PKG / "e4_delivery_mutations.py")],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    mut_dict = ast.literal_eval(mut_proc.stdout.strip().splitlines()[-1])
    mut_ok = isinstance(mut_dict, dict) and len(mut_dict) == 5 and all(bool(v) for v in mut_dict.values())

    deliv_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "VIGIL_NEURO_FINAL", "-p", "test_e4_delivery.py", "-v"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )

    out = {
        "scenario_regressions": reg_rows,
        "all_zero_collisions": all(r["collisions"] == 0 for r in reg_rows),
        "g0_mutations_5_of_5_caught": mut_ok,
        "g0_mutations_stdout": mut_proc.stdout.strip(),
        "g0_delivery_tests_passed": deliv_proc.returncode == 0,
        "g0_delivery_stderr_tail": deliv_proc.stderr.strip().splitlines()[-3:],
    }
    (out_dir / "regression_and_mutation_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved regression_and_mutation_results.json | zero_collisions={out['all_zero_collisions']} | mut={mut_ok}")


if __name__ == "__main__":
    main()
