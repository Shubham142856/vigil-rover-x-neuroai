import math
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, r"D:\rover\VIGIL_NEURO_FINAL")
from e4_bio_crossing_worlds import build_bio_crossing_benchmark_splits, build_crossing_env
from e4_g41_planner import ExperimentalG41Planner
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
)


def run_one(args):
    s, arm = args
    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    pl = ExperimentalG41Planner(arm=arm)
    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    goal = False
    fc = None
    tt = 0
    with build_crossing_env(s) as sim:
        for t in range(s["horizon"]):
            obs = sim.observe()
            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            if ir.camera_healthy and cap is not None and cap != last_cap:
                vo = vis.step(obs["rgb"], 0.1, ir.imu_gyro_z, ir.imu_gyro_y)
                last_cap = cap
            bs = sb2.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)
            occ.update(obs, prev, bs, ir, compute_metrics=False)
            ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if ir.camera_healthy else {
                "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0
            }
            act, _ = pl.step(obs, occ, bs, ir, vo, tuple(s["goal_xy"]), prev_action=prev, ipm_out=ipm)
            sim.step(act)
            ev = sim.evaluator()
            prev = act
            tt = t + 1
            if fc is None and ev["body_contact_events"] > 0:
                fc = t
            if math.hypot(s["goal_xy"][0] - ev["x_m"], s["goal_xy"][1] - ev["y_m"]) <= s["goal_tol_m"] and ev["body_contact_events"] == 0:
                goal = True
                break
    return f"arm={arm} {s['name']:44s} goal={str(goal):5s} col={ev['body_contact_events']} fc={str(fc):4s} t={tt} x={ev['x_m']:.2f}"


if __name__ == "__main__":
    sp = build_bio_crossing_benchmark_splits()
    jobs = [(s, "A") for s in sp["controls"]] + [(s, "D") for s in sp["controls"]]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for line in pool.map(run_one, jobs):
            print(line)
