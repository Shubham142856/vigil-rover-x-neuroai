"""Unit and closed-loop verification tests for P7.10 sensor-only occupancy mapping and lattice navigation."""
from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np

from blindspot_dataset import ORACLE_KEYS
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p700_threat_loop_trial import chicane_layout
from p710_audit_observability import GRAY_DARK, RED, _build_custom_chicane, detect_column_ground_points
from p710_generalization_eval import UNSEEN_CHICANES, _unseen_world_factory
from p710_matched_eval import run_matched_episode
from safety_arbitrator_v2 import IntegrityReport, ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief


class TestTask2Observability(unittest.TestCase):
    def test_red_and_dark_gray_front_edge_accuracy(self) -> None:
        for name, color in (("red", RED), ("gray", GRAY_DARK)):
            with _build_custom_chicane([0.40, +0.03, 0.04], [0.72, -0.09, 0.045], color, seed=105) as sim:
                obs = sim.observe()
                det = detect_column_ground_points(obs)
                pts = det["points_xy"]
                self.assertGreater(len(pts), 10, msg=f"No ground points detected for {name}")
                b1_pts = pts[np.abs(pts[:, 0] - 0.40) < 0.09]
                self.assertGreater(len(b1_pts), 5, msg=f"Barrier 1 missing for {name}")
                front_err = abs(float(np.median(b1_pts[:, 0])) - (0.40 - 0.025))
                self.assertLess(front_err, 0.025, msg=f"{name} range error {front_err:.4f}m too high")

    def test_bottom_row_red_obstacle_prevents_false_free_clearing(self) -> None:
        rgb = np.full((96, 128, 3), 180, dtype=np.uint8)
        rgb[50:96, 54:74] = [210, 30, 20]  # red obstacle clipped against bottom rows
        obs = {"rgb": rgb}
        det = detect_column_ground_points(obs)
        for u in range(56, 72):
            self.assertIn(u, det["clipped_cols"])
            self.assertNotIn(u, det["free_cols"])


class TestTask3SensorOccupancyMap(unittest.TestCase):
    def test_batch_vs_scalar_parity_and_hold_brake_zero_infogain(self) -> None:
        occ = SensorLocalOccupancyMap()
        with _build_custom_chicane([0.42, 0.0, 0.04], [0.75, -0.10, 0.04], RED, seed=11) as sim:
            obs = sim.observe()
            self.assertTrue(ORACLE_KEYS.isdisjoint(obs))
            rep = ObservationIntegrityMonitor().step(obs, imu_enabled=True)
            bel = FactorizedSpatialBelief().update(obs)
            metrics = occ.update(obs, "brake", bel, rep, compute_metrics=True)
            self.assertGreater(metrics["free_cells"], 5)
            self.assertGreater(metrics["occupied_cells"], 3)
            self.assertGreater(metrics["unknown_cells"], 100)

            lat = build_maneuver_lattice(0.0)[:15]
            batch = occ.evaluate_batch(lat, now=obs["time_s"])
            for name, seq, res_b in batch:
                res_s = occ.evaluate_sequence(seq, append_brake_tail=(seq[0] != "brake"), now=obs["time_s"])
                self.assertEqual(res_b["safe"], res_s["safe"], msg=name)
                self.assertEqual(res_b["occupied_hits"], res_s["occupied_hits"], msg=name)
                self.assertEqual(res_b["rollout_samples"], res_s["rollout_samples"], msg=name)
                self.assertEqual(res_b["info_gain_cells"], res_s["info_gain_cells"], msg=name)

            brake_res = occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=obs["time_s"])[0][2]
            self.assertEqual(brake_res["info_gain_cells"], 0)

    def test_stationary_occupied_persistence_past_3s_and_tactile_injection(self) -> None:
        occ = SensorLocalOccupancyMap()
        rgb = np.full((96, 128, 3), 170, dtype=np.uint8)
        obs_tact = {
            "time_s": 0.05,
            "capture_s": 0.05,
            "frame_valid": True,
            "frame_age_s": 0.0,
            "rgb": rgb,
            "whisker_left": True,
            "whisker_right": False,
            "encoder_speed_m_s": 0.0,
            "imu_gyro_z": 0.0,
            "imu_gyro_y": 0.0,
        }
        rep = ObservationIntegrityMonitor().step(obs_tact, imu_enabled=True)
        bel = {"yaw_est_rad": 0.0, "heading_uncertainty_rad": 0.02, "task_uncertainty": 0.2, "dynamic_uncertainty": [0.0]}
        occ.update(obs_tact, "forward", bel, rep, compute_metrics=False)
        # Verify occupied cell persists at 3.5s (> 2.5s free-ray age window) so standing stopped does not forget walls
        states = occ.cell_states(now=3.5)
        self.assertGreater(int(np.sum(states == 2)), 0)

    def test_odd_5x7_footprint_catches_single_centerline_post(self) -> None:
        occ = SensorLocalOccupancyMap()
        # Verify y=0 center line is present in odd 5x7 rollout samples
        self.assertTrue(np.any(np.abs(occ._roll_fp_y) < 1e-9))
        ix, iy, ok = occ._to_idx(np.array([0.28]), np.array([0.0]))
        self.assertTrue(ok[0])
        occ.log_odds[ix[0], iy[0]] = 3.5
        occ.last_obs_s[ix[0], iy[0]] = 0.0
        res = occ.evaluate_batch([("fwd_12", ("forward",) * 12)], now=0.1)[0][2]
        self.assertFalse(res["safe"])


class TestTask4To6PlannerPersistenceAndSafety(unittest.TestCase):
    def _rep(self, healthy: bool = True) -> IntegrityReport:
        mon = ObservationIntegrityMonitor(max_freeze_probes=0)
        rgb = np.full((96, 128, 3), 170, dtype=np.uint8)
        obs = {
            "time_s": 1.5,
            "capture_s": 1.5 if healthy else 0.0,
            "frame_valid": healthy,
            "frame_age_s": 0.0 if healthy else 1.5,
            "rgb": rgb,
            "imu_gyro_z": 0.0,
            "imu_gyro_y": 0.0,
        }
        return mon.step(obs, imu_enabled=True)

    def test_tactile_bilateral_outage_and_dynamic_occupied_interruption(self) -> None:
        occ = SensorLocalOccupancyMap()
        planner = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
        bel = FactorizedSpatialBelief().snapshot(0.0)
        vis_ok = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        rgb = np.full((96, 128, 3), 170, dtype=np.uint8)
        obs = {"time_s": 0.1, "capture_s": 0.1, "rgb": rgb, "whisker_left": True, "whisker_right": True, "encoder_speed_m_s": 0.0}
        act, rsn = planner.step(obs, occ, bel, self._rep(True), vis_ok)
        self.assertEqual(act, "brake")
        self.assertIn("bilateral_tactile", rsn)

        # Outage triggers safe outage action / abstention
        obs_out = {"time_s": 0.2, "capture_s": 0.1, "rgb": rgb, "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.0}
        act_o, rsn_o = planner.step(obs_out, occ, bel, self._rep(False), vis_ok)
        self.assertIn("outage", rsn_o)

        # Plan persistence and occupied-path invalidation interruption
        planner.reset()
        occ.log_odds.fill(-1.5)
        occ.last_obs_s.fill(0.25)
        tr = {}
        act1, _ = planner.step({"time_s": 0.3, "capture_s": 0.3, "rgb": rgb, "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.0}, occ, bel, self._rep(True), vis_ok, trace_out=tr)
        self.assertTrue(tr.get("replanned"))
        self.assertGreater(len(planner.plan), 3)

        # Next step persists without replanning
        tr2 = {}
        act2, rsn2 = planner.step({"time_s": 0.35, "capture_s": 0.3, "rgb": rgb, "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.1}, occ, bel, self._rep(True), vis_ok, trace_out=tr2)
        self.assertFalse(tr2.get("replanned", True))
        self.assertIn("persist", rsn2)

        # Inject sudden obstacle right ahead -> immediate occupied-path invalidation replan
        ix, iy, _ = occ._to_idx(np.array([0.22]), np.array([0.0]))
        occ.log_odds[ix[0], iy[0]] = 4.0
        occ.last_obs_s[ix[0], iy[0]] = 0.40
        tr3 = {}
        planner.step({"time_s": 0.40, "capture_s": 0.40, "rgb": rgb, "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.15}, occ, bel, self._rep(True), vis_ok, trace_out=tr3)
        self.assertTrue(tr3.get("replanned"))
        self.assertEqual(tr3.get("replan_reason"), "plan_invalidated_occupied")

    def test_bio_raw_veto_vs_bio_terminal_scoring(self) -> None:
        occ = SensorLocalOccupancyMap()
        occ.log_odds.fill(-1.5)
        occ.last_obs_s.fill(0.1)
        bel = FactorizedSpatialBelief().snapshot(0.1)
        vis_ok = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        rgb = np.full((96, 128, 3), 170, dtype=np.uint8)
        obs = {"time_s": 0.1, "capture_s": 0.1, "rgb": rgb, "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.0}

        # Fake frozen-style over-conservative neural risk predictions for all moving actions
        m_high = {a: {"contact_prob": 0.0 if a == "brake" else 0.85, "progress": 0.0, "delta_u": 0.0, "delta_u_std": 0.0} for a in ("forward", "slow", "left", "right", "brake")}
        rep_ok = self._rep(True)
        p_veto = MotionLatticePlanner(LatticePlannerConfig(mode="bio_raw_veto"))
        act_v, _ = p_veto.step(obs, occ, bel, rep_ok, vis_ok, m4_preds=m_high, m8_preds=m_high)
        self.assertEqual(act_v, "brake")

        p_term = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))
        act_t, _ = p_term.step(obs, occ, bel, rep_ok, vis_ok, m4_preds=m_high, m8_preds=m_high)
        self.assertEqual(act_t, "forward")


class TestTask10ClosedLoopAndLatency(unittest.TestCase):
    def test_heldout_chicane_and_dark_gray_chicane_collision_free_completion(self) -> None:
        weights = Path("runs/p700-threat-loop/gpu/p700_weights.npz")
        lay3 = chicane_layout(3)
        r_red = run_matched_episode("chicane_slalom", "lattice_sensor_only", 77003, weights, "untouched", "unit", max_steps=80, layout=lay3)
        self.assertEqual(r_red["body_collisions"], 0)
        self.assertTrue(r_red["cleared_b1"])
        self.assertTrue(r_red["cleared_b2"])
        self.assertTrue(r_red["collision_free_goal_completion"])
        self.assertLess(r_red["ctrl_mean_ms"], 30.0)
        self.assertLess(r_red["ctrl_p95_ms"], 55.0)

        spec_gray = UNSEEN_CHICANES[0]
        lay_gray = {"index": "gray_chicane_left", "b1": spec_gray["barriers"][0], "b2": spec_gray["barriers"][1]}
        r_gray = run_matched_episode(
            "chicane_slalom", "lattice_sensor_only", 78100, weights, "untouched", "unit",
            max_steps=80, layout=lay_gray, world_factory=_unseen_world_factory(spec_gray),
        )
        self.assertEqual(r_gray["body_collisions"], 0)
        self.assertTrue(r_gray["cleared_b1"])
        self.assertTrue(r_gray["cleared_b2"])
        self.assertTrue(r_gray["collision_free_goal_completion"])

    def test_planner_step_compute_budget(self) -> None:
        occ = SensorLocalOccupancyMap()
        planner = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
        rgb = np.full((96, 128, 3), 170, dtype=np.uint8)
        obs = {
            "time_s": 0.1, "capture_s": 0.1, "frame_valid": True, "frame_age_s": 0.0,
            "rgb": rgb, "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.0,
            "imu_gyro_z": 0.0, "imu_gyro_y": 0.0,
        }
        rep = ObservationIntegrityMonitor().step(obs, imu_enabled=True)
        bel = FactorizedSpatialBelief().snapshot(0.1)
        vis_ok = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        # Warm three cycles so JIT/LRU/allocator settle, then measure 40 steady-state 20 Hz ticks (matching test_latency_budget.py)
        import gc
        mon = ObservationIntegrityMonitor()
        for w_idx in range(3):
            wt = 0.02 + 0.02 * w_idx
            obs["time_s"] = wt
            obs["capture_s"] = wt
            r_w = mon.step(obs, imu_enabled=True)
            b_w = FactorizedSpatialBelief().snapshot(wt)
            occ.update(obs, "brake", b_w, r_w, compute_metrics=False)
            planner.step(obs, occ, b_w, r_w, vis_ok)
        planner.reset()
        gc.collect()
        steady_ms = []
        for idx in range(40):
            t = 0.2 + 0.1 * idx
            obs["time_s"] = t
            obs["capture_s"] = t
            rep_step = mon.step(obs, imu_enabled=True)
            bel_step = FactorizedSpatialBelief().snapshot(t)
            t0 = time.perf_counter()
            occ.update(obs, "brake", bel_step, rep_step, compute_metrics=False)
            planner.step(obs, occ, bel_step, rep_step, vis_ok)
            steady_ms.append((time.perf_counter() - t0) * 1000.0)
        self.assertLess(float(np.mean(steady_ms)), 35.0)
        self.assertLess(float(np.percentile(steady_ms, 95)), 50.0)

        cold_ms = []
        for idx in range(40, 50):
            t = 0.2 + 0.1 * idx
            obs["time_s"] = t
            obs["capture_s"] = t
            rep_step = mon.step(obs, imu_enabled=True)
            bel_step = FactorizedSpatialBelief().snapshot(t)
            planner.reset()
            t0 = time.perf_counter()
            occ.update(obs, "brake", bel_step, rep_step, compute_metrics=False)
            planner.step(obs, occ, bel_step, rep_step, vis_ok)
            cold_ms.append((time.perf_counter() - t0) * 1000.0)
        self.assertLess(float(np.mean(cold_ms)), 100.0)


if __name__ == "__main__":
    unittest.main()
