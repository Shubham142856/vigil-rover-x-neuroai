"""Unit Tests for Shared Physical + Biological Predictive Belief Interface (Eqs. 1-6)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from predictive_belief_interface import PredictiveTrackerConfig, SharedPredictiveBeliefEngine
from safety_arbitrator_v2 import IntegrityReport


def _healthy_ir(gz: float = 0.0, gy: float = 0.0) -> IntegrityReport:
    return IntegrityReport(
        camera_status="healthy",
        camera_healthy=True,
        delta_yaw_rad=gz * 0.05,
        imu_available=True,
        imu_duplicate=False,
        imu_gyro_z=gz,
        imu_gyro_y=gy,
        heading_uncertainty_delta_rad=0.0,
        probing_exhausted=False,
    )


class TestSharedPredictiveBeliefInterface(unittest.TestCase):
    def test_oracle_keys_rejected_strictly(self):
        eng = SharedPredictiveBeliefEngine()
        obs_bad = {"time_s": 0.1, "capture_s": 0.1, "rgb": np.zeros((96, 128, 3), dtype=np.uint8), "x_m": 0.0}
        with self.assertRaises(AssertionError):
            eng.step(obs_bad, "brake", {"yaw_est_rad": 0.0, "heading_uncertainty_rad": 0.02}, _healthy_ir())

    def test_moving_crossing_track_increases_forward_risk_over_brake(self):
        # Crossing target on collision course: y = -0.35 moving +y at 0.45 m/s across x = 0.55
        det_seq = [
            {
                "hit_cols": np.array([75], dtype=np.int32),
                "points_xy": np.array([[0.55, -0.35 + 0.05 * k]], dtype=np.float64),
                "hit_depth_m": np.array([0.55], dtype=np.float64),
                "clipped_cols": np.zeros(0, dtype=np.int32),
                "free_cols": np.arange(10, 60, dtype=np.int32),
            }
            for k in range(5)
        ]

        results = {}
        for mode in ("conventional_kalman", "bio_motion_conditioned"):
            eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode=mode))
            for k, det in enumerate(det_seq):
                obs = {
                    "time_s": 0.10 * (k + 1),
                    "capture_s": 0.10 * (k + 1),
                    "rgb": np.full((96, 128, 3), 120, dtype=np.uint8),
                    "whisker_left": False,
                    "whisker_right": False,
                    "encoder_speed_m_s": 0.0,
                }
                with patch("p712_phase_d_belief.detect_column_ground_points", return_value=det), patch(
                    "e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det
                ):
                    eng.step(obs, "brake", {"yaw_est_rad": 0.0, "heading_uncertainty_rad": 0.02}, _healthy_ir())

            r_fwd = eng.predict_spacetime_risk(("forward",) * 20, now=0.50)
            r_brk = eng.predict_spacetime_risk(("brake",) * 20, now=0.50)
            bel = eng.belief_channels(0.50)
            self.assertEqual(set(bel.keys()), {"p_s", "p_d", "u", "a"})
            self.assertGreater(float(np.max(bel["p_d"])), 0.1)
            self.assertGreater(r_fwd["r_dyn_spacetime"], r_brk["r_dyn_spacetime"])
            results[mode] = (r_fwd, r_brk)

        self.assertGreater(results["bio_motion_conditioned"][0]["r_dyn_spacetime"], 0.25)

    def test_bio_conditioning_damps_static_corner_jitter_without_visual_motion(self):
        # Stationary wall corner with +/-1.5 cm depth jitter and zero external T4/T5 motion:
        eng_conv = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode="conventional_kalman"))
        eng_bio = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode="bio_motion_conditioned"))
        # Constant static RGB floor/wall image (zero residual motion across frames)
        rgb = np.full((96, 128, 3), 90, dtype=np.uint8)
        bs = {"yaw_est_rad": 0.0, "heading_uncertainty_rad": 0.02}
        ir = _healthy_ir()
        for k in range(4):
            jitter_y = 0.015 if (k % 2 == 0) else -0.015
            det = {
                "hit_cols": np.array([64], dtype=np.int32),
                "points_xy": np.array([[0.70, 0.28 + jitter_y]], dtype=np.float64),
                "hit_depth_m": np.array([0.70], dtype=np.float64),
                "clipped_cols": np.zeros(0, dtype=np.int32),
                "free_cols": np.zeros(0, dtype=np.int32),
            }
            obs = {"time_s": 0.10 * (k + 1), "capture_s": 0.10 * (k + 1), "rgb": rgb, "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.0}
            with patch("p712_phase_d_belief.detect_column_ground_points", return_value=det), patch(
                "e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det
            ):
                out_c = eng_conv.step(obs, "brake", bs, ir)
                out_b = eng_bio.step(obs, "brake", bs, ir)

        self.assertLessEqual(out_b["dyn_weights"][0], out_c["dyn_weights"][0])

    def test_clean_rollout_helpers_ablation_and_mirror_symmetry(self):
        from e4_clean_rollout_collector import apply_predictive_dir_ablation, mirror_predictive_features
        from predictive_belief_interface import PRED_CAND_DIM, PRED_STATE_DIM

        rng = np.random.default_rng(7)
        s = rng.normal(size=(4, PRED_STATE_DIM)).astype(np.float32)
        c = rng.normal(size=(4, PRED_CAND_DIM)).astype(np.float32)
        abl = apply_predictive_dir_ablation(s)
        # Signed velocity components rel_vx/rel_vy inside tk16 MUST be zeroed under directional ablation
        self.assertTrue(np.all(abl[:, 155 + 3] == 0.0))
        self.assertTrue(np.all(abl[:, 155 + 4] == 0.0))
        # Double reflection recovers exact input features
        sm1, cm1 = mirror_predictive_features(s, c)
        sm2, cm2 = mirror_predictive_features(sm1, cm1)
        self.assertTrue(np.allclose(sm2, s, atol=1e-6))
        self.assertTrue(np.allclose(cm2, c, atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
