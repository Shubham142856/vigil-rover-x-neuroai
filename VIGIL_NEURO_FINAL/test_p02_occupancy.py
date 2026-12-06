"""Unit Tests for Experiment P0-2 Occupancy Mechanisms (Dedup, Local Clear, Eq. 7 Split)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_experiment_p02_occupancy import ExperimentalP02OccupancyMap, P02Config
from safety_arbitrator_v2 import IntegrityReport


def _fake_integrity(gy: float = 0.0) -> IntegrityReport:
    return IntegrityReport(
        camera_status="healthy",
        camera_healthy=True,
        delta_yaw_rad=0.0,
        imu_available=True,
        imu_duplicate=False,
        imu_gyro_z=0.0,
        imu_gyro_y=gy,
        heading_uncertainty_delta_rad=0.0,
        probing_exhausted=False,
    )


def _obs(t: float) -> dict:
    return {
        "time_s": t,
        "capture_s": t,
        "rgb": np.zeros((96, 128, 3), dtype=np.uint8),
        "whisker_left": False,
        "whisker_right": False,
        "encoder_speed_m_s": 0.0,
    }


class TestP02OccupancyMechanisms(unittest.TestCase):
    def test_factor_a_deduplicates_multi_column_hits_per_frame(self):
        # 10 adjacent pixel columns hitting the exact same world cell (0.50, 0.00)
        det = {
            "hit_cols": np.arange(55, 65, dtype=np.int32),
            "points_xy": np.tile(np.array([[0.50, 0.00]]), (10, 1)),
            "hit_depth_m": np.full(10, 0.50, dtype=np.float64),
            "clipped_cols": np.zeros(0, dtype=np.int32),
            "free_cols": np.zeros(0, dtype=np.int32),
        }
        m_raw = ExperimentalP02OccupancyMap(p02_cfg=P02Config("raw", dedup_hits=False))
        m_dedup = ExperimentalP02OccupancyMap(p02_cfg=P02Config("dedup", dedup_hits=True))
        bs = {"yaw_est_rad": 0.0, "heading_uncertainty_rad": 0.02}
        ir = _fake_integrity()

        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det):
            m_raw.update(_obs(0.10), "brake", bs, ir, compute_metrics=False)
            m_dedup.update(_obs(0.10), "brake", bs, ir, compute_metrics=False)

        ix, iy, _ = m_dedup._to_idx(np.array([0.50]), np.array([0.00]))
        # Raw np.add.at saturates cell to clamp (+4.5); dedup applies max single-frame evidence (+1.8) once
        self.assertAlmostEqual(float(m_raw.log_odds[ix[0], iy[0]]), 4.5, places=4)
        self.assertAlmostEqual(float(m_dedup.log_odds[ix[0], iy[0]]), 1.8, places=4)
        self.assertEqual(m_dedup.frame_hit_writes_raw, 20)
        self.assertLessEqual(m_dedup.frame_hit_writes_dedup, 2)

    def test_factor_b_removes_global_clip_cutout_while_keeping_local_margin(self):
        # Left side heavily clipped (40 cols 0..39); right corridor clear (cols 70..115)
        det = {
            "hit_cols": np.zeros(0, dtype=np.int32),
            "points_xy": np.zeros((0, 2), dtype=np.float64),
            "hit_depth_m": np.zeros(0, dtype=np.float64),
            "clipped_cols": np.arange(0, 40, dtype=np.int32),
            "free_cols": np.arange(70, 115, dtype=np.int32),
        }
        m_global_cut = ExperimentalP02OccupancyMap(p02_cfg=P02Config("cut", local_angular_clear=False))
        m_local = ExperimentalP02OccupancyMap(p02_cfg=P02Config("local", local_angular_clear=True))
        bs = {"yaw_est_rad": 0.0, "heading_uncertainty_rad": 0.02}
        ir = _fake_integrity()

        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det):
            for t in (0.10, 0.20):
                m_global_cut.update(_obs(t), "brake", bs, ir, compute_metrics=False)
                m_local.update(_obs(t), "brake", bs, ir, compute_metrics=False)

        # Free rays right side beyond rover chassis (x > 0.30m) clear after 2 frames in m_local, frozen in m_global_cut
        fwd_cut = (m_global_cut.grid_x > 0.30) & (m_global_cut.cell_states(0.20) == 1)
        fwd_loc = (m_local.grid_x > 0.30) & (m_local.cell_states(0.20) == 1)
        self.assertEqual(int(np.sum(fwd_cut)), 0)
        self.assertGreater(int(np.sum(fwd_loc)), 5)
        self.assertEqual(m_local.frame_global_cutouts_avoided, 2)

    def test_factor_d_static_vs_dynamic_split_preserves_wall_clears_transient(self):
        cfg = P02Config("split", dedup_hits=True, local_angular_clear=True, split_static_dynamic=True)
        m = ExperimentalP02OccupancyMap(p02_cfg=cfg)
        bs = {"yaw_est_rad": 0.0, "heading_uncertainty_rad": 0.02}
        ir = _fake_integrity()

        # Cell A (0.50, -0.50) has static wall hit directly without prior empty observation
        # Cell B (0.50, 0.00) is first observed free across 3 frames (<= -0.90), then temporarily occupied by actor
        det_empty = {
            "hit_cols": np.array([105], dtype=np.int32),
            "points_xy": np.array([[0.50, -0.50]], dtype=np.float64),
            "hit_depth_m": np.array([0.50], dtype=np.float64),
            "clipped_cols": np.zeros(0, dtype=np.int32),
            "free_cols": np.arange(55, 75, dtype=np.int32),
        }
        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det_empty):
            for k in range(3):
                m.update(_obs(0.10 * (k + 1)), "brake", bs, ir, compute_metrics=False)

        # Actor temporarily crosses center (0.50, 0.00)
        det_actor = {
            "hit_cols": np.array([64], dtype=np.int32),
            "points_xy": np.array([[0.50, 0.00]], dtype=np.float64),
            "hit_depth_m": np.array([0.50], dtype=np.float64),
            "clipped_cols": np.zeros(0, dtype=np.int32),
            "free_cols": np.zeros(0, dtype=np.int32),
        }
        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det_actor):
            m.update(_obs(0.40), "brake", bs, ir, compute_metrics=False)

        st_now = m.cell_states(0.40)
        ixa, iya, _ = m._to_idx(np.array([0.50]), np.array([-0.50]))
        ixb, iyb, _ = m._to_idx(np.array([0.50]), np.array([0.00]))
        self.assertEqual(int(st_now[ixa[0], iya[0]]), 2)  # Static wall occupied
        self.assertEqual(int(st_now[ixb[0], iyb[0]]), 2)  # Dynamic actor occupied while present

        # Advance 1.1s without re-seeing either cell (outside FOV): dynamic corridor expires; static wall persists!
        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value={
            "hit_cols": np.zeros(0, dtype=np.int32),
            "points_xy": np.zeros((0, 2), dtype=np.float64),
            "hit_depth_m": np.zeros(0, dtype=np.float64),
            "clipped_cols": np.zeros(0, dtype=np.int32),
            "free_cols": np.zeros(0, dtype=np.int32),
        }):
            for k in range(22):
                m.update({"time_s": 0.45 + 0.05 * k, "capture_s": 0.40, "rgb": np.zeros((96, 128, 3), dtype=np.uint8), "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.0}, "brake", bs, ir, compute_metrics=False)

        st_later = m.cell_states(1.50)
        self.assertEqual(int(st_later[ixa[0], iya[0]]), 2)     # Static wall STILL preserved
        self.assertNotEqual(int(st_later[ixb[0], iyb[0]]), 2)  # Dynamic actor cleared cleanly

    def test_bayes_split_preserves_prior_and_out_of_fov_safety(self):
        from e4_experiment_p02_occupancy import P02_ARMS

        cfg = next(c for c in P02_ARMS if c.name == "P0_2_BayesSplit")
        m = ExperimentalP02OccupancyMap(p02_cfg=cfg)
        bs = {"yaw_est_rad": 0.0, "heading_uncertainty_rad": 0.02}
        ir = _fake_integrity()

        # 5 clean frames confirm empty corridor at (0.60, 0.00) -> known_free_floor = True with strong negative log-odds
        det_empty = {
            "hit_cols": np.zeros(0, dtype=np.int32),
            "points_xy": np.zeros((0, 2), dtype=np.float64),
            "hit_depth_m": np.zeros(0, dtype=np.float64),
            "clipped_cols": np.zeros(0, dtype=np.int32),
            "free_cols": np.arange(55, 75, dtype=np.int32),
        }
        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det_empty):
            for k in range(5):
                m.update(_obs(0.10 * (k + 1)), "brake", bs, ir, compute_metrics=False)

        ix, iy, _ = m._to_idx(np.array([0.60]), np.array([0.00]))
        self.assertTrue(bool(m.known_free_floor[ix[0], iy[0]]))
        lo_empty = float(m.log_odds[ix[0], iy[0]])
        self.assertLess(lo_empty, -2.2)

        # Single stray weak (+1.1) false pixel does NOT override strong negative floor prior!
        det_noise = {
            "hit_cols": np.array([64], dtype=np.int32),
            "points_xy": np.array([[0.60, 0.00]], dtype=np.float64),
            "hit_depth_m": np.array([1.10], dtype=np.float64),
            "clipped_cols": np.zeros(0, dtype=np.int32),
            "free_cols": np.zeros(0, dtype=np.int32),
        }
        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det_noise):
            m.update(_obs(0.40), "brake", bs, ir, compute_metrics=False)
        self.assertNotEqual(int(m.cell_states(0.40)[ix[0], iy[0]]), 2)

        # Sustained strong multi-column crossing actor (+3.5 capped) DOES mark cell occupied & flags dynamic
        det_actor = {
            "hit_cols": np.array([63, 64, 65], dtype=np.int32),
            "points_xy": np.tile(np.array([[0.60, 0.00]]), (3, 1)),
            "hit_depth_m": np.full(3, 0.60, dtype=np.float64),
            "clipped_cols": np.zeros(0, dtype=np.int32),
            "free_cols": np.zeros(0, dtype=np.int32),
        }
        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det_actor):
            m.update(_obs(0.50), "brake", bs, ir, compute_metrics=False)
        self.assertEqual(int(m.cell_states(0.50)[ix[0], iy[0]]), 2)
        self.assertTrue(bool(m.dynamic_flagged[ix[0], iy[0]]))

        # Stepping 1.5s without seeing it (out-of-FOV): still preserved conservatively (no blind expiry!)
        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value={
            "hit_cols": np.zeros(0, dtype=np.int32),
            "points_xy": np.zeros((0, 2), dtype=np.float64),
            "hit_depth_m": np.zeros(0, dtype=np.float64),
            "clipped_cols": np.zeros(0, dtype=np.int32),
            "free_cols": np.zeros(0, dtype=np.int32),
        }):
            for k in range(30):
                m.update({"time_s": 0.55 + 0.05 * k, "capture_s": 0.50, "rgb": np.zeros((96, 128, 3), dtype=np.uint8), "whisker_left": False, "whisker_right": False, "encoder_speed_m_s": 0.0}, "brake", bs, ir, compute_metrics=False)
        self.assertEqual(int(m.cell_states(2.00)[ix[0], iy[0]]), 2)

        # Clean unobstructed free sightlines erase the flagged dynamic corridor rapidly (~2 frames @ 2.2x clear)
        with patch("e4_experiment_p02_occupancy._ORIG_DETECT", return_value=det_empty):
            m.update(_obs(2.10), "brake", bs, ir, compute_metrics=False)
            m.update(_obs(2.20), "brake", bs, ir, compute_metrics=False)
        self.assertNotEqual(int(m.cell_states(2.20)[ix[0], iy[0]]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
