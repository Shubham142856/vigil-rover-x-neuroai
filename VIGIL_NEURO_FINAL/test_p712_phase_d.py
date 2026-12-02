"""Targeted regression tests for Phase D spatial T4/T5 channels and probabilistic dynamic tracker."""
import unittest

import numpy as np

from blindspot_dataset import ORACLE_KEYS
from p712_phase_d_belief import DYN_TRACK_DIM, SPATIAL_BIO_DIM, ProbabilisticDynamicTracker, dev_confirm_d_manifest
from safety_arbitrator_v2 import IntegrityReport
from sensor_occupancy_map import SensorLocalOccupancyMap
from t4_t5_vision import DualPathwayT4T5Vision


class P712PhaseDTests(unittest.TestCase):
    def test_spatial_t4t5_emits_left_right_polarity_without_oracle(self):
        vis = DualPathwayT4T5Vision()
        # Blank frame followed by a high-contrast vertical stripe moving right across center
        f1 = np.full((96, 128, 3), 120, dtype=np.uint8)
        f2 = f1.copy()
        f3 = f1.copy()
        f1[30:70, 86:98] = 20
        f2[30:70, 90:102] = 20
        f3[30:70, 94:106] = 20  # Moved rightward inside right visual sector (84..127)
        _ = vis.step(f1, 0.1, 0.0, 0.0)
        _ = vis.step(f2, 0.1, 0.0, 0.0)
        out = vis.step(f3, 0.1, 0.0, 0.0)
        self.assertIn("spatial_bio_13", out)
        sp = np.asarray(out["spatial_bio_13"], dtype=np.float32)
        self.assertEqual(sp.shape, (SPATIAL_BIO_DIM,))
        # Right sector energy [5] should dominate left sector energy [3]
        self.assertGreater(float(sp[5]), float(sp[3]))
        self.assertGreater(float(sp[2]), 0.0)

    def test_dynamic_tracker_grows_uncertainty_during_outage_and_rejects_oracle(self):
        trk = ProbabilisticDynamicTracker()
        occ = SensorLocalOccupancyMap()
        rep_ok = IntegrityReport("healthy", True, 0.0, True, False, 0.0, 0.0, 0.01, False)
        rep_bad = IntegrityReport("frozen", False, 0.0, True, False, 0.0, 0.0, 0.05, False)
        obs = {
            "time_s": 0.1, "capture_s": 0.1, "rgb": np.zeros((96, 128, 3), dtype=np.uint8),
            "whisker_left": False, "whisker_right": False,
        }
        # Inject synthetic track and step across healthy vs outage ticks
        from p712_phase_d_belief import DynamicTrack
        trk.tracks.append(DynamicTrack(x=0.8, y=0.0, vx=0.0, vy=-0.5, var_pos=0.02, age_s=0.0, hits=2, last_cap_s=0.1))
        v1 = trk.step(obs, occ, rep_ok, dt=0.1)
        obs2 = dict(obs, time_s=0.3, capture_s=0.3)
        v2 = trk.step(obs2, occ, rep_bad, dt=0.2)
        self.assertEqual(v1.shape, (DYN_TRACK_DIM,))
        # Uncertainty (slot 5) and age (slot 6) must strictly increase when camera is unhealthy
        self.assertGreater(float(v2[5]), float(v1[5]))
        self.assertGreater(float(v2[6]), float(v1[6]))
        self.assertEqual(float(v2[15]), 0.0)

        oracle_key = next(iter(ORACLE_KEYS))
        with self.assertRaises(AssertionError):
            trk.step(dict(obs, **{oracle_key: 1.0}), occ, rep_ok, dt=0.05)

    def test_dev_confirm_d_manifest_strictly_disjoint_and_sealed_final(self):
        rows = dev_confirm_d_manifest()
        seeds = {int(r["seed"]) for r in rows}
        self.assertEqual(len(rows), 64)
        sealed = set(range(871072, 871096))
        self.assertEqual(seeds & sealed, set())
        self.assertEqual(seeds & set(range(880000, 882060)), set())


if __name__ == "__main__":
    unittest.main()
