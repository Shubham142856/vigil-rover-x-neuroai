"""Unit tests for Gate 4-8 controlled MaleCNS cycle helpers, calibration, lesions, and safety guards."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_controlled_cns_cycle import PortablePredictiveMLP, PredictiveCrossingExecutive, train_predictive_mlp
from malecns_batch_learn import (
    DEFAULT_CACHE_DIR,
    MaleCNSRateBackend,
    _brier_score,
    _ece_score,
    _fit_platt_calibrator,
    train_malecns_batches,
)
from malecns_interface import mirror_crossing_batch
from predictive_belief_interface import PredictiveTrackerConfig, SharedPredictiveBeliefEngine
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from spatial_belief_v2 import FactorizedSpatialBelief
from e4_bio_crossing_features import MotionHistoryBuffer


def _make_dummy_dataset(path: Path, n_tr: int = 32, n_va: int = 16, s_dim: int = 171, c_dim: int = 18) -> None:
    rng = np.random.default_rng(123)
    tr_s = rng.normal(0.0, 0.5, size=(n_tr, s_dim)).astype(np.float32)
    tr_c = rng.normal(0.0, 0.5, size=(n_tr, c_dim)).astype(np.float32)
    # Construct correlated binary risk signal on feature 15 (spacetime dynamic risk slot)
    risk_p = 1.0 / (1.0 + np.exp(-2.5 * tr_c[:, 15]))
    tr_r = (rng.uniform(size=n_tr) < risk_p).astype(np.float32)
    tr_y = np.stack([tr_r, 0.4 * (1.0 - tr_r), 0.3 - tr_r], axis=1).astype(np.float32)

    va_s = rng.normal(0.0, 0.5, size=(n_va, s_dim)).astype(np.float32)
    va_c = rng.normal(0.0, 0.5, size=(n_va, c_dim)).astype(np.float32)
    vp = 1.0 / (1.0 + np.exp(-2.5 * va_c[:, 15]))
    va_r = (rng.uniform(size=n_va) < vp).astype(np.float32)
    va_y = np.stack([va_r, 0.4 * (1.0 - va_r), 0.3 - va_r], axis=1).astype(np.float32)

    np.savez_compressed(
        path,
        train_S_Full_T4T5=tr_s,
        train_S_Conv_Motion=tr_s,
        train_S_Dir_Ablated=tr_s,
        train_C=tr_c,
        train_C_conv=tr_c,
        train_Y=tr_y,
        val_S_Full_T4T5=va_s,
        val_S_Conv_Motion=va_s,
        val_S_Dir_Ablated=va_s,
        val_C=va_c,
        val_C_conv=va_c,
        val_Y=va_y,
    )


class TestControlledCNSCycle(unittest.TestCase):
    def test_mirror_crossing_batch_involution(self) -> None:
        rng = np.random.default_rng(7)
        s171 = rng.normal(size=(6, 171)).astype(np.float32)
        c18 = rng.normal(size=(6, 18)).astype(np.float32)
        s_m, c_m = mirror_crossing_batch(s171, c18)
        s_m2, c_m2 = mirror_crossing_batch(s_m, c_m)
        np.testing.assert_allclose(s_m2, s171, atol=1e-6)
        np.testing.assert_allclose(c_m2, c18, atol=1e-6)
        # Signed lateral tracker velocity slots (155+4, 155+11) must flip sign cleanly
        np.testing.assert_allclose(s_m[:, 159], -s171[:, 159], atol=1e-6)
        np.testing.assert_allclose(s_m[:, 166], -s171[:, 166], atol=1e-6)

    def test_calibration_helpers_and_platt_fit(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1], dtype=np.float32)
        logits = np.array([-2.0, -1.5, -1.0, 1.5, 2.0, 1.2, -0.5, 0.8, -1.2, 2.2], dtype=np.float32)
        a, b = _fit_platt_calibrator(logits, y)
        self.assertGreater(a, 0.1)
        p = 1.0 / (1.0 + np.exp(-(a * logits + b)))
        self.assertLess(_brier_score(y, p), 0.15)
        self.assertLess(_ece_score(y, p), 0.25)

    def test_freeze_gains_and_acute_ablation_restoration(self) -> None:
        cache_ready = (DEFAULT_CACHE_DIR / "mode3_realtime_sub.npz").exists()
        if not cache_ready:
            self.skipTest("MaleCNS cache not built")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds_p = td_p / "dummy.npz"
            _make_dummy_dataset(ds_p)
            out_dir = td_p / "cns_frozen"

            res = train_malecns_batches(
                subgraph_name="mode3_realtime_sub",
                cache_dir=DEFAULT_CACHE_DIR,
                dataset_npz=ds_p,
                out_dir=out_dir,
                device="cpu",
                batch_size=16,
                epochs=2,
                bptt_steps=2,
                mirror_aug=True,
                freeze_gains=True,
            )
            self.assertEqual(res["state_dim"], 171)
            self.assertEqual(res["cand_dim"], 18)
            self.assertTrue(res["freeze_gains"])
            # Frozen theta guarantees g_ij remains identically 1.0
            self.assertAlmostEqual(res["g_ij_min"], 1.0, places=4)
            self.assertAlmostEqual(res["g_ij_max"], 1.0, places=4)

            backend = MaleCNSRateBackend(
                subgraph_name="mode3_realtime_sub",
                cache_dir=DEFAULT_CACHE_DIR,
                weights_npz=out_dir / "malecns_gains.npz",
                bptt_steps=2,
                device="cpu",
            )
            s = np.ones(171, dtype=np.float32) * 0.25
            c = np.ones((4, 18), dtype=np.float32) * 0.15
            out_base = backend.score_candidates(s, c)
            self.assertIn("p_risk_cal", out_base)

            # Acute circuit lesion then restoration must recover identical numerical logits
            backend.set_ablation("lc4_lplc2_looming")
            out_les = backend.score_candidates(s, c)
            self.assertGreater(float(np.max(np.abs(out_les["logit_risk"] - out_base["logit_risk"]))), 1e-4)
            backend.set_ablation(None)
            out_rest = backend.score_candidates(s, c)
            np.testing.assert_allclose(out_rest["logit_risk"], out_base["logit_risk"], atol=1e-6)

    def test_stage0_whisker_overrides_learned_head(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ds_p = td_p / "dummy.npz"
            _make_dummy_dataset(ds_p)
            mlp_dir = td_p / "mlp"
            train_predictive_mlp("Bio_Full_MLP", ds_p, "Full_T4T5", "C", mlp_dir, epochs=2, batch_size=16)

            exec_ctl = PredictiveCrossingExecutive("Bio_Full_MLP", ckpt_path=mlp_dir / "mlp_weights.npz")
            eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig("bio_motion_conditioned"))
            sb = FactorizedSpatialBelief(max_age_s=0.6)
            mon = ObservationIntegrityMonitor()
            hist = MotionHistoryBuffer()
            obs = {
                "rgb": np.zeros((96, 128, 3), dtype=np.uint8),
                "time_s": 0.1,
                "capture_s": 0.1,
                "imu_gyro_z": 0.0,
                "imu_gyro_y": 0.0,
                "encoder_speed_m_s": 0.1,
                "camera_frozen": False,
                "whisker_left": True,
                "whisker_right": False,
                "obstacle_center": 0.0,
                "friction_mu": 0.6,
            }
            ir = mon.step(obs, imu_enabled=True)
            bs = sb.update(obs, delta_yaw_rad=0.0, heading_unc_delta_rad=0.01, action_cmd="forward")
            eo = eng.step(obs, "forward", bs, ir, dt=0.05)
            ipm = {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            act, why, _ = exec_ctl.step(obs, eng, eo, bs, ir, hist, ipm, (1.5, 0.0))
            self.assertEqual(act, "brake")
            self.assertEqual(why, "stage0_whisker")


if __name__ == "__main__":
    unittest.main()
