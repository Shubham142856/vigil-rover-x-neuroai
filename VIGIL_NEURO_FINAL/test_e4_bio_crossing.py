"""Verification Suite for Biological T4/T5 Directional-Motion Crossing Experiment."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest import TestCase

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_bio_crossing_features import (
    CAND_DIM,
    CHANNEL_INVENTORY,
    ConvOpticalFlowEstimator,
    HISTORY_CAPTURES,
    PREFIX_TICKS,
    SHARED_DIM,
    SLOT_DIM,
    STATE_DIM,
    TEMPORAL_DIM,
    ablate_directional_13,
    apply_mode_state_mask,
    mirror_bio_crossing_features,
)
from e4_bio_crossing_planner import BioCrossingPlanner, CHECKPOINT_CONTRACT
from e4_bio_crossing_train import PortableBioCrossingPredictor, _init_params, forward_and_grads
from e4_bio_crossing_worlds import SEALED_SEEDS, build_bio_crossing_benchmark_splits
from p712_phase_d_belief import FactorizedSpatialBelief, ObservationIntegrityMonitor, SensorLocalOccupancyMap


class TestBioCrossingExperiment(TestCase):
    def _dummy_obs(self, t_s: float = 0.2, wl: bool = False, wr: bool = False, valid: bool = True):
        return {
            "time_s": t_s,
            "rgb": np.full((96, 128, 3), 85, dtype=np.uint8),
            "capture_s": t_s if valid else None,
            "delivery_s": t_s if valid else None,
            "frame_age_s": 0.0 if valid else None,
            "frame_valid": valid,
            "whisker_left": wl,
            "whisker_right": wr,
            "brightness": 0.33,
            "contrast": 0.05,
            "obstacle_center": 0.0,
            "looming_center": 0.0,
        }

    def test_splits_disjoint_mirrors_paired_and_zero_sealed_seeds(self):
        splits = build_bio_crossing_benchmark_splits()
        fams = {k: {x["layout_family"] for x in v} for k, v in splits.items()}
        seeds = {k: {int(x["seed"]) for x in v} for k, v in splits.items()}
        self.assertTrue(fams["train"].isdisjoint(fams["val"]))
        self.assertTrue(fams["train"].isdisjoint(fams["test"]))
        self.assertTrue(fams["val"].isdisjoint(fams["test"]))
        self.assertTrue(seeds["train"].isdisjoint(seeds["val"]))
        self.assertTrue(seeds["train"].isdisjoint(seeds["test"]))
        self.assertTrue(seeds["val"].isdisjoint(seeds["test"]))
        all_seeds = set().union(*seeds.values())
        self.assertTrue(all_seeds.isdisjoint(SEALED_SEEDS))

        # Every mirrored pair lives strictly in one split
        by_pair = {}
        for k in ("train", "val", "test", "controls"):
            for row in splits[k]:
                by_pair.setdefault(row["pair_id"], set()).add(k)
        self.assertTrue(all(len(s) == 1 for s in by_pair.values()))

    def test_directional_ablation_and_mirror_equivariance(self):
        self.assertIn("Dir_Ablated", CHANNEL_INVENTORY["motion_temporal_window"])
        self.assertEqual(CHECKPOINT_CONTRACT["prefix_ticks"], PREFIX_TICKS)
        rng = np.random.default_rng(11)
        s = rng.normal(0.0, 1.0, size=(8, STATE_DIM)).astype(np.float32)
        c = rng.normal(0.0, 0.5, size=(8, CAND_DIM)).astype(np.float32)

        # Applying mask eliminates ALL signed directional channels & sector energy gradients
        s_abl = apply_mode_state_mask(s, "Dir_Ablated")
        tv = s_abl[:, SHARED_DIM:].reshape(8, HISTORY_CAPTURES, SLOT_DIM)
        self.assertTrue(np.allclose(tv[:, :, 0:3], 0.0))
        self.assertTrue(np.allclose(tv[:, :, 6:9], 0.0))
        self.assertTrue(np.allclose(tv[:, :, 9:12], 0.0))
        # Pooled energy [3:6] must be constant across L, C, R sectors
        self.assertTrue(np.allclose(tv[:, :, 3], tv[:, :, 4]))
        self.assertTrue(np.allclose(tv[:, :, 4], tv[:, :, 5]))

        # Mirror reflection must preserve shape and flip back identically under double mirror
        sm, cm = mirror_bio_crossing_features(s, c)
        sm2, cm2 = mirror_bio_crossing_features(sm, cm)
        self.assertTrue(np.allclose(sm2, s, atol=1e-6))
        self.assertTrue(np.allclose(cm2, c, atol=1e-6))

        # Synthetic horizontal textured bar shift tests ConvOpticalFlowEstimator directional ordering
        img0 = np.full((96, 128, 3), 120, dtype=np.uint8)
        for col in range(48, 72):
            img0[34:62, col] = 40
        conv_l = ConvOpticalFlowEstimator()
        conv_l.step(img0, 0.1)
        img_left = np.roll(img0, -3, axis=1)
        flow_l = conv_l.step(img_left, 0.1)

        conv_r = ConvOpticalFlowEstimator()
        conv_r.step(img0, 0.1)
        img_right = np.roll(img0, +3, axis=1)
        flow_r = conv_r.step(img_right, 0.1)
        self.assertLess(float(np.mean(flow_l[:3])), 0.0)
        self.assertGreater(float(np.mean(flow_r[:3])), 0.0)

    def test_analytical_gradient_matches_central_finite_difference(self):
        rng = np.random.default_rng(7)
        params = _init_params(rng)
        sn = rng.normal(0.0, 1.0, size=(10, STATE_DIM))
        cn = rng.normal(0.0, 1.0, size=(10, CAND_DIM))
        yr = (rng.random(10) > 0.5).astype(np.float64)
        yp = rng.normal(0.1, 0.2, size=10)
        y = np.stack([yr, yp, yp - 0.85 * yr], axis=1)
        _, grads, _ = forward_and_grads(params, sn, cn, y, pos_weight=1.5)
        eps = 1e-6
        for k in params:
            it = np.nditer(params[k], flags=["multi_index"])
            for _ in range(8):
                if it.finished:
                    break
                idx = it.multi_index
                orig = params[k][idx]
                params[k][idx] = orig + eps
                lp, _, _ = forward_and_grads(params, sn, cn, y, pos_weight=1.5)
                params[k][idx] = orig - eps
                lm, _, _ = forward_and_grads(params, sn, cn, y, pos_weight=1.5)
                params[k][idx] = orig
                num = (lp - lm) / (2.0 * eps)
                rel = abs(num - grads[k][idx]) / max(1.0, abs(num), abs(grads[k][idx]))
                self.assertLess(rel, 1e-5, f"Grad mismatch on {k}{idx}: {rel}")
                it.iternext()

    def test_planner_validation_hooks_and_stage0_protection(self):
        rng = np.random.default_rng(99)
        params = _init_params(rng)
        weights = {
            "s_mean": np.zeros(STATE_DIM, dtype=np.float32),
            "s_std": np.ones(STATE_DIM, dtype=np.float32),
            "c_mean": np.zeros(CAND_DIM, dtype=np.float32),
            "c_std": np.ones(CAND_DIM, dtype=np.float32),
            **{k: v.astype(np.float32) for k, v in params.items()},
        }
        pred = PortableBioCrossingPredictor(weights, mode="Full_T4T5")
        occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
        occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
        mon = ObservationIntegrityMonitor()
        sb2 = FactorizedSpatialBelief()
        obs = self._dummy_obs()
        ir = mon.step(obs, imu_enabled=True)
        bs = sb2.update(obs)
        occ.update(obs, "brake", bs, ir, compute_metrics=False)
        vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        state_vec = np.zeros(STATE_DIM, dtype=np.float32)

        calls = []
        pl = BioCrossingPlanner(predictor=pred, mode_name="Full_T4T5", recording_callback=calls.append)
        pl.step(obs, occ, bs, ir, vo, (1.4, 0.0), state_vec=state_vec)
        self.assertEqual(pl.learned_head_calls, 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["state_shape"], (STATE_DIM,))

        # Forced failure degrades cleanly without crashing, preserving Stage-0 whisker stop
        pl_fail = BioCrossingPlanner(predictor=pred, mode_name="Full_T4T5", force_prediction_failure=True)
        act_f, _ = pl_fail.step(obs, occ, bs, ir, vo, (1.4, 0.0), state_vec=state_vec)
        self.assertEqual(pl_fail.learned_prediction_failures, 1)
        self.assertIn(act_f, ("forward", "slow", "left", "right", "brake"))

        obs_w = self._dummy_obs(t_s=0.25, wl=True, wr=True)
        ir_w = mon.step(obs_w, imu_enabled=True)
        tr = {}
        act_w, _ = pl.step(obs_w, occ, sb2.update(obs_w), ir_w, vo, (1.4, 0.0), state_vec=state_vec, trace_out=tr)
        self.assertEqual(act_w, "brake")
        self.assertEqual(tr["protection_reason"], "whisker")

    def test_completed_run_artifacts_and_sha256_integrity(self):
        run_dir = ROOT / "runs" / "e4-bio-crossing-20261203-020200"
        if not (run_dir / "SHA256.json").is_file():
            self.skipTest("Pending run_dir completion")
        hashes = json.loads((run_dir / "SHA256.json").read_text(encoding="utf-8"))
        self.assertTrue((run_dir / "REPORT.md").is_file())
        self.assertTrue((run_dir / "summary.json").is_file())
        self.assertTrue((run_dir / "source_diff.patch").is_file())
        self.assertTrue(any(k.endswith(".json.gz") for k in hashes))
        for rel, exp in hashes.items():
            fp = ROOT / rel
            self.assertTrue(fp.is_file(), f"Missing hashed file: {rel}")
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), exp, f"SHA256 mismatch: {rel}")
