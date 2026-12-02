"""E.4-G4.1 Unit & Instrumentation Verification Tests (Step 3 + Pre-Interpretation Contracts)."""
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

from e4_g41_planner import ExperimentalG41Planner, compute_stopping_tail_ticks
from e4_g41_protocol import HORIZON_TICKS, comparison_candidates
from p712_phase_d_belief import FactorizedSpatialBelief, ObservationIntegrityMonitor, SensorLocalOccupancyMap
from p712_phase_e_causal import propagate_viewpoints


class TestE4G41Contracts(TestCase):
    def _make_obs(self, t_s: float = 0.2, cap_s: float = 0.2, wl: bool = False, wr: bool = False, valid: bool = True):
        return {
            "time_s": t_s,
            "rgb": np.full((96, 128, 3), 80, dtype=np.uint8),
            "capture_s": cap_s if valid else None,
            "delivery_s": t_s if valid else None,
            "frame_age_s": 0.0 if valid else None,
            "frame_valid": valid,
            "whisker_left": wl,
            "whisker_right": wr,
            "brightness": 0.3,
            "contrast": 0.0,
            "obstacle_center": 0.0,
            "looming_center": 0.0,
        }

    def test_rollout_backend_does_not_truncate_80_ticks(self):
        occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
        seq80 = ("forward",) * 80
        res = occ.evaluate_batch([("f80", seq80)], now=0.0)[0][2]
        self.assertEqual(res["ticks"], 80)
        # Propagate single-step kinematics independently for 80 ticks (with v0=0 -> v->0.35 m/s) + brake tail
        vp = propagate_viewpoints((0.0, 0.0, 0.0), 0.0, [seq80], sample_fracs=(1.0,))[0, 0]
        self.assertGreater(res["terminal_x_m"], vp[0] - 0.15)
        self.assertGreater(res["terminal_x_m"], 1.25)

    def test_queued_execution_uses_original_commands_and_scores_sum_to_total(self):
        occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
        mon = ObservationIntegrityMonitor()
        sb2 = FactorizedSpatialBelief()
        obs = self._make_obs()
        ir = mon.step(obs, imu_enabled=True)
        bs = sb2.update(obs)
        occ.update(obs, "brake", bs, ir, compute_metrics=False)
        vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}

        for arm in ("A", "B", "C", "D"):
            pl = ExperimentalG41Planner(arm=arm)
            tr = {}
            act, _ = pl.step(obs, occ, bs, ir, vo, (2.60, 0.0), trace_out=tr, record_candidates=True)
            self.assertEqual(pl.learned_head_calls, 0)
            cands = tr["candidates"]
            self.assertTrue(len(cands) >= 61)
            cmap = {c["name"]: c for c in cands}

            # Verify every scored candidate's component sum equals recorded total within floating tolerance
            for c in cands:
                if c["veto_reason"] is not None:
                    self.assertIsNone(c["total"])
                    continue
                recomp = (
                    1.55 * c["progress"]
                    - 0.22 * c["yaw_err"]
                    + 0.42 * c["clearance"]
                    - 0.35 * c["unknown_fraction"]
                    - c["duration_cost"]
                    - c["turn_cost"]
                    + c["brake_penalty"]
                    + c["voi_weight_term"]
                    + c["sense_delib_penalty"]
                )
                self.assertAlmostEqual(recomp, c["total"], places=11)

            # Verify queued plan length corresponds to original executable commands, NOT 80-tick padding!
            proto = {nm: cmds for nm, cmds, _ in comparison_candidates(arm, 0.0, 0.0)}
            sel_nm = tr["plan_name"]
            self.assertEqual(len(pl.base.plan) + 1, len(proto[sel_nm]))
            self.assertEqual(act, proto[sel_nm][0])
            if arm in ("C", "D"):
                self.assertEqual(cmap["hold_brake"]["executable_duration"], 6)
                self.assertEqual(cmap["hold_brake"]["evaluated_duration"], HORIZON_TICKS)
                self.assertEqual(compute_stopping_tail_ticks(("forward",) * 80, 0.0), 9)

    def test_protective_interruption_during_extended_maneuver(self):
        occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
        mon = ObservationIntegrityMonitor()
        sb2 = FactorizedSpatialBelief()
        pl = ExperimentalG41Planner(arm="D")
        obs = self._make_obs()
        ir = mon.step(obs, imu_enabled=True)
        bs = sb2.update(obs)
        occ.update(obs, "brake", bs, ir, compute_metrics=False)
        vo_calm = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}

        # Arm an active 80-tick extended forward/bypass plan, then inject impending occupied obstacle & loom
        pl.base.plan = ["forward"] * 79
        pl.base.plan_name = "ext_bypass_left_8_f36_right8_f12"
        pl.base.trans_in_plan = 1
        ix = int((0.28 - occ.x_min) / occ.res_m)
        iy = int((0.0 - occ.y_min) / occ.res_m)
        occ.log_odds[ix - 1 : ix + 2, iy - 2 : iy + 3] = 3.0
        occ.last_obs_s[ix - 1 : ix + 2, iy - 2 : iy + 3] = 0.2
        tr1 = {}
        act1, _ = pl.step(obs, occ, bs, ir, vo_calm, (1.3, 0.0), trace_out=tr1)
        self.assertEqual(tr1["protection_reason"], "plan_invalidated_occupied")
        self.assertNotIn("persist", tr1.get("plan_name", ""))

        # Whisker hit must unconditionally interrupt mid-extended plan
        pl.base.plan = ["forward"] * 79
        pl.base.plan_name = "g41_forward_80"
        obs_w = self._make_obs(t_s=0.25, wl=True, wr=True)
        ir_w = mon.step(obs_w, imu_enabled=True)
        tr2 = {}
        act2, _ = pl.step(obs_w, occ, sb2.update(obs_w), ir_w, vo_calm, (1.3, 0.0), trace_out=tr2)
        self.assertEqual(act2, "brake")
        self.assertEqual(tr2["protection_reason"], "whisker")

    def test_run_artifacts_parity_and_sha256_integrity(self):
        run_dir = ROOT / "runs" / "g41-20261203-004000"
        self.assertTrue(run_dir.is_dir())

        env = json.loads((run_dir / "environment_and_freeze.json").read_text(encoding="utf-8"))
        self.assertEqual(env["g2_hashes_verified"], 37)
        self.assertIn("871072..871095", env["sealed_final_seeds"])

        parity = json.loads((run_dir / "baseline_parity_vs_g40.json").read_text(encoding="utf-8"))
        self.assertEqual(parity["cases_checked"], 12)
        self.assertTrue(parity["all_exact_parity"])

        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 13)
        self.assertEqual(sum(bool(m["is_primary_physical_case"]) for m in manifest), 11)

        raw = json.loads((run_dir / "raw_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(raw), 52)
        self.assertTrue(all(r["learned_head_call_count"] == 0 for r in raw))

        tm = json.loads((run_dir / "timing_50ms_serial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tm), 52)

        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertTrue((run_dir / "G4_1_HORIZON_CONSISTENCY_REPORT.md").is_file())
        self.assertIn("advancement_gates", summary)
        for arm in ("B", "C", "D"):
            self.assertFalse(summary["advancement_gates"][arm]["advance"])
            self.assertEqual(summary["advancement_gates"][arm]["verdict"], "HOLD_MIXED_OR_NULL")

        # Verify every SHA256 digest in SHA256.json (including compressed .json.gz telemetry traces)
        hashes = json.loads((run_dir / "SHA256.json").read_text(encoding="utf-8"))
        self.assertTrue(any(k.endswith(".json.gz") for k in hashes))
        self.assertIn("VIGIL_NEURO_FINAL/test_e4_g41.py", hashes)
        for rel_path, expected_hex in hashes.items():
            fpath = ROOT / rel_path
            # Archived research sources can evolve after a run. Verify the exact run revision.
            snapshot = ROOT / "runs" / "g41-source-snapshots" / expected_hex
            if rel_path.startswith("VIGIL_NEURO_FINAL/") and snapshot.is_file():
                fpath = snapshot
            self.assertTrue(fpath.is_file(), f"Missing hashed file: {rel_path}")
            digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
            self.assertEqual(digest, expected_hex, f"SHA256 mismatch for {rel_path}")
