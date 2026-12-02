"""E.4-G2 Task 1 & Task 6 Unit Tests: Planning Semantics, Suppression Safety, and Symmetry.

Written prior to running the E.4-G2 2x2 factorial panel to lock in exact replanning semantics:
  - Condition A reproduces frozen C_explicit_voi cleanly.
  - Suppression (`B` / `D`) never blocks immediate interruption from obstacles, dynamic looming,
    whisker contact, or camera outage.
  - Extended repertoire preserves strict left/right mirror symmetry and zero-unknown-as-free safety.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import TestCase

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g2_planner import ExperimentalE4G2Planner, build_extended_general_lattice
from p712_phase_d_belief import DualPathwayT4T5Vision, FactorizedSpatialBelief, ObservationIntegrityMonitor, SensorLocalOccupancyMap
from p712_phase_e3_geometry import GeneralizedNavigationPlanner


class TestE4G2Semantics(TestCase):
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

    def test_condition_a_matches_frozen_c_explicit_voi_step_parity(self):
        occ_f = SensorLocalOccupancyMap()
        occ_a = SensorLocalOccupancyMap()
        mon = ObservationIntegrityMonitor()
        sb2 = FactorizedSpatialBelief()
        pl_f = GeneralizedNavigationPlanner(mode="C_explicit_voi")
        pl_a = ExperimentalE4G2Planner(condition="A_orig_orig")
        vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13)}

        for t in range(12):
            obs = self._make_obs(t_s=t * 0.05, cap_s=(t // 2) * 0.1)
            irep = mon.step(obs, imu_enabled=True)
            bs = sb2.update(obs)
            occ_f.update(obs, "brake", bs, irep, compute_metrics=False)
            occ_a.update(obs, "brake", bs, irep, compute_metrics=False)
            act_f, rsn_f = pl_f.step(obs, occ_f, bs, irep, vo, (1.3, 0.0), deadline_ms=float("inf"))
            act_a, rsn_a = pl_a.step(obs, occ_a, bs, irep, vo, (1.3, 0.0), deadline_ms=float("inf"))
            self.assertEqual(act_f, act_a)
            self.assertEqual(rsn_f, rsn_a)

    def test_suppress_periodic_continues_safe_plan_but_immediately_interrupts_unsafe_plan(self):
        occ = SensorLocalOccupancyMap()
        mon = ObservationIntegrityMonitor()
        sb2 = FactorizedSpatialBelief()
        pl_b = ExperimentalE4G2Planner(condition="B_orig_suppress")
        vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13)}

        obs0 = self._make_obs(t_s=0.1, cap_s=0.1)
        irep = mon.step(obs0, imu_enabled=True)
        bs = sb2.update(obs0)
        occ.update(obs0, "brake", bs, irep, compute_metrics=False)

        # Inject a safe 12-tick forward plan that crosses eff_refresh=5 without obstacles -> MUST suppress & continue!
        pl_b.base.plan = ["forward"] * 12
        pl_b.base.plan_name = "test_fwd_12"
        pl_b.base.trans_in_plan = 5
        act, rsn = pl_b.step(obs0, occ, bs, irep, vo, (1.3, 0.0), deadline_ms=float("inf"))
        self.assertEqual(act, "forward")
        self.assertEqual(rsn, "e3:persist(test_fwd_12)")
        self.assertEqual(pl_b.interruption_log[-1].trigger, "periodic_refresh")
        self.assertEqual(pl_b.interruption_log[-1].outcome, "suppressed_continue")

        # Now inject occupied cell directly ahead on ongoing plan -> MUST immediately interrupt!
        ix = int((0.25 - occ.x_min) / occ.res_m)
        iy = int((0.0 - occ.y_min) / occ.res_m)
        occ.log_odds[ix - 1 : ix + 2, iy - 2 : iy + 3] = 3.0
        occ.last_obs_s[ix - 1 : ix + 2, iy - 2 : iy + 3] = 0.1
        act2, rsn2 = pl_b.step(obs0, occ, bs, irep, vo, (1.3, 0.0), deadline_ms=float("inf"))
        self.assertNotIn("persist", rsn2)
        self.assertEqual(pl_b.interruption_log[-1].trigger, "plan_invalidated_occupied")
        self.assertEqual(pl_b.interruption_log[-1].outcome, "replaced")

        # Now test immediate protective interruption via dynamic looming & whisker while an ongoing plan exists
        pl_b.base.plan = ["forward"] * 10
        pl_b.base.plan_name = "test_loom"
        vo_loom = {"raw_lplc2": 0.70, "residual_lplc2": 0.60, "residual_lc4": 0.35, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13)}
        act3, _ = pl_b.step(obs0, occ, bs, irep, vo_loom, (1.3, 0.0), deadline_ms=float("inf"))
        self.assertNotEqual(act3, "forward")
        self.assertEqual(pl_b.interruption_log[-1].trigger, "dynamic_loom_interrupt")

        pl_frozen_w = GeneralizedNavigationPlanner(mode="C_explicit_voi")
        pl_b.base.plan = ["forward"] * 10
        pl_frozen_w.base.plan = ["forward"] * 10
        obs_w = self._make_obs(t_s=0.15, cap_s=0.1, wl=True)
        irep_w = mon.step(obs_w, imu_enabled=True)
        act4_frozen, rsn4_frozen = pl_frozen_w.step(obs_w, occ, bs, irep_w, vo, (1.3, 0.0), deadline_ms=float("inf"))
        act4, rsn4 = pl_b.step(obs_w, occ, bs, irep_w, vo, (1.3, 0.0), deadline_ms=float("inf"))
        self.assertNotEqual(act4, "forward")
        self.assertEqual(act4, act4_frozen)
        self.assertEqual(rsn4, rsn4_frozen)
        self.assertEqual(pl_b.last_decision.selected_mode, "protective")
        self.assertEqual(pl_b.interruption_log[-1].trigger, "whisker")

        # Camera outage must immediately interrupt & abstain identically to frozen C_explicit_voi
        pl_frozen_out = GeneralizedNavigationPlanner(mode="C_explicit_voi")
        pl_b.base.plan = ["forward"] * 10
        pl_frozen_out.base.plan = ["forward"] * 10
        obs_out = self._make_obs(t_s=0.20, valid=False)
        irep_out = mon.step(obs_out, imu_enabled=True)
        bs_out = sb2.update(obs_out)
        act5_frozen, rsn5_frozen = pl_frozen_out.step(obs_out, occ, bs_out, irep_out, vo, (1.3, 0.0), deadline_ms=float("inf"))
        act5, rsn5 = pl_b.step(obs_out, occ, bs_out, irep_out, vo, (1.3, 0.0), deadline_ms=float("inf"))
        self.assertNotEqual(act5, "forward")
        self.assertEqual(act5, act5_frozen)
        self.assertEqual(rsn5, rsn5_frozen)
        self.assertEqual(pl_b.last_decision.selected_mode, "abstain")
        self.assertEqual(pl_b.interruption_log[-1].trigger, "sensor_outage")

        # Sustained blackout (1.0s+) must match frozen C_explicit_voi brake/abstain even mid-plan
        pl_frozen_bk = GeneralizedNavigationPlanner(mode="C_explicit_voi")
        mon_bk_f = ObservationIntegrityMonitor()
        sb2_bk_f = FactorizedSpatialBelief()
        mon_bk_b = ObservationIntegrityMonitor()
        sb2_bk_b = FactorizedSpatialBelief()
        for k in range(18):
            obs_bk = self._make_obs(t_s=0.25 + 0.05 * k, cap_s=0.1, valid=False)
            irep_f = mon_bk_f.step(obs_bk, imu_enabled=True)
            irep_b = mon_bk_b.step(obs_bk, imu_enabled=True)
            bs_f = sb2_bk_f.update(obs_bk)
            bs_b = sb2_bk_b.update(obs_bk)
            pl_frozen_bk.base.plan = ["forward"] * 6
            pl_b.base.plan = ["forward"] * 6
            act_f_bk, _ = pl_frozen_bk.step(obs_bk, occ, bs_f, irep_f, vo, (1.3, 0.0), deadline_ms=float("inf"))
            act_bk, _ = pl_b.step(obs_bk, occ, bs_b, irep_b, vo, (1.3, 0.0), deadline_ms=float("inf"))
            self.assertEqual(act_bk, act_f_bk)
        self.assertEqual(act_bk, "brake")
        self.assertEqual(pl_b.last_decision.selected_mode, "abstain")

    def test_extended_lattice_symmetry_and_unknown_never_free(self):
        cands = build_extended_general_lattice(0.0, 0.0, include_active=True)
        cmap = dict(cands)
        flip = {"left": "right", "right": "left", "forward": "forward", "slow": "slow", "brake": "brake"}
        for nm, sq in cands:
            if "_left_" in nm:
                twin = nm.replace("_left_", "_right_").replace("right", "TMP").replace("left", "right").replace("TMP", "left")
                # Check mirror sequence exists cleanly in extended candidates
                expected_sq = tuple(flip[a] for a in sq)
                self.assertIn(expected_sq, cmap.values(), f"Missing symmetric twin for {nm}")
        # Verify unknown cells ahead are NOT marked free in swept rollout
        occ = SensorLocalOccupancyMap()
        ev = occ.evaluate_batch([("ext_bypass_left_12_f28_right12_f12", cmap["ext_bypass_left_12_f28_right12_f12"])], now=0.5)
        self.assertGreater(ev[0][2]["unknown_hits"], 0)

    def test_eff_refresh_4_suppression_when_lc4_high(self):
        occ = SensorLocalOccupancyMap()
        mon = ObservationIntegrityMonitor()
        sb2 = FactorizedSpatialBelief()
        pl_b = ExperimentalE4G2Planner(condition="B_orig_suppress")
        obs = self._make_obs(t_s=0.1, cap_s=0.1)
        irep = mon.step(obs, imu_enabled=True)
        bs = sb2.update(obs)
        occ.update(obs, "brake", bs, irep, compute_metrics=False)
        pl_b.base.plan = ["forward"] * 10
        pl_b.base.plan_name = "test_lc4"
        pl_b.base.trans_in_plan = 4
        vo_hi = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.30, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13)}
        act, rsn = pl_b.step(obs, occ, bs, irep, vo_hi, (1.3, 0.0), deadline_ms=float("inf"))
        self.assertEqual(act, "forward")
        self.assertEqual(rsn, "e3:persist(test_lc4)")
        self.assertEqual(pl_b.interruption_log[-1].outcome, "suppressed_continue")

    def test_artifacts_ledgers_hashes_and_report_agree(self):
        import hashlib
        import json

        root = PKG.parent
        out = root / "runs" / "e4-g2"
        self.assertTrue((out / "E4_G2_PLANNING_ABLATION_REPORT.md").exists())
        inp = json.loads((out / "inputs.json").read_text())
        self.assertTrue(inp["verified"])
        self.assertEqual(inp["confirm_e3_count"], 30)
        self.assertTrue(inp["sealed_final_disjoint"])

        fac = json.loads((out / "factorial_manifest.json").read_text())
        self.assertTrue(fac["baseline_parity_A_vs_G0"]["strict_bit_exact_parity"])
        self.assertEqual(fac["condition_summaries"]["A_orig_orig"]["goals"], 6)
        self.assertEqual(fac["condition_summaries"]["C_ext_orig"]["goals"], 13)
        for cond, sm in fac["condition_summaries"].items():
            self.assertEqual(sm["contact_episodes"], 0, cond)
            self.assertEqual(sm["contact_events"], 0, cond)

        raw = json.loads((out / "raw_episodes.json").read_text())
        self.assertEqual(len(raw), 120)

        reg = json.loads((out / "regression_and_mutation_results.json").read_text())
        self.assertTrue(reg["all_zero_collisions"])
        self.assertTrue(reg["g0_mutations_5_of_5_caught"])
        self.assertTrue(reg["g0_delivery_tests_passed"])

        timing = json.loads((out / "timing_50ms_serial.json").read_text())
        for cond, tm in timing.items():
            self.assertEqual(tm["missed_50ms_total"], 0, cond)

        overrun = json.loads((out / "overrun_52ms_investigation.json").read_text())
        self.assertTrue(overrun["frozen_e_learned_relational_unmodified"])
        self.assertEqual(overrun["g1_recorded_overrun_episode"]["seed"], 912100)

        hashes = json.loads((out / "SHA256.json").read_text())
        self.assertGreaterEqual(len(hashes), 15)
        for rel, expected in hashes.items():
            p = root / rel
            self.assertTrue(p.exists(), f"Missing hashed file {rel}")
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(h, expected, f"SHA256 mismatch on {rel}")
