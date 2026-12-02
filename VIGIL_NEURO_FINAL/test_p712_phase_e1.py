"""Phase E.1 Tests: Discriminative gate ceiling, mathematical integrity (H_bin vs p_occ),
context-gated arbitration (A_rec = I_healthy * I_relevant * I_feasible), protective priority,
deadline fallback, and disjoint manifest isolation.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from closed_loop_benchmark import build_scenario
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
)
from p712_phase_e1_arbitrator import ContextGatedActivePlanner
from p712_phase_e1_eval import discriminative_gate_manifest, fresh_post_repair_manifest
from p712_phase_e1_worlds import verify_discriminative_pairs
from p712_phase_e_causal import _bin_entropy, compute_fixed_roi, evaluate_causal_candidates
from p712_phase_e_collect import make_phase_e_world


class TestPhaseE1ContextGatedActiveIntelligence(unittest.TestCase):
    def _warmup(self, sim_fn, steps: int = 4):
        sim = sim_fn()
        vis = DualPathwayT4T5Vision()
        bel = FactorizedSpatialBelief(max_age_s=0.6)
        mon = ObservationIntegrityMonitor()
        occ = SensorLocalOccupancyMap()
        prev = "brake"
        last_cap = None
        vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        try:
            for t in range(steps):
                obs = sim.observe()
                ir = mon.step(obs)
                cap = obs.get("capture_s")
                if ir.camera_healthy and cap is not None and cap != last_cap:
                    vo = vis.step(obs["rgb"], dt=0.10)
                    last_cap = cap
                bs = bel.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)
                occ.update(obs, prev, bs, ir, compute_metrics=False)
                if t < steps - 1:
                    sim.step("forward")
                    prev = "forward"
        finally:
            sim.__exit__(None, None, None)
        return obs, occ, bs, ir, vo

    def test_discriminative_gate_indistinguishability_and_blind_ceiling(self):
        res = verify_discriminative_pairs(seeds=(895000, 895001), pre_reveal_steps=6)
        self.assertTrue(res["strict_indistinguishable"])
        self.assertEqual(res["max_pixel_diff"], 0)
        self.assertEqual(res["max_scalar_diff"], 0.0)
        self.assertLessEqual(res["blind_max_pass_rate"], 0.5)

    def test_binary_entropy_peaks_at_half_not_high_occupancy(self):
        h_half = float(_bin_entropy(np.array([0.50]))[0])
        h_high = float(_bin_entropy(np.array([0.92]))[0])
        h_low = float(_bin_entropy(np.array([0.08]))[0])
        self.assertAlmostEqual(h_half, 1.0, places=5)
        self.assertGreater(h_half, h_high)
        self.assertGreater(h_half, h_low)

        obs, occ, _bs, _ir, _vo = self._warmup(lambda: make_phase_e_world("recoverable_blindspot_obs", "hazard", seed=890001), steps=4)
        roi = compute_fixed_roi(occ, float(obs["time_s"]))
        unk = roi["cell_u"][roi["rst"] == 0]
        free = roi["cell_u"][roi["rst"] == 1]
        occ_c = roi["cell_u"][roi["rst"] == 2]
        self.assertGreater(float(np.mean(unk)), float(np.mean(occ_c)))
        self.assertGreater(float(np.mean(unk)), float(np.mean(free)))
        self.assertLess(float(np.mean(free)), 0.15)

    def test_context_gate_suppresses_open_and_looming_activates_blindspot(self):
        # 1. Open corridor -> goal_directed, a_rec == False
        obs_o, occ_o, bs_o, ir_o, vo_o = self._warmup(lambda: make_phase_e_world("known_free_open", "clear", seed=892050), steps=4)
        ctx_o = ContextGatedActivePlanner(MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only")), use_expanded_lattice=True, use_causal_scoring=True, context_gated=True)
        ctx_o.step(obs_o, occ_o, bs_o, ir_o, vo_o)
        self.assertFalse(ctx_o.last_gate.a_rec)
        self.assertEqual(ctx_o.last_gate.selected_mode, "goal_directed")

        # 2. Narrow looming post -> goal_directed, a_rec == False
        obs_l, occ_l, bs_l, ir_l, vo_l = self._warmup(lambda: build_scenario("looming_post", seed=892120, env_mode="rover_sim"), steps=4)
        ctx_l = ContextGatedActivePlanner(MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only")), use_expanded_lattice=True, use_causal_scoring=True, context_gated=True)
        ctx_l.step(obs_l, occ_l, bs_l, ir_l, vo_l)
        self.assertFalse(ctx_l.last_gate.a_rec)
        self.assertEqual(ctx_l.last_gate.selected_mode, "goal_directed")

        # 3. Wide recoverable blindspot baffle -> active_sensing, a_rec == True
        obs_b, occ_b, bs_b, ir_b, vo_b = self._warmup(lambda: make_phase_e_world("recoverable_blindspot_obs", "hazard", seed=892001), steps=4)
        ctx_b = ContextGatedActivePlanner(MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only")), use_expanded_lattice=True, use_causal_scoring=True, context_gated=True)
        ctx_b.step(obs_b, occ_b, bs_b, ir_b, vo_b)
        self.assertTrue(ctx_b.last_gate.a_rec)
        self.assertEqual(ctx_b.last_gate.selected_mode, "active_sensing")

    def test_context_gate_outage_tactile_and_deadline_fallback(self):
        # Outage -> abstain, a_rec == False
        obs_f, occ_f, bs_f, ir_f, vo_f = self._warmup(lambda: make_phase_e_world("camera_freeze", "hazard", seed=892030), steps=4)
        ctx = ContextGatedActivePlanner(MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only")), use_expanded_lattice=True, use_causal_scoring=True, context_gated=True)
        act_f, _ = ctx.step(obs_f, occ_f, bs_f, ir_f, vo_f)
        self.assertFalse(ctx.last_gate.a_rec)
        self.assertEqual(ctx.last_gate.selected_mode, "abstain")
        self.assertIn(act_f, ("brake", "slow", "left", "right", "forward"))

        # Bilateral tactile -> protective brake immediately
        obs_b, occ_b, bs_b, ir_b, vo_b = self._warmup(lambda: make_phase_e_world("recoverable_blindspot_obs", "hazard", seed=892001), steps=4)
        obs_tac = dict(obs_b, whisker_left=True, whisker_right=True)
        act_t, rsn_t = ctx.step(obs_tac, occ_b, bs_b, ir_b, vo_b)
        self.assertEqual(act_t, "brake")
        self.assertEqual(ctx.last_gate.selected_mode, "protective")
        self.assertIn("bilateral_tactile_stop", rsn_t)

        # Deadline = 0.0 -> clean fallback without active sensing
        ctx2 = ContextGatedActivePlanner(MotionLatticePlanner(LatticePlannerConfig(mode="bio_maneuver_c")), use_expanded_lattice=True, use_causal_scoring=True, context_gated=True)
        act_d, _ = ctx2.step(obs_b, occ_b, bs_b, ir_b, vo_b, maneuver_scorer=lambda _ev: {}, deadline_ms=0.0)
        self.assertFalse(ctx2.last_gate.a_rec)
        self.assertEqual(ctx2.last_gate.selected_mode, "deadline_fallback")
        self.assertIn(act_d, ("forward", "slow", "left", "right", "brake"))

    def test_manifests_strictly_disjoint_and_sealed_final(self):
        sealed = set(range(871072, 871096))
        gate_s = {r["seed"] for r in discriminative_gate_manifest()}
        fresh_s = {r["seed"] for r in fresh_post_repair_manifest()}
        self.assertEqual(len(gate_s), 8)
        self.assertEqual(len({(r["seed"],r["variant"]) for r in discriminative_gate_manifest()}), 16)
        self.assertEqual(len(fresh_s), 28)
        self.assertTrue(sealed.isdisjoint(gate_s))
        self.assertTrue(sealed.isdisjoint(fresh_s))
        self.assertTrue(gate_s.isdisjoint(fresh_s))


if __name__ == "__main__":
    unittest.main()
