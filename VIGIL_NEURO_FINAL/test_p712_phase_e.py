"""Phase E Task 7: Semantic, causal VOI, outage, occlusion, deadline, and split-isolation tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
)
from p712_phase_d_eval import encode_maneuver_batch
from p712_phase_e_causal import (
    PortableRecoverabilityPredictor,
    compute_fixed_roi,
    evaluate_causal_candidates,
    evaluate_learned_causal_candidates,
)
from p712_phase_e_collect import (
    build_phase_e_sensing_lattice,
    make_phase_e_world,
    verify_paired_indistinguishability,
)
from p712_phase_e_eval import confirm_e_manifest


class TestPhaseECausalActivePerception(unittest.TestCase):
    def _warmup_perception(self, regime: str, variant: str = "hazard", seed: int = 890001, steps: int = 4):
        sim = make_phase_e_world(regime, variant=variant, seed=seed, hidden_side=1)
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
                irep = mon.step(obs)
                cap = obs.get("capture_s")
                if irep.camera_healthy and cap is not None and cap != last_cap:
                    vo = vis.step(obs["rgb"], dt=0.10)
                    last_cap = cap
                bs = bel.update(
                    obs,
                    delta_yaw_rad=irep.delta_yaw_rad,
                    heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                    res_motion_cols=vo.get("col_flow"),
                    action_cmd=prev,
                )
                occ.update(obs, prev, bs, irep, compute_metrics=False)
                if t < steps - 1:
                    sim.step("forward")
                    prev = "forward"
        finally:
            sim.__exit__(None, None, None)
        return obs, occ, bs, irep, vo

    def test_paired_world_exact_indistinguishability(self):
        res = verify_paired_indistinguishability(
            regimes=("recoverable_blindspot_obs", "recoverable_moving_blindspot", "irrecoverable_occlusion", "camera_freeze", "persistent_blackout"),
            seeds=(890001, 890002),
            pre_reveal_seq=("forward",) * 5,
        )
        self.assertTrue(res["strict_indistinguishable"])
        self.assertEqual(res["max_pixel_diff"], 0)
        self.assertEqual(res["max_scalar_diff"], 0.0)

    def test_oracle_free_runtime_inputs(self):
        obs, _occ, bs, _ir, _vo = self._warmup_perception("recoverable_blindspot_obs", "hazard", steps=2)
        sanitized = {k: v for k, v in obs.items() if k not in ORACLE_KEYS}
        self.assertTrue(ORACLE_KEYS.isdisjoint(sanitized.keys()))
        self.assertTrue(ORACLE_KEYS.isdisjoint(bs.keys()))

    def test_camera_outage_zero_gain(self):
        for reg in ("camera_freeze", "persistent_blackout"):
            obs, occ, bs, irep, _vo = self._warmup_perception(reg, "hazard", steps=4)
            self.assertFalse(irep.camera_healthy)
            lat = build_phase_e_sensing_lattice(float(occ.pose[2]))
            ev = occ.evaluate_batch(lat, now=float(obs["time_s"]))
            cp = evaluate_causal_candidates(ev, occ, bs, irep, mode="causal_voi")
            self.assertTrue(all(v["g_t"] == 0.0 and v["voi"] == 0.0 for v in cp.values()))
            # Learned causal head must also produce strictly zero gain under camera outage
            w_path = ROOT / "runs" / "p712-phase-e" / "weights_phase_e_rec.npz"
            if w_path.exists():
                rec = PortableRecoverabilityPredictor(dict(np.load(w_path)))
                m_vecs = encode_maneuver_batch([sq for _nm, sq, _r in ev]).astype(np.float32)
                lp = evaluate_learned_causal_candidates(ev, occ, bs, irep, np.zeros(340, dtype=np.float32), m_vecs, rec)
                self.assertTrue(all(v["g_t"] == 0.0 and v["voi"] == 0.0 and v["p_rec"] == 0.0 for v in lp.values()))

    def test_known_free_open_zero_gain(self):
        obs, occ, bs, irep, _vo = self._warmup_perception("known_free_open", "clear", steps=4)
        lat = build_phase_e_sensing_lattice(float(occ.pose[2]))
        ev = occ.evaluate_batch(lat, now=float(obs["time_s"]))
        cp = evaluate_causal_candidates(ev, occ, bs, irep, mode="causal_voi")
        self.assertLess(max(v["g_t"] for v in cp.values()), 1e-4)
        self.assertLess(max(v["voi"] for v in cp.values()), 1e-4)

    def test_unknown_never_treated_as_free(self):
        obs, occ, _bs, _irep, _vo = self._warmup_perception("recoverable_blindspot_obs", "hazard", steps=4)
        roi = compute_fixed_roi(occ, float(obs["time_s"]))
        unk_cells = roi["cell_u"][roi["rst"] == 0]
        free_cells = roi["cell_u"][roi["rst"] == 1]
        self.assertGreater(len(unk_cells), 0)
        self.assertGreater(len(free_cells), 0)
        self.assertGreater(float(np.mean(unk_cells)), 1.0)
        self.assertLess(float(np.mean(free_cells)), 0.15)

    def test_irrecoverable_occlusion_near_zero_gain(self):
        obs, occ, bs, irep, _vo = self._warmup_perception("irrecoverable_occlusion", "hazard", steps=4)
        lat = build_phase_e_sensing_lattice(float(occ.pose[2]))
        ev = occ.evaluate_batch(lat, now=float(obs["time_s"]))
        cp = evaluate_causal_candidates(ev, occ, bs, irep, mode="causal_voi")
        self.assertLess(max(v["g_t"] for v in cp.values()), 0.03)
        self.assertLess(max(v["voi"] for v in cp.values()), 0.02)

    def test_high_entropy_vs_low_voi_distinction(self):
        # Case A: Known-free forward path (high entropy ONLY in peripheral unseen sectors -> VOI == 0)
        obs_o, occ_o, bs_o, irep_o, _ = self._warmup_perception("known_free_open", "clear", steps=4)
        lat_o = build_phase_e_sensing_lattice(float(occ_o.pose[2]))
        ev_o = occ_o.evaluate_batch(lat_o, now=float(obs_o["time_s"]))
        cp_o = evaluate_causal_candidates(ev_o, occ_o, bs_o, irep_o, mode="causal_voi")
        # Case B: Center baffle blocking goal corridor (flank unknowns behind baffle -> high VOI)
        obs_b, occ_b, bs_b, irep_b, _ = self._warmup_perception("recoverable_blindspot_obs", "hazard", steps=4)
        lat_b = build_phase_e_sensing_lattice(float(occ_b.pose[2]))
        ev_b = occ_b.evaluate_batch(lat_b, now=float(obs_b["time_s"]))
        cp_b = evaluate_causal_candidates(ev_b, occ_b, bs_b, irep_b, mode="causal_voi")
        self.assertEqual(max(v["voi"] for v in cp_o.values()), 0.0)
        self.assertGreater(max(v["voi"] for v in cp_b.values()), 0.15)
        self.assertEqual(cp_b["hold_brake"]["g_t"], 0.0)
        self.assertEqual(cp_b["hold_brake"]["voi"], 0.0)

    def test_tactile_protection_and_deadline_fallback_non_weakening(self):
        obs, occ, bs, irep, vo = self._warmup_perception("recoverable_blindspot_obs", "hazard", steps=4)
        planner = MotionLatticePlanner(LatticePlannerConfig(mode="bio_maneuver_c", bio_symmetric_excess_risk=True))
        # Deadline = 0.0 must fall back safely without calling causal_scorer or crashing
        called = {"flag": False}

        def _fail_if_called(*_a, **_kw):
            called["flag"] = True
            return {}

        act, rsn = planner.step(
            obs, occ, bs, irep, vo,
            maneuver_scorer=lambda _ev: {},
            deadline_ms=0.0,
            extra_candidates=build_phase_e_sensing_lattice(float(occ.pose[2])),
            causal_scorer=_fail_if_called,
        )
        self.assertFalse(called["flag"])
        self.assertIn("deadline_fallback", rsn)
        self.assertIn(act, ("forward", "slow", "left", "right", "brake"))

        # Unconditional bilateral tactile protection must override any causal score
        obs_tac = dict(obs, whisker_left=True, whisker_right=True)
        act_t, rsn_t = planner.step(obs_tac, occ, bs, irep, vo)
        self.assertEqual(act_t, "brake")
        self.assertIn("bilateral_tactile_stop", rsn_t)

    def test_confirm_e_manifest_strictly_disjoint(self):
        rows = confirm_e_manifest()
        seeds = {r["seed"] for r in rows}
        self.assertEqual(len(rows), 68)
        self.assertEqual(len(seeds), 68)
        sealed_final = set(range(871072, 871096))
        self.assertTrue(sealed_final.isdisjoint(seeds))


if __name__ == "__main__":
    unittest.main()
