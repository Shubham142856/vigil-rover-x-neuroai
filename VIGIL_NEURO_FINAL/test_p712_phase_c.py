"""Targeted regression tests for Phase C maneuver semantics, rollout invariants, and deadline fallback."""
import unittest

import numpy as np

from closed_loop_benchmark import build_scenario
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p712_phase_c_collect import (
    MANEUVER_FEAT_DIM,
    ManeuverSpec,
    collect_phase_c_episode,
    encode_maneuver,
    phase_c_splits,
    rollout_maneuver_labels,
)


class P712PhaseCTests(unittest.TestCase):
    def test_maneuver_encoding_bounds_and_interval_alignment(self):
        seqs = [seq for _nm, seq in build_maneuver_lattice(0.0, 0.0)]
        vecs = np.stack([encode_maneuver(s) for s in seqs])
        self.assertEqual(vecs.shape[1], MANEUVER_FEAT_DIM)
        self.assertTrue(np.all(vecs[:, :26] >= -1e-6) and np.all(vecs[:, :26] <= 1.0 + 1e-6))
        self.assertTrue(np.all(vecs[:, 26] >= -1.0) and np.all(vecs[:, 26] <= 1.0))
        # Short fwd_6 has forward in [0:2) and [2:6), then pure brake in [6:48)
        v_f6 = encode_maneuver(("forward",) * 6)
        self.assertAlmostEqual(float(v_f6[0]), 1.0)
        self.assertAlmostEqual(float(v_f6[5]), 1.0)
        self.assertAlmostEqual(float(v_f6[12]), 1.0)  # brake index=2 inside interval [6:12)

    def test_phase_c_manifests_are_strictly_disjoint_and_keep_final_sealed(self):
        sp = phase_c_splits()
        tr = {int(r["seed"]) for r in sp["train_c"]}
        va = {int(r["seed"]) for r in sp["val_c"]}
        cf = {int(r["seed"]) for r in sp["dev_confirm_c"]}
        sealed_final = set(range(871072, 871096))
        self.assertEqual(tr & va, set())
        self.assertEqual(tr & cf, set())
        self.assertEqual(va & cf, set())
        self.assertEqual((tr | va | cf) & sealed_final, set())

    def test_rollout_maneuver_labels_camera_stub_invariant(self):
        specs = [
            ManeuverSpec("prim6_forward", ("forward",) * 6),
            ManeuverSpec("detour_right_4_fwd12", ("right",) * 4 + ("forward",) * 12),
            ManeuverSpec("hold_brake", ("brake",) * 4),
        ]
        with build_scenario("warehouse_forklift_cross", 880000, env_mode="real_world") as sim:
            obs0 = sim.observe()
            for _ in range(72):
                obs0 = sim.step("forward")
            out_a = rollout_maneuver_labels(sim, specs, expected_init_obs=obs0)
            obs_after = sim.observe()
            self.assertTrue(np.array_equal(obs0["rgb"], obs_after["rgb"]))
            for c in specs:
                r = out_a[c.name]
                self.assertEqual(r["cum_new_contact_bins"].shape, (5,))
                self.assertTrue(np.all(np.diff(r["cum_new_contact_bins"]) >= 0.0))

    def test_deadline_fallback_reverts_cleanly_to_sensor_only(self):
        from sensor_occupancy_map import SensorLocalOccupancyMap
        from safety_arbitrator_v2 import IntegrityReport
        pl = MotionLatticePlanner(LatticePlannerConfig(mode="bio_maneuver_c"))
        occ = SensorLocalOccupancyMap()
        rep = IntegrityReport("healthy", True, 0.0, True, False, 0.0, 0.0, 0.01, False)
        obs = {"time_s": 1.0, "capture_s": 1.0, "rgb": np.zeros((96, 128, 3), dtype=np.uint8), "whisker_left": False, "whisker_right": False}
        vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        trace = {}
        called = {"n": 0}
        def _slow_scorer(evaluated):
            called["n"] += 1
            return {nm: {"r24": 0.9, "prog": -0.5} for nm, _s, _r in evaluated}
        # Zero deadline budget forces immediate deterministic fallback without running scorer.
        act, rsn = pl.step(obs, occ, {"task_uncertainty": 0.2}, rep, vis_out, trace_out=trace, maneuver_scorer=_slow_scorer, deadline_ms=0.0)
        self.assertEqual(called["n"], 0)
        self.assertTrue(trace.get("deadline_fallback"))
        self.assertIn("deadline_fallback_sensor", rsn)
        self.assertIn(act, ("forward", "slow", "brake", "left", "right"))


if __name__ == "__main__":
    unittest.main()
