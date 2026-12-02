"""Targeted regression tests for P7.12 diagnosis collector, Phase A restoration, and Phase B scoring."""
import json
from hashlib import sha256
from pathlib import Path
import unittest

from closed_loop_benchmark import build_scenario
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p712_diagnosis_collect import REPO_ROOT, collect_verified_episode, dev_v2_manifest_rows
from p712_repair import augmented_train_manifest, confirmation_manifest


class P712DiagnosisTests(unittest.TestCase):
    def test_dev_v2_manifest_is_disjoint_and_preregistered(self):
        rows = dev_v2_manifest_rows()
        self.assertEqual(len(rows), 24)
        seeds = [r["seed"] for r in rows]
        self.assertEqual(seeds, list(range(872000, 872024)))
        # Strictly outside manifest.json (871000..871095) and sealed final scenarios.
        self.assertEqual({r["scenario"] for r in rows}, {"warehouse_forklift_cross", "looming_post"})

    def test_repair_train_and_confirmation_panels_are_strictly_disjoint(self):
        m_path = REPO_ROOT / "runs/p712-fallback/manifest.json"
        if not m_path.exists():
            self.skipTest("manifest.json not present")
        orig = json.loads(m_path.read_text(encoding="utf-8"))
        orig_seeds = {int(r["seed"]) for r in orig["episodes"]}
        dev_v2_seeds = {int(r["seed"]) for r in dev_v2_manifest_rows()}
        aug_seeds = {int(r["seed"]) for r in augmented_train_manifest()}
        conf_seeds = {int(r["seed"]) for r in confirmation_manifest()["episodes"]}
        self.assertEqual(orig_seeds & dev_v2_seeds, set())
        self.assertEqual(orig_seeds & aug_seeds, set())
        self.assertEqual(orig_seeds & conf_seeds, set())
        self.assertEqual(dev_v2_seeds & aug_seeds, set())
        self.assertEqual(dev_v2_seeds & conf_seeds, set())
        self.assertEqual(aug_seeds & conf_seeds, set())

    def test_skipped_decision_tick_raises_error(self):
        bad_row = {
            "scenario": "warehouse_forklift_cross",
            "backend": "real_world",
            "seed": 872000,
            "max_steps": 100,
            "ticks": [64, 112],
        }
        with self.assertRaises(ValueError):
            collect_verified_episode(bad_row)

    def test_real_world_env_observe_idempotent_at_fixed_tick(self):
        with build_scenario("warehouse_forklift_cross", 872004, env_mode="real_world") as sim:
            obs1 = sim.observe()
            obs2 = sim.observe()
            self.assertEqual(obs1["whisker_left"], obs2["whisker_left"])
            self.assertEqual(obs1["whisker_right"], obs2["whisker_right"])
            self.assertEqual(sha256(obs1["rgb"].tobytes()).hexdigest(), sha256(obs2["rgb"].tobytes()).hexdigest())
            state_before = repr(sim._sensor_model._rng.bit_generator.state)
            _ = sim.observe()
            self.assertEqual(state_before, repr(sim._sensor_model._rng.bit_generator.state))

    def test_phase_a_collect_separates_contact_categories(self):
        row = {
            "scenario": "warehouse_forklift_cross",
            "backend": "real_world",
            "seed": 872004,
            "max_steps": 120,
            "ticks": [64, 112],
        }
        out = collect_verified_episode(row)
        for key in (
            "contact_at_start",
            "new_protected_body_contact",
            "protected_whisker_contact",
            "protected_body_contact_within_budget",
            "new_protected_body_contact_within_budget",
            "protected_body_contact_beyond_budget",
        ):
            self.assertIn(key, out)
        self.assertTrue((out["new_protected_body_contact"] == (out["protected_body_contact"] & ~out["contact_at_start"])).all())

    def test_symmetric_excess_risk_removes_subthreshold_penalty(self):
        m4 = {a: {"contact_prob": 0.34 if a == "forward" else 0.01} for a in ("forward", "slow", "brake", "left", "right")}
        m8 = {a: {"contact_prob": 0.10, "progress": 0.0, "delta_u": 0.0} for a in ("forward", "slow", "brake", "left", "right")}
        eval_res = {"safe": True, "progress_x_m": 0.17, "terminal_y_m": 0.0, "terminal_yaw_rad": 0.0, "min_clearance_m": 0.08, "unknown_hits": 0, "info_gain_cells": 0}
        pl_leg = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal", bio_symmetric_excess_risk=False))
        pl_r1 = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal", bio_symmetric_excess_risk=True))
        _, j_leg, _ = pl_leg._score_candidate("fwd_6", ("forward",) * 6, eval_res, 0.3, False, 0.17, m4, m8)
        _, j_r1, _ = pl_r1._score_candidate("fwd_6", ("forward",) * 6, eval_res, 0.3, False, 0.17, m4, m8)
        self.assertGreater(j_r1, j_leg + 0.15)


if __name__ == "__main__":
    unittest.main()
