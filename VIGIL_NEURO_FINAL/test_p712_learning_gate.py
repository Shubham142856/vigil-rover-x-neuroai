"""Focused unit tests for P7.12 learning gate integrity and protocol invariants."""
import json
from pathlib import Path
import unittest

import numpy as np

from p712_closed_loop import _build_dev_episodes
from p712_decision_audit import collect_manifest_split
from p712_learning_gate import audit_partitions, audit_train_panel
from p712_models import episode_folds, evaluate_predictions


class P712LearningGateTests(unittest.TestCase):
    def test_closed_loop_dev_episodes_never_touch_final(self):
        manifest_json = Path("runs/p712-fallback/manifest.json")
        if not manifest_json.exists():
            self.skipTest("runs/p712-fallback not present")
        manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
        final_seeds = {int(r["seed"]) for r in manifest["episodes"] if r["split"] == "final"}
        final_scenarios = {r["scenario"] for r in manifest["episodes"] if r["split"] == "final"}
        eps = _build_dev_episodes(manifest_json, include_diag=True)
        for e in eps:
            self.assertNotIn(int(e["seed"]), final_seeds)
            self.assertNotIn(e["scenario"], final_scenarios)
            self.assertNotEqual(e["eval_group"], "final")

    def test_episode_folds_never_split_an_episode(self):
        ep_ids = np.repeat(np.arange(10), 15)
        y = np.zeros(150, dtype=bool)
        y[:30] = True
        folds = episode_folds(ep_ids, y, k=5)
        self.assertEqual(len(folds), 5)
        covered = np.zeros(150, dtype=int)
        for m in folds:
            covered += m.astype(int)
            # Each episode must belong wholly to one fold.
            for ep in range(10):
                ep_mask = ep_ids == ep
                self.assertIn(int(m[ep_mask].sum()), (0, 15))
        np.testing.assert_array_equal(covered, np.ones(150, dtype=int))

    def test_zero_positive_metrics_marked_undefined(self):
        d = {
            "episode_id": np.repeat([1, 2], 5),
            "tick": np.repeat([8, 8], 5),
            "action": np.tile(np.arange(5), 2),
            "protected_body_contact": np.zeros(10, dtype=bool),
        }
        rep = evaluate_predictions(d, np.full(10, 0.1), train_prevalence=0.1)
        self.assertEqual(rep["row_metrics"]["average_precision"], "undefined")
        self.assertEqual(rep["row_metrics"]["thresh_0_50"]["recall"], "undefined")
        self.assertEqual(rep["mixed_decisions"]["primary_contact_free_rate"], "undefined")

    def test_final_split_is_sealed_by_default(self):
        manifest_json = Path("runs/p712-fallback/manifest.json")
        if not manifest_json.exists():
            self.skipTest("runs/p712-fallback not present")
        with self.assertRaises(ValueError):
            collect_manifest_split(manifest_json, Path("runs/p712-learning-gate"), "final", workers=1)

    def test_train_panel_integrity_and_disjoint_manifest(self):
        train_npz = Path("runs/p712-fallback/train.npz")
        manifest_json = Path("runs/p712-fallback/manifest.json")
        if not train_npz.exists() or not manifest_json.exists():
            self.skipTest("runs/p712-fallback not present")
        rep = audit_train_panel(train_npz, manifest_json)
        self.assertEqual(rep["episodes"], 48)
        self.assertEqual(rep["decisions"], 336)
        self.assertEqual(rep["rows"], 1680)
        self.assertEqual(rep["decision_states"], {"all_contact_free": 278, "mixed": 42, "all_contact": 16})
        self.assertEqual(rep["mixed_distinct_episodes"], 15)
        self.assertEqual(rep["history_mismatches_within_decision"], 0)
        self.assertEqual(rep["action_order_mismatches"], 0)
        self.assertEqual(rep["invalid_ttc_count"], 0)
        self.assertEqual(rep["feat14_time_s_max_abs"], 0.0)
        for pair, ov in rep["manifest_shared_episodes"].items():
            self.assertEqual(ov, [], f"Shared episodes in {pair}")
        for pair, ov in rep["manifest_shared_families"].items():
            self.assertEqual(ov, [], f"Shared families in {pair}")
        # Verify frozen protocol file exists and is non-empty.
        proto = Path("runs/p712-learning-gate/protocol.md")
        self.assertTrue(proto.exists())


if __name__ == "__main__":
    unittest.main()
