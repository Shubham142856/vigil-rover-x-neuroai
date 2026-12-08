"""Invariants of the E.6 relay variant / size-matched control caches and the transmission test helpers.
    .\\rover-python.ps1 -m unittest VIGIL_NEURO_FINAL/test_e6_relay_variant.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e5_stage5_experiment as s5  # noqa: E402
import e6_variant_transmission as vt  # noqa: E402

CACHE = s5.DEFAULT_CACHE_DIR
HAVE = (CACHE / "mode3_motion_relay_v1.npz").exists() and (CACHE / "mode3_size_ctrl_v1.npz").exists()


def _load(name):
    with np.load(CACHE / f"{name}.npz") as d:
        return {k: d[k] for k in d.files}


@unittest.skipUnless(HAVE, "variant caches not built")
class TestCaches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m3 = _load("mode3_realtime_sub")
        cls.var = _load("mode3_motion_relay_v1")
        cls.ctl = _load("mode3_size_ctrl_v1")

    def test_sizes(self):
        self.assertEqual(len(self.var["body_ids"]), 3147)
        self.assertEqual(len(self.ctl["body_ids"]), 3147)

    def test_mode3_subset_and_sets_preserved(self):
        for g in (self.var, self.ctl):
            self.assertTrue(np.all(np.isin(self.m3["body_ids"], g["body_ids"])))
            for k in ("sensory_idx", "readout_idx", "cand_mod_idx"):
                np.testing.assert_array_equal(g["body_ids"][g[k]], self.m3["body_ids"][self.m3[k]])

    def test_mode3_edges_embedded(self):
        """Every Mode 3 edge appears in the variant with the same synapse count and sign."""
        pos = {int(b): i for i, b in enumerate(self.var["body_ids"])}
        n3 = len(self.m3["body_ids"])
        post3 = np.repeat(np.arange(n3), np.diff(self.m3["indptr"]))
        vpost = np.repeat(np.arange(len(self.var["body_ids"])), np.diff(self.var["indptr"]))
        vmap = {(int(p), int(q)): (c, s) for p, q, c, s in zip(vpost, self.var["indices"], self.var["syn_counts"], self.var["edge_signs"])}
        for p, q, c, s in zip(post3, self.m3["indices"], self.m3["syn_counts"], self.m3["edge_signs"]):
            key = (pos[int(self.m3["body_ids"][p])], pos[int(self.m3["body_ids"][q])])
            self.assertIn(key, vmap)
            self.assertEqual(vmap[key], (c, s))

    def test_added_nodes_not_sensory_or_readout(self):
        for g, grp in ((self.var, "group_lobula_plate_relay"), (self.ctl, "group_size_matched_expansion")):
            added = g[grp].astype(bool)
            self.assertEqual(int(added.sum()), 3147 - 1674)
            self.assertFalse(np.any(added[g["sensory_idx"]]))
            self.assertFalse(np.any(added[g["readout_idx"]]))

    def test_matched_init(self):
        a, _ = vt.build("Mode3", 71203)
        b, _ = vt.build("Variant", 71203)
        for k, v in a.params.items():
            if k != "theta":
                np.testing.assert_array_equal(np.asarray(v), np.asarray(b.params[k]))


class TestRidge(unittest.TestCase):
    def test_separable(self):
        rng = np.random.default_rng(0)
        y = np.repeat([1.0, -1.0], 20)
        X = np.c_[y + 0.1 * rng.normal(size=40), rng.normal(size=(40, 3))]
        groups = np.repeat(np.arange(20), 2)
        self.assertGreater(vt.ridge_lopo(X, y, groups, 1.0), 0.95)

    def test_noise_near_chance(self):
        rng = np.random.default_rng(1)
        y = np.tile([1.0, -1.0], 60)
        X = rng.normal(size=(120, 5))
        groups = np.repeat(np.arange(60), 2)
        self.assertLess(abs(vt.ridge_lopo(X, y, groups, 1.0) - 0.5), 0.2)


if __name__ == "__main__":
    unittest.main()
