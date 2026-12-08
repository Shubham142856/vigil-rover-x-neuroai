"""Structural invariants of the RelayDN graphs (mode3_relay_dnexp_v1 / mode3_relaydn_v1 / mode3_ctrldn_v1)."""
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "male-cns-v1.0" / "cache"
BUILD = ROOT / "runs" / "e6-relaydn-build-v1" / "build.json"
OP = ROOT / "runs" / "e6-output-placement-v1" / "output_placement.json"
NAMES = ("mode3_motion_relay_v1", "mode3_relay_dnexp_v1", "mode3_relaydn_v1", "mode3_ctrldn_v1")


def _load(name):
    with np.load(CACHE / f"{name}.npz") as d:
        return {k: d[k] for k in d.files}


@unittest.skipUnless(all((CACHE / f"{n}.npz").exists() for n in NAMES) and BUILD.exists(), "run e6_build_relaydn.py first")
class TestRelayDNGraphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = {n: _load(n) for n in NAMES}
        cls.b = json.loads(BUILD.read_text(encoding="utf-8"))
        fd = json.loads(OP.read_text(encoding="utf-8"))["followup_design"]
        cls.new, cls.ctrl, cls.drop = (set(fd[k]) for k in ("new_dn_body_ids", "ctrl_dn_body_ids", "dropped_AN_body_ids"))

    def ro(self, n):
        g = self.g[n]
        return set(g["body_ids"][g["readout_idx"]].tolist())

    def test_build_verified_against_raw(self):
        self.assertTrue(self.b["saved"])
        for v in self.b["raw_feather_verification"].values():
            self.assertTrue(v["exact_match"])

    def test_sizes(self):
        for n in NAMES[1:]:
            self.assertEqual(len(self.g[n]["body_ids"]), 3303)
            self.assertEqual(len(self.g[n]["readout_idx"]), 731)
            self.assertEqual(len(self.g[n]["sensory_idx"]), 743)

    def test_sensory_identical_in_order(self):
        v = self.g["mode3_motion_relay_v1"]
        ref = v["body_ids"][v["sensory_idx"]]
        for n in NAMES[1:]:
            g = self.g[n]
            np.testing.assert_array_equal(g["body_ids"][g["sensory_idx"]], ref)

    def test_readout_sets(self):
        var_ro = self.ro("mode3_motion_relay_v1")
        self.assertEqual(self.ro("mode3_relay_dnexp_v1"), var_ro)
        self.assertEqual(self.ro("mode3_relaydn_v1"), (var_ro - self.drop) | self.new)
        self.assertEqual(self.ro("mode3_ctrldn_v1"), (var_ro - self.drop) | self.ctrl)

    def test_dropped_ans_remain_nodes(self):
        for n in NAMES[1:]:
            self.assertTrue(self.drop <= set(self.g[n]["body_ids"].tolist()))

    def test_dnexp_and_relaydn_share_graph(self):
        a, b = self.g["mode3_relay_dnexp_v1"], self.g["mode3_relaydn_v1"]
        for k in ("body_ids", "indptr", "indices", "syn_counts", "edge_signs"):
            np.testing.assert_array_equal(a[k], b[k])

    def test_variant_edges_preserved(self):
        """Every Variant edge exists with the same synapse count in each expanded graph (no edge removed/altered)."""
        v = self.g["mode3_motion_relay_v1"]
        vb = v["body_ids"]
        post = np.repeat(np.arange(len(vb)), np.diff(v["indptr"]))
        ve = {(int(vb[p]), int(vb[q])): float(c) for q, p, c in zip(post, v["indices"], v["syn_counts"])}
        for n in ("mode3_relaydn_v1", "mode3_ctrldn_v1"):
            g = self.g[n]
            gb = g["body_ids"]
            gp = np.repeat(np.arange(len(gb)), np.diff(g["indptr"]))
            ge = {(int(gb[p]), int(gb[q])): float(c) for q, p, c in zip(gp, g["indices"], g["syn_counts"])}
            self.assertTrue(all(ge.get(k) == c for k, c in ve.items()), n)


if __name__ == "__main__":
    unittest.main()
