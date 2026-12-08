"""Tests for E.6 steps 1-2 (score audit + transmission). Run with the MaleCNS runtime:
    .\\malecns-python.ps1 -m pytest VIGIL_NEURO_FINAL/test_e6_motion_transmission.py -q
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e6_motion_transmission as e6  # noqa: E402

STAGE5 = e6.DEFAULT_STAGE5_DIR
HAVE_STAGE5 = (STAGE5 / "e5_stage5_sequences.npz").exists()


class TestChannelGroups(unittest.TestCase):
    def test_partition(self):
        g = e6.channel_groups(171)
        parts = ["static_looming", "polar_memory", "heading", "emd_motion", "slot_meta", "tracker"]
        allidx = np.concatenate([g[p] for p in parts])
        self.assertEqual(len(allidx), 171)
        self.assertEqual(len(np.unique(allidx)), 171)
        self.assertEqual(len(g["emd_motion"]), 6 * 13)
        self.assertTrue(set(g["tracker_signed_vel"]).issubset(set(g["tracker"])))
        self.assertEqual(len(np.union1d(g["all_motion"], g["non_motion"])), 171)
        self.assertEqual(len(np.intersect1d(g["all_motion"], g["non_motion"])), 0)


class TestStats(unittest.TestCase):
    def test_partner_index(self):
        pid = np.array([5, 5, 9, 9, 2, 2])
        part = e6.partner_index(pid)
        self.assertTrue(np.array_equal(part, [1, 0, 3, 2, 5, 4]))

    def test_cluster_ci_wider_than_iid_for_duplicated_rows(self):
        rng = np.random.default_rng(0)
        n_pairs = 30
        pair_effect = rng.choice([0.0, 1.0], size=n_pairs)
        d = np.repeat(pair_effect, 2)[None, :].repeat(3, axis=0)  # identical across histories and seeds
        pid = np.repeat(np.arange(n_pairs), 2)
        fam = np.zeros_like(pid)
        iid = e6.iid_bootstrap(d, 2000, 1)
        clu = e6.cluster_bootstrap(d, pid, fam, 2000, 1, False)
        self.assertGreater(clu[1] - clu[0], 1.8 * (iid[1] - iid[0]))

    def test_signflip_null(self):
        pid = np.repeat(np.arange(20), 2)
        d = np.zeros((3, 40))
        self.assertEqual(e6.pair_signflip_test(d, pid, 500, 0), 1.0)


@unittest.skipUnless(HAVE_STAGE5, "Stage 5 run directory not present")
class TestReplayParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(STAGE5 / "e5_stage5_sequences.npz") as d:
            cls.o = d["eval_all_o_seq"][:4]
            cls.c = d["eval_all_c_pair"][:4]

    def _check(self, arm: str):
        net, norm, _ = e6.load_checkpoint(arm, e6.SEEDS[0], STAGE5)
        o_n, c_n = e6.normalize(self.o, self.c, norm, arm == "MaleCNS_V2_T4T5_Ablated")
        rep = e6.BatchedReplay(net)
        ref = e6.sequential_reference(net, o_n, c_n)
        out = rep.run(o_n, c_n)
        np.testing.assert_allclose(out["J"][:, -1, :], ref, atol=1e-4)
        # identity hook changes nothing; rerun is deterministic
        out2 = rep.run(o_n, c_n, drive_hook=lambda t, dr: dr)
        self.assertEqual(float(np.max(np.abs(out2["J"] - out["J"]))), 0.0)

    def test_malecns_full(self):
        self._check("MaleCNS_V2_Full")

    def test_mlp(self):
        self._check("MLP_V2_Matched")

    def test_swap_all_observations_and_candidates_equals_partner(self):
        net, norm, _ = e6.load_checkpoint("MaleCNS_V2_Full", e6.SEEDS[0], STAGE5)
        o_n, c_n = e6.normalize(self.o, self.c, norm, False)
        rep = e6.BatchedReplay(net)
        part = np.array([1, 0, 3, 2])
        a = rep.run(o_n[part], c_n[part])["J"]
        b = rep.run(o_n.copy()[part], c_n[part])["J"]
        self.assertEqual(float(np.max(np.abs(a - b))), 0.0)


if __name__ == "__main__":
    unittest.main()
