"""Correctness tests for the E.6 Jacobian machinery. Run with:
    .\\rover-python.ps1 -m unittest VIGIL_NEURO_FINAL/test_e6_transmission_dynamics.py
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
import e6_transmission_dynamics as td  # noqa: E402

HAVE = (e6.DEFAULT_STAGE5_DIR / "e5_stage5_sequences.npz").exists()


class TestSplitGroups(unittest.TestCase):
    def test_polar_split(self):
        g = td.split_channel_groups(171)
        self.assertEqual(len(g["polar_occupancy"]) + len(g["polar_knownness"]), 40)
        self.assertEqual(len(np.intersect1d(g["polar_occupancy"], g["polar_knownness"])), 0)
        self.assertTrue(set(g["looming"]).issubset(set(range(7))))


@unittest.skipUnless(HAVE, "Stage 5 run directory not present")
class TestJacobians(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(e6.DEFAULT_STAGE5_DIR / "e5_stage5_sequences.npz") as d:
            o, c = d["eval_all_o_seq"][:3], d["eval_all_c_pair"][:3]
        net, norm, _ = e6.load_checkpoint("MaleCNS_V2_Full", e6.SEEDS[0], e6.DEFAULT_STAGE5_DIR)
        cls.rep = e6.BatchedReplay(net)
        cls.dyn = td.Dyn(cls.rep)
        cls.dec = td.Decoder64(net)
        o_n, c_n = e6.normalize(o, c, norm, False)
        cls.o_n, cls.c_n = o_n.astype(np.float64), c_n.astype(np.float64)

    def _delta_final(self, o_n):
        fw = self.dyn.forward(o_n, 1, 0)
        zl = np.tanh(fw["h"][-1][self.rep.read, :].T @ self.dec.p["w_z"])
        return self.dec.delta(zl, self.c_n)

    def test_float64_matches_replay(self):
        ref = self.rep.run(self.o_n.astype(np.float32), self.c_n.astype(np.float32))["delta"][:, -1]
        np.testing.assert_allclose(self._delta_final(self.o_n), ref, atol=1e-4)

    def test_adjoint_and_finite_difference(self):
        rng = np.random.default_rng(0)
        fw = self.dyn.forward(self.o_n, 1, 0)
        sF = self.dyn.decision_substep(fw)
        g = self.dec.grad_h(fw["h"][sF], self.c_n)
        sens_ext = self.dyn.vjp_to_ext(fw, g, sF)
        k = 3
        d_o = np.zeros_like(self.o_n)
        d_o[:, k, :] = rng.normal(size=d_o.shape[2]) * 1e-4
        d_ext = np.zeros((self.dyn.n, d_o.shape[0]))
        d_ext[self.dyn.sens, :] = (d_o[:, k, :] @ self.dyn.b_eff).T
        jv = self.dyn.jvp(fw, {k: d_ext})
        lin_fwd = np.sum(g * jv[sF], axis=0)                   # forward-mode
        lin_bwd = np.sum(sens_ext[k] * d_ext, axis=0)           # reverse-mode
        np.testing.assert_allclose(lin_fwd, lin_bwd, rtol=1e-8, atol=1e-12)
        fd = self._delta_final(self.o_n + d_o) - self._delta_final(self.o_n)
        np.testing.assert_allclose(lin_fwd, fd, rtol=5e-3, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
