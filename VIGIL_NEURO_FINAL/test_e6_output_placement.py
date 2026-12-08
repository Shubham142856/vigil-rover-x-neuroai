"""Invariants of the E.6 output-placement audit and the proposed follow-up arms (reads the saved JSON)."""
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "runs" / "e6-output-placement-v1" / "output_placement.json"
CACHE = ROOT / "data" / "male-cns-v1.0" / "cache"


@unittest.skipUnless(RES.exists(), "run e6_output_placement.py first")
class TestOutputPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads(RES.read_text(encoding="utf-8"))
        cls.fd = cls.r["followup_design"]
        with np.load(CACHE / "mode3_motion_relay_v1.npz") as d:
            cls.var_body = set(d["body_ids"].tolist())
            cls.ro_body = set(d["body_ids"][d["readout_idx"]].tolist())

    def test_readout_composition_sums(self):
        c = self.r["readout_composition"]
        self.assertEqual(sum(c["by_class"].values()), c["n_readout"])
        self.assertEqual(c["n_readout"], 731)

    def test_landing_fractions_sum_to_one(self):
        for k, v in self.r["dn_landing"].items():
            if v["total_synapses"]:
                s = v["on_readout_DNs"] + v["on_DNs_in_variant_not_read_out"] + v["on_DNs_absent_from_variant"]
                self.assertAlmostEqual(s, 1.0, places=3, msg=k)

    def test_followup_arms_matched_and_disjoint(self):
        new, ctrl, drop = set(self.fd["new_dn_body_ids"]), set(self.fd["ctrl_dn_body_ids"]), set(self.fd["dropped_AN_body_ids"])
        k = self.fd["K_new_relay_fed_DNs"]
        self.assertEqual(len(new), k)
        self.assertEqual(len(ctrl), k)
        self.assertEqual(len(drop), k)
        self.assertFalse(new & ctrl)
        self.assertFalse((new | ctrl) & self.var_body)  # added DNs are new nodes
        self.assertTrue(drop <= self.ro_body)  # dropped ANs come from the original readout
        p = self.fd["structural_prediction"]
        for a in ("RelayDN", "CtrlDN", "Variant_original_readout"):
            self.assertEqual(p[a]["n_readout"], 731)
        self.assertEqual(p["RelayDN"]["n_nodes"], p["CtrlDN"]["n_nodes"])

    def test_control_input_size_matched(self):
        q_new, q_ctrl = self.fd["input_synapse_quantiles_new_vs_ctrl"]
        for a, b in zip(q_new, q_ctrl):
            self.assertLess(abs(a - b) / max(a, 1), 0.05)


if __name__ == "__main__":
    unittest.main()
