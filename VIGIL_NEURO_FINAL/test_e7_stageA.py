"""E.7 Stage A: interventions, statistics, split and preregistration invariants (no training)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e7_analyze as an  # noqa: E402
import e7_stageA as e7  # noqa: E402

RUN = e7.DEFAULT_OUT
DATA = e7.STAGE5_DIR / "e5_stage5_sequences.npz"


class TestChannels(unittest.TestCase):
    def test_emd_layout(self):
        self.assertEqual(len(e7.EMD), 78)
        slots = e7.EMD.reshape(e7.N_SLOTS, -1)
        self.assertEqual(slots.shape, (6, 13))
        self.assertTrue(np.all(np.diff(slots[:, 0]) == 17))  # slots are 17 dims apart
        self.assertFalse(set(e7.LOOM.tolist()) & set(e7.EMD.tolist()))

    def test_train_ablation_zeroes_only_emd(self):
        o = np.random.default_rng(0).normal(size=(3, 9, 171)).astype(np.float32)
        z = e7.emd_zero_raw(o)
        self.assertTrue(np.all(z[..., e7.EMD] == 0))
        keep = np.setdiff1d(np.arange(171), e7.EMD)
        np.testing.assert_array_equal(z[..., keep], o[..., keep])


class TestInterventions(unittest.TestCase):
    def setUp(self):
        self.pid = np.array([5, 5, 9, 9, 11, 11])
        self.o = np.random.default_rng(1).normal(size=(6, 9, 171)).astype(np.float32)
        self.iv = e7.interventions(self.pid, 71203)

    def test_emd_mean(self):
        x = self.iv["emd_mean"](self.o)
        self.assertTrue(np.all(x[:, :, e7.EMD] == 0))
        keep = np.setdiff1d(np.arange(171), e7.EMD)
        np.testing.assert_array_equal(x[:, :, keep], self.o[:, :, keep])

    def test_swap_uses_partner_and_only_emd(self):
        x = self.iv["emd_swap"](self.o)
        np.testing.assert_array_equal(x[0][:, e7.EMD], self.o[1][:, e7.EMD])
        np.testing.assert_array_equal(x[1][:, e7.EMD], self.o[0][:, e7.EMD])
        keep = np.setdiff1d(np.arange(171), e7.EMD)
        np.testing.assert_array_equal(x[:, :, keep], self.o[:, :, keep])

    def test_time_shuffle_is_permutation_not_identity(self):
        x = self.iv["emd_time_shuffle"](self.o)
        for i in range(len(x)):
            self.assertFalse(np.array_equal(x[i][:, e7.EMD], self.o[i][:, e7.EMD]))
            np.testing.assert_allclose(np.sort(x[i][:, e7.EMD], axis=0), np.sort(self.o[i][:, e7.EMD], axis=0))

    def test_loom_mean_only_looming(self):
        x = self.iv["loom_mean"](self.o)
        self.assertTrue(np.all(x[:, :, e7.LOOM] == 0))
        keep = np.setdiff1d(np.arange(171), e7.LOOM)
        np.testing.assert_array_equal(x[:, :, keep], self.o[:, :, keep])


class TestStatistics(unittest.TestCase):
    def test_collision_labels(self):
        q = np.array([[[0, 1, 0, 0, 0], [0, 0, 0, 0, 0]], [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]], float)
        m = np.array([[[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], [[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]], float)
        lab = e7.collision_labels(q, m)
        self.assertEqual(lab[0, 0], 1.0)
        self.assertEqual(lab[0, 1], 0.0)
        self.assertTrue(np.isnan(lab[1, 0]))

    def test_calibration_perfect_and_base(self):
        y = np.array([0, 1, 0, 1, np.nan])
        c = e7.calibration(np.array([0, 1, 0, 1, 0.3]), y, 0.5)
        self.assertEqual(c["n"], 4)
        self.assertEqual(c["brier"], 0.0)
        self.assertEqual(c["brier_skill"], 1.0)
        self.assertEqual(c["ece10"], 0.0)

    def test_pair_bootstrap_clusters_pairs(self):
        pid = np.repeat(np.arange(20), 2)
        x = np.tile([0.1, 0.1], 20)
        b = an.pair_boot(x, pid)
        self.assertEqual(b["n_pairs"], 20)
        self.assertAlmostEqual(b["estimate"], 0.1)
        self.assertEqual(b["ci95"], [0.1, 0.1])
        b0 = an.pair_boot(np.zeros(40), pid)
        self.assertGreater(b0["p_signflip_one_sided"], 0.5)
        sub = an.pair_boot(x, pid, keep={0, 1, 2})
        self.assertEqual(sub["n_pairs"], 3)

    def test_gmean(self):
        self.assertAlmostEqual(an.gmean([2.0, 8.0]), 4.0)


@unittest.skipUnless(DATA.exists(), "Stage 5 dataset missing")
class TestSplits(unittest.TestCase):
    def test_dev_fit_sel(self):
        with np.load(DATA) as d:
            arr = {k: d[k] for k in d.files if k.startswith("dev_all")}
        fit, sel, sel_pids = e7.dev_fit_sel(arr)
        pid = arr["dev_all_pair_idx"]
        self.assertFalse(set(pid[fit].tolist()) & set(pid[sel].tolist()))
        self.assertEqual(sorted(set(pid[sel].tolist())), sel_pids)
        self.assertEqual(int(sel.sum()), 2 * len(sel_pids))


@unittest.skipUnless((RUN / "PREREGISTRATION.json").exists(), "run e7_preregister.py first")
class TestPreregistration(unittest.TestCase):
    def setUp(self):
        self.pre = json.loads((RUN / "PREREGISTRATION.json").read_text(encoding="utf-8"))

    def test_frozen_rules_present(self):
        self.assertEqual(self.pre["primary_endpoint"]["pass_if"], "Delta_A >= 0.05 AND 95% CI lower bound > 0")
        self.assertEqual(self.pre["seeds"], list(e7.SEEDS))
        self.assertEqual(set(self.pre["arms"]), set(e7.ARMS))
        self.assertEqual(set(self.pre["verdict_rules"]) >= {"PASS", "HOLD", "FAIL"}, True)

    def test_param_matched_control(self):
        a = self.pre["arms"]["A_RelayDN"]["trainable_params"]
        i = self.pre["arms"]["I_DenseRec_ParamMatched"]["trainable_params"]
        self.assertLess(abs(i - a) / a, 0.01)

    def test_inputs_unchanged(self):
        import e5_stage5_experiment as s5
        for g, h in self.pre["graph_cache_sha256"].items():
            self.assertEqual(s5._sha256_file(e7.DEFAULT_CACHE_DIR / f"{g}.npz"), h)
        self.assertEqual(s5._sha256_file(DATA), self.pre["dataset_sha256"])

    def test_foundation_passed(self):
        f = json.loads((RUN / "foundation_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(f["all_pass"])
        self.assertTrue(f["transmission_reproduction"]["identical_within_1e-9"])

    def test_prereg_refuses_after_results(self):
        import e7_preregister as pr
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "per_run").mkdir()
            (Path(t) / "per_run" / "x.json").write_text("{}")
            with self.assertRaises(SystemExit):
                pr.main(["--out-dir", t, "--skip-transmission-rerun"])


if __name__ == "__main__":
    unittest.main()
