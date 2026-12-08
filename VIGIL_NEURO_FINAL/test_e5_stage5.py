"""Unit, numerical gradient, symmetry, and warmup-replay tests for Stage 5 V2 benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e5_stage5_experiment as s5
from e4_bio_crossing_worlds import SEALED_SEEDS
from malecns_batch_learn import DEFAULT_CACHE_DIR


class TestE5Stage5(unittest.TestCase):
    def test_dense_recurrent_v2_online_matches_batch_and_gradients(self) -> None:
        rng = np.random.default_rng(71203)
        net = s5.DenseRecurrentV2Baseline(n_hidden=16, state_dim=171, cand_dim=18, latent_dim=8, seed=71203)
        o_seq = rng.normal(0.0, 0.4, size=(4, 9, 171)).astype(np.float32)
        c_fin = rng.normal(0.0, 0.4, size=(4, 18)).astype(np.float32)
        yq = (rng.uniform(size=(4, 5)) > 0.6).astype(np.float32)
        ym = np.ones((4, 5), dtype=np.float32)
        yp = rng.normal(0.0, 0.5, size=4).astype(np.float32)
        yu = rng.normal(0.0, 0.5, size=4).astype(np.float32)
        yv = (rng.uniform(size=4) > 0.5).astype(np.float32)
        ymot = rng.normal(0.0, 0.5, size=(4, 4)).astype(np.float32)
        ynxt = rng.normal(0.0, 0.5, size=(4, 24)).astype(np.float32)

        # Online sequential inference matches batch forward pass within float32 tolerance
        _, _, batch_preds = net.forward_sequence_and_grads(o_seq, c_fin)
        for i in range(o_seq.shape[0]):
            net.reset_online_state()
            z_lat = None
            for t in range(o_seq.shape[1]):
                z_lat = net.step_observation(o_seq[i, t])
            dec = net.decode_candidates(z_lat, c_fin[i : i + 1])
            self.assertLess(float(np.max(np.abs(dec["r_cum"][0] - batch_preds["r_cum"][i]))), 1e-5)
            self.assertLess(float(np.max(np.abs(dec["pred_util"][0] - batch_preds["pred_util"][i]))), 1e-5)

        # Central finite-difference check across every parameter tensor
        loss0, grads, _ = net.forward_sequence_and_grads(
            o_seq, c_fin, y_surv_q=yq, y_surv_m=ym, y_prog=yp, y_util=yu, y_viab=yv, y_motion=ymot, y_next_obs=ynxt
        )
        self.assertTrue(np.isfinite(loss0))
        eps = 2.5e-3
        coord_rng = np.random.default_rng(19)
        for pname, pval in net.params.items():
            flat = pval.reshape(-1)
            gflat = grads[pname].reshape(-1)
            picks = coord_rng.choice(len(flat), size=min(4, len(flat)), replace=False)
            for idx in picks:
                orig = float(flat[idx])
                flat[idx] = orig + eps
                lp, _, _ = net.forward_sequence_and_grads(
                    o_seq, c_fin, y_surv_q=yq, y_surv_m=ym, y_prog=yp, y_util=yu, y_viab=yv, y_motion=ymot, y_next_obs=ynxt
                )
                flat[idx] = orig - eps
                lm, _, _ = net.forward_sequence_and_grads(
                    o_seq, c_fin, y_surv_q=yq, y_surv_m=ym, y_prog=yp, y_util=yu, y_viab=yv, y_motion=ymot, y_next_obs=ynxt
                )
                flat[idx] = orig
                num_g = (lp - lm) / (2.0 * eps)
                ana_g = float(gflat[idx])
                if max(abs(num_g), abs(ana_g)) > 5e-4:
                    rel_err = abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-8)
                    self.assertLess(rel_err, 0.03, msg=f"Grad mismatch on {pname}[{idx}]: num={num_g} ana={ana_g}")

    def test_mirror_involution_and_direction_ablation(self) -> None:
        rng = np.random.default_rng(2026)
        o_seq = rng.normal(0.0, 1.0, size=(3, 9, 171)).astype(np.float32)
        c_fin = rng.normal(0.0, 1.0, size=(3, 18)).astype(np.float32)
        y_mot = rng.normal(0.0, 1.0, size=(3, 4)).astype(np.float32)

        o_m1, c_m1, y_m1 = s5.mirror_sequence_sample_batch(o_seq, c_fin, y_mot)
        o_m2, c_m2, y_m2 = s5.mirror_sequence_sample_batch(o_m1, c_m1, y_m1)
        self.assertLess(float(np.max(np.abs(o_m2 - o_seq))), 1e-6)
        self.assertLess(float(np.max(np.abs(c_m2 - c_fin))), 1e-6)
        self.assertLess(float(np.max(np.abs(y_m2 - y_mot))), 1e-6)

        o_abl = s5.ablate_sequence_inputs(o_seq)
        t_view = o_abl[:, :, 53:155].reshape(3, 9, 6, 17)
        # res_h [0:3], res_v [6:9], raw_h [9:12] zeroed; res_e [3:6] symmetrically averaged
        self.assertEqual(float(np.max(np.abs(t_view[:, :, :, 0:3]))), 0.0)
        self.assertEqual(float(np.max(np.abs(t_view[:, :, :, 6:12]))), 0.0)
        self.assertLess(float(np.max(np.abs(t_view[:, :, :, 3] - t_view[:, :, :, 5]))), 1e-6)

    def test_pack_history_targets_and_rewire_mode3_restore(self) -> None:
        fake_pair = {
            "specs": {"A": {"goal_xy": [2.0, 0.0]}},
            "outcomes": {
                "A_go": {"first_contact": 8, "ticks": 45, "goal": False, "final_dist_m": 0.9},
                "A_wait": {"first_contact": None, "ticks": 90, "goal": True, "final_dist_m": 0.1},
            },
        }
        tgs = s5._pack_history_targets(fake_pair, "A")
        self.assertEqual(tgs["goal_pair"].tolist(), [0.0, 1.0])
        self.assertEqual(tgs["q_pair"][0].tolist(), [0.0, 1.0, 0.0, 0.0, 0.0])  # tick 8 hits horizon index 1 (10 ticks)
        self.assertEqual(tgs["m_pair"][0].tolist(), [1.0, 1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(tgs["util_pair"][0]), -1.0, places=5)
        self.assertGreater(float(tgs["util_pair"][1]), 0.9)

        if DEFAULT_CACHE_DIR.exists():
            net, info = s5._make_v2_model("MaleCNS_V2_Full", seed=71203, subgraph_name="mode3_realtime_sub")
            self.assertEqual(info["rewired_seed"], None)
            rng = np.random.default_rng(7)
            o_t = rng.normal(0.0, 0.5, size=(171,)).astype(np.float32)
            c_t = rng.normal(0.0, 0.5, size=(2, 18)).astype(np.float32)
            net.reset_online_state()
            z0 = net.step_observation(o_t)
            dec0 = net.decode_candidates(z0, c_t)

            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / "w.npz"
                np.savez_compressed(ckpt, **net.params)
                net2, _ = s5._make_v2_model("MaleCNS_V2_Full", seed=71203, subgraph_name="mode3_realtime_sub")
                with np.load(ckpt, allow_pickle=False) as d:
                    net2.params = {k: np.array(d[k], copy=True) for k in net2.params}
                net2.reset_online_state()
                z1 = net2.step_observation(o_t)
                dec1 = net2.decode_candidates(z1, c_t)
                self.assertLess(float(np.max(np.abs(dec1["pred_util"] - dec0["pred_util"]))), 1e-6)

            m2_net, m2_info = s5._make_v2_model("MaleCNS_V2_Mode2", seed=71203)
            self.assertEqual(m2_info["subgraph"], "mode2_functional_reduced")
            self.assertEqual(m2_net.n_nodes, 5177)

        # Verify relative display path never raises ValueError inside or outside workspace root
        self.assertEqual(s5._rel_display(s5.ROOT / "runs" / "x"), "runs/x")
        self.assertTrue(len(s5._rel_display(Path("runs/e5-stage5-smoke"))) > 0)

    def test_single_history_warmup_replay_endpoint_parity(self) -> None:
        dp_path = s5.DEFAULT_BENCHMARK_DIR / "decisive_pairs.json"
        if not dp_path.exists():
            self.skipTest("E5 benchmark directory missing")
        dp = json.loads(dp_path.read_text(encoding="utf-8"))
        p0 = dp["dev_all_observable"][0]
        self.assertNotIn(int(p0["seed"]), SEALED_SEEDS)
        out = s5._replay_warmup_history_job((p0["specs"]["A"], p0["endpoint_sha256"], "dev_all", 0))
        self.assertEqual(out["o_seq"].shape, (9, 171))
        self.assertEqual(out["c_pair"].shape, (2, 18))
        self.assertEqual(out["y_motion_4"].shape, (4,))
        self.assertEqual(out["y_next_24"].shape, (24,))
        self.assertTrue(np.all(np.isfinite(out["o_seq"])))
        self.assertTrue(np.all(np.isfinite(out["c_pair"])))
        # Ensure go_now and wait_then candidate action indicators differ
        self.assertGreater(float(np.linalg.norm(out["c_pair"][0] - out["c_pair"][1])), 0.5)


if __name__ == "__main__":
    unittest.main()
