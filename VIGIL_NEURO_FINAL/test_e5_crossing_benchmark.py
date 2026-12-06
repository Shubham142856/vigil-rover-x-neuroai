"""Unit and Contract Tests for E5 Paired Motion-History Crossing Benchmark Builder."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_bio_crossing_worlds import SEALED_SEEDS
from e5_crossing_benchmark_builder import (
    WAIT_TICKS,
    audit_pair_outcomes,
    build_candidate_pools,
    make_candidate_spec,
    simulate_branch,
)


class TestE5CrossingBenchmarkBuilder(unittest.TestCase):
    def test_no_sealed_seeds_in_any_candidate_pool(self) -> None:
        """Strictly ensure zero SEALED_SEEDS (871072..871095) appear anywhere in dev/eval/unfiltered pools."""
        pools = build_candidate_pools()
        for bname, items in pools.items():
            for it in items:
                self.assertNotIn(int(it["seed"]), SEALED_SEEDS, f"Sealed seed leaked into {bname}: {it}")

    def test_all_three_families_produce_byte_identical_endpoints_and_motion_diff(self) -> None:
        """Verify History A and B match byte-for-byte at t=0.80s while differing in earlier motion features."""
        pools = build_candidate_pools()
        for fam in ("patrol_reversal_rail", "two_actor_scissors", "pedestrian_cart_corridor"):
            sample = next(x for x in pools["dev_candidates"] if x["family"] == fam)
            spec_a = make_candidate_spec(
                pair_idx=sample["pair_idx"],
                seed=sample["seed"],
                family=fam,
                split_tag="test_unit",
                hist_sign=1,
                side_sign=sample["side_sign"],
                params=sample["params"],
            )
            spec_b = make_candidate_spec(
                pair_idx=sample["pair_idx"],
                seed=sample["seed"],
                family=fam,
                split_tag="test_unit",
                hist_sign=-1,
                side_sign=sample["side_sign"],
                params=sample["params"],
            )
            a_go = simulate_branch(spec_a, wait_ticks=0)
            b_go = simulate_branch(spec_b, wait_ticks=0)
            self.assertEqual(a_go["endpoint"], b_go["endpoint"], f"Endpoint frame mismatch for {fam}")
            self.assertNotEqual(a_go["frame_hashes"][0], b_go["frame_hashes"][0], f"Warmup frame 0 identical for {fam}")
            self.assertNotEqual(a_go["features"], b_go["features"], f"T4/T5 features did not separate A vs B in {fam}")

    def test_observability_validator_flags_unseen_actor_and_hidden_reversal(self) -> None:
        """Confirm unseen_actor and unpredictable_future_reversal probes are strictly rejected."""
        pools = build_candidate_pools()
        unseen_probe = next(x for x in pools["uncertainty_probes"] if x["split_tag"] == "uncertainty_unseen_actor")
        hidden_rev_probe = next(x for x in pools["uncertainty_probes"] if x["split_tag"] == "uncertainty_hidden_reversal")

        for probe, expected_flag in ((unseen_probe, "unseen_actor_1"), (hidden_rev_probe, "unpredictable_future_reversal")):
            spec_a = make_candidate_spec(
                pair_idx=probe["pair_idx"], seed=probe["seed"], family=probe["family"],
                split_tag=probe["split_tag"], hist_sign=1, side_sign=probe["side_sign"], params=probe["params"],
            )
            spec_b = make_candidate_spec(
                pair_idx=probe["pair_idx"], seed=probe["seed"], family=probe["family"],
                split_tag=probe["split_tag"], hist_sign=-1, side_sign=probe["side_sign"], params=probe["params"],
            )
            res = audit_pair_outcomes(
                probe,
                spec_a,
                spec_b,
                simulate_branch(spec_a, 0),
                simulate_branch(spec_a, WAIT_TICKS),
                simulate_branch(spec_b, 0),
                simulate_branch(spec_b, WAIT_TICKS),
            )
            self.assertFalse(res["observable_decisive"])
            self.assertIn(expected_flag, res["flags"])

    def test_cutoff_timeout_diagnostic_preserves_primary_outcome_and_flags_artifact(self) -> None:
        """Ensure pure episode-cutoff timeouts are flagged out of observable decisive labels cleanly."""
        stub_bundle = {"pair_idx": 999, "seed": 962999, "family": "two_actor_scissors", "split_tag": "dev", "side_sign": 1, "params": {}}
        stub_spec = {"reversal_expected": False, "visible_rails": True}
        vis_ok = {"actor_0": [{"visible": True}] * 9, "actor_1": [{"visible": True}] * 9}
        f_a = [[0.1] * 13 for _ in range(9)]
        f_b = [[-0.1] * 13 for _ in range(9)]
        ha = [f"a{i}" for i in range(8)] + ["same_end"]
        hb = [f"b{i}" for i in range(8)] + ["same_end"]

        def _row(goal, hashes, feats, diag=None, fail="none"):
            return {
                "endpoint": "same_end",
                "frame_hashes": hashes,
                "features": feats,
                "actor_visibility": vis_ok,
                "rails_all_visible_frames": 9,
                "goal": goal,
                "failure_reason": fail,
                "diag_extra_time": diag,
            }

        res = audit_pair_outcomes(
            stub_bundle,
            stub_spec,
            stub_spec,
            _row(True, ha, f_a),
            _row(False, ha, f_a, diag={"diagnosis": "pure_episode_cutoff", "goal": True}, fail="timed_out"),
            _row(False, hb, f_b, fail="collided"),
            _row(True, hb, f_b),
        )
        self.assertTrue(res["raw_decisive"])
        self.assertFalse(res["observable_decisive"])
        self.assertIn("cutoff_only_artifact", res["flags"])
        self.assertFalse(res["outcomes"]["A_wait"]["goal"])
        self.assertEqual(res["outcomes"]["A_wait"]["failure_reason"], "timed_out")

    def test_eval_families_produce_byte_identical_endpoints_and_motion_diff(self) -> None:
        """Verify disjoint eval pool covers all 3 families with exact t=0.80s parity and distinct seeds."""
        pools = build_candidate_pools()
        dev_seeds = {int(x["seed"]) for x in pools["dev_candidates"]}
        eval_seeds = {int(x["seed"]) for x in pools["eval_candidates"]}
        self.assertTrue(dev_seeds.isdisjoint(eval_seeds), "Dev and eval pools must not share seeds")
        for fam in ("patrol_reversal_rail", "two_actor_scissors", "pedestrian_cart_corridor"):
            sample = next(x for x in pools["eval_candidates"] if x["family"] == fam)
            spec_a = make_candidate_spec(
                pair_idx=sample["pair_idx"], seed=sample["seed"], family=fam,
                split_tag="test_eval", hist_sign=1, side_sign=sample["side_sign"], params=sample["params"],
            )
            spec_b = make_candidate_spec(
                pair_idx=sample["pair_idx"], seed=sample["seed"], family=fam,
                split_tag="test_eval", hist_sign=-1, side_sign=sample["side_sign"], params=sample["params"],
            )
            a_go = simulate_branch(spec_a, wait_ticks=0)
            b_go = simulate_branch(spec_b, wait_ticks=0)
            self.assertEqual(a_go["endpoint"], b_go["endpoint"], f"Eval endpoint frame mismatch for {fam}")
            self.assertNotEqual(a_go["frame_hashes"][0], b_go["frame_hashes"][0], f"Eval frame 0 identical for {fam}")
            self.assertNotEqual(a_go["features"], b_go["features"], f"Eval T4/T5 features identical for {fam}")

    def test_frozen_benchmark_manifest_contract_invariants(self) -> None:
        """Verify generated frozen benchmark directory satisfies pre-training acceptance gate and invariants."""
        run_dirs = sorted((ROOT / "runs").glob("e5-crossing-benchmark-*"))
        self.assertTrue(run_dirs, "Expected a generated e5-crossing-benchmark-* run directory")
        latest = run_dirs[-1]

        manifest = json.loads((latest / "manifest_frozen.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["gate_passed"])
        self.assertTrue(manifest["sealed_seeds_untouched"])
        dev_d = manifest["denominators"]["dev"]
        self.assertGreaterEqual(dev_d["observable_decisive"], 20)
        self.assertGreaterEqual(dev_d["obs_left"], 4)
        self.assertGreaterEqual(dev_d["obs_right"], 4)
        self.assertGreaterEqual(len([f for f, v in dev_d["by_family"].items() if v["observable_decisive"] > 0]), 2)
        self.assertEqual(manifest["denominators"]["uncertainty_probes"]["observable_decisive"], 0)

        decisive = json.loads((latest / "decisive_pairs.json").read_text(encoding="utf-8"))
        dev_bal = decisive["dev_balanced_manifest"]
        eval_bal = decisive["eval_balanced_manifest"]
        self.assertTrue(dev_bal and eval_bal)
        dev_ids = {int(x["seed"]) for x in dev_bal}
        eval_ids = {int(x["seed"]) for x in eval_bal}
        self.assertTrue(dev_ids.isdisjoint(eval_ids))

        for split_name, rows in (("dev", dev_bal), ("eval", eval_bal)):
            go_wins = 0
            wait_wins = 0
            oracle_wins = 0
            left_n = sum(1 for r in rows if r["mirror_dir"] == "left")
            right_n = sum(1 for r in rows if r["mirror_dir"] == "right")
            self.assertGreaterEqual(left_n, 4, f"{split_name} balanced manifest needs leftward coverage")
            self.assertGreaterEqual(right_n, 4, f"{split_name} balanced manifest needs rightward coverage")
            for r in rows:
                self.assertNotIn(int(r["seed"]), SEALED_SEEDS)
                self.assertTrue(r["endpoint_identical"])
                self.assertTrue(r["observable_decisive"])
                self.assertEqual(r["flags"], [])
                o = r["outcomes"]
                for h_prefix in ("A", "B"):
                    g = bool(o[f"{h_prefix}_go"]["goal"])
                    w = bool(o[f"{h_prefix}_wait"]["goal"])
                    go_wins += int(g)
                    wait_wins += int(w)
                    oracle_wins += int(g or w)
            total_hist = 2 * len(rows)
            self.assertEqual(go_wins, len(rows), f"{split_name} always_go must equal 50%")
            self.assertEqual(wait_wins, len(rows), f"{split_name} always_wait must equal 50%")
            self.assertEqual(oracle_wins, total_hist, f"{split_name} oracle must equal 100%")


if __name__ == "__main__":
    unittest.main()
