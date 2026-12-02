"""Regression & Ledger Integrity Tests for E.4-G1 Failure Attribution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parent.parent
E4_G1 = ROOT / "runs" / "e4-g1"
G0_DIR = ROOT / "runs" / "e4-g0-corrected"


class TestE4G1Diagnosis(TestCase):
    def test_raw_search_and_g0_counts_match_artifacts(self):
        ev = json.loads((E4_G1 / "evidence_summary.json").read_text(encoding="utf-8"))
        sr = json.loads((E4_G1 / "search.json").read_text(encoding="utf-8"))
        lb = json.loads((G0_DIR / "leaderboard.json").read_text(encoding="utf-8"))

        self.assertEqual(len(sr), 30)
        self.assertEqual(ev["search_counts"], {"realized_lattice": 18, "expanded": 14, "grid_astar": 12})
        self.assertEqual(ev["union_solved_count"], 23)
        self.assertEqual(len(ev["priority_new5"]), 5)
        self.assertEqual(len(ev["unsolved_7"]), 7)
        self.assertEqual(len(lb["episodes"]), 240)
        self.assertEqual(ev["unsuccessful_ledger_rows"], 201)

    def test_ledger_complete_and_every_replay_verified(self):
        ledger = json.loads((E4_G1 / "unsuccessful_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(len(ledger), 201)
        self.assertTrue(all("final_cause" in r and r["final_cause"] for r in ledger))
        unsolved_rows = [r for r in ledger if r["episode_category"] == "unsolved_7"]
        self.assertEqual(len(unsolved_rows), 56)
        self.assertTrue(all(r["final_cause"] == "no_solution_found_within_search_budget" for r in unsolved_rows))

        off_rep = json.loads((E4_G1 / "offline_replay_verification.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(off_rep), 60)
        self.assertTrue(all(r["verified"] and r["goal"] and r["collisions"] == 0 for r in off_rep))

    def test_matched_branches_preserve_repeat_exact_parity(self):
        p5 = json.loads((E4_G1 / "priority_5_diagnosis.json").read_text(encoding="utf-8"))["priority_5_records"]
        self.assertEqual(len(p5), 5)
        for ep in p5:
            for m, mc in ep["controllers"].items():
                self.assertTrue(mc["matched_branches_t0"]["branches"]["repeat_exact_parity"], f"{ep['seed']} {m} t0 parity")
                if mc["matched_branches_late"]:
                    self.assertTrue(mc["matched_branches_late"]["branches"]["repeat_exact_parity"], f"{ep['seed']} {m} late parity")

        cc = json.loads((E4_G1 / "cross_controller_disagreements.json").read_text(encoding="utf-8"))["cross_controller_controls"]
        for r in cc:
            self.assertTrue(r["matched_branches_at_div"]["branches"]["repeat_exact_parity"])

    def test_timing_replays_hashes_and_report_agree(self):
        timing = json.loads((E4_G1 / "timing_50ms_serial.json").read_text(encoding="utf-8"))
        for m in ("C_explicit_voi", "E_learned_relational", "A_frozen_e2"):
            self.assertEqual(timing[m]["episodes"], 30)
            self.assertGreater(timing[m]["total_ticks"], 5000)

        hashes = json.loads((E4_G1 / "SHA256.json").read_text(encoding="utf-8"))
        for rel, expected in hashes.items():
            actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"Hash mismatch for {rel}")

        report = (E4_G1 / "E4_G1_PLANNING_DIAGNOSIS_REPORT.md").read_text(encoding="utf-8")
        self.assertIn("no solution found within the search budget", report)
        self.assertIn("23/30", report)
        self.assertIn("--reproduce 912001 right_open_left_blocked E_learned_relational 102 ctrl:F_control_conventional 1", report)
