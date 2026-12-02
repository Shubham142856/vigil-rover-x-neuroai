"""E.4-G4.0 Audit Tests: `learned_evaluator` interface audit, aligned far-goal map ablation, and capability suite integrity."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import TestCase

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g2_planner import ExperimentalE4G2Planner
from p712_phase_d_belief import FactorizedSpatialBelief, ObservationIntegrityMonitor, SensorLocalOccupancyMap
from p712_phase_e3_geometry import GeneralizedNavigationPlanner


class TestE4G4Audit(TestCase):
    def _setup_state(self):
        occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
        mon = ObservationIntegrityMonitor()
        sb2 = FactorizedSpatialBelief()
        obs = {
            "time_s": 0.2,
            "rgb": np.full((96, 128, 3), 80, dtype=np.uint8),
            "capture_s": 0.2,
            "delivery_s": 0.2,
            "frame_age_s": 0.0,
            "frame_valid": True,
            "whisker_left": False,
            "whisker_right": False,
            "brightness": 0.3,
            "contrast": 0.0,
            "obstacle_center": 0.0,
            "looming_center": 0.0,
        }
        irep = mon.step(obs, imu_enabled=True)
        bs = sb2.update(obs)
        occ.update(obs, "brake", bs, irep, compute_metrics=False)
        vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13)}
        return obs, occ, bs, irep, vo

    def test_recording_and_ranking_swap_catches_unused_vs_active_learned_evaluator(self):
        obs, occ, bs, irep, vo = self._setup_state()

        # 1. Confirm E4-G2 C_explicit_voi planner leaves learned_evaluator uninvoked (audited stub behavior)
        calls_g2 = []
        def rec_eval_g2(evaluated, o_m, r_m, v_m):
            calls_g2.append(len(evaluated))
            return {nm: {"p_risk": 0.0, "pred_prog": 0.0, "pred_gain": 0.0, "pred_util": 0.0} for nm, _s, _r in evaluated}

        pl_g2 = ExperimentalE4G2Planner("C_ext_orig")
        pl_g2.step(obs, occ, bs, irep, vo, (1.3, 0.0), learned_evaluator=rec_eval_g2, deadline_ms=float("inf"))
        self.assertEqual(calls_g2, [], "Unexpected call inside explicit-VOI G2 planner")

        # 2. Confirm GeneralizedNavigationPlanner('E_learned_relational') invokes learned_evaluator AND obeys reversed rankings
        calls_e = []
        def make_ranker(favor_side: str):
            def _rank(evaluated, o_m, r_m, v_m):
                calls_e.append(len(evaluated))
                out = {}
                for nm, sq, _res in evaluated:
                    is_target = sq[0] == favor_side
                    out[nm] = {
                        "p_risk": 0.05 if is_target else 0.90,
                        "pred_prog": 2.0 if is_target else -1.0,
                        "pred_gain": 0.5 if is_target else 0.0,
                        "pred_util": 1.5 if is_target else 0.0,
                    }
                return out
            return _rank

        pl_left = GeneralizedNavigationPlanner(mode="E_learned_relational")
        act_left, _ = pl_left.step(obs, occ, bs, irep, vo, (1.3, 0.0), learned_evaluator=make_ranker("left"), deadline_ms=float("inf"))
        pl_right = GeneralizedNavigationPlanner(mode="E_learned_relational")
        act_right, _ = pl_right.step(obs, occ, bs, irep, vo, (1.3, 0.0), learned_evaluator=make_ranker("right"), deadline_ms=float("inf"))
        self.assertEqual(len(calls_e), 2)
        self.assertEqual(act_left, "left")
        self.assertEqual(act_right, "right")
        self.assertNotEqual(act_left, act_right)

    def test_g4_0_artifacts_far_goal_alignment_and_capability_suite(self):
        out = ROOT / "runs" / "e4-g4-0"
        n4_man = json.loads((out / "novel_4_manifest.json").read_text())
        n4_res = json.loads((out / "novel_4_results.json").read_text())
        self.assertEqual(len(n4_man), 4)
        self.assertEqual(len(n4_res), 8)
        for sp in n4_man:
            self.assertNotIn(int(sp["seed"]), range(871072, 871096))

        abl = json.loads((out / "far_goal_ablation.json").read_text())
        ga = abl["grid_alignment_verified"]
        self.assertEqual(ga["res_m"], 0.03)
        self.assertLess(ga["max_center_diff_m"], 1e-12)
        self.assertEqual(
            abl["baseline_map_run"]["init_rgb_sha256"],
            abl["extended_map_run"]["init_rgb_sha256"],
        )
        self.assertTrue((out / "traces" / "far_goal_baseline_map.json.gz").exists())
        self.assertTrue((out / "traces" / "far_goal_extended_map.json.gz").exists())

        cap_man = json.loads((out / "capability_suite_manifest.json").read_text())
        cap_res = json.loads((out / "capability_suite_results.json").read_text())
        cap_tm = json.loads((out / "capability_timing_50ms_serial.json").read_text())
        req_caps = {
            "nearby_goal_open",
            "distant_goal",
            "goal_behind_obstacle",
            "goal_beyond_dead_end",
            "goal_across_moving_traffic",
            "blocked_or_unreachable_goal",
        }
        self.assertEqual({r["capability"] for r in cap_man}, req_caps)
        for sp in cap_man:
            self.assertNotIn(int(sp["seed"]), range(871072, 871096))
        self.assertEqual(len(cap_res), 2 * len(cap_man))
        self.assertEqual(len(cap_tm), 2 * len(cap_man))

        import hashlib
        self.assertTrue((out / "E4_G4_0_AUDIT_REPORT.md").exists())
        hashes = json.loads((out / "SHA256.json").read_text())
        self.assertGreaterEqual(len(hashes), 9)
        for rel, expected in hashes.items():
            p = ROOT / rel
            self.assertTrue(p.exists(), f"Missing hashed file {rel}")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), expected, f"Hash mismatch {rel}")
