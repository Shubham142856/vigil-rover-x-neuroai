"""Phase E.3 Unit & Integration Tests:
  - Disjoint manifests across 3 world families + sealed final protection
  - Bit-exact pre-reveal indistinguishability across rotated & noisy paired worlds
  - Mirror symmetry & involution of compact relational `(O_t, M_t, H_t, D_t)` features
  - Rotation-invariant goal ROI & zero hardcoded world-coordinate dependence
  - Seed 897102 neural causal pathway probe integrity
  - Safe deadline=0.0ms & camera outage fallback preservation
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest import TestCase

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS
from p712_phase_e3_geometry import (
    GeneralizedNavigationPlanner,
    build_general_lattice,
    compute_goal_corridor_roi,
    goal_kinematics,
)
from p712_phase_e3_relational import CAND_DIM, STATE_DIM, extract_ego_polar_memory, mirror_features
from p712_phase_e3_worlds import FAMILIES, build_e3_manifests, verify_pair_equivalence
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief


class TestPhaseE3(TestCase):
    def test_e3_manifests_disjoint_and_keep_final_sealed(self):
        m = build_e3_manifests()
        tr = {s["seed"] for s in m["train_e3"]}
        va = {s["seed"] for s in m["val_e3"]}
        co = {s["seed"] for s in m["confirm_e3"]}
        fin = set(range(871072, 871096))
        self.assertTrue(tr.isdisjoint(va))
        self.assertTrue(tr.isdisjoint(co))
        self.assertTrue(va.isdisjoint(co))
        self.assertTrue((tr | va | co).isdisjoint(fin))
        for sp_name, rows in m.items():
            fams = {r["family"] for r in rows}
            self.assertEqual(fams, set(FAMILIES), f"{sp_name} missing families")

    def test_rotated_and_noisy_pairs_exact_pre_reveal_indistinguishable(self):
        m = build_e3_manifests()
        # Verify one pair from each of the 3 families in OOD confirm_e3 (rotated + noisy + tinted)
        sample = []
        seen_p = set()
        for fam in FAMILIES:
            for r in m["confirm_e3"]:
                if r["family"] == fam and (r["pair_id"] in seen_p or len([p for p in seen_p if p.startswith(fam)]) == 0):
                    sample.append(r)
                    seen_p.add(r["pair_id"])
        res = verify_pair_equivalence(sample, pre_reveal_steps=5)
        self.assertEqual(res["max_pixel_diff"], 0)
        self.assertEqual(res["max_scalar_diff"], 0.0)
        self.assertTrue(res["strict_indistinguishable"])

    def test_relational_mirror_involution_and_ego_polar_symmetry(self):
        rng = np.random.default_rng(42)
        s = rng.normal(size=(5, STATE_DIM)).astype(np.float32)
        c = rng.normal(size=(5, CAND_DIM)).astype(np.float32)
        ms, mc = mirror_features(s, c)
        mms, mmc = mirror_features(ms, mc)
        np.testing.assert_allclose(s, mms, atol=1e-6)
        np.testing.assert_allclose(c, mmc, atol=1e-6)

        # Ego polar map symmetry under y <-> -y obstacle placement
        occ_l = SensorLocalOccupancyMap()
        occ_r = SensorLocalOccupancyMap()
        ix_obs = int((0.55 - occ_l.x_min) / occ_l.res_m)
        iy_l = int((0.25 - occ_l.y_min) / occ_l.res_m)
        iy_r = int((-0.25 - occ_l.y_min) / occ_l.res_m)
        occ_l.log_odds[ix_obs, iy_l] = 3.0
        occ_l.last_obs_s[ix_obs, iy_l] = 0.5
        occ_r.log_odds[ix_obs, iy_r] = 3.0
        occ_r.last_obs_s[ix_obs, iy_r] = 0.5
        ml = extract_ego_polar_memory(occ_l, now=0.5)[None, :]
        mr = extract_ego_polar_memory(occ_r, now=0.5)[None, :]
        # Reverse 5-bearing axis of 4x5x2 polar array
        ml_flip = ml.reshape(1, 2, 4, 5)[:, :, :, ::-1].reshape(1, 40)
        np.testing.assert_allclose(ml_flip, mr, atol=1e-5)

    def test_goal_roi_rotation_invariance_and_oracle_disjoint(self):
        occ0 = SensorLocalOccupancyMap()
        occ_rot = SensorLocalOccupancyMap()
        theta = 0.42
        occ_rot.pose = np.array([0.0, 0.0, theta])
        # Place identical front blocker at 0.55m ahead of each rover's heading
        for occ, yaw in ((occ0, 0.0), (occ_rot, theta)):
            wx = 0.55 * math.cos(yaw)
            wy = 0.55 * math.sin(yaw)
            ix = int(math.floor((wx - occ.x_min) / occ.res_m))
            iy = int(math.floor((wy - occ.y_min) / occ.res_m))
            occ.log_odds[ix - 1 : ix + 2, iy - 2 : iy + 3] = 2.5
            occ.last_obs_s[ix - 1 : ix + 2, iy - 2 : iy + 3] = 0.5

        roi0 = compute_goal_corridor_roi(occ0, (1.20, 0.0), now=0.5)
        roi_r = compute_goal_corridor_roi(occ_rot, (1.20 * math.cos(theta), 1.20 * math.sin(theta)), now=0.5)
        self.assertTrue(roi0["forward_blocked"])
        self.assertTrue(roi_r["forward_blocked"])
        self.assertAlmostEqual(roi0["d_blk"], roi_r["d_blk"], delta=0.05)
        # Ensure clean lattice symmetry around zero bearing
        cands = build_general_lattice(0.0, 0.0, include_active=True)
        names = {nm for nm, _ in cands}
        for side in ("left", "right"):
            other = "right" if side == "left" else "left"
            self.assertIn(f"view_{side}_9_f10_{other}9_f6", names)
        # Confirm ORACLE_KEYS stay disjoint from dummy sensor packet keys
        dummy_obs_keys = {"time_s", "rgb", "whisker_left", "whisker_right", "brightness", "contrast"}
        self.assertTrue(ORACLE_KEYS.isdisjoint(dummy_obs_keys))

    def test_seed897102_causal_probe_verified_when_present(self):
        probe_path = ROOT / "runs" / "p712-phase-e3" / "seed897102_causal_probe.json"
        if not probe_path.exists():
            self.skipTest("seed897102 probe not generated yet")
        data = json.loads(probe_path.read_text(encoding="utf-8"))
        self.assertTrue(data["branches"]["actual"]["goal"])
        self.assertFalse(data["branches"]["withheld"]["goal"])
        self.assertTrue(data["branches"]["sham"]["goal"])
        ivs = {row["base_arm"] + ":" + row["intervention"]: row for row in data["interventions"]}
        self.assertTrue(ivs["withheld:swap_occ"]["goal"])
        self.assertFalse(ivs["withheld:swap_emb340_only"]["goal"])
        self.assertFalse(ivs["actual:swap_occ"]["goal"])

    def test_deadline_0ms_and_outage_safe_fallback(self):
        pl = GeneralizedNavigationPlanner(mode="E_learned_relational")
        occ = SensorLocalOccupancyMap()
        mon = ObservationIntegrityMonitor()
        sb2 = FactorizedSpatialBelief()
        obs_bad = {
            "time_s": 0.5,
            "rgb": np.zeros((96, 128, 3), dtype=np.uint8),
            "whisker_left": False,
            "whisker_right": False,
            "frame_valid": False,
            "capture_s": None,
            "delivery_s": None,
            "frame_age_s": None,
        }
        irep_bad = mon.step(obs_bad, imu_enabled=True)
        bs_bad = sb2.update(obs_bad)
        act, _ = pl.step(obs_bad, occ, bs_bad, irep_bad, {"spatial_bio_13": np.zeros(13)}, (1.2, 0.0), deadline_ms=0.0)
        self.assertEqual(act, "brake")

        obs_ok = dict(obs_bad, frame_valid=True, capture_s=0.5, delivery_s=0.5, frame_age_s=0.0, rgb=np.full((96, 128, 3), 80, dtype=np.uint8))
        irep_ok = mon.step(obs_ok, imu_enabled=True)
        bs_ok = sb2.update(obs_ok)
        occ.camera_healthy = True
        act2, rsn2 = pl.step(obs_ok, occ, bs_ok, irep_ok, {"spatial_bio_13": np.zeros(13)}, (1.2, 0.0), deadline_ms=0.0)
        self.assertIn(act2, ("forward", "slow", "left", "right", "brake"))
        self.assertIn("deadline_fallback", rsn2)
