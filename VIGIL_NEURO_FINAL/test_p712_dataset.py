"""P7.12 checks for a paired intervention with known, different outcomes."""
import unittest

import numpy as np

from p712_dataset import episode_manifest
from pilot_dataset_v3 import rollout_multi_horizon_branches
from rover_sim import RoverSim
from spatial_belief_v2 import FactorizedSpatialBelief


class InterventionTests(unittest.TestCase):
    def test_episode_assignments_are_repeatable(self):
        manifest = episode_manifest()
        self.assertEqual(manifest, episode_manifest())
        self.assertEqual([list(manifest.values()).count(k) for k in ("train", "val", "test")], [48, 6, 6])
        self.assertLess(max(manifest), 72000)

    def test_protected_contact_and_rollback_are_independent_of_action_order(self):
        with RoverSim(scene="post", fault="delay", fault_start_s=0, fault_end_s=2) as sim:
            belief = FactorizedSpatialBelief()
            for _ in range(50):
                obs = sim.step("forward")
                belief.update(obs, action_cmd="forward")
                if sim.evaluator()["x_m"] >= 0.30:
                    break
            initial = sim.evaluator()
            image = obs["rgb"].copy()
            capture = obs["capture_s"]
            first = rollout_multi_horizon_branches(sim, ["forward", "brake"], belief, sensor_only_heading=True)
            second = rollout_multi_horizon_branches(sim, ["brake", "forward"], belief, sensor_only_heading=True)
            self.assertEqual(first, second)
            self.assertEqual(initial, sim.evaluator())
            self.assertEqual(capture, sim.observe()["capture_s"])
            np.testing.assert_array_equal(image, sim.observe()["rgb"])
            self.assertTrue(first["forward"]["protected_body_contact"])
            self.assertFalse(first["brake"]["protected_body_contact"])

