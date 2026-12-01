import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from motion_lattice_planner import MotionLatticePlanner
from p711_safety import EmergencyBrakePlanner


class EmergencyBrakeTests(unittest.TestCase):
    def test_close_obstacle_displaces_queue_and_brakes_until_rest(self):
        planner = EmergencyBrakePlanner()
        planner.plan = ["left", "forward"]
        occ = SimpleNamespace(speed=0.30)
        integrity = SimpleNamespace(camera_healthy=True, imu_gyro_z=0.,
                                    imu_gyro_y=0., imu_available=True)
        obs = {"rgb": np.zeros((96, 128, 3), dtype=np.uint8)}
        ipm = dict(obstacle_detected=True, ipm_reliable=True, estimated_clearance_m=0.01)
        trace = {}
        args = (obs, occ, {}, integrity, {})
        with patch.object(MotionLatticePlanner, "step", return_value=("left", "new_plan")) as base:
            self.assertEqual(planner.step(*args, ipm_out=ipm, trace_out=trace)[0], "brake")
            self.assertEqual(planner.plan, [])
            self.assertTrue(trace["stopping"])
            ipm["obstacle_detected"] = False
            occ.speed = 0.1
            self.assertEqual(planner.step(*args, ipm_out=ipm)[0], "brake")
            base.assert_not_called()
            occ.speed = 0.
            self.assertEqual(planner.step(*args, ipm_out=ipm), ("left", "new_plan"))
            base.assert_called_once()
