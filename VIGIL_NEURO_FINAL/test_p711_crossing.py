import math
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from ground_range_estimator import CAM_HEIGHT_M, CAM_OFFSET_X_M, CAM_TILT_DOWN_RAD
from p711_crossing import CrossingPlanner, MotionConfirmedPlanner
from t4_t5_vision import DEFAULT_CX, DEFAULT_CY, DEFAULT_FX, DEFAULT_FY


def camera(point, yaw):
    forward = point[0]*math.cos(yaw) + point[1]*math.sin(yaw) - CAM_OFFSET_X_M
    left = -point[0]*math.sin(yaw) + point[1]*math.cos(yaw)
    u = round(DEFAULT_CX - DEFAULT_FX*left/forward)
    v = round(DEFAULT_CY + DEFAULT_FY*math.tan(math.atan2(CAM_HEIGHT_M,forward)-CAM_TILT_DOWN_RAD))
    rgb = np.zeros((96,128,3),np.uint8)
    rgb[15:v+1,max(0,u-7):min(128,u+8),0] = 180
    return rgb


class TrackingTests(unittest.TestCase):
    def test_ground_projection_is_shared_and_reset_per_episode(self):
        planner = MotionConfirmedPlanner()
        obs = dict(capture_s=0., rgb=camera((.48, .02), 0.))
        with patch("p711_crossing.ground_observation", return_value=None) as project:
            planner._ground_point(obs)
            planner._ground_point(obs)
            project.assert_called_once()
            obs["capture_s"] = .1
            planner._ground_point(obs)
            planner.reset()
            planner._ground_point(obs)
            self.assertEqual(project.call_count, 3)

    def simulate(self, moving):
        planner = CrossingPlanner()
        history = []
        for tick in range(12):
            t = tick*.1
            yaw = 0. if moving else .3*math.sin(t*2)
            x = .35*t if moving else 0.
            # Both trajectories meet at (0.7, 0) at t=2 s; the obstacle
            # stays within the camera field during the estimation window.
            target = (.7-x,.32-.16*t if moving else .1)
            occ = SimpleNamespace(pose=np.array([x,0.,yaw]),speed=.35 if moving else 0.)
            obs = dict(time_s=t,capture_s=t,rgb=camera(target,yaw))
            integrity = SimpleNamespace(camera_healthy=True)
            history.append(planner.crossing(obs,occ,integrity,{}))
        return history

    def test_rotation_around_stationary_landmark(self):
        self.assertFalse(any(self.simulate(False)))

    def test_recognizes_lateral_intersection(self):
        self.assertTrue(any(self.simulate(True)))

    def test_retinal_activity_requires_recent_motion_support(self):
        planner = MotionConfirmedPlanner()
        occ = SimpleNamespace(pose=np.zeros(3), speed=.35)
        integrity = SimpleNamespace(camera_healthy=True, imu_gyro_z=0.)
        obs = dict(time_s=2., capture_s=2., rgb=camera((.48, .02), 0.))
        motion = {"residual_lc4": .8}
        self.assertFalse(planner.crossing(obs, occ, integrity, motion))
        self.assertTrue(planner.trace["retinal_alert"])
        planner.track = (1.9, np.array([.48, .02]), np.zeros(2), .08)
        self.assertTrue(planner.crossing(obs, occ, integrity, motion))
        obs["time_s"] = 3.
        self.assertFalse(planner.crossing(obs, occ, integrity, motion))
