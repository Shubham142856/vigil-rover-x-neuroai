"""Experimental sensor-only turn veto for the flat-ground RoverSim development panel."""
import math

import numpy as np

from ground_range_estimator import CAM_HEIGHT_M, CAM_OFFSET_X_M, CAM_TILT_DOWN_RAD
from safety_arbitrator_v2 import ActionFeasibilityChecker
from t4_t5_vision import DEFAULT_CX, DEFAULT_CY, DEFAULT_FX, DEFAULT_FY


class FootprintTurnChecker(ActionFeasibilityChecker):
    """Retain local post sightings when a close obstacle moves below the camera."""
    def __init__(self, check_approach=False, refresh_visible=False):
        super().__init__()
        self.pose = np.zeros(3)
        self.check_approach = check_approach
        self.refresh_visible = refresh_visible
        self.speed = 0.0
        self.sightings = []
        self.last_capture = None
        self.was_touching = False

    def observe_motion(self, obs, previous, dt, healthy):
        speed_cmd = {"forward": 0.35, "slow": 0.12}.get(previous, 0.0)
        yaw_rate = {"left": 1.0, "right": -1.0}.get(previous, 0.0)
        if self.was_touching:
            speed_cmd = yaw_rate = 0.0
        self.was_touching = bool(obs["whisker_left"] or obs["whisker_right"])
        old_speed = self.speed
        measured = obs.get("encoder_speed_m_s")
        self.speed = float(measured if measured is not None else
                           old_speed + np.clip(speed_cmd - old_speed, -0.8 * dt, 0.8 * dt))
        dyaw = float(obs.get("imu_gyro_z") if obs.get("imu_gyro_z") is not None else yaw_rate) * dt
        mid = self.pose[2] + dyaw / 2
        self.pose[:2] += (old_speed + self.speed) * dt / 2 * np.array([math.cos(mid), math.sin(mid)])
        self.pose[2] += dyaw
        now = obs["time_s"]
        self.sightings = [(t, p) for t, p in self.sightings if now - t <= 2.4]
        if not healthy or obs["capture_s"] == self.last_capture or obs["capture_s"] != now:
            return
        self.last_capture = obs["capture_s"]
        rgb = obs["rgb"].astype(float)
        red, green, blue = rgb.transpose(2, 0, 1)
        mask = (red > 55) & (red > 1.65 * green) & (red > 1.65 * blue)
        if self.refresh_visible:
            self._refresh_visible(mask)
        bottom = mask.shape[0] - 1 - np.argmax(mask[::-1], axis=0)
        cols = np.flatnonzero(mask.any(axis=0) & (bottom > DEFAULT_CY) & (bottom < mask.shape[0] - 2))
        if not cols.size:
            return
        elevation = CAM_TILT_DOWN_RAD + np.arctan((bottom[cols] - DEFAULT_CY) / DEFAULT_FY)
        depth = CAM_HEIGHT_M / np.tan(elevation)
        local = np.column_stack((depth + CAM_OFFSET_X_M, depth * (DEFAULT_CX - cols) / DEFAULT_FX))
        yaw = self.pose[2]
        rotation = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
        self.sightings.append((now, local @ rotation + self.pose[:2]))

    def _refresh_visible(self, mask):
        """Release a red landmark when its predicted image patch becomes clear."""
        h, w = mask.shape
        integral = np.pad(mask.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
        yaw = self.pose[2]
        retained = []
        for t, points in self.sightings:
            dx, dy = (points - self.pose[:2]).T
            depth = dx * math.cos(yaw) + dy * math.sin(yaw) - CAM_OFFSET_X_M
            lateral = dy * math.cos(yaw) - dx * math.sin(yaw)
            z = np.maximum(depth, 0.01)
            u = np.rint(DEFAULT_CX - DEFAULT_FX * lateral / z).astype(int)
            v = np.rint(DEFAULT_CY + DEFAULT_FY * np.tan(np.arctan2(CAM_HEIGHT_M, z) - CAM_TILT_DOWN_RAD)).astype(int)
            visible = (depth > 0) & (u >= 3) & (u < w - 3) & (v >= 8) & (v < h - 3)
            keep = np.ones(len(points), dtype=bool)
            x, y = u[visible], v[visible]
            count = (integral[y + 3, x + 4] - integral[y - 8, x + 4]
                     - integral[y + 3, x - 3] + integral[y - 8, x - 3])
            keep[visible] = count > 0
            if keep.any():
                retained.append((t, points[keep]))
        self.sightings = retained

    def feasible_actions(self, actions, belief_snap, obs, integrity, speed_m_s):
        result = super().feasible_actions(actions, belief_snap, obs, integrity, speed_m_s)
        if not self.sightings:
            return result
        obstacles = np.vstack([points for _, points in self.sightings])
        motions = [("left", 1, 0.0), ("right", -1, 0.0)]
        if self.check_approach:
            motions.extend([("forward", 0, 0.35), ("slow", 0, 0.12)])
        for action, sign, target_speed in motions:
            if action not in result or not result[action][0]:
                continue
            x, y, yaw = self.pose
            speed = self.speed
            for tick in range(16 if target_speed else 6):
                target = target_speed if tick < 6 else 0.0
                next_speed = speed + min(0.04, max(-0.04, target - speed))
                travel = 0.025 * (speed + next_speed)
                x += travel * math.cos(yaw + sign * 0.025)
                y += travel * math.sin(yaw + sign * 0.025)
                yaw += sign * 0.05
                speed = next_speed
                dx, dy = (obstacles - [x, y]).T
                longitudinal = dx * math.cos(yaw) + dy * math.sin(yaw)
                lateral = dy * math.cos(yaw) - dx * math.sin(yaw)
                if np.any((np.abs(longitudinal) <= 0.106) & (np.abs(lateral) <= 0.086)):
                    reason = "approach_footprint_overlap" if target_speed else "turn_footprint_overlap"
                    result[action] = False, reason
                    self.last_diagnostics[action].update(allowed=False, rejected_by=[reason])
                    break
                if tick >= 6 and speed <= 0.0:
                    break
        return result
