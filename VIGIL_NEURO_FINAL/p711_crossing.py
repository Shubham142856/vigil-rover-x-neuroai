"""Experimental sensor-only crossing guard for the rendered high-visibility actors."""
from collections import deque
import math

import numpy as np
from scipy.ndimage import find_objects, label

from ground_range_estimator import CAM_HEIGHT_M, CAM_OFFSET_X_M, CAM_TILT_DOWN_RAD
from p711_safety import EmergencyBrakePlanner
from t4_t5_vision import DEFAULT_CX, DEFAULT_CY, DEFAULT_FX, DEFAULT_FY


def ground_observation(rgb):
    """Local ground point and apparent half-width; reject clipped ground contacts."""
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    mask = (r > 55) & (r > 1.65 * g) & (r > 1.65 * b)
    components, _ = label(mask)
    objects = [s for s in find_objects(components) if s and s[0].stop-s[0].start >= 8
               and s[1].stop-s[1].start >= 5]
    if not objects:
        return None
    rows, cols = max(objects, key=lambda s: (s[0].stop-s[0].start)*(s[1].stop-s[1].start))
    bottom = rows.stop - 1
    if bottom >= rgb.shape[0]-2 or bottom < DEFAULT_CY+3:
        return None
    depth = CAM_HEIGHT_M / math.tan(CAM_TILT_DOWN_RAD + math.atan((bottom-DEFAULT_CY)/DEFAULT_FY))
    center = (cols.start + cols.stop - 1)/2
    return np.array([depth+CAM_OFFSET_X_M, depth*(DEFAULT_CX-center)/DEFAULT_FX]), depth*(cols.stop-cols.start)/(2*DEFAULT_FX)


class CrossingPlanner(EmergencyBrakePlanner):
    """Fit ground-plane velocity over distinct captures; test relative swept paths."""
    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.history = deque()
        self.last_capture = None
        self.track = None
        self.trace = {}

    def reset(self):
        super().reset()
        self.history.clear()
        self.last_capture = self.track = None
        self._ground_stamp = None
        self._cached_ground = None
        self.trace = {}

    def crossing(self, obs, occ, integrity, vis):
        now = obs["time_s"]
        stamp = obs["capture_s"]
        pose = occ.pose
        heading = np.array([math.cos(pose[2]), math.sin(pose[2])])
        left = np.array([-heading[1], heading[0]])
        self.trace = dict(visible=False, confirmed=False)
        if integrity.camera_healthy and stamp is not None and stamp != self.last_capture:
            self.last_capture = stamp
            obj = self._ground_point(obs)
            if obj is not None:
                local, width = obj
                point = pose[:2] + local[0]*heading + local[1]*left
                self.trace.update(visible=True, range_m=float(local[0]))
                if self.history and (stamp-self.history[-1][0] > .35 or
                                     np.linalg.norm(point-self.history[-1][1]) > .25):
                    self.history.clear()
                self.history.append((stamp, point))
                while self.history and stamp-self.history[0][0] > .65:
                    self.history.popleft()
                if len(self.history) >= 4 and stamp-self.history[0][0] >= .29:
                    times = np.array([v[0] for v in self.history])
                    points = np.stack([v[1] for v in self.history])
                    t = times-times.mean()
                    velocity = (t @ points)/(t @ t)
                    residual = points-points.mean(axis=0)-t[:, None]*velocity
                    error = np.sqrt(np.mean(residual**2))
                    if .11 < np.linalg.norm(velocity) < 1.5 and error < .055:
                        self.track = (stamp, point.copy(), velocity, width)
                        self.trace.update(confirmed=True)
        if self.track is None:
            return False
        ts, point, velocity, width = self.track
        age = now-ts
        if age > 1.0:
            return False
        horizon = np.linspace(0, 1.5, 16)
        future = point + (age+horizon[:,None])*velocity
        path = pose[:2] + horizon[:,None]*max(.22, occ.speed)*heading
        margin = np.linalg.norm(future-path, axis=1).min() - (.17 + min(.22, width) + .06*age)
        self.trace.update(margin_m=float(margin), age_s=age)
        return margin <= 0

    def _ground_point(self, obs):
        # The tracker and retinal pathway consume the same delivered frame.
        # Invalid timestamps cannot identify a frame across decisions.
        stamp = obs.get("capture_s")
        if stamp is None:
            return ground_observation(obs["rgb"])
        if stamp != getattr(self, "_ground_stamp", None):
            self._cached_ground = ground_observation(obs["rgb"])
            self._ground_stamp = stamp
        return self._cached_ground

    def _dynamic_threat_check(self, obs, belief_snap, integrity, vis_out, speed_m_s,
                              prev_action="brake", ipm_out=None):
        if self.crossing_alert:
            return True, True, "predicted_crossing"
        return super()._dynamic_threat_check(obs, belief_snap, integrity, vis_out, speed_m_s,
                                             prev_action, ipm_out)

    def step(self, obs, occ_map, belief_snap, integrity, vis_out, *args, **kwargs):
        self.crossing_alert = self.crossing(obs, occ_map, integrity, vis_out)
        return super().step(obs, occ_map, belief_snap, integrity, vis_out, *args, **kwargs)

class RetinalPlanner(CrossingPlanner):
    """Biological-channel ablation using residual lateral flow and looming."""
    def crossing(self, obs, occ, integrity, vis):
        point = self._ground_point(obs) if integrity.camera_healthy else None
        self.trace = {"visible": point is not None}
        if point is None:
            return False
        local, width = point
        lateral = abs(vis.get("lateral_imbalance", 0.))
        expansion = max(vis.get("residual_lc4", 0.), vis.get("residual_lplc2", 0.))
        turning = abs(integrity.imu_gyro_z) > .25
        # Use compensated channels, restricting lateral-only warnings during rotation.
        activity = expansion > .45 or (lateral > .45 and not turning)
        warning = (activity and abs(local[1]) < .18+width and
                   local[0] < .24 + max(0.,occ.speed)*1.5)
        self.trace.update(retinal_motion=bool(activity),retinal_alert=bool(warning))
        return bool(warning)


class CombinedPlanner(CrossingPlanner):
    """Test whether the retinal warning adds protection to the trajectory model."""
    def crossing(self, obs, occ, integrity, vis):
        geometric = super().crossing(obs, occ, integrity, vis)
        geometric_trace = self.trace
        retinal = RetinalPlanner.crossing(self, obs, occ, integrity, vis)
        self.trace = {**geometric_trace, **self.trace}
        return geometric or retinal


class MotionConfirmedPlanner(CombinedPlanner):
    """Use crossing-specific retinal evidence while a motion track is current."""
    def crossing(self, obs, occ, integrity, vis):
        warning = super().crossing(obs, occ, integrity, vis)
        tracked = self.track is not None and 0 <= obs["time_s"] - self.track[0] <= 1.0
        self.trace["motion_supported"] = tracked
        return warning and tracked
