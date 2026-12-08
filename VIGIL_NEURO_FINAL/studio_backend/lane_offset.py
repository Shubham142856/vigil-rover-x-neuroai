"""Experimental 'side-lane yield' controller for corridor scenes (studio only, NOT validated, NOT promoted).

Sensor-only: dead reckoning from wheel encoder + IMU gyro. Strategy: leave the corridor centre line (where
crossing pedestrians walk), drive along a side lane offset by `lane_y`, stop just past the goal line, hold.
The RealWorldEnv whisker safety brake remains active. No evaluator truth is read.
"""
from __future__ import annotations

import math
from typing import List

CTRL_DT = 1.0 / 20.0


class LaneOffsetController:
    def __init__(self, goal_x: float, lane_y: float = 0.27, stop_margin: float = 0.05, odom_scale: float = 1.0):
        self.goal_x, self.lane_y, self.stop_margin, self.k = goal_x, lane_y, stop_margin, odom_scale
        self.x = self.y = self.yaw = 0.0
        self.done = False

    def _update(self, obs, action):
        v = obs.get("encoder_speed_m_s", 0.0) or 0.0
        w = obs.get("imu_gyro_z", 0.0) or 0.0
        self.yaw += w * CTRL_DT
        self.x += v * math.cos(self.yaw) * CTRL_DT / self.k
        self.y += v * math.sin(self.yaw) * CTRL_DT / self.k

    def act(self, obs) -> str:
        if self.done or self.x >= self.goal_x + self.stop_margin:
            self.done = True
            return "brake"
        # pure-pursuit-ish: aim at a point on the side lane 0.25 m ahead
        tx, ty = self.x + 0.25, self.lane_y
        desired = math.atan2(ty - self.y, tx - self.x)
        err = (desired - self.yaw + math.pi) % (2 * math.pi) - math.pi
        if err > 0.18:
            return "left"
        if err < -0.18:
            return "right"
        return "forward"


def run_episode(sim, goal_x: float, max_steps: int, **kw) -> dict:
    ctl = LaneOffsetController(goal_x, **kw)
    obs = sim.observe()
    actions: List[str] = []
    for _ in range(max_steps):
        a = ctl.act(obs)
        obs = sim.step(a)
        ctl._update(obs, a)
        actions.append(a)
    ev = sim.evaluator()  # scoring only, after the episode
    return {"x_m": ev["x_m"], "y_m": ev["y_m"], "body_collisions": int(ev["body_contact_events"]),
            "actions": "".join(c[0] for c in actions), "odom": [round(ctl.x, 3), round(ctl.y, 3)]}
