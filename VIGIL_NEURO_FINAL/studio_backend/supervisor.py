"""Experimental mission supervisor layered on top of the frozen P7.10 controller (studio only).

P7.10 is run unmodified; this layer sits between the controller and the actuators (the same place the
RealWorldEnv whisker brake sits) and may replace the commanded action. It sees ONLY onboard sensor data:
wheel-encoder speed, IMU gyro z and whiskers. It never reads evaluator truth (pose, contacts, actor states).

Validation status: experimental / diagnostic_only. Not promoted; P7.10 remains the operational baseline.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

CTRL_DT = 1.0 / 20.0
# commanded-speed model used only when the simulator provides no encoder (RoverSim worlds)
_CMD_SPEED = {"forward": 0.35, "slow": 0.12, "brake": 0.0, "left": 0.0, "right": 0.0}
_CMD_TURN = {"left": 1.0, "right": -1.0}


class MissionSupervisor:
    """Sensor-only dead reckoning + mission rules.

    goal hold: once odometry says the rover is past the goal line (+ margin), hold 'brake' so the
    rover does not keep driving into traffic after the mission is complete.
    """

    # Dead-reckoning over-reads distance (wheel slip, bumps): measured odom/true = 1.07 mean, up to ~1.3-1.4
    # on the development seeds. The hold therefore fires at odom >= odom_scale * goal_x + margin so the
    # true position is past the line in nearly all runs, while still stopping well before downstream traffic.
    def __init__(self, goal_x: float, goal_margin_m: float = 0.04, odom_scale: float = 1.3):
        self.goal_x = float(goal_x) * float(odom_scale)
        self.margin = float(goal_margin_m)
        self.x = self.y = self.yaw = 0.0
        self.goal_hold = False
        self.overrides = 0
        self.last_reason: Optional[str] = None

    def update_odometry(self, obs: Dict[str, Any], action: str) -> None:
        v = obs.get("encoder_speed_m_s")
        w = obs.get("imu_gyro_z")
        if v is None:
            v = _CMD_SPEED.get(action, 0.0)
        if w is None:
            w = _CMD_TURN.get(action, 0.0)
        self.yaw += float(w) * CTRL_DT
        self.x += float(v) * math.cos(self.yaw) * CTRL_DT
        self.y += float(v) * math.sin(self.yaw) * CTRL_DT

    def filter(self, action: str) -> str:
        if not self.goal_hold and self.x >= self.goal_x + self.margin:
            self.goal_hold = True
        if self.goal_hold and action != "brake":
            self.overrides += 1
            self.last_reason = "supervisor:goal_hold (odometry past goal line)"
            return "brake"
        self.last_reason = None
        return action


class SupervisedSim:
    """Proxy around a simulator: step(action) is filtered by the supervisor; everything else delegates."""

    def __init__(self, sim, supervisor: MissionSupervisor):
        object.__setattr__(self, "_sim", sim)
        object.__setattr__(self, "_sup", supervisor)

    def __getattr__(self, name):
        return getattr(self._sim, name)

    def __setattr__(self, name, value):
        setattr(self._sim, name, value)

    def step(self, action):
        applied = self._sup.filter(action)
        obs = self._sim.step(applied)
        self._sup.update_odometry(obs, applied)
        return obs


class SupervisedCtx:
    """Context-manager wrapper so it can be used as run_matched_episode(world_factory=...)."""

    def __init__(self, ctx, goal_x: float, **kw):
        self.ctx = ctx
        self.goal_x = goal_x
        self.kw = kw
        self.supervisor: Optional[MissionSupervisor] = None

    def __enter__(self):
        sim = self.ctx.__enter__()
        self.supervisor = MissionSupervisor(self.goal_x, **self.kw)
        return SupervisedSim(sim, self.supervisor)

    def __exit__(self, *a):
        return self.ctx.__exit__(*a)
