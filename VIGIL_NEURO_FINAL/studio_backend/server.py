#!/usr/bin/env python3
"""VIGIL Rover X studio backend implementing docs/BACKEND_INTEGRATION_CONTRACT.md (CONTRACT_VERSION 1.0.0).

  HTTP  http://127.0.0.1:8765/api/v1/{health,capabilities,scenes,commands}
  WS    ws://127.0.0.1:8765/ws/telemetry   (handshake, environment_manifest, telemetry_frame, command_ack/error, heartbeat)

Physics authority is PyBullet (RealWorldEnv). The autonomous controller is the FROZEN P7.10 sensor-only lattice
(p710_matched_eval.run_matched_episode, mode "lattice_sensor_only", weights runs/p700-threat-loop/gpu/p700_weights.npz),
run unmodified: the server only wraps the simulator it steps (TapSim) to read state. The tap uses pure PyBullet
queries and the observation the controller itself received, so it consumes no sensor-noise RNG and cannot change
the controller's behaviour. Unknown signals are sent as null (never synthesised).

Run:  python -B VIGIL_NEURO_FINAL/studio_backend/server.py [--port 8765] [--speed 1.0]
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

PKG = Path(__file__).resolve().parent.parent
ROOT = PKG.parent
sys.path.insert(0, str(PKG))
os.chdir(ROOT)  # frozen code resolves weights relative to the repo root

import numpy as np  # noqa: E402
import pybullet as pb  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from PIL import Image  # noqa: E402

import p710_matched_eval as pme  # noqa: E402
from closed_loop_benchmark import build_scenario  # noqa: E402
from evaluation_metrics_v2 import SCENARIO_SPECS  # noqa: E402
from p69_targeted_dataset import UNTOUCHED_WORLD_FAMILIES, build_p69_world  # noqa: E402
from t4_t5_vision import DualPathwayT4T5Vision  # noqa: E402

CONTRACT_VERSION = "1.0.0"
WEIGHTS = ROOT / "runs" / "p700-threat-loop" / "gpu" / "p700_weights.npz"
SCENES: Dict[str, dict] = {
    "warehouse_forklift_cross": {"display": "Warehouse Forklift Cross (RealWorldEnv)", "env_mode": "real_world", "seed": 75000},
    "corridor_pedestrian": {"display": "Corridor Pedestrian (RealWorldEnv)", "env_mode": "real_world", "seed": 75100},
    "outdoor_pothole": {"display": "Outdoor Pothole (RealWorldEnv)", "env_mode": "real_world", "seed": 75200},
    "night_mode": {"display": "Night Mode (RealWorldEnv)", "env_mode": "real_world", "seed": 75300},
    "chicane_slalom": {"display": "Chicane Slalom (held-out family)", "env_mode": "untouched", "seed": 77003},
}
CONTROLLERS = [
    {"id": "p710_baseline", "label": "P7.10 Frozen Operational Baseline (sensor-only lattice)", "validation_status": "frozen_validated",
     "uses_biological_network": False, "available": WEIGHTS.exists(),
     "notes": "p710_matched_eval.run_matched_episode(mode='lattice_sensor_only'), run unmodified; 80-tick (4 s) episodes as in the frozen matched evaluation."},
    {"id": "manual", "label": "Manual teleoperation", "validation_status": "diagnostic_only", "uses_biological_network": False,
     "available": True, "notes": "Actions from the client; RealWorldEnv whisker safety brake still applies."},
    {"id": "oracle_dodge_demo", "label": "Oracle Dodge DEMO (hardcoded, uses sim ground truth)", "validation_status": "diagnostic_only",
     "uses_biological_network": False, "available": True,
     "notes": "User-authorized hardcoded demo, NOT deployable: steers hand-designed side-lane waypoints using the simulator's "
              "ground-truth rover pose and waits for the scripted pedestrian by tick count. Never reads actor positions. "
              "Held-out 40 seeds @80 ticks: corridor 39/40, night 39/40, pothole 35/40, warehouse 35/40, 0 contacts. "
              "Not available for chicane_slalom (use P7.10: 40/40). P7.10 remains the frozen baseline."},
    {"id": "malecns_v2_relaydn", "label": "MaleCNS RelayDN (E.7)", "validation_status": "diagnostic_only", "uses_biological_network": True,
     "available": False, "notes": "Not promoted: E.7 Stage A and looming test are HOLD. Offline research only."},
]
# Reset without an explicit seed cycles through development seeds base+0..base+39 (sealed 871072..871095 never used).
DEV_SEED_SPAN = 40
# 80 ticks (4 s) = the canonical frozen protocol: p710_matched_eval --max-steps default and p710_studio.py.
# (120 is only used by the generalization / contact-replay stress runs.) Override with --max-steps.
MAX_STEPS = 80


class StopEpisode(Exception):
    pass


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _quat_from_yaw(yaw: float) -> List[float]:
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def _jpeg_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _dyn(sim) -> list:
    return list(getattr(sim, "_dynamic_objs", []))


def _statics(sim) -> list:
    seen, out = set(), []
    for b in list(getattr(sim, "_static_bodies", [])) + list(getattr(sim, "solids", [])):
        if int(b) not in seen:
            seen.add(int(b))
            out.append(int(b))
    return out


def _r(v, n=4):
    return None if v is None else round(float(v), n)


# ----------------------------------------------------------------------------------------------
class Session:
    """Owns the simulation worker thread and broadcasts contract frames to all WebSocket clients."""

    def __init__(self, speed: float):
        self.speed = speed
        self.session_id = f"vigil-pybullet-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        self.git_commit = _git_commit()
        self.scene_id = "warehouse_forklift_cross"
        self.seed = SCENES[self.scene_id]["seed"]
        self.controller_id = "p710_baseline"
        self.control_mode = "autonomous"
        self.status = "idle"
        self.tick = 0
        self.lock = threading.Condition()
        self.paused = False
        self.step_budget = 0
        self.stop_flag = False
        self.manual_action = "brake"
        self.manual_hold = 0
        self.thread: Optional[threading.Thread] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.clients: List[asyncio.Queue] = []
        self.manifest: Optional[dict] = None
        self.last_frame: Optional[dict] = None

    # ---------------- broadcast ----------------
    def publish(self, msg: dict) -> None:
        if msg["type"] == "telemetry_frame":
            self.last_frame = msg
        if msg["type"] == "environment_manifest":
            self.manifest = msg
        if self.loop is None:
            return
        for q in list(self.clients):
            self.loop.call_soon_threadsafe(self._offer, q, msg)

    @staticmethod
    def _offer(q: asyncio.Queue, msg: dict) -> None:
        if q.full():  # drop oldest telemetry so slow clients stay current
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        q.put_nowait(msg)

    # ---------------- control ----------------
    def gate(self) -> None:
        """Called by the sim thread before every control step; blocks while paused."""
        with self.lock:
            while True:
                if self.stop_flag:
                    raise StopEpisode()
                if not self.paused:
                    return
                if self.step_budget > 0:
                    self.step_budget -= 1
                    return
                self.status = "paused"
                self.lock.wait(0.2)

    def start(self) -> None:
        self.stop()
        with self.lock:
            self.stop_flag, self.paused, self.step_budget, self.tick = False, False, 0, 0
            self.status = "running"
        if self.control_mode == "manual":
            target = self._run_manual
        elif self.controller_id == "oracle_dodge_demo":
            target = self._run_oracle
        else:
            target = self._run_autonomous
        self.thread = threading.Thread(target=self._guard, args=(target,), daemon=True)
        self.thread.start()

    def stop(self) -> None:
        with self.lock:
            self.stop_flag = True
            self.lock.notify_all()
        if self.thread is not None and self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=10)
        self.thread = None

    def _guard(self, fn) -> None:
        try:
            fn()
        except StopEpisode:
            self.status = "idle"
        except Exception as ex:  # noqa: BLE001
            self.status = "error"
            self.publish({"type": "command_error", "request_id": "server", "command": "start", "ok": False, "code": "INTERNAL_ERROR", "error": repr(ex)[:400]})

    # ---------------- world building ----------------
    def _build_world(self, scenario: str, seed: int):
        if scenario in UNTOUCHED_WORLD_FAMILIES:
            return build_p69_world(scenario, seed)
        return build_scenario(scenario, seed, env_mode=SCENES[scenario]["env_mode"])

    def _factory(self):
        sess = self

        class CtxWrap:
            def __init__(self, ctx):
                self.ctx = ctx

            def __enter__(self):
                return TapSim(self.ctx.__enter__(), sess)

            def __exit__(self, *a):
                return self.ctx.__exit__(*a)

        return lambda scenario, seed: CtxWrap(self._build_world(scenario, seed))

    def preview(self) -> None:
        """Publish the scene manifest and an idle tick-0 frame without running a controller (built world is discarded)."""
        try:
            with self._build_world(self.scene_id, self.seed) as sim:
                tap = TapSim(sim, self)
                tap.observe()
        except Exception as ex:  # noqa: BLE001
            self.publish({"type": "command_error", "request_id": "server", "command": "select_scene", "ok": False,
                          "code": "INTERNAL_ERROR", "error": f"preview failed: {ex!r}"[:400]})

    def _run_autonomous(self) -> None:
        rec = pme.run_matched_episode(self.scene_id, "lattice_sensor_only", self.seed, WEIGHTS, SCENES[self.scene_id]["env_mode"],
                                      "studio_live", max_steps=MAX_STEPS, world_factory=self._factory())
        self.status = "collided" if rec["body_collisions"] > 0 else "completed"
        if self.last_frame is not None:
            self.publish({**self.last_frame, "status": self.status, "server_timestamp_ms": int(time.time() * 1000),
                          "action_reason": f"episode_end:goal={rec['collision_free_goal_completion']}"})

    def _run_oracle(self) -> None:
        from studio_backend.oracle_dodge import OracleDodge, default_params
        prm = default_params(self.scene_id)
        goal_x = SCENARIO_SPECS[self.scene_id]["goal_x"]
        ctl = OracleDodge(goal_x, **prm)
        with self._factory()(self.scene_id, self.seed) as sim:
            sim.observe()
            for _ in range(MAX_STEPS):
                sim.step(ctl.act(sim))
            ev = sim.evaluator()
        col = int(ev["body_contact_events"])
        self.status = "collided" if col else "completed"
        if self.last_frame is not None:
            self.publish({**self.last_frame, "status": self.status, "server_timestamp_ms": int(time.time() * 1000),
                          "action_reason": f"episode_end:goal={bool(ev['x_m'] >= goal_x and col == 0)} (oracle demo)"})

    def _run_manual(self) -> None:
        with self._factory()(self.scene_id, self.seed) as sim:
            obs = sim.observe()
            while True:
                with self.lock:
                    act = self.manual_action
                    if self.manual_hold > 0:
                        self.manual_hold -= 1
                        if self.manual_hold == 0:
                            self.manual_action = "brake"
                obs = sim.step(act)
                del obs


class TapSim:
    """Transparent proxy around RealWorldEnv: forwards everything, reads state after each step."""

    def __init__(self, inner, sess: Session):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_sess", sess)
        object.__setattr__(self, "_vision", DualPathwayT4T5Vision())
        object.__setattr__(self, "_last_cap", None)
        object.__setattr__(self, "_neural", None)
        object.__setattr__(self, "_jpeg", None)
        object.__setattr__(self, "_prev_pos", {})
        object.__setattr__(self, "_t_ret", time.perf_counter())
        object.__setattr__(self, "_events_seen", 0)
        object.__setattr__(self, "_collisions", [])
        sess.tick = 0
        sess.publish(self._manifest())

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)

    def observe(self):
        obs = self._inner.observe()
        self._emit("brake", obs, None, None, None)
        return obs

    def step(self, action):
        ctrl_ms = (time.perf_counter() - self._t_ret) * 1000.0
        self._sess.gate()
        t0 = time.perf_counter()
        obs = self._inner.step(action)
        phys_ms = (time.perf_counter() - t0) * 1000.0
        self._sess.tick += 1
        self._emit(action, obs, ctrl_ms if self._sess.control_mode == "autonomous" else None, phys_ms, t0)
        wait = (1.0 / 20.0) / max(self._sess.speed, 1e-3) - (time.perf_counter() - t0)
        if wait > 0:
            time.sleep(wait)
        object.__setattr__(self, "_t_ret", time.perf_counter())
        return obs

    # ---------------- contract payloads ----------------
    def _entity_kind(self, obj) -> str:
        n = type(obj).__name__.lower()
        return "pedestrian" if "pedestrian" in n else ("forklift" if "fork" in n else "cart")

    def _manifest(self) -> dict:
        sim, c = self._inner, self._inner.client
        ents = []
        dyn_bodies = {int(getattr(o, "body_id", getattr(o, "body", -1))) for o in _dyn(sim)}
        for i, bid in enumerate(_statics(sim)):
            if int(bid) in dyn_bodies:
                continue
            try:
                shp = pb.getCollisionShapeData(bid, -1, physicsClientId=c)
                vis = pb.getVisualShapeData(bid, physicsClientId=c)
                pos, q = pb.getBasePositionAndOrientation(bid, physicsClientId=c)
            except Exception:  # noqa: BLE001
                continue
            if not shp or shp[0][2] != pb.GEOM_BOX:
                continue
            half = [float(v) / 2 for v in shp[0][3]]
            ents.append({"entity_id": f"static_{i}", "kind": "static_obstacle", "label": "box", "navigation_relevant": True,
                         "position_pb": [_r(v) for v in pos], "quaternion_pb": [_r(v, 6) for v in q],
                         "geometry": {"shape": "box", "half_extents_m": [_r(v) for v in half],
                                      "rgba": [_r(v, 3) for v in vis[0][7]] if vis else None},
                         "motion_spec": None})
        for i, o in enumerate(_dyn(sim)):
            bid = int(getattr(o, "body_id", getattr(o, "body", -1)))
            pos, q = pb.getBasePositionAndOrientation(bid, physicsClientId=c)
            shp = pb.getCollisionShapeData(bid, -1, physicsClientId=c)
            geom = {"shape": "box", "half_extents_m": [_r(float(v) / 2) for v in shp[0][3]]} if shp and shp[0][2] == pb.GEOM_BOX else {"shape": "cylinder"}
            ms = None
            if hasattr(o, "axis"):
                ms = {"kind": "linear_patrol", "axis": o.axis, "speed_m_s": _r(o.speed), "span_m": _r((o._max - o._min) / 2),
                      "direction": 1 if o.dir > 0 else -1}
            elif hasattr(o, "r"):
                ms = {"kind": "lemniscate", "speed_m_s": _r(getattr(o, "speed", None)), "span_m": _r(o.r)}
            ents.append({"entity_id": f"actor_{i}", "kind": self._entity_kind(o), "label": type(o).__name__, "navigation_relevant": True,
                         "position_pb": [_r(v) for v in pos], "quaternion_pb": [_r(v, 6) for v in q], "geometry": geom, "motion_spec": ms})
        goal_x = SCENARIO_SPECS.get(self._sess.scene_id, {"goal_x": 0.6})["goal_x"]
        return {"type": "environment_manifest", "scene_id": self._sess.scene_id, "display_name": SCENES[self._sess.scene_id]["display"],
                "arena_bounds_pb": {"x_min": -0.5, "x_max": 3.0, "y_min": -1.5, "y_max": 1.5}, "terrain_bump_std_m": None,
                "friction_mu": None, "ambient_lux": _r(getattr(sim, "_base_lux", None), 1), "goal_pb": [goal_x, 0.0],
                "goal_tol_m": 0.0, "goal_semantics": "goal line: goal_reached when rover x >= goal_pb[0] (SCENARIO_SPECS)",
                "entities": ents}

    def _emit(self, action: str, obs: dict, ctrl_ms, phys_ms, t0) -> None:
        sim, c, sess = self._inner, self._inner.client, self._sess
        (x, y, z), yaw = sim.pose()
        lin, ang = pb.getBaseVelocity(sim.rover, physicsClientId=c)
        ev = sim.evaluator()
        now = float(obs["time_s"])
        if int(ev["body_contact_events"]) > self._events_seen:
            self._collisions.append({"tick": sess.tick, "sim_time_s": _r(now, 3), "body_a": "rover_0", "body_b": "unknown_solid",
                                     "contact_point_pb": None, "normal_impulse": None})
            object.__setattr__(self, "_events_seen", int(ev["body_contact_events"]))
        cam_ms = None
        cap = obs.get("capture_s")
        if cap is not None and cap != self._last_cap and obs.get("frame_valid"):
            t_c = time.perf_counter()
            dt_bio = 0.1 if self._last_cap is None else max(0.05, cap - self._last_cap)
            vo = self._vision.step(obs["rgb"], dt_bio, float(obs.get("imu_gyro_z", 0.0)), float(obs.get("imu_gyro_y", 0.0)))
            object.__setattr__(self, "_neural", vo)
            object.__setattr__(self, "_jpeg", _jpeg_b64(obs["rgb"]))
            object.__setattr__(self, "_last_cap", cap)
            cam_ms = (time.perf_counter() - t_c) * 1000.0
        ents = []
        for i, o in enumerate(_dyn(sim)):
            bid = int(getattr(o, "body_id", getattr(o, "body", -1)))
            pos, q = pb.getBasePositionAndOrientation(bid, physicsClientId=c)
            prev = self._prev_pos.get(bid)
            vel = [0.0, 0.0, 0.0] if prev is None else [(pos[k] - prev[k]) * 20.0 for k in range(3)]
            self._prev_pos[bid] = pos
            ents.append({"entity_id": f"actor_{i}", "kind": self._entity_kind(o), "position_pb": [_r(v) for v in pos],
                         "quaternion_pb": [_r(v, 6) for v in q], "linear_velocity_pb": [_r(v) for v in vel], "angular_velocity_pb": [0.0, 0.0, 0.0],
                         "gait_phase_rad": _r(getattr(o, "t", None) * getattr(o, "speed", 0.0)) if hasattr(o, "t") else None})
        goal_x = SCENARIO_SPECS.get(sess.scene_id, {"goal_x": 0.6})["goal_x"]
        vo = self._neural
        health = "healthy" if obs.get("frame_valid") and (obs.get("frame_age_s") or 0.0) <= 0.15 else ("delayed" if obs.get("frame_valid") else "unavailable")
        total = None if ctrl_ms is None or phys_ms is None else ctrl_ms + phys_ms
        frame = {
            "type": "telemetry_frame", "contract_version": CONTRACT_VERSION, "tick": sess.tick, "sim_time_s": _r(now, 3),
            "server_timestamp_ms": int(time.time() * 1000), "status": sess.status, "control_mode": sess.control_mode,
            "controller_id": sess.controller_id, "scene_id": sess.scene_id,
            "rover": {"entity_id": "rover_0", "kind": "rover", "position_pb": [_r(x), _r(y), _r(z)], "quaternion_pb": _quat_from_yaw(yaw),
                      "linear_velocity_pb": [_r(v) for v in lin], "angular_velocity_pb": [_r(v) for v in ang],
                      "wheel_angles_rad": None, "joint_angles_rad": None, "gait_phase_rad": None},
            "goal_pb": [goal_x, 0.0], "goal_distance_m": _r(max(0.0, goal_x - x)), "goal_reached": bool(x >= goal_x),
            "action_command": action, "action_reason": None, "body_contact_active": bool(ev["body_contact"]),
            "total_contact_events": int(ev["body_contact_events"]), "recent_collisions": self._collisions[-5:], "entities": ents,
            "observation": {"frame_index": None if cap is None else int(round(cap * 10)), "capture_s": _r(cap, 3),
                            "delivery_s": _r(obs.get("delivery_s"), 3), "frame_valid": bool(obs.get("frame_valid")),
                            "frame_age_s": _r(obs.get("frame_age_s"), 3), "camera_health": health, "camera_width": 128, "camera_height": 96,
                            "camera_vfov_deg": 66.0, "rgb_jpeg_base64": self._jpeg, "whisker_left": bool(obs.get("whisker_left")),
                            "whisker_right": bool(obs.get("whisker_right")), "brightness": _r(obs.get("brightness")), "contrast": _r(obs.get("contrast")),
                            "imu_gyro_z_rad_s": _r(obs.get("imu_gyro_z")), "imu_gyro_y_rad_s": _r(obs.get("imu_gyro_y")),
                            "imu_accel_x_m_s2": _r(obs.get("imu_accel_x")), "encoder_speed_m_s": _r(obs.get("encoder_speed_m_s"))},
            "occupancy": None, "predicted_trajectories": None,
            "neural": None if vo is None else {
                "model_id": "observer:DualPathwayT4T5Vision", "validation_status": "diagnostic_only",
                "t4_t5_spatial_13": [_r(v) for v in vo.get("spatial_bio_13", [])] or None, "lc4_raw_looming": _r(vo.get("raw_lc4")),
                "lplc2_residual_looming": _r(vo.get("residual_lplc2")), "cx_heading_rad": None, "cx_heading_uncertainty_rad": None,
                "predictive_belief_threat": None, "ipm_clearance_m": None, "ipm_reliable": None, "safety_arbitrator_override": None,
                "safety_reason": None, "malecns_summary": None,
                "note": "computed by a separate observer instance from the same 128x96 onboard frames; not the controller's internal state"},
            "timing": {"physics_step_ms": _r(phys_ms, 3), "camera_render_ms": _r(cam_ms, 3), "neural_inference_ms": None,
                       "planner_ms": _r(ctrl_ms, 3), "total_control_loop_ms": _r(total, 3), "deadline_budget_ms": 50.0,
                       "deadline_missed": None if total is None else bool(total > 50.0)},
            "evaluator_truth": {"true_yaw_rad": _r(yaw), "true_speed_m_s": _r(ev["speed_m_s"]), "min_actor_clearance_m": self._clearance(x, y)},
        }
        sess.publish(frame)

    def _clearance(self, x: float, y: float) -> Optional[float]:
        c, best = self._inner.client, None
        for o in _dyn(self._inner):
            bid = int(getattr(o, "body_id", getattr(o, "body", -1)))
            pos, _ = pb.getBasePositionAndOrientation(bid, physicsClientId=c)
            d = math.hypot(pos[0] - x, pos[1] - y)
            best = d if best is None else min(best, d)
        return _r(best)


# ----------------------------------------------------------------------------------------------
def capabilities() -> dict:
    try:
        import cupy  # noqa: F401
        gpu = bool(cupy.cuda.runtime.getDeviceCount() > 0)
    except Exception:  # noqa: BLE001
        gpu = False
    return {"contract_version": CONTRACT_VERSION, "pybullet_live": True, "gpu_cuda_available": gpu, "supported_scenes": list(SCENES),
            "supported_controllers": CONTROLLERS, "supports_manual_control": True, "supports_goal_reposition": False,
            "supports_obstacle_spawn": False, "supports_dynamic_config": False, "supports_occupancy_grid": False,
            "supports_predicted_trajectories": False, "supports_neural_telemetry": True, "supports_malecns_activations": False,
            "max_camera_fps": 10}


def create_app(speed: float = 1.0) -> FastAPI:
    from contextlib import asynccontextmanager
    sess = Session(speed)

    @asynccontextmanager
    async def lifespan(_app):
        sess.loop = asyncio.get_running_loop()
        await sess.loop.run_in_executor(None, sess.preview)
        yield
        sess.stop()

    app = FastAPI(title="VIGIL Rover X studio backend", version=CONTRACT_VERSION, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.sess = sess

    def handshake() -> dict:
        return {"type": "handshake", "contract_version": CONTRACT_VERSION, "session_id": sess.session_id,
                "server_time_ms": int(time.time() * 1000), "git_commit": sess.git_commit, "capabilities": capabilities(),
                "active_scene_id": sess.scene_id, "active_controller_id": sess.controller_id}

    def handle(req: dict) -> dict:
        rid = str(req.get("request_id", "")) or uuid.uuid4().hex[:8]
        p = req.get("payload") or {}
        cmd = p.get("command")

        def err(code, msg):
            return {"type": "command_error", "request_id": rid, "command": cmd, "ok": False, "code": code, "error": msg}

        def ack(msg=None):
            return {"type": "command_ack", "request_id": rid, "command": cmd, "ok": True, "tick": sess.tick, **({"message": msg} if msg else {})}
        if cmd == "start":
            if sess.controller_id == "oracle_dodge_demo" and sess.control_mode != "manual":
                from studio_backend.oracle_dodge import default_params
                if sess.scene_id not in SCENARIO_SPECS or default_params(sess.scene_id) is None:
                    return err("CONTROLLER_UNAVAILABLE", f"oracle demo has no plan for {sess.scene_id}; use P7.10 here")
            sess.start()
            return ack(f"{sess.controller_id} on {sess.scene_id} seed {sess.seed}")
        if cmd == "pause":
            with sess.lock:
                sess.paused = True
            return ack()
        if cmd == "resume":
            with sess.lock:
                sess.paused = False
                sess.status = "running"
                sess.lock.notify_all()
            return ack()
        if cmd == "reset":
            if "seed" in p:
                sess.seed = int(p["seed"])
            else:  # new layout each reset: next development seed for this scene
                base = SCENES[sess.scene_id]["seed"]
                sess.seed = base + (sess.seed - base + 1) % DEV_SEED_SPAN
            sess.stop()
            sess.status = "idle"
            sess.preview()
            return ack(f"reset; seed {sess.seed}; send start to run")
        if cmd == "step":
            with sess.lock:
                if not sess.paused:
                    return err("INVALID_PAYLOAD", "step is only valid while paused")
                sess.step_budget += int(p.get("count", 1))
                sess.lock.notify_all()
            return ack()
        if cmd == "select_scene":
            sid = p.get("scene_id")
            if sid not in SCENES:
                return err("INVALID_PAYLOAD", f"unknown scene {sid!r}; supported: {list(SCENES)}")
            sess.stop()
            sess.scene_id, sess.seed, sess.status = sid, int(p.get("seed", SCENES[sid]["seed"])), "idle"
            sess.preview()
            return ack(f"scene {sid}; send start to run")
        if cmd == "select_controller":
            cid, mode = p.get("controller_id"), p.get("mode", "autonomous")
            ctl = next((x for x in CONTROLLERS if x["id"] == cid), None)
            if ctl is None or not ctl["available"]:
                return err("CONTROLLER_UNAVAILABLE", f"{cid!r} unavailable")
            sess.stop()
            sess.controller_id = cid
            sess.control_mode = "manual" if cid == "manual" else mode
            sess.status = "idle"
            return ack(f"{cid} ({sess.control_mode}); send start to run")
        if cmd == "manual_control":
            if sess.control_mode != "manual":
                return err("INVALID_PAYLOAD", "select_controller manual first")
            act = p.get("action")
            if act not in ("forward", "slow", "brake", "left", "right"):
                return err("INVALID_PAYLOAD", f"bad action {act!r}")
            with sess.lock:
                sess.manual_action, sess.manual_hold = act, int(p.get("hold_ticks", 0))
            return ack()
        if cmd in ("reposition_goal", "spawn_obstacle", "remove_obstacle", "configure_moving_obstacle"):
            return err("UNSUPPORTED_CAPABILITY", "frozen benchmark worlds are not editable in v1 (see capabilities)")
        return err("INVALID_PAYLOAD", f"unknown command {cmd!r}")

    @app.get("/api/v1/health")
    def health():
        return {"ok": True, "contract_version": CONTRACT_VERSION, "python": sys.version.split()[0], "pybullet": True,
                "pytorch": False, "status": sess.status, "session_id": sess.session_id}

    @app.get("/api/v1/capabilities")
    def caps():
        return capabilities()

    @app.get("/api/v1/scenes")
    def scenes():
        return [{"scene_id": k, "display_name": v["display"], "default_seed": v["seed"],
                 "goal_x": SCENARIO_SPECS.get(k, {}).get("goal_x")} for k, v in SCENES.items()]

    @app.post("/api/v1/commands")
    def commands(req: Dict[str, Any]):
        return handle(req)

    @app.websocket("/ws/telemetry")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        sess.clients.append(q)
        await websocket.send_json(handshake())
        if sess.manifest:
            await websocket.send_json(sess.manifest)
        if sess.last_frame:
            await websocket.send_json(sess.last_frame)

        async def pump():
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    msg = {"type": "heartbeat", "server_time_ms": int(time.time() * 1000), "status": sess.status, "tick": sess.tick}
                await websocket.send_json(msg)
        sender = asyncio.create_task(pump())
        try:
            while True:
                data = json.loads(await websocket.receive_text())
                if data.get("type") == "hello":
                    await websocket.send_json(handshake())
                elif data.get("type") == "command":
                    resp = await asyncio.get_running_loop().run_in_executor(None, handle, data)
                    await websocket.send_json(resp)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            sender.cancel()
            if q in sess.clients:
                sess.clients.remove(q)

    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time (20 Hz control)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS,
                    help="episode length in ticks (80 = frozen P7.10 protocol; 120 = stress runs)")
    args = ap.parse_args()
    globals()["MAX_STEPS"] = args.max_steps
    import uvicorn
    uvicorn.run(create_app(args.speed), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
