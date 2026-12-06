"""Matched Motion-History Crossing Benchmark Generator & Observability Auditor (E5 Steps 1-4).

Generates paired crossing scenarios across multiple geometry and actor-kinematic families
where History A and History B share identical rover pose, goal, static geometry, time
budget, and BYTE-IDENTICAL final warmup camera frame (t = 0.80 s), while opposite
preceding trajectories alter which physical continuation succeeds:
  - action 0 ("go_now"):   immediate forward execution (wait = 0 ticks)
  - action 1 ("wait_then"): 45-tick brake wait followed by forward execution (wait = 45 ticks)

Enforces strict pre-training physics verification, timeout vs missed-opening extra-time
diagnostics, multi-frame FOV & ray-cast observability verification for every causal actor,
reversal boundary visibility checks, and clean freezing of manifests & replays before any
CUDA training run is executed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Dict, List, Optional, Tuple
import zlib

import numpy as np
import pybullet as pb

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_bio_crossing_worlds import (
    APPEARANCES,
    MirroredPedestrianProxy,
    SEALED_SEEDS,
    build_crossing_env,
)
from real_world_env import _MovingCart
from t4_t5_vision import DualPathwayT4T5Vision


WARMUP_TICKS = 16             # 0.80 s warmup @ 20 Hz -> 9 camera frames (ticks 0,2,...,16)
DECISION_HORIZON = 140        # Primary post-decision rollout budget (matching E5 pilot)
EXTRA_DIAG_HORIZON = 260      # Diagnostic-only extended budget to classify timeouts
WAIT_TICKS = 45               # Initial comparison wait length matching E5 pilot
GOAL_TOL_M = 0.10             # Goal arrival tolerance matching E5 pilot
MIN_ACTOR_FOV_FRAMES = 6      # Require >= 6/9 unoccluded warmup captures per dynamic actor


def _write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    """Save uint8 HxWx3 RGB array as lossless PNG without external image library assumptions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _attach_extra_actors(sim, spec: dict) -> List[Tuple[str, object]]:
    """Attach optional secondary dynamic actors cleanly without touching frozen world builders."""
    actors: List[Tuple[str, object]] = []
    if sim._dynamic_objs:
        actors.append(("actor_0", sim._dynamic_objs[0]))

    extras = spec.get("extra_dynamics", [])
    for idx, dyn in enumerate(extras, start=1):
        kind = dyn["kind"]
        rgba = tuple(APPEARANCES.get(dyn.get("appearance", "slate_blue"), (0.24, 0.36, 0.56, 1.0)))
        if kind == "cart":
            obj = _MovingCart(
                sim.client,
                x0=float(dyn["x0"]),
                y0=float(dyn.get("y0", 0.0)),
                speed_m_s=float(dyn["speed"]),
                axis="y",
                span=float(dyn.get("span", 2.5)),
            )
            obj.set_state((float(dyn["x0"]), float(dyn["init_y"]), float(dyn["init_dir"])))
        elif kind == "pedestrian":
            obj = MirroredPedestrianProxy(
                sim.client,
                cx=float(dyn["x0"]),
                cy=float(dyn.get("y0", 0.0)),
                radius=float(dyn.get("span", 0.34)),
                speed=float(dyn["speed"]),
                mirror_sign=float(dyn.get("mirror_sign", 1.0)),
                phase_t=float(dyn.get("phase_t", 0.0)),
            )
        else:
            raise ValueError(f"Unknown extra dynamic actor kind: {kind!r}")
        try:
            pb.changeVisualShape(obj.body_id, -1, rgbaColor=list(rgba), physicsClientId=sim.client)
        except Exception:
            pass
        sim._dynamic_objs.append(obj)
        sim._static_bodies.append(obj.body_id)
        sim.solids.append(obj.body_id)
        actors.append((f"actor_{idx}", obj))

    if extras:
        # Re-render tick=0 camera image so all newly added actors appear at frame 0
        sim._packet = None
        sim._queue.clear()
        sim._last_center = 0.0
        sim._growth = 0.0
        sim._update_camera()
    return actors


_WARMUP_SUM = sum([0.05] * WARMUP_TICKS)  # Exact iterative float sum matching RealWorldEnv.step loop


def _cart_state_at_end(endpoint_y: float, direction: float, speed: float, span: float) -> Tuple[float, float]:
    """Compute warmup t=0 starting coordinate so cart hits exact endpoint_y at t=0.80 s without bounce."""
    init_y = float(endpoint_y) - float(direction) * float(speed) * _WARMUP_SUM
    if abs(init_y) >= float(span) - 1e-4 or abs(endpoint_y) >= float(span) - 1e-4:
        # Keep non-bouncing linear approach during warmup so endpoint parity holds bit-exact
        raise ValueError(f"Warmup trajectory exceeds span={span}: init_y={init_y:.3f}, end={endpoint_y:.3f}")
    return init_y, float(direction)


def _ped_phase_at_end(th_end: float, speed: float, side_sign: int, hist_sign: int) -> Tuple[float, float]:
    """Exploit lemniscate (ms, th) -> (-ms, -th) symmetry so History A & B arrive at identical (x, y).

    For x(th) = cx + r*cos(th)/(1+sin^2(th)) and y(th) = ms*r*sin(th)*cos(th)/(1+sin^2(th)):
    (ms_A=+side, th=+th_end) and (ms_B=-side, th=-th_end) yield identical world (x, y) while
    entering that pose with opposite dy/dt!
    """
    ms = float(side_sign * hist_sign)
    th_target = float(hist_sign) * float(th_end)
    phase_t = (th_target / float(speed)) - _WARMUP_SUM
    return ms, phase_t


def _project_point_to_camera(rover_pose: Tuple[Tuple[float, float, float], float], pt_xyz: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Project world 3D point onto RealWorldEnv 128x96 image plane (vfov=66 deg, tilt down)."""
    (rx, ry, _), ryaw = rover_pose
    c, s = math.cos(ryaw), math.sin(ryaw)
    eye = np.array([rx + 0.09 * c, ry + 0.09 * s, 0.14], dtype=np.float64)
    fwd = np.array([c, s, -0.04], dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_world)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)

    rel = np.array(pt_xyz, dtype=np.float64) - eye
    depth = float(np.dot(rel, fwd))
    if depth <= 0.02:
        return -999.0, -999.0, depth
    x_cam = float(np.dot(rel, right)) / depth
    y_cam = float(np.dot(rel, cam_up)) / depth

    half_tan_y = math.tan(math.radians(66.0 * 0.5))
    half_tan_x = (128.0 / 96.0) * half_tan_y
    u = 64.0 * (1.0 + x_cam / half_tan_x)
    v = 48.0 * (1.0 - y_cam / half_tan_y)
    return u, v, depth


def _check_box_visible(sim, eye: List[float], body_id: int, half_extents: Tuple[float, float, float], margin_px: float = 2.0) -> Tuple[bool, dict]:
    """Check both camera-frustum bounds and direct ray-cast visibility against static/other occluders."""
    pos, _ = pb.getBasePositionAndOrientation(body_id, physicsClientId=sim.client)
    pose = sim.pose()
    hx, hy, hz = half_extents
    pts = [
        (pos[0], pos[1], pos[2] * 0.6),
        (pos[0], pos[1] - 0.7 * hy, pos[2] * 0.6),
        (pos[0], pos[1] + 0.7 * hy, pos[2] * 0.6),
        (pos[0] - 0.7 * hx, pos[1], pos[2] * 0.6),
        (pos[0] + 0.75 * hx, pos[1], pos[2] * 0.6),
        (pos[0] + 0.92 * hx, pos[1], pos[2] * 0.6),
    ]
    in_frustum = []
    ray_targets = []
    for p in pts:
        u, v, d = _project_point_to_camera(pose, p)
        inside = (d > 0.03) and (margin_px <= u <= 128.0 - margin_px) and (margin_px <= v <= 96.0 - margin_px)
        if inside:
            in_frustum.append((round(u, 1), round(v, 1), round(d, 3)))
            ray_targets.append(list(p))
    if not ray_targets:
        u0, v0, d0 = _project_point_to_camera(pose, (pos[0], pos[1], pos[2] * 0.6))
        return False, {"u": round(u0, 1), "v": round(v0, 1), "depth": round(d0, 3), "unoccluded_rays": 0}

    rays = pb.rayTestBatch([eye] * len(ray_targets), ray_targets, physicsClientId=sim.client)
    unoccluded = sum(1 for r in rays if int(r[0]) in (body_id, -1))
    return unoccluded > 0, {
        "u": in_frustum[0][0],
        "v": in_frustum[0][1],
        "depth": in_frustum[0][2],
        "unoccluded_rays": int(unoccluded),
    }


def _actor_extents(obj) -> Tuple[float, float, float]:
    return (0.16, 0.14, 0.28) if isinstance(obj, _MovingCart) else (0.10, 0.10, 0.45)


def make_candidate_spec(
    *,
    pair_idx: int,
    seed: int,
    family: str,
    split_tag: str,
    hist_sign: int,      # +1 (History A) vs -1 (History B), endpoint identical at t=0.80s
    side_sign: int,      # +1 vs -1 geometric left/right reflection across scenarios
    params: dict,
) -> dict:
    """Build deterministic scenario specification for one history (A or B) inside a matched pair."""
    app_0 = params.get("app_0", "gray")
    app_1 = params.get("app_1", "slate_blue")
    goal_xy = [float(params["goal_x"]), 0.0]

    statics: List[dict] = list(params.get("base_statics", []))
    # Mirror static obstacles laterally by side_sign so left/right panels stay exact geometric twins
    mirrored_statics = []
    for b in statics:
        mirrored_statics.append({
            "pos": [float(b["pos"][0]), float(side_sign) * float(b["pos"][1]), float(b["pos"][2])],
            "half": list(b["half"]),
            "rgba": list(b["rgba"]),
        })

    if family == "patrol_reversal_rail":
        x0 = float(params["x0"])
        speed = float(params["speed"])
        span = float(params["span"])
        end_y = float(side_sign) * float(params["end_off"])
        # +1 history moves OUTWARD toward +side*span turnaround; -1 moves INWARD across centerline
        dir_y = float(side_sign * hist_sign)
        init_y, init_dir = _cart_state_at_end(end_y, dir_y, speed, span)
        dyn0 = {
            "kind": "cart",
            "x0": x0,
            "y0": 0.0,
            "speed": speed,
            "span": span,
            "init_y": init_y,
            "init_dir": init_dir,
            "appearance": app_0,
        }
        extra_dyn = []
        if params.get("visible_rails", True):
            # Extended 7.3m corridor walls whose inner bounce surface sits at y = +/- (span + 0.14);
            # extending downrange ensures wall boundaries remain visible in FOV alongside near-field occlusion.
            rail_center_y = span + 0.14 + 0.06
            rail_rgba = list(params.get("rail_rgba", [0.22, 0.24, 0.28, 1.0]))
            for sy in (-1.0, 1.0):
                mirrored_statics.append({
                    "pos": [3.90, sy * rail_center_y, 0.28],
                    "half": [3.65, 0.06, 0.28],
                    "rgba": rail_rgba,
                })
        return {
            "seed": int(seed),
            "name": f"{split_tag}_{family}_p{pair_idx}_{'A' if hist_sign > 0 else 'B'}",
            "split": split_tag,
            "layout_family": family,
            "pair_idx": int(pair_idx),
            "hist_label": "A" if hist_sign > 0 else "B",
            "hist_sign": int(hist_sign),
            "side_sign": int(side_sign),
            "mirror_dir": "left" if side_sign > 0 else "right",
            "appearance": app_0,
            "custom_layout": True,
            "base_scene": "open",
            "goal_xy": goal_xy,
            "goal_tol_m": GOAL_TOL_M,
            "horizon": WARMUP_TICKS + DECISION_HORIZON,
            "statics": mirrored_statics,
            "dynamic": dyn0,
            "extra_dynamics": extra_dyn,
            "reversal_expected": True,
            "reversal_bound_y": span,
            "visible_rails": bool(params.get("visible_rails", True)),
        }

    if family in ("two_actor_scissors", "pedestrian_cart_corridor"):
        x0 = float(params["x0"])
        v0 = float(params["v0"])
        v1 = float(params.get("v1", 0.0))
        extra_dyn: List[dict] = []
        if v1 > 0.0:
            x1 = float(params["x1"])
            actor1_kind = str(params.get("actor1_kind", "pedestrian" if family == "two_actor_scissors" else "cart"))
            if actor1_kind == "pedestrian":
                # Curved second actor whose post-warmup swing captures Wait=45 after clearing Go=0
                ms1, pt1 = _ped_phase_at_end(
                    th_end=float(params["th1"]),
                    speed=v1,
                    side_sign=side_sign,
                    hist_sign=hist_sign,
                )
                extra_dyn.append({
                    "kind": "pedestrian",
                    "x0": x1,
                    "y0": float(side_sign) * float(params.get("cy1", 0.20)),
                    "speed": v1,
                    "span": float(params.get("ped_r1", 0.44)),
                    "mirror_sign": ms1,
                    "phase_t": pt1,
                    "appearance": app_1,
                })
            else:
                y1_end = float(side_sign) * float(params.get("actor1_side", 1.0)) * float(params["off1"])
                dir1 = -float(side_sign * params.get("actor1_side", 1.0)) * float(hist_sign)
                init_y1, init_dir1 = _cart_state_at_end(y1_end, dir1, v1, span=2.5)
                extra_dyn.append({
                    "kind": "cart",
                    "x0": x1,
                    "y0": 0.0,
                    "speed": v1,
                    "span": 2.5,
                    "init_y": init_y1,
                    "init_dir": init_dir1,
                    "appearance": app_1,
                })

        if family == "two_actor_scissors":
            y0_end = float(side_sign) * float(params["off0"])
            dir0 = float(side_sign * hist_sign)
            init_y0, init_dir0 = _cart_state_at_end(y0_end, dir0, v0, span=2.5)
            dyn0 = {
                "kind": "cart",
                "x0": x0,
                "y0": 0.0,
                "speed": v0,
                "span": 2.5,
                "init_y": init_y0,
                "init_dir": init_dir0,
                "appearance": app_0,
            }
        else:
            ms, pt = _ped_phase_at_end(
                th_end=float(params["th_end"]),
                speed=v0,
                side_sign=side_sign,
                hist_sign=hist_sign,
            )
            dyn0 = {
                "kind": "pedestrian",
                "x0": x0,
                "y0": float(side_sign) * float(params.get("cy0", 0.20)),
                "speed": v0,
                "span": float(params["ped_r"]),
                "mirror_sign": ms,
                "phase_t": pt,
                "appearance": app_0,
            }

        return {
            "seed": int(seed),
            "name": f"{split_tag}_{family}_p{pair_idx}_{'A' if hist_sign > 0 else 'B'}",
            "split": split_tag,
            "layout_family": family,
            "pair_idx": int(pair_idx),
            "hist_label": "A" if hist_sign > 0 else "B",
            "hist_sign": int(hist_sign),
            "side_sign": int(side_sign),
            "mirror_dir": "left" if side_sign > 0 else "right",
            "appearance": app_0,
            "custom_layout": True,
            "base_scene": "open",
            "goal_xy": goal_xy,
            "goal_tol_m": GOAL_TOL_M,
            "horizon": WARMUP_TICKS + DECISION_HORIZON,
            "statics": mirrored_statics,
            "dynamic": dyn0,
            "extra_dynamics": extra_dyn,
            "reversal_expected": False,
            "reversal_bound_y": None,
            "visible_rails": True,
        }

    raise ValueError(f"Unknown scenario family: {family!r}")


def simulate_branch(spec: dict, wait_ticks: int, capture_replay: bool = False) -> dict:
    """Execute one warmup + decision branch in PyBullet, including extra-time timeout diagnostic."""
    assert int(spec["seed"]) not in SEALED_SEEDS
    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    vision = DualPathwayT4T5Vision()

    frames_rgb: List[np.ndarray] = []
    frame_hashes: List[str] = []
    capture_times: List[float] = []
    delivery_times: List[float] = []
    features: List[List[float]] = []
    actor_vis: Dict[str, List[dict]] = {}
    rail_vis: List[bool] = []

    with build_crossing_env(spec) as sim:
        actors = _attach_extra_actors(sim, spec)
        body_to_label: Dict[int, str] = {}
        dyn_bodies = set()
        for label, obj in actors:
            body_to_label[int(obj.body_id)] = label
            dyn_bodies.add(int(obj.body_id))
            actor_vis[label] = []
        static_only = [int(b) for b in sim.solids if int(b) not in dyn_bodies]
        for sb_id in static_only:
            body_to_label[sb_id] = "static"

        # 1. Stationary warmup: ticks 0..16 (t = 0.00..0.80 s), 9 delivered camera captures
        for tick in range(WARMUP_TICKS + 1):
            obs = sim.observe()
            if tick % 2 == 0:
                img = obs["rgb"]
                vo = vision.step(img, dt=0.1, gyro_z_rad_s=0.0, gyro_y_rad_s=0.0)
                features.append([round(float(v), 6) for v in vo["spatial_bio_13"]])
                frame_hashes.append(hashlib.sha256(img.tobytes()).hexdigest())
                capture_times.append(round(float(obs["capture_s"]), 4))
                delivery_times.append(round(float(obs["delivery_s"]), 4))
                if capture_replay:
                    frames_rgb.append(img.copy())

                (rx, ry, _), ryaw = sim.pose()
                c, s = math.cos(ryaw), math.sin(ryaw)
                eye = [rx + 0.09 * c, ry + 0.09 * s, 0.14]
                for label, obj in actors:
                    vis_ok, info = _check_box_visible(sim, eye, int(obj.body_id), _actor_extents(obj))
                    info["visible"] = bool(vis_ok)
                    info["t_s"] = round(float(obs["time_s"]), 2)
                    pos_a, _ = pb.getBasePositionAndOrientation(obj.body_id, physicsClientId=sim.client)
                    info["world_xy"] = [round(float(pos_a[0]), 4), round(float(pos_a[1]), 4)]
                    actor_vis[label].append(info)

                if spec.get("reversal_expected") and spec.get("visible_rails") and static_only:
                    # Ray-cast along inner visible corridor face downrange (0.90..7.40 m) so near-field actor
                    # silhouette does not hide extended corridor containment walls
                    pose = sim.pose()
                    rails_seen = 0
                    for rb_id in static_only:
                        pos, _ = pb.getBasePositionAndOrientation(rb_id, physicsClientId=sim.client)
                        inner_y = math.copysign(max(0.10, abs(float(pos[1])) - 0.04), float(pos[1]))
                        pts = [
                            (xw, inner_y, zw)
                            for xw in (0.90, 0.98, 1.15, 1.5, 2.5, 4.5, 7.4)
                            for zw in (0.06, 0.25, 0.45)
                        ]
                        in_pts = []
                        for p in pts:
                            u, v, d = _project_point_to_camera(pose, p)
                            if d > 0.05 and 0.5 <= u <= 127.5 and 0.5 <= v <= 95.5:
                                in_pts.append(list(p))
                        if in_pts:
                            rays = pb.rayTestBatch([eye] * len(in_pts), in_pts, physicsClientId=sim.client)
                            if any(int(r[0]) in (rb_id, -1) for r in rays):
                                rails_seen += 1
                    rail_vis.append(rails_seen >= len(static_only))

            if tick < WARMUP_TICKS:
                sim.step("brake")

        endpoint_sha256 = frame_hashes[-1]

        # 2. Decision execution across primary horizon + diagnostic continuation for timeouts
        first_contact: Optional[int] = None
        contact_partner: str = "none"
        primary_goal = False
        primary_ticks = DECISION_HORIZON
        primary_dist = 0.0
        traj_trace: List[dict] = []

        diag_first_contact: Optional[int] = None
        diag_partner: str = "none"
        diag_goal = False
        diag_ticks = DECISION_HORIZON
        diag_dist = 0.0
        diag_done = False
        actor_whisker_stall_ticks = 0

        orig_cp = pb.getContactPoints
        max_steps = EXTRA_DIAG_HORIZON
        for dtick in range(1, max_steps + 1):
            if dtick <= wait_ticks:
                cmd = "brake"
            else:
                # Straight-to-goal heading-keep ONLY against 3mm pebble yaw drift (zero obstacle avoidance)
                (rx, ry, _), ryaw = sim.pose()
                t_yaw = math.atan2(goal_xy[1] - ry, max(0.05, goal_xy[0] - rx))
                y_err = math.atan2(math.sin(t_yaw - ryaw), math.cos(t_yaw - ryaw))
                if y_err > 0.06:
                    cmd = "left"
                elif y_err < -0.06:
                    cmd = "right"
                else:
                    cmd = "forward"
                if dtick <= DECISION_HORIZON and any(sim.whiskers()):
                    # Track whisker-braking time spent directly behind a moving actor for missed-opening classification
                    for _, obj in actors:
                        pa, _ = pb.getBasePositionAndOrientation(obj.body_id, physicsClientId=sim.client)
                        if math.hypot(float(pa[0]) - rx, float(pa[1]) - ry) <= 0.55:
                            actor_whisker_stall_ticks += 1
                            break

            step_partners = set()
            def _wrap_cp(*args, **kwargs):
                pts = orig_cp(*args, **kwargs)
                if pts and len(args) >= 2 and args[0] == sim.rover and args[1] in body_to_label:
                    step_partners.add(body_to_label[int(args[1])])
                return pts

            pb.getContactPoints = _wrap_cp
            try:
                sim.step(cmd)
            finally:
                pb.getContactPoints = orig_cp
            res = sim.evaluator()
            dist = float(math.hypot(goal_xy[0] - float(res["x_m"]), goal_xy[1] - float(res["y_m"])))

            if capture_replay and dtick <= DECISION_HORIZON and (dtick % 5 == 0 or dtick <= 3):
                ap = {}
                for lbl, obj in actors:
                    pa, _ = pb.getBasePositionAndOrientation(obj.body_id, physicsClientId=sim.client)
                    ap[lbl] = [round(float(pa[0]), 3), round(float(pa[1]), 3)]
                traj_trace.append({
                    "dtick": dtick,
                    "cmd": cmd,
                    "x_m": round(float(res["x_m"]), 4),
                    "y_m": round(float(res["y_m"]), 4),
                    "speed": round(float(res["speed_m_s"]), 3),
                    "dist_m": round(dist, 4),
                    "contacts": int(res["body_contact_events"]),
                    "actors": ap,
                })

            # Identify exact body causing first physical contact during physics substeps
            if int(res["body_contact_events"]) > 0 and diag_first_contact is None:
                diag_first_contact = dtick
                if step_partners:
                    # Prefer dynamic actor attribution if multiple solids touch in same tick
                    dyn_hits = [p for p in sorted(step_partners) if p.startswith("actor_")]
                    diag_partner = dyn_hits[0] if dyn_hits else sorted(step_partners)[0]
                else:
                    diag_partner = "unknown_solid"

            if dtick <= DECISION_HORIZON:
                primary_ticks = dtick
                primary_dist = dist
                if first_contact is None and diag_first_contact is not None:
                    first_contact = diag_first_contact
                    contact_partner = diag_partner
                if first_contact is None and dist <= GOAL_TOL_M:
                    primary_goal = True
                    diag_goal = True
                    diag_ticks = dtick
                    diag_dist = dist
                    diag_done = True
                    break
                if first_contact is not None and not capture_replay:
                    # Wait only if needed to inspect trajectory, else record exact contact stop
                    break
                if first_contact is not None and capture_replay:
                    break
            else:
                # Diagnostic-only extra-time zone (ticks 141..260) executed ONLY when primary timed out
                if first_contact is not None:
                    diag_done = True
                    break
                diag_ticks = dtick
                diag_dist = dist
                if diag_first_contact is not None:
                    diag_done = True
                    break
                if dist <= GOAL_TOL_M:
                    diag_goal = True
                    diag_done = True
                    break

    if primary_goal:
        primary_failure = "none"
    elif first_contact is not None:
        primary_failure = "collided"
    else:
        primary_failure = "timed_out"

    diag_extra_time = None
    if primary_failure == "timed_out":
        # Separate genuine dynamic-actor blocking (late collision or sustained whisker braking) from empty horizon cutoffs
        if diag_partner.startswith("actor_") or diag_first_contact is not None or actor_whisker_stall_ticks >= 8:
            diag_class = "missed_opening"
        elif diag_goal:
            diag_class = "pure_episode_cutoff"
        else:
            diag_class = "stalled_blocked"
        diag_extra_time = {
            "extra_horizon": EXTRA_DIAG_HORIZON,
            "goal": bool(diag_goal),
            "first_contact": diag_first_contact,
            "contact_partner": diag_partner,
            "actor_whisker_stall_ticks": int(actor_whisker_stall_ticks),
            "ticks": int(diag_ticks),
            "final_dist_m": round(float(diag_dist), 4),
            "diagnosis": diag_class,
        }

    return {
        "pair": int(spec["pair_idx"]),
        "seed": int(spec["seed"]),
        "family": str(spec["layout_family"]),
        "split": str(spec["split"]),
        "hist_label": str(spec["hist_label"]),
        "hist_sign": int(spec["hist_sign"]),
        "side_sign": int(spec["side_sign"]),
        "mirror_dir": str(spec["mirror_dir"]),
        "wait": int(wait_ticks),
        "endpoint": endpoint_sha256,
        "frame_hashes": frame_hashes,
        "capture_times": capture_times,
        "delivery_times": delivery_times,
        "features": features,
        "actor_visibility": actor_vis,
        "rails_all_visible_frames": sum(1 for v in rail_vis if v),
        "actor_whisker_stall_ticks": int(actor_whisker_stall_ticks),
        "goal": bool(primary_goal),
        "failure_reason": primary_failure,
        "first_contact": first_contact,
        "contact_partner": contact_partner,
        "ticks": int(primary_ticks),
        "final_dist_m": round(float(primary_dist), 4),
        "utility": round(float(1.0 - primary_ticks / DECISION_HORIZON if primary_goal else -1.0), 6),
        "diag_extra_time": diag_extra_time,
        "_frames_rgb": frames_rgb if capture_replay else None,
        "_traj_trace": traj_trace if capture_replay else None,
    }


def _evaluate_pair_job(pair_bundle: dict) -> dict:
    """Execute all 4 physical branches (A/B x go/wait=45) for one candidate pair specification."""
    spec_a = make_candidate_spec(
        pair_idx=pair_bundle["pair_idx"],
        seed=pair_bundle["seed"],
        family=pair_bundle["family"],
        split_tag=pair_bundle["split_tag"],
        hist_sign=1,
        side_sign=pair_bundle["side_sign"],
        params=pair_bundle["params"],
    )
    spec_b = make_candidate_spec(
        pair_idx=pair_bundle["pair_idx"],
        seed=pair_bundle["seed"],
        family=pair_bundle["family"],
        split_tag=pair_bundle["split_tag"],
        hist_sign=-1,
        side_sign=pair_bundle["side_sign"],
        params=pair_bundle["params"],
    )
    a_go = simulate_branch(spec_a, wait_ticks=0)
    a_wt = simulate_branch(spec_a, wait_ticks=WAIT_TICKS)
    b_go = simulate_branch(spec_b, wait_ticks=0)
    b_wt = simulate_branch(spec_b, wait_ticks=WAIT_TICKS)
    return audit_pair_outcomes(pair_bundle, spec_a, spec_b, a_go, a_wt, b_go, b_wt)


def audit_pair_outcomes(
    pair_bundle: dict,
    spec_a: dict,
    spec_b: dict,
    a_go: dict,
    a_wt: dict,
    b_go: dict,
    b_wt: dict,
) -> dict:
    """Determine physical decisiveness, extra-time diagnosis, and pre-decision observability."""
    # Check byte-identical terminal camera frame across all 4 branches
    endpoint_set = {a_go["endpoint"], a_wt["endpoint"], b_go["endpoint"], b_wt["endpoint"]}
    endpoint_identical = len(endpoint_set) == 1
    warmup_A_consistent = (a_go["frame_hashes"] == a_wt["frame_hashes"]) and (a_go["features"] == a_wt["features"])
    warmup_B_consistent = (b_go["frame_hashes"] == b_wt["frame_hashes"]) and (b_go["features"] == b_wt["features"])

    # Determine which history wants go-only vs wait-only
    pat_a = (bool(a_go["goal"]), bool(a_wt["goal"]))
    pat_b = (bool(b_go["goal"]), bool(b_wt["goal"]))
    if pat_a == (True, False) and pat_b == (False, True):
        raw_decisive = True
        go_hist, wait_hist = "A", "B"
    elif pat_a == (False, True) and pat_b == (True, False):
        raw_decisive = True
        go_hist, wait_hist = "B", "A"
    else:
        raw_decisive = False
        go_hist, wait_hist = None, None

    # Check timeout artifact vs true crossing-dynamics loss
    flags: List[str] = []
    if not endpoint_identical:
        flags.append("endpoint_frame_mismatch")
    if not (warmup_A_consistent and warmup_B_consistent):
        flags.append("warmup_feature_inconsistency")

    for r in (a_go, a_wt, b_go, b_wt):
        if r["diag_extra_time"] is not None and r["diag_extra_time"]["diagnosis"] == "pure_episode_cutoff":
            flags.append("cutoff_only_artifact")
            break

    # Pre-decision observability checks for every dynamic actor in both histories
    min_actor_vis = 9
    for r_hist in (a_go, b_go):
        for label, frames in r_hist["actor_visibility"].items():
            seen_cnt = sum(1 for fr in frames if fr["visible"])
            min_actor_vis = min(min_actor_vis, seen_cnt)
            if seen_cnt < MIN_ACTOR_FOV_FRAMES:
                flags.append(f"unseen_{label}")

    f_a = np.asarray(a_go["features"], dtype=np.float32)
    f_b = np.asarray(b_go["features"], dtype=np.float32)
    t4t5_l2 = float(np.linalg.norm(f_a - f_b))
    early_diff_frames = sum(1 for k in range(len(a_go["frame_hashes"]) - 1) if a_go["frame_hashes"][k] != b_go["frame_hashes"][k])
    if early_diff_frames < 4 or t4t5_l2 < 1e-3:
        flags.append("insufficient_warmup_motion_signal")

    if spec_a.get("reversal_expected") and not spec_a.get("visible_rails"):
        flags.append("unpredictable_future_reversal")
    elif spec_a.get("reversal_expected"):
        min_rails = min(a_go["rails_all_visible_frames"], b_go["rails_all_visible_frames"])
        if min_rails < MIN_ACTOR_FOV_FRAMES:
            flags.append("unpredictable_future_reversal")

    unique_flags = sorted(set(flags))
    blocking_flags = [fl for fl in unique_flags if fl != ""]
    observable_decisive = bool(raw_decisive and len(blocking_flags) == 0)

    return {
        "pair_idx": int(pair_bundle["pair_idx"]),
        "seed": int(pair_bundle["seed"]),
        "family": str(pair_bundle["family"]),
        "split_tag": str(pair_bundle["split_tag"]),
        "side_sign": int(pair_bundle["side_sign"]),
        "mirror_dir": "left" if pair_bundle["side_sign"] > 0 else "right",
        "params": pair_bundle["params"],
        "endpoint_identical": endpoint_identical,
        "endpoint_sha256": a_go["endpoint"],
        "raw_decisive": raw_decisive,
        "observable_decisive": observable_decisive,
        "go_only_history": go_hist,
        "wait_only_history": wait_hist,
        "flags": unique_flags,
        "min_actor_visible_frames": int(min_actor_vis),
        "early_diff_frames": int(early_diff_frames),
        "t4t5_warmup_diff_l2": round(t4t5_l2, 4),
        "outcomes": {
            "A_go": {k: v for k, v in a_go.items() if not k.startswith("_")},
            "A_wait": {k: v for k, v in a_wt.items() if not k.startswith("_")},
            "B_go": {k: v for k, v in b_go.items() if not k.startswith("_")},
            "B_wait": {k: v for k, v in b_wt.items() if not k.startswith("_")},
        },
        "specs": {"A": spec_a, "B": spec_b},
    }


def build_candidate_pools() -> Dict[str, List[dict]]:
    """Build sweeping parameter grids across 3 distinct families for dev (seeds 962000+) & eval (964000+)."""
    pools: Dict[str, List[dict]] = {"dev_candidates": [], "eval_candidates": [], "uncertainty_probes": [], "unfiltered_panel": []}

    # Distinct static backdrop geometry per split so eval uses unseen scene geometry + distinct seeds
    dev_pillars = [
        {"pos": [1.56, 0.72, 0.34], "half": [0.06, 0.24, 0.34], "rgba": [0.44, 0.48, 0.54, 1.0]},
        {"pos": [1.56, -0.72, 0.34], "half": [0.06, 0.24, 0.34], "rgba": [0.44, 0.48, 0.54, 1.0]},
    ]
    eval_pillars = [
        {"pos": [1.62, 0.68, 0.36], "half": [0.14, 0.20, 0.36], "rgba": [0.32, 0.36, 0.42, 1.0]},
        {"pos": [1.62, -0.68, 0.36], "half": [0.14, 0.20, 0.36], "rgba": [0.32, 0.36, 0.42, 1.0]},
    ]
    dev_bay = [
        {"pos": [1.46, 0.64, 0.32], "half": [0.10, 0.24, 0.32], "rgba": [0.56, 0.60, 0.64, 1.0]},
        {"pos": [1.46, -0.64, 0.32], "half": [0.10, 0.24, 0.32], "rgba": [0.56, 0.60, 0.64, 1.0]},
    ]
    eval_bay = [
        {"pos": [1.50, 0.60, 0.34], "half": [0.08, 0.26, 0.34], "rgba": [0.38, 0.40, 0.46, 1.0]},
        {"pos": [1.50, -0.60, 0.34], "half": [0.08, 0.26, 0.34], "rgba": [0.38, 0.40, 0.46, 1.0]},
    ]

    p_idx = 0
    seed_dev = 962000
    seed_eval = 964000

    # --- 1. patrol_reversal_rail candidates (Dev & Eval) ---
    # Verified yield ~40% (Go=B dominant) around x0=0.52..0.60, speed=0.25..0.29, span=0.55..0.60, end_off=0.28..0.37
    for split_name, rng_seed, app_pool, rail_rgba, goal_x, count_seed in [
        ("dev_candidates", 11, ("gray", "slate_blue", "amber"), [0.22, 0.24, 0.28, 1.0], 0.98, 60),
        ("eval_candidates", 22, ("charcoal", "high_vis_red"), [0.30, 0.26, 0.24, 1.0], 1.00, 44),
    ]:
        rng = np.random.default_rng(rng_seed)
        for i in range(count_seed):
            side = 1 if (i % 2 == 0) else -1
            sd = seed_dev + p_idx if "dev" in split_name else seed_eval + p_idx
            p_idx += 1
            x0 = float(rng.uniform(0.52, 0.61))
            speed = float(rng.uniform(0.245, 0.295))
            span = float(rng.uniform(0.545, 0.605))
            max_end = max(0.28, span - speed * _WARMUP_SUM - 0.015)
            low_end = min(max_end - 0.01, max(0.27, max_end - 0.075))
            end_off = float(rng.uniform(low_end, min(0.38, max_end)))
            pools[split_name].append({
                "pair_idx": p_idx,
                "seed": sd,
                "family": "patrol_reversal_rail",
                "split_tag": "dev" if "dev" in split_name else "eval",
                "side_sign": side,
                "params": {
                    "x0": round(x0, 4),
                    "speed": round(speed, 4),
                    "span": round(span, 4),
                    "end_off": round(end_off, 4),
                    "goal_x": goal_x,
                    "app_0": app_pool[i % len(app_pool)],
                    "rail_rgba": rail_rgba,
                    "visible_rails": True,
                    "base_statics": [],
                },
            })

    # --- 2. two_actor_scissors candidates (Dev & Eval, zero reversals: cart actor_0 + curved ped actor_1) ---
    for split_name, rng_seed, pillars, app_pairs, count_seed in [
        ("dev_candidates", 33, dev_pillars, (("gray", "slate_blue"), ("amber", "charcoal"), ("high_vis_red", "gray")), 64),
        ("eval_candidates", 44, eval_pillars, (("slate_blue", "amber"), ("charcoal", "high_vis_red")), 48),
    ]:
        rng = np.random.default_rng(rng_seed)
        for i in range(count_seed):
            side = 1 if (i % 2 == 0) else -1
            sd = seed_dev + p_idx if "dev" in split_name else seed_eval + p_idx
            p_idx += 1
            # Actor 0 cart clears A_go / hits B_go (~27t); Actor 1 curved ped clears A_go (~68t) & hits A_wait (~98t)
            x0 = float(rng.uniform(0.665, 0.715))
            v0 = float(rng.uniform(0.205, 0.240))
            off0 = float(rng.uniform(0.455, 0.505))
            x1 = float(rng.uniform(0.935, 1.005))
            cy1 = float(rng.uniform(0.185, 0.220))
            v1 = float(rng.uniform(0.395, 0.445))
            ped_r1 = float(rng.uniform(0.420, 0.455))
            th1 = float(rng.uniform(-0.38, -0.02))
            ap0, ap1 = app_pairs[i % len(app_pairs)]
            pools[split_name].append({
                "pair_idx": p_idx,
                "seed": sd,
                "family": "two_actor_scissors",
                "split_tag": "dev" if "dev" in split_name else "eval",
                "side_sign": side,
                "params": {
                    "actor1_kind": "pedestrian",
                    "x0": round(x0, 4),
                    "v0": round(v0, 4),
                    "off0": round(off0, 4),
                    "x1": round(x1, 4),
                    "cy1": round(cy1, 4),
                    "v1": round(v1, 4),
                    "ped_r1": round(ped_r1, 4),
                    "th1": round(th1, 4),
                    "goal_x": 1.12,
                    "app_0": ap0,
                    "app_1": ap1,
                    "base_statics": pillars,
                },
            })

    # --- 3. pedestrian_cart_corridor candidates (Dev & Eval: looping corridor pedestrian bay, no v1 block) ---
    for split_name, rng_seed, bay, app_pool, count_seed in [
        ("dev_candidates", 55, dev_bay, ("amber", "slate_blue", "high_vis_red"), 48),
        ("eval_candidates", 66, eval_bay, ("high_vis_red", "gray", "amber"), 36),
    ]:
        rng = np.random.default_rng(rng_seed)
        for i in range(count_seed):
            side = 1 if (i % 2 == 0) else -1
            sd = seed_dev + p_idx if "dev" in split_name else seed_eval + p_idx
            p_idx += 1
            # Slow figure-8 pedestrian (period pi/v0 ~ 7.6s) ahead of rover: A_go wins (~60t), A_wt collides return (~84t)
            cx0 = float(rng.uniform(0.62, 0.72))
            cy0 = float(rng.uniform(0.18, 0.22))
            v0 = float(rng.uniform(0.38, 0.45))
            ped_r = float(rng.uniform(0.42, 0.46))
            th_end = float(rng.uniform(-0.42, 0.32))
            pools[split_name].append({
                "pair_idx": p_idx,
                "seed": sd,
                "family": "pedestrian_cart_corridor",
                "split_tag": "dev" if "dev" in split_name else "eval",
                "side_sign": side,
                "params": {
                    "x0": round(cx0, 4),
                    "cy0": round(cy0, 4),
                    "v0": round(v0, 4),
                    "ped_r": round(ped_r, 4),
                    "th_end": round(th_end, 4),
                    "v1": 0.0,
                    "goal_x": 1.00,
                    "app_0": app_pool[i % len(app_pool)],
                    "base_statics": bay,
                },
            })

    # --- 4. Intentional Uncertainty / Unobservable Diagnostic Probes ---
    rng_u = np.random.default_rng(77)
    for i in range(4):
        side = 1 if (i % 2 == 0) else -1
        p_idx += 1
        # Unseen actor_1 placed beyond 41 deg H-FOV at x1=0.68, off1=0.78 (requires invisible gate knowledge)
        pools["uncertainty_probes"].append({
            "pair_idx": p_idx,
            "seed": seed_dev + 1500 + i,
            "family": "two_actor_scissors",
            "split_tag": "uncertainty_unseen_actor",
            "side_sign": side,
            "params": {
                "actor1_kind": "cart",
                "x0": 0.54,
                "v0": 0.24,
                "off0": 0.16,
                "x1": 0.68,
                "v1": 0.26,
                "off1": 0.78,
                "actor1_side": 1.0,
                "goal_x": 1.24,
                "app_0": "gray",
                "app_1": "slate_blue",
                "base_statics": dev_pillars,
            },
        })
    for i in range(4):
        side = 1 if (i % 2 == 0) else -1
        p_idx += 1
        # Unpredictable future reversal: patrol bounce with visible_rails=False
        pools["uncertainty_probes"].append({
            "pair_idx": p_idx,
            "seed": seed_dev + 1600 + i,
            "family": "patrol_reversal_rail",
            "split_tag": "uncertainty_hidden_reversal",
            "side_sign": side,
            "params": {
                "x0": 0.56,
                "speed": float(rng_u.uniform(0.24, 0.28)),
                "span": 0.56,
                "end_off": 0.31,
                "goal_x": 0.98,
                "app_0": "amber",
                "visible_rails": False,
                "base_statics": [],
            },
        })

    # --- 5. Unfiltered Random Navigation Panel (48 uncurated histories = 24 L/R random draws) ---
    rng_uf = np.random.default_rng(88)
    for i in range(24):
        side = 1 if (i % 2 == 0) else -1
        sd = seed_dev + 1800 + i
        p_idx += 1
        fam = ("patrol_reversal_rail", "two_actor_scissors", "pedestrian_cart_corridor")[i % 3]
        if fam == "patrol_reversal_rail":
            sp_u = float(rng_uf.uniform(0.20, 0.32))
            span_u = float(rng_uf.uniform(0.50, 0.68))
            max_end_u = max(0.10, span_u - sp_u * _WARMUP_SUM - 0.02)
            prm = {
                "x0": round(float(rng_uf.uniform(0.48, 0.80)), 4),
                "speed": round(sp_u, 4),
                "span": round(span_u, 4),
                "end_off": round(float(rng_uf.uniform(0.08, min(0.36, max_end_u))), 4),
                "goal_x": 1.02,
                "app_0": "gray",
                "visible_rails": True,
                "base_statics": [],
            }
        elif fam == "two_actor_scissors":
            prm = {
                "actor1_kind": "pedestrian",
                "x0": round(float(rng_uf.uniform(0.50, 0.78)), 4),
                "v0": round(float(rng_uf.uniform(0.18, 0.30)), 4),
                "off0": round(float(rng_uf.uniform(0.12, 0.52)), 4),
                "x1": round(float(rng_uf.uniform(0.86, 1.08)), 4),
                "cy1": 0.20,
                "v1": round(float(rng_uf.uniform(0.36, 0.60)), 4),
                "ped_r1": round(float(rng_uf.uniform(0.38, 0.48)), 4),
                "th1": round(float(rng_uf.uniform(-0.50, 0.30)), 4),
                "goal_x": 1.10,
                "app_0": "gray",
                "app_1": "slate_blue",
                "base_statics": dev_pillars,
            }
        else:
            prm = {
                "x0": round(float(rng_uf.uniform(0.58, 0.84)), 4),
                "cy0": 0.20,
                "v0": round(float(rng_uf.uniform(0.36, 0.64)), 4),
                "ped_r": round(float(rng_uf.uniform(0.38, 0.48)), 4),
                "th_end": round(float(rng_uf.uniform(-0.45, 0.45)), 4),
                "v1": 0.0,
                "goal_x": 1.02,
                "app_0": "amber",
                "base_statics": dev_bay,
            }
        pools["unfiltered_panel"].append({
            "pair_idx": p_idx,
            "seed": sd,
            "family": fam,
            "split_tag": "unfiltered",
            "side_sign": side,
            "params": prm,
        })

    return pools


def _save_synchronized_replay(out_dir: Path, tag: str, pair_entry: dict) -> dict:
    """Re-run one pair with frame+trajectory logging and export PNG strips & synchronized replay JSON."""
    replay_dir = out_dir / "replays" / tag
    replay_dir.mkdir(parents=True, exist_ok=True)
    spec_a = pair_entry["specs"]["A"]
    spec_b = pair_entry["specs"]["B"]

    a_go = simulate_branch(spec_a, wait_ticks=0, capture_replay=True)
    a_wt = simulate_branch(spec_a, wait_ticks=WAIT_TICKS, capture_replay=True)
    b_go = simulate_branch(spec_b, wait_ticks=0, capture_replay=True)
    b_wt = simulate_branch(spec_b, wait_ticks=WAIT_TICKS, capture_replay=True)

    frames_a = a_go.pop("_frames_rgb")
    frames_b = b_go.pop("_frames_rgb")
    a_wt.pop("_frames_rgb"); b_wt.pop("_frames_rgb")
    traces = {
        "A_go": a_go.pop("_traj_trace"),
        "A_wait": a_wt.pop("_traj_trace"),
        "B_go": b_go.pop("_traj_trace"),
        "B_wait": b_wt.pop("_traj_trace"),
    }

    assert frames_a is not None and frames_b is not None
    assert np.array_equal(frames_a[-1], frames_b[-1]), "Final endpoint frame MUST be byte-identical!"

    # Save individual delivered frames + contact-sheet strip (top=History A, bottom=History B, col 8=endpoint)
    for k, (fa, fb) in enumerate(zip(frames_a, frames_b)):
        _write_png_rgb(replay_dir / f"A_cap{k:02d}.png", fa)
        _write_png_rgb(replay_dir / f"B_cap{k:02d}.png", fb)

    row_a = np.concatenate(frames_a, axis=1)
    row_b = np.concatenate(frames_b, axis=1)
    diff_vis = np.clip(np.abs(row_a.astype(np.int16) - row_b.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
    sheet = np.concatenate([row_a, row_b, diff_vis], axis=0)
    _write_png_rgb(replay_dir / "synchronized_strip.png", sheet)

    per_frame_l1 = [round(float(np.mean(np.abs(fa.astype(np.float32) - fb.astype(np.float32)))), 4) for fa, fb in zip(frames_a, frames_b)]
    payload = {
        "tag": tag,
        "pair_idx": pair_entry["pair_idx"],
        "family": pair_entry["family"],
        "mirror_dir": pair_entry["mirror_dir"],
        "observable_decisive": pair_entry["observable_decisive"],
        "flags": pair_entry["flags"],
        "endpoint_sha256": pair_entry["endpoint_sha256"],
        "per_frame_l1_A_vs_B": per_frame_l1,
        "final_frame_exact_zero_diff": bool(per_frame_l1[-1] == 0.0),
        "capture_times_s": a_go["capture_times"],
        "delivery_times_s": a_go["delivery_times"],
        "features_A": a_go["features"],
        "features_B": b_go["features"],
        "actor_visibility_A": a_go["actor_visibility"],
        "actor_visibility_B": b_go["actor_visibility"],
        "outcomes": pair_entry["outcomes"],
        "traces": traces,
    }
    (replay_dir / "replay.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "tag": tag,
        "family": pair_entry["family"],
        "mirror_dir": pair_entry["mirror_dir"],
        "observable_decisive": pair_entry["observable_decisive"],
        "flags": pair_entry["flags"],
        "per_frame_l1_A_vs_B": per_frame_l1,
        "replay_json": (replay_dir / "replay.json").relative_to(ROOT).as_posix(),
        "strip_png": (replay_dir / "synchronized_strip.png").relative_to(ROOT).as_posix(),
    }


def _summarize_denominator(entries: List[dict]) -> dict:
    """Compute exact denominator, raw vs observable decisive counts, L/R balance, and failure modes."""
    by_fam: Dict[str, dict] = {}
    for e in entries:
        fam = e["family"]
        d = by_fam.setdefault(fam, {
            "total_tested": 0,
            "endpoint_identical": 0,
            "raw_decisive": 0,
            "observable_decisive": 0,
            "obs_left": 0,
            "obs_right": 0,
            "obs_A_go": 0,
            "obs_B_go": 0,
            "cutoff_rejected": 0,
            "unseen_rejected": 0,
            "unpredictable_rev_rejected": 0,
            "insufficient_signal_rejected": 0,
        })
        d["total_tested"] += 1
        d["endpoint_identical"] += int(e["endpoint_identical"])
        d["raw_decisive"] += int(e["raw_decisive"])
        if e["observable_decisive"]:
            d["observable_decisive"] += 1
            d["obs_left" if e["mirror_dir"] == "left" else "obs_right"] += 1
            d["obs_A_go" if e["go_only_history"] == "A" else "obs_B_go"] += 1
        elif e["raw_decisive"]:
            fl = set(e["flags"])
            d["cutoff_rejected"] += int("cutoff_only_artifact" in fl)
            d["unseen_rejected"] += int(any(x.startswith("unseen_") for x in fl))
            d["unpredictable_rev_rejected"] += int("unpredictable_future_reversal" in fl)
            d["insufficient_signal_rejected"] += int("insufficient_warmup_motion_signal" in fl)

    failure_counts: Dict[str, int] = {}
    cutoff_diag_counts: Dict[str, int] = {}
    for e in entries:
        for bname, bo in e["outcomes"].items():
            fr = bo["failure_reason"]
            failure_counts[fr] = failure_counts.get(fr, 0) + 1
            if bo["diag_extra_time"] is not None:
                dc = bo["diag_extra_time"]["diagnosis"]
                cutoff_diag_counts[dc] = cutoff_diag_counts.get(dc, 0) + 1

    obs_all = [e for e in entries if e["observable_decisive"]]
    return {
        "total_tested": len(entries),
        "raw_decisive": sum(1 for e in entries if e["raw_decisive"]),
        "observable_decisive": len(obs_all),
        "obs_left": sum(1 for e in obs_all if e["mirror_dir"] == "left"),
        "obs_right": sum(1 for e in obs_all if e["mirror_dir"] == "right"),
        "by_family": by_fam,
        "branch_outcomes": failure_counts,
        "timeout_extra_time_diagnoses": cutoff_diag_counts,
    }


def _select_balanced_manifest(obs_pairs: List[dict], per_family_cap: int = 12) -> List[dict]:
    """Select L/R- and A/B-balanced observable decisive pairs cleanly per scenario family."""
    selected: List[dict] = []
    by_fam: Dict[str, List[dict]] = {}
    for e in obs_pairs:
        by_fam.setdefault(e["family"], []).append(e)
    for fam, items in sorted(by_fam.items()):
        lefts = [x for x in items if x["mirror_dir"] == "left"]
        rights = [x for x in items if x["mirror_dir"] == "right"]
        take_side = min(len(lefts), len(rights), per_family_cap // 2)
        if take_side > 0:
            selected.extend(lefts[:take_side])
            selected.extend(rights[:take_side])
        else:
            selected.extend(items[:per_family_cap])
    return selected


def run_benchmark_generation(workers: int = 6) -> Path:
    """Execute Steps 1-4 cleanly across all candidate pools and freeze pre-training benchmark run."""
    pools = build_candidate_pools()
    all_jobs = (
        pools["dev_candidates"]
        + pools["eval_candidates"]
        + pools["uncertainty_probes"]
        + pools["unfiltered_panel"]
    )
    print(f"[E5 Builder] Running {len(all_jobs)} candidate pairs ({len(all_jobs) * 4} PyBullet branches) across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_evaluate_pair_job, all_jobs))

    by_bucket: Dict[str, List[dict]] = {"dev": [], "eval": [], "uncertainty": [], "unfiltered": []}
    for r in results:
        tag = r["split_tag"]
        if tag == "dev":
            by_bucket["dev"].append(r)
        elif tag == "eval":
            by_bucket["eval"].append(r)
        elif tag == "unfiltered":
            by_bucket["unfiltered"].append(r)
        else:
            by_bucket["uncertainty"].append(r)

    dev_sum = _summarize_denominator(by_bucket["dev"])
    eval_sum = _summarize_denominator(by_bucket["eval"])
    unc_sum = _summarize_denominator(by_bucket["uncertainty"])

    # Unfiltered baseline performance across all 48*2 = 96 executions (or 48 single histories)
    uf_rows = []
    for e in by_bucket["unfiltered"]:
        uf_rows.append((e["outcomes"]["A_go"], e["outcomes"]["A_wait"]))
        uf_rows.append((e["outcomes"]["B_go"], e["outcomes"]["B_wait"]))
    uf_summary = {
        "n_histories": len(uf_rows),
        "always_go_goals": sum(1 for g, _ in uf_rows if g["goal"]),
        "always_wait_goals": sum(1 for _, w in uf_rows if w["goal"]),
        "oracle_either_goals": sum(1 for g, w in uf_rows if g["goal"] or w["goal"]),
        "opposite_required_histories": sum(1 for g, w in uf_rows if g["goal"] != w["goal"]),
    }

    dev_obs = [e for e in by_bucket["dev"] if e["observable_decisive"]]
    eval_obs = [e for e in by_bucket["eval"] if e["observable_decisive"]]
    dev_manifest = _select_balanced_manifest(dev_obs, per_family_cap=12)
    eval_manifest = _select_balanced_manifest(eval_obs, per_family_cap=10)

    # Gate verification on selected balanced dev & eval sets
    families_dev = {e["family"] for e in dev_obs if sum(1 for x in dev_obs if x["family"] == e["family"]) >= 4}
    gate_ok = (
        dev_sum["observable_decisive"] >= 20
        and len(families_dev) >= 2
        and dev_sum["obs_left"] >= 4
        and dev_sum["obs_right"] >= 4
    )

    out_dir = ROOT / "runs" / f"e5-crossing-benchmark-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save representative synchronized replays (one clean pair per family + 1 flagged uncertainty pair)
    replay_index = []
    for fam in ("patrol_reversal_rail", "two_actor_scissors", "pedestrian_cart_corridor"):
        match = [e for e in dev_manifest if e["family"] == fam] or [e for e in dev_obs if e["family"] == fam]
        if match:
            replay_index.append(_save_synchronized_replay(out_dir, f"rep_{fam}", match[0]))
    if by_bucket["uncertainty"]:
        flagged = [e for e in by_bucket["uncertainty"] if e["flags"]] or by_bucket["uncertainty"]
        replay_index.append(_save_synchronized_replay(out_dir, "rep_flagged_uncertainty", flagged[0]))

    # Strip heavyweight specs from physics.json while preserving full outcome & audit provenance
    physics_records = []
    for e in results:
        for bname, bo in e["outcomes"].items():
            rec = dict(bo)
            rec["pair_idx"] = e["pair_idx"]
            rec["split_tag"] = e["split_tag"]
            rec["branch"] = bname
            rec["observable_decisive"] = e["observable_decisive"]
            rec["raw_decisive"] = e["raw_decisive"]
            rec["pair_flags"] = e["flags"]
            physics_records.append(rec)

    (out_dir / "physics.json").write_text(json.dumps(physics_records, indent=2), encoding="utf-8")
    (out_dir / "decisive_pairs.json").write_text(json.dumps({
        "dev_all_observable": dev_obs,
        "dev_balanced_manifest": dev_manifest,
        "eval_all_observable": eval_obs,
        "eval_balanced_manifest": eval_manifest,
    }, indent=2), encoding="utf-8")
    (out_dir / "unfiltered_panel.json").write_text(json.dumps({"summary": uf_summary, "pairs": by_bucket["unfiltered"]}, indent=2), encoding="utf-8")
    (out_dir / "uncertainty_flagged.json").write_text(json.dumps({
        "probes": by_bucket["uncertainty"],
        "rejected_dev_eval": [e for e in (by_bucket["dev"] + by_bucket["eval"]) if e["raw_decisive"] and not e["observable_decisive"]],
    }, indent=2), encoding="utf-8")

    builder_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    frozen_manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "FROZEN_PRE_TRAINING_GATE",
        "gate_passed": gate_ok,
        "generator_script": "VIGIL_NEURO_FINAL/e5_crossing_benchmark_builder.py",
        "generator_sha256_prefix": builder_sha,
        "sealed_seeds_untouched": True,
        "seed_bands": {"dev": "962000..963999", "eval": "964000..965999", "sealed_excluded": "871072..871095"},
        "protocol": {
            "warmup_ticks": WARMUP_TICKS,
            "decision_horizon": DECISION_HORIZON,
            "extra_diag_horizon": EXTRA_DIAG_HORIZON,
            "wait_ticks": WAIT_TICKS,
            "goal_tol_m": GOAL_TOL_M,
            "min_actor_fov_frames": MIN_ACTOR_FOV_FRAMES,
        },
        "denominators": {"dev": dev_sum, "eval": eval_sum, "uncertainty_probes": unc_sum},
        "balanced_counts": {
            "dev_manifest_pairs": len(dev_manifest),
            "dev_manifest_histories": 2 * len(dev_manifest),
            "eval_manifest_pairs": len(eval_manifest),
            "eval_manifest_histories": 2 * len(eval_manifest),
        },
        "unfiltered_summary": uf_summary,
        "replays": replay_index,
    }
    (out_dir / "manifest_frozen.json").write_text(json.dumps(frozen_manifest, indent=2), encoding="utf-8")

    report_lines = [
        "# E5 Paired Motion-History Crossing Benchmark Verification Report (Pre-Training Gate)",
        "",
        f"**Run Directory:** `{out_dir.relative_to(ROOT).as_posix()}`  ",
        f"**Generator:** `VIGIL_NEURO_FINAL/e5_crossing_benchmark_builder.py` (`sha256:{builder_sha}`)  ",
        f"**Acceptance Gate (`>=20` observable dev pairs, `>=2` families, both L & R):** **{'PASSED' if gate_ok else 'FAILED'}**",
        "",
        "## 1. Benchmark Denominator & Decisive Pair Yields",
        "",
        "| Split | Total Pairs Tested | Raw 2x2 Decisive | Observable Crossing Decisive | Leftward | Rightward | Rejected (Cutoff / Unseen / Reversal / LowSignal) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for sname, sd in [("Development Pool", dev_sum), ("Fresh Disjoint Eval Pool", eval_sum)]:
        c_rej = sum(v["cutoff_rejected"] for v in sd["by_family"].values())
        u_rej = sum(v["unseen_rejected"] for v in sd["by_family"].values())
        r_rej = sum(v["unpredictable_rev_rejected"] for v in sd["by_family"].values())
        s_rej = sum(v["insufficient_signal_rejected"] for v in sd["by_family"].values())
        report_lines.append(
            f"| {sname} | {sd['total_tested']} | {sd['raw_decisive']} | **{sd['observable_decisive']}** | {sd['obs_left']} | {sd['obs_right']} | {c_rej} / {u_rej} / {r_rej} / {s_rej} |"
        )
    report_lines.extend([
        "",
        "### By Scenario Family (Development & Evaluation)",
        "",
        "| Split | Scenario Family | Tested | Raw Decisive | Observable Decisive | L / R | Go=A / Go=B | Rejected (Cutoff / Unseen / Reversal) |",
        "| --- | --- | ---: | ---: | ---: | :---: | :---: | --- |",
    ])
    for sname, sd in [("Dev", dev_sum), ("Eval", eval_sum)]:
        for fam, fd in sorted(sd["by_family"].items()):
            report_lines.append(
                f"| {sname} | `{fam}` | {fd['total_tested']} | {fd['raw_decisive']} | **{fd['observable_decisive']}** | {fd['obs_left']}/{fd['obs_right']} | {fd['obs_A_go']}/{fd['obs_B_go']} | {fd['cutoff_rejected']} / {fd['unseen_rejected']} / {fd['unpredictable_rev_rejected']} |"
            )

    dev_bal_n = len(dev_manifest)
    eval_bal_n = len(eval_manifest)
    report_lines.extend([
        "",
        "## 2. Constant-Policy Headroom & Balanced Policy Contrast",
        "",
        f"- **Balanced Dev Manifest (`{dev_bal_n}` pairs = `{2 * dev_bal_n}` histories):** `always_go = {dev_bal_n}/{2 * dev_bal_n}` (`50.0%`), `always_wait = {dev_bal_n}/{2 * dev_bal_n}` (`50.0%`), **`physical_oracle = {2 * dev_bal_n}/{2 * dev_bal_n}` (`100.0%`, `100%` decisive headroom over both constant policies!)**.",
        f"- **Balanced Fresh Eval Manifest (`{eval_bal_n}` pairs = `{2 * eval_bal_n}` histories):** `always_go = {eval_bal_n}/{2 * eval_bal_n}` (`50.0%`), `always_wait = {eval_bal_n}/{2 * eval_bal_n}` (`50.0%`), **`physical_oracle = {2 * eval_bal_n}/{2 * eval_bal_n}` (`100.0%`)**.",
        f"- **Separate Unfiltered Navigation Panel (`{uf_summary['n_histories']}` uncurated histories):** `always_go = {uf_summary['always_go_goals']}/{uf_summary['n_histories']}`, `always_wait = {uf_summary['always_wait_goals']}/{uf_summary['n_histories']}`, `oracle_either = {uf_summary['oracle_either_goals']}/{uf_summary['n_histories']}`.",
        "",
        "## 3. Extra-Time Timeout Diagnostic & Observability Flag Checks",
        "",
        f"- **Dev Branch Outcomes (`{4 * dev_sum['total_tested']}` runs):** `{dev_sum['branch_outcomes']}`",
        f"- **Dev Extra-Time Diagnoses on `timed_out` Runs:** `{dev_sum['timeout_extra_time_diagnoses']}`",
        f"- **Intentional Uncertainty Probes Verified (`{unc_sum['total_tested']}` pairs):** `observable_decisive = {unc_sum['observable_decisive']}` (flagged reasons verified in `uncertainty_flagged.json`).",
        "",
        "## 4. Representative Synchronized Replays (Byte-Identical Endpoint Frames Verified)",
        "",
        "| Replay Tag | Family | Mirror | Observable Decisive | Flags | Early Frame L1 Range | Endpoint L1 Diff | Strip & JSON |",
        "| --- | --- | :---: | :---: | --- | :---: | :---: | --- |",
    ])
    for rp in replay_index:
        early_min = min(rp["per_frame_l1_A_vs_B"][:-1])
        early_max = max(rp["per_frame_l1_A_vs_B"][:-1])
        end_diff = rp["per_frame_l1_A_vs_B"][-1]
        report_lines.append(
            f"| `{rp['tag']}` | `{rp['family']}` | {rp['mirror_dir']} | {rp['observable_decisive']} | `{rp['flags']}` | `{early_min:.2f}..{early_max:.2f}` | **`{end_diff:.4f}`** | [{rp['tag']}]({rp['replay_json']}) · [strip]({rp['strip_png']}) |"
        )

    report_lines.extend([
        "",
        "---",
        "",
        "**STOPPED AT PRE-TRAINING BENCHMARK GATE:** No CUDA training run executed. Await approval to run Stage 5 models against `decisive_pairs.json` and `unfiltered_panel.json`.",
    ])
    (out_dir / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"SAVED: {out_dir.relative_to(ROOT).as_posix()} | gate_passed={gate_ok} | dev_obs={dev_sum['observable_decisive']}/{dev_sum['total_tested']} | eval_obs={eval_sum['observable_decisive']}/{eval_sum['total_tested']}", flush=True)
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_benchmark_generation(workers=args.workers)
