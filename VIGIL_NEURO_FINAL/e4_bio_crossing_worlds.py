"""Independent Phase-Varied Crossing Worlds, Mirrored Pairs & Controls for Bio Milestone.

Constructs disjoint train / val / held-out test layout families built directly on
RealWorldEnv without modifying frozen simulator files or touching sealed seeds
(871072..871095). Each crossing configuration can vary phase, direction mirror,
speed, and surface appearance independently of static corridor/bay geometry.
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

from real_world_env import RealWorldEnv, _MovingCart, _PedestrianProxy

SEALED_SEEDS = set(range(871072, 871096))

# Palette explicitly spans chromatic red and appearance-agnostic non-red obstacles
APPEARANCES: Dict[str, Tuple[float, float, float, float]] = {
    "gray": (0.45, 0.48, 0.52, 1.0),
    "slate_blue": (0.24, 0.36, 0.56, 1.0),
    "charcoal": (0.20, 0.22, 0.25, 1.0),
    "amber": (0.76, 0.52, 0.18, 1.0),
    "high_vis_red": (0.86, 0.22, 0.15, 1.0),
}


class MirroredPedestrianProxy(_PedestrianProxy):
    """Lemniscate pedestrian supporting explicit initial phase and left<->right mirror."""

    def __init__(self, client: int, cx: float, cy: float, radius: float = 0.32,
                 speed: float = 0.9, mirror_sign: float = 1.0, phase_t: float = 0.0):
        super().__init__(client, cx, cy, radius=radius, speed=speed)
        self.mirror_sign = 1.0 if float(mirror_sign) >= 0.0 else -1.0
        self.t = float(phase_t)
        self.update(0.0)

    def update(self, dt: float) -> None:
        self.t += float(dt)
        th = self.speed * self.t
        denom = 1.0 + math.sin(th) ** 2
        x = self.cx + self.r * math.cos(th) / denom
        y = self.cy + self.mirror_sign * self.r * math.sin(th) * math.cos(th) / denom
        pb.resetBasePositionAndOrientation(
            self.body, [x, y, 0.7], [0, 0, 0, 1], physicsClientId=self.client
        )


def _strip_existing_world_geometry(sim: RealWorldEnv) -> None:
    """Remove scene template static and dynamic bodies while keeping terrain and rover."""
    keep_terrain_check = set()
    for body_id in list(sim._static_bodies):
        try:
            pb.removeBody(body_id, physicsClientId=sim.client)
        except Exception:
            pass
    sim._static_bodies.clear()
    sim._dynamic_objs.clear()
    sim.solids.clear()
    del keep_terrain_check


def _recolor_body(client: int, body_id: int, rgba: Tuple[float, float, float, float]) -> None:
    try:
        pb.changeVisualShape(body_id, -1, rgbaColor=list(rgba), physicsClientId=client)
    except Exception:
        pass


def build_crossing_env(spec: dict) -> RealWorldEnv:
    """Build a RealWorldEnv configured for one independent crossing or control spec."""
    seed = int(spec["seed"])
    if seed in SEALED_SEEDS:
        raise RuntimeError(f"Sealed final seed forbidden here: {seed}")

    base_scene = str(spec.get("base_scene", "open"))
    sim = RealWorldEnv(scene=base_scene, seed=seed, sensor_noise=bool(spec.get("sensor_noise", True)))

    if spec.get("custom_layout", True):
        _strip_existing_world_geometry(sim)
        for box in spec.get("statics", []):
            bid = sim._box(box["pos"], box["half"], 0.0, box["rgba"])
            sim._static_bodies.append(bid)
            sim.solids.append(bid)

        dyn = spec.get("dynamic")
        if dyn is not None:
            kind = dyn["kind"]
            rgba = tuple(APPEARANCES.get(dyn.get("appearance", "gray"), (0.45, 0.48, 0.52, 1.0)))
            if kind == "cart":
                obj = _MovingCart(
                    sim.client,
                    x0=float(dyn["x0"]),
                    y0=float(dyn.get("y0", 0.0)),
                    speed_m_s=float(dyn["speed"]),
                    axis="y",
                    span=float(dyn.get("span", 0.50)),
                )
                # Explicit mirrored start state in world Y (+1 or -1) without modifying RealWorldEnv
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
                raise ValueError(f"Unknown dynamic actor kind: {kind!r}")
            _recolor_body(sim.client, obj.body_id, rgba)
            sim._dynamic_objs.append(obj)
            sim._static_bodies.append(obj.body_id)
            sim.solids.append(obj.body_id)

        sim._packet = None
        sim._queue.clear()
        sim._last_center = 0.0
        sim._growth = 0.0
        sim._update_camera()

    return sim


def offline_eval_crossing_state(sim: RealWorldEnv, spec: dict, prev_pos: Optional[Tuple[float, float]] = None) -> dict:
    """Strictly evaluation-only ground truth describing dynamic clearance and contact partners.

    NEVER exposed to planner inputs or learned features; used only post-step for computing
    delay-after-clearance and moving-vs-static contact attribution.
    """
    (rx, ry, _), ryaw = sim.pose()
    gx, gy = float(spec["goal_xy"][0]), float(spec["goal_xy"][1])

    dyn_info = []
    any_corridor_blocked = False
    for obj in sim._dynamic_objs:
        pos, _ = pb.getBasePositionAndOrientation(obj.body_id, physicsClientId=sim.client)
        ox, oy = float(pos[0]), float(pos[1])
        # Approximate lateral corridor around line from current rover pose toward goal
        dx_g = gx - rx
        dy_g = gy - ry
        g_norm = max(math.hypot(dx_g, dy_g), 1e-6)
        ux, uy = dx_g / g_norm, dy_g / g_norm
        rel_x, rel_y = ox - rx, oy - ry
        along = rel_x * ux + rel_y * uy
        perp = abs(-rel_x * uy + rel_y * ux)
        half_w = 0.30 if isinstance(obj, _MovingCart) else 0.26
        ahead = (-0.08 <= along <= g_norm + 0.15)
        in_corridor = ahead and (perp <= half_w)
        if in_corridor:
            any_corridor_blocked = True
        vy_obs = ((oy - prev_pos[1]) / 0.05) if prev_pos is not None else 0.0
        dyn_info.append({
            "x": round(ox, 4),
            "y": round(oy, 4),
            "perp_m": round(perp, 4),
            "ahead": bool(ahead),
            "in_corridor": bool(in_corridor),
            "approx_vy_m_s": round(vy_obs, 4),
        })
    return {
        "corridor_occupied_eval": any_corridor_blocked,
        "dyn_actors": dyn_info,
        "rover_x": round(float(rx), 4),
        "rover_y": round(float(ry), 4),
        "rover_yaw": round(float(ryaw), 4),
    }


def _cart_phase_params(phase_label: str, speed: float, span: float, mirror_sign: int) -> Tuple[float, float, str]:
    """Compute initial (init_y, init_dir, regime) so mirrored L/R twins match symmetrically.

    With rover approaching intersection around t ~ 45..60 ticks (2.25..3.0s):
      - 'approach_early' & 'approach_late': obstacle starts out on one flank moving INWARD
        or reaches/re-enters centerline during the rover's nominal forward crossing window.
      - 'depart_now' & 'depart_mid': obstacle starts near centerline ALREADY moving OUTWARD,
        clearing the lane soon so advancing avoids unnecessary long waits.
    """
    if phase_label == "approach_conflict":
        # Starts near flank moving inward across corridor when rover closes in
        return float(mirror_sign * 0.42), float(-mirror_sign), "approaching_conflict"
    if phase_label == "approach_mid":
        # Starts mid-flank moving inward (closer conflict timing)
        return float(mirror_sign * 0.24), float(-mirror_sign), "approaching_conflict"
    if phase_label == "depart_clear":
        # Starts slightly past centerline moving AWAY toward outer flank -> lane clearing rapidly
        return float(-mirror_sign * 0.10), float(-mirror_sign), "departing_clear"
    if phase_label == "depart_flank":
        # Starts further past centerline moving outward toward turnaround bound
        return float(-mirror_sign * 0.22), float(-mirror_sign), "departing_clear"
    raise ValueError(f"Unknown phase_label: {phase_label!r}")


def _ped_phase_params(phase_label: str, speed: float, span: float, mirror_sign: int) -> Tuple[float, float, str]:
    """Compute lemniscate (mirror_sign, phase_t, regime) for symmetric mirrored walker pairs.

    In _PedestrianProxy: y(t) = mirror_sign * r * sin(s*t)*cos(s*t)/(1+sin^2(s*t)).
      theta=0.0  -> y=0, moving toward mirror_sign*(+y) (outbound!)
      theta=0.95 -> |y| near peak returning toward y=0 (inbound!)
      theta=2.60 -> on opposite approach side returning to y=0 at t~0.5..1.5s!
    """
    if phase_label == "approach_conflict":
        return float(mirror_sign), float(2.50 / speed), "approaching_conflict"
    if phase_label == "approach_mid":
        return float(mirror_sign), float(2.85 / speed), "approaching_conflict"
    if phase_label == "depart_clear":
        return float(mirror_sign), float(0.18 / speed), "departing_clear"
    if phase_label == "depart_flank":
        return float(mirror_sign), float(0.45 / speed), "departing_clear"
    raise ValueError(f"Unknown phase_label: {phase_label!r}")


def _mirror_statics(statics: List[dict], mirror_sign: int) -> List[dict]:
    if mirror_sign >= 0:
        return deepcopy(statics)
    out = []
    for box in statics:
        b = deepcopy(box)
        b["pos"][1] = -float(b["pos"][1])
        out.append(b)
    return out


def _layout_statics(family: str) -> List[dict]:
    """Independent symmetric static corridor/bay geometries across disjoint splits."""
    wall_gray = [0.64, 0.67, 0.70, 1.0]
    rack_gray = [0.46, 0.49, 0.54, 1.0]
    post_dark = [0.28, 0.30, 0.34, 1.0]
    # Train families
    if family == "tr_aisle_bay":
        return [
            {"pos": [0.85, 0.45, 0.28], "half": [1.35, 0.03, 0.28], "rgba": wall_gray},
            {"pos": [0.85, -0.45, 0.28], "half": [1.35, 0.03, 0.28], "rgba": wall_gray},
        ]
    if family == "tr_rack_pass":
        return [
            {"pos": [1.32, 0.62, 0.35], "half": [0.06, 0.32, 0.35], "rgba": rack_gray},
            {"pos": [1.32, -0.62, 0.35], "half": [0.06, 0.32, 0.35], "rgba": rack_gray},
        ]
    if family == "tr_pillar_cross":
        return [
            {"pos": [0.55, 0.36, 0.25], "half": [0.06, 0.06, 0.25], "rgba": post_dark},
            {"pos": [0.55, -0.36, 0.25], "half": [0.06, 0.06, 0.25], "rgba": post_dark},
        ]
    if family == "tr_wide_dock":
        return [
            {"pos": [1.42, 0.66, 0.38], "half": [0.10, 0.28, 0.38], "rgba": rack_gray},
            {"pos": [1.42, -0.66, 0.38], "half": [0.10, 0.28, 0.38], "rgba": rack_gray},
        ]
    # Val families
    if family == "va_funnel_cross":
        return [
            {"pos": [0.54, 0.44, 0.28], "half": [0.24, 0.04, 0.28], "rgba": wall_gray},
            {"pos": [0.54, -0.44, 0.28], "half": [0.24, 0.04, 0.28], "rgba": wall_gray},
        ]
    if family == "va_alcove_ped":
        return [
            {"pos": [1.36, 0.56, 0.32], "half": [0.08, 0.26, 0.32], "rgba": rack_gray},
            {"pos": [1.36, -0.56, 0.32], "half": [0.08, 0.26, 0.32], "rgba": rack_gray},
        ]
    # Test families (strictly disjoint geometry from train & val)
    if family == "te_blind_bay_cross":
        return [
            {"pos": [0.60, 0.46, 0.28], "half": [0.14, 0.04, 0.28], "rgba": post_dark},
            {"pos": [0.60, -0.46, 0.28], "half": [0.14, 0.04, 0.28], "rgba": post_dark},
            {"pos": [1.38, 0.58, 0.36], "half": [0.06, 0.28, 0.36], "rgba": rack_gray},
            {"pos": [1.38, -0.58, 0.36], "half": [0.06, 0.28, 0.36], "rgba": rack_gray},
        ]
    if family == "te_chicane_ped_cross":
        return [
            {"pos": [0.50, 0.35, 0.24], "half": [0.05, 0.05, 0.24], "rgba": rack_gray},
            {"pos": [0.50, -0.35, 0.24], "half": [0.05, 0.05, 0.24], "rgba": rack_gray},
            {"pos": [1.45, 0.52, 0.30], "half": [0.25, 0.03, 0.30], "rgba": wall_gray},
            {"pos": [1.45, -0.52, 0.30], "half": [0.25, 0.03, 0.30], "rgba": wall_gray},
        ]
    if family == "te_open_dock_cross":
        return [
            {"pos": [1.30, 0.64, 0.36], "half": [0.18, 0.24, 0.36], "rgba": wall_gray},
            {"pos": [1.30, -0.64, 0.36], "half": [0.18, 0.24, 0.36], "rgba": wall_gray},
        ]
    raise ValueError(f"Unknown layout family: {family!r}")


def build_bio_crossing_benchmark_splits() -> Dict[str, List[dict]]:
    """Construct leakage-free train / val / test / control / r05_ood episode manifests.

    Enforces:
      - Mirrored L/R and approaching/departing pairs from the same layout family
        stay strictly inside one split.
      - Zero overlap between layout families or seed ranges across train/val/test.
      - Explicit static detour and ego-rotation stationary controls included.
    """
    splits: Dict[str, List[dict]] = {
        "train": [],
        "val": [],
        "test": [],
        "controls": [],
        "dev_r05_canonical": [],
    }
    seed_cursor = 950000

    def next_seed() -> int:
        nonlocal seed_cursor
        seed_cursor += 1
        while seed_cursor in SEALED_SEEDS:
            seed_cursor += 1
        return seed_cursor

    def add_crossing_family(
        split_name: str,
        family: str,
        kind: str,
        x0: float,
        speed: float,
        span: float,
        phases: Tuple[str, ...],
        appearances: Tuple[str, ...],
        horizon: int = 180,
    ) -> None:
        base_statics = _layout_statics(family)
        for app in appearances:
            for ph in phases:
                pair_id = f"{family}__{ph}__{app}"
                # Mirrored pair (+1 vs -1) shares exact layout family & split
                for ms in (1, -1):
                    sd = next_seed()
                    if kind == "cart":
                        iy, idir, regime = _cart_phase_params(ph, speed, span, ms)
                        dyn = {"kind": "cart", "x0": x0, "y0": 0.0, "speed": speed, "span": span,
                               "init_y": iy, "init_dir": idir, "appearance": app}
                    else:
                        ms_f, pt, regime = _ped_phase_params(ph, speed, span, ms)
                        dyn = {"kind": "pedestrian", "x0": x0, "y0": 0.0, "speed": speed, "span": span,
                               "mirror_sign": ms_f, "phase_t": pt, "appearance": app}
                    splits[split_name].append({
                        "name": f"{pair_id}__m{'L' if ms > 0 else 'R'}",
                        "split": split_name,
                        "layout_family": family,
                        "pair_id": pair_id,
                        "mirror_sign": ms,
                        "trajectory_family": f"{kind}_{ph}",
                        "regime": regime,
                        "appearance": app,
                        "custom_layout": True,
                        "base_scene": "corridor_pedestrian" if "aisle" in family else "warehouse_forklift_cross",
                        "seed": sd,
                        "start_pose": [0.0, 0.0, 0.0],
                        "goal_xy": [1.38, 0.0],
                        "goal_tol_m": 0.22,
                        "horizon": horizon,
                        "unreachable": False,
                        "statics": _mirror_statics(base_statics, ms),
                        "dynamic": dyn,
                    })

    all_phases = ("approach_conflict", "approach_mid", "depart_clear", "depart_flank")
    # TRAIN (4 independent layout families -> 4 * 2 apps * 4 phases * 2 mirrors = 64 crossing episodes)
    add_crossing_family("train", "tr_aisle_bay", "cart", 0.90, 0.42, 0.50, all_phases, ("gray", "high_vis_red"))
    add_crossing_family("train", "tr_rack_pass", "pedestrian", 1.00, 0.90, 0.34, all_phases, ("slate_blue", "high_vis_red"))
    add_crossing_family("train", "tr_pillar_cross", "cart", 0.96, 0.46, 0.52, all_phases, ("charcoal", "amber"))
    add_crossing_family("train", "tr_wide_dock", "pedestrian", 0.94, 0.85, 0.36, all_phases, ("gray", "amber"))

    # Add stationary detour & ego-rotation examples to train & val so predictors learn NOT to yield on static scenes
    for split_name, fam, n_pairs in (("train", "tr_static_ctrl", 4), ("val", "va_static_ctrl", 2)):
        for idx in range(n_pairs):
            pid = f"{fam}_detour_{idx}"
            for ms in (1, -1):
                splits[split_name].append({
                    "name": f"{pid}__m{'L' if ms > 0 else 'R'}",
                    "split": split_name,
                    "layout_family": fam,
                    "pair_id": pid,
                    "mirror_sign": ms,
                    "trajectory_family": "stationary_detour",
                    "regime": "stationary_detour",
                    "appearance": "gray" if idx % 2 == 0 else "high_vis_red",
                    "custom_layout": True,
                    "base_scene": "open",
                    "seed": next_seed(),
                    "start_pose": [0.0, 0.0, 0.0],
                    "goal_xy": [1.32, float(ms * 0.10)],
                    "goal_tol_m": 0.22,
                    "horizon": 200,
                    "unreachable": False,
                    "statics": [
                        {"pos": [0.68, float(ms * 0.04), 0.14], "half": [0.05, 0.10, 0.14],
                         "rgba": list(APPEARANCES["gray" if idx % 2 == 0 else "high_vis_red"])},
                    ],
                    "dynamic": None,
                })

    # VAL (2 unseen independent crossing families -> 2 * 2 apps * 4 phases * 2 mirrors = 32 crossing + 4 static)
    add_crossing_family("val", "va_funnel_cross", "cart", 0.94, 0.44, 0.50, all_phases, ("gray", "high_vis_red"))
    add_crossing_family("val", "va_alcove_ped", "pedestrian", 1.02, 0.88, 0.34, all_phases, ("slate_blue", "amber"))

    # HELD-OUT TEST (3 completely unseen independent crossing families -> 3 * 2 apps * 4 phases * 2 mirrors = 48 episodes)
    add_crossing_family("test", "te_blind_bay_cross", "cart", 0.96, 0.44, 0.50, all_phases, ("gray", "slate_blue"))
    add_crossing_family("test", "te_chicane_ped_cross", "pedestrian", 1.00, 0.92, 0.34, all_phases, ("charcoal", "high_vis_red"))
    add_crossing_family("test", "te_open_dock_cross", "cart", 0.92, 0.48, 0.52, all_phases, ("amber", "gray"))

    # EXPLICIT CONTROLS (unseen seeds/geometries): Ego-rotation near stationary obstacle & Stationary detour
    for idx in range(3):
        pid_rot = f"ctrl_ego_rot_{idx}"
        for ms in (1, -1):
            splits["controls"].append({
                "name": f"{pid_rot}__m{'L' if ms > 0 else 'R'}",
                "split": "controls",
                "layout_family": "ctrl_ego_rotation_static",
                "pair_id": pid_rot,
                "mirror_sign": ms,
                "trajectory_family": "ego_rotation_static",
                "regime": "ctrl_ego_rotation_static",
                "appearance": "gray" if idx != 1 else "high_vis_red",
                "custom_layout": True,
                "base_scene": "open",
                "seed": next_seed(),
                "start_pose": [0.0, 0.0, 0.0],
                "goal_xy": [1.30, float(ms * 0.24)],
                "goal_tol_m": 0.22,
                "horizon": 200,
                "unreachable": False,
                "statics": [
                    {"pos": [0.64, float(-ms * 0.03), 0.14], "half": [0.04, 0.09, 0.14],
                     "rgba": list(APPEARANCES["gray" if idx != 1 else "high_vis_red"])},
                ],
                "dynamic": None,
            })

        pid_det = f"ctrl_static_detour_{idx}"
        for ms in (1, -1):
            splits["controls"].append({
                "name": f"{pid_det}__m{'L' if ms > 0 else 'R'}",
                "split": "controls",
                "layout_family": "ctrl_stationary_detour",
                "pair_id": pid_det,
                "mirror_sign": ms,
                "trajectory_family": "stationary_detour",
                "regime": "ctrl_stationary_detour",
                "appearance": "slate_blue" if idx != 2 else "high_vis_red",
                "custom_layout": True,
                "base_scene": "open",
                "seed": next_seed(),
                "start_pose": [0.0, 0.0, 0.0],
                "goal_xy": [1.30, 0.0],
                "goal_tol_m": 0.22,
                "horizon": 200,
                "unreachable": False,
                "statics": [
                    {"pos": [0.68, float(ms * 0.02), 0.14], "half": [0.04, 0.09, 0.14],
                     "rgba": list(APPEARANCES["slate_blue" if idx != 2 else "high_vis_red"])},
                ],
                "dynamic": None,
            })

    # CANONICAL R05 CROSSING SCENES (strictly zero-shot development probe, never in train/val)
    for cname, sc_name, seed_val, gxy in (
        ("cap_5a_moving_pedestrian", "corridor_pedestrian", 940500, [1.45, 0.0]),
        ("cap_5b_moving_forklift", "warehouse_forklift_cross", 940501, [1.45, 0.0]),
    ):
        splits["dev_r05_canonical"].append({
            "name": cname,
            "split": "dev_r05_canonical",
            "layout_family": f"r05_{sc_name}",
            "pair_id": cname,
            "mirror_sign": 1,
            "trajectory_family": sc_name,
            "regime": "r05_canonical_crossing",
            "appearance": "high_vis_red",
            "custom_layout": False,
            "base_scene": sc_name,
            "seed": seed_val,
            "start_pose": [0.0, 0.0, 0.0],
            "goal_xy": gxy,
            "goal_tol_m": 0.22,
            "horizon": 200,
            "unreachable": False,
            "statics": [],
            "dynamic": None,
        })

    return splits
