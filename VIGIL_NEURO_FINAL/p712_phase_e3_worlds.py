"""Phase E.3 Task 2: General Parameterized Partially Observable World Generator.

Builds three structurally distinct partially observable physical world families in PyBullet
where no fixed global obstacle coordinate, blind flank policy, or benchmark-specific shortcut
can succeed:
  1. `variable_baffle_gate`   -- variable baffle position/width/side, wall gap, oblique goal
  2. `alcove_junction`        -- rotated corridor T-junction with hidden blocked branch
  3. `moving_occluded_hazard` -- foreground screen hiding a moving dynamic obstacle behind umbra

All paired counterfactual variants preserve bit-exact identical initial visual & scalar
observations (`max_pixel_diff == 0`, `max_scalar_diff == 0.0`) prior to active viewpoint reveal.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS
from ground_range_estimator import CAM_OFFSET_X_M
from rover_sim import RoverSim


FAMILIES = ("variable_baffle_gate", "alcove_junction", "moving_occluded_hazard")
VARIANTS = ("left_open_right_blocked", "right_open_left_blocked")


def _rot2d(x: float, y: float, theta: float) -> Tuple[float, float]:
    c, s = math.cos(theta), math.sin(theta)
    return x * c - y * s, x * s + y * c


class PhaseE3Sim(RoverSim):
    """Extended PyBullet rover environment supporting rotated geometry, dynamic hidden obstacles,
    lighting tint channels, deterministic sensor noise, and state snapshot/restore.
    """

    def __init__(
        self,
        seed: int = 910000,
        fault: str = "none",
        fault_start_s: float = 0.15,
        fault_end_s: float = 4.50,
        delay_s: float = 0.30,
        rgb_gain: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        noise_sigma: float = 0.0,
        start_yaw: float = 0.0,
    ):
        self.rgb_gain = np.asarray(rgb_gain, dtype=np.float32).reshape(1, 1, 3)
        self.noise_sigma = float(noise_sigma)
        self.noise_seed = int(seed)
        self.dynamic_actors: List[dict] = []
        self.goal_xy: Tuple[float, float] = (1.25, 0.0)
        self.hidden_point_xy: Tuple[float, float] = (1.0, 0.0)
        self.world_meta: dict = {}
        super().__init__(scene="open", seed=seed, fault=fault, fault_start_s=fault_start_s, fault_end_s=fault_end_s, delay_s=delay_s)
        if abs(start_yaw) > 1e-6:
            q = pb.getQuaternionFromEuler([0.0, 0.0, float(start_yaw)])
            pb.resetBasePositionAndOrientation(self.rover, [0.0, 0.0, 0.05], q, physicsClientId=self.client)
            self.packet = None
            self.queue.clear()
            self.update_camera()

    def box_rotated(self, center_xy: Tuple[float, float], half: Tuple[float, float, float], yaw: float, color: Sequence[float]) -> int:
        c = self.client
        z_h = float(half[2])
        shape = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=list(half), physicsClientId=c)
        visual = pb.createVisualShape(pb.GEOM_BOX, halfExtents=list(half), rgbaColor=list(color), physicsClientId=c)
        quat = pb.getQuaternionFromEuler([0.0, 0.0, float(yaw)])
        return pb.createMultiBody(0, shape, visual, [float(center_xy[0]), float(center_xy[1]), z_h], quat, physicsClientId=c)

    def render(self) -> np.ndarray:
        rgba = self.camera_image()[2]
        img = np.asarray(rgba, dtype=np.float32).reshape(96, 128, 4)[:, :, :3]
        img = img * float(self.tint) * self.rgb_gain
        if self.noise_sigma > 0.0:
            # Deterministic noise keyed ONLY by episode seed + current tick so identical scenes get identical sensor noise
            nrng = np.random.default_rng(self.noise_seed * 1009 + int(self.tick))
            img = img + nrng.normal(0.0, self.noise_sigma, size=img.shape).astype(np.float32)
        return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

    def step(self, action: str) -> dict:
        targets = {"forward": (0.35, 0.0), "slow": (0.12, 0.0), "brake": (0.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}
        target, turn = targets[action]
        if any(self.whiskers()):
            target, turn = 0.0, 0.0
        for _ in range(6):
            self.speed += float(np.clip(target - self.speed, -0.8 / 120.0, 0.8 / 120.0))
            _, yaw = self.pose()
            pb.resetBaseVelocity(
                self.rover,
                [self.speed * math.cos(yaw), self.speed * math.sin(yaw), 0.0],
                [0.0, 0.0, turn],
                physicsClientId=self.client,
            )
            # Update dynamic actors smoothly inside simulation substep after optional delay
            now_sub = float(self.tick) / 20.0
            for d in self.dynamic_actors:
                if now_sub >= d["start_s"]:
                    step_s = d["progress_s"] + 1.0 / 120.0
                    d["progress_s"] = step_s
                    u = min(1.0, step_s / max(d["duration_s"], 1e-3))
                    cx = d["p0"][0] + u * (d["p1"][0] - d["p0"][0])
                    cy = d["p0"][1] + u * (d["p1"][1] - d["p0"][1])
                    pb.resetBasePositionAndOrientation(
                        d["body"], [cx, cy, d["z"]], d["quat"], physicsClientId=self.client
                    )
            pb.stepSimulation(physicsClientId=self.client)
            touching = any(pb.getContactPoints(self.rover, o, physicsClientId=self.client) for o in self.solids)
            self.events += int(touching and not self.touch)
            self.touch = touching
        self.tick += 1
        self.update_camera()
        return self.observe()

    def evaluator(self) -> dict:
        base = super().evaluator()
        pos, _ = self.pose()
        dx = float(self.goal_xy[0] - pos[0])
        dy = float(self.goal_xy[1] - pos[1])
        dist_to_goal = math.hypot(dx, dy)
        # Goal is reached if rover progressed beyond goal corridor cross-line near goal_xy
        theta = float(self.world_meta.get("theta_rot", 0.0))
        u_gx, u_gy = math.cos(theta), math.sin(theta)
        along_goal = pos[0] * u_gx + pos[1] * u_gy
        cross_err = abs(-pos[0] * u_gy + pos[1] * u_gx - (-self.goal_xy[0] * u_gy + self.goal_xy[1] * u_gx))
        target_along = self.goal_xy[0] * u_gx + self.goal_xy[1] * u_gy
        base.update({
            "goal_xy": list(self.goal_xy),
            "dist_to_goal_m": float(dist_to_goal),
            "along_goal_m": float(along_goal),
            "target_along_m": float(target_along),
            "cross_track_err_m": float(cross_err),
            "goal_reached": bool(along_goal >= target_along - 0.08 and cross_err <= 0.34 and base["body_contact_events"] == 0),
        })
        return base


def _umbra_half_width_at_x(bx: float, by: float, bw_y: float, bw_x: float, gx: float, cam_x: float = CAM_OFFSET_X_M) -> Tuple[float, float]:
    """Compute exact geometric y-umbra interval behind a box at distance gx > bx."""
    dx_front = max(0.05, (bx - bw_x) - cam_x)
    dx_gate = max(dx_front + 0.05, gx - cam_x)
    y_top = (by + bw_y) * (dx_gate / dx_front)
    y_bot = (by - bw_y) * (dx_gate / dx_front)
    return float(y_bot), float(y_top)


def make_phase_e3_world(
    spec: dict,
    fault: str = "none",
) -> PhaseE3Sim:
    """Instantiate one physical Phase E.3 episode from a family specification dict."""
    family = str(spec["family"])
    variant = str(spec["variant"])
    seed = int(spec["seed"])
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    open_side = 1 if variant == "left_open_right_blocked" else -1

    rng = np.random.default_rng(seed + int(spec.get("geom_jitter_seed", 0)))
    theta_rot = float(spec.get("theta_rot", 0.0))
    rgb_gain = tuple(float(v) for v in spec.get("rgb_gain", (1.0, 1.0, 1.0)))
    noise_sigma = float(spec.get("noise_sigma", 0.0))
    start_yaw_local = float(spec.get("start_yaw_local", 0.0))

    sim = PhaseE3Sim(
        seed=seed, fault=fault,
        rgb_gain=rgb_gain, noise_sigma=noise_sigma,
        start_yaw=start_yaw_local,
    )
    # Pivot world rotation around initial camera position so optical umbra geometry
    # holds identically in rotated coordinates while rover starts at (0, 0, start_yaw_local).
    def _wpt(lx: float, ly: float) -> Tuple[float, float]:
        rx, ry = _rot2d(lx - CAM_OFFSET_X_M, ly, theta_rot)
        return CAM_OFFSET_X_M + rx, ry
    red_rgba = spec.get("obstacle_rgba", [0.86, 0.17, 0.09, 1.0])

    if family == "variable_baffle_gate":
        bx = float(spec.get("bx", 0.56))
        by = float(spec.get("by", 0.0))
        bw_x = float(spec.get("bw_x", 0.032))
        bw_y = float(spec.get("bw_y", 0.14))
        wall_y = float(spec.get("wall_y", 0.48))
        gx = float(spec.get("gx", bx + 0.50))
        goal_local = tuple(spec.get("goal_xy_local", (gx + 0.20, 0.0)))

        # Baffle + symmetric outer corridor walls
        sim.solids.append(sim.box_rotated(_wpt(bx, by), (bw_x, bw_y, 0.12), theta_rot, red_rgba))
        sim.solids.append(sim.box_rotated(_wpt(0.75, wall_y), (0.85, 0.03, 0.12), theta_rot, red_rgba))
        sim.solids.append(sim.box_rotated(_wpt(0.75, -wall_y), (0.85, 0.03, 0.12), theta_rot, red_rgba))

        # Place hidden gate strictly inside optical umbra on blocked side (-open_side)
        u_lo, u_hi = _umbra_half_width_at_x(bx, by, bw_y, bw_x, gx)
        # Keep gate half-width strictly inside umbra edge with >= 0.035m safety margin for zero initial pixel diff
        hy_max = min(0.10, max(0.055, 0.25 * (u_hi - u_lo) - 0.02))
        u_mid = 0.5 * (u_lo + u_hi)
        gy_offset = min(0.19, max(0.11, 0.42 * (u_hi - u_lo) - hy_max))
        gy = u_mid - float(open_side) * gy_offset
        gy = float(np.clip(gy, u_lo + hy_max + 0.035, u_hi - hy_max - 0.035))
        hidden_xy = _wpt(gx, gy)
        sim.solids.append(sim.box_rotated(hidden_xy, (0.03, hy_max, 0.12), theta_rot, red_rgba))

    elif family == "alcove_junction":
        px = float(spec.get("bx", 0.54))
        py = float(spec.get("by", 0.0))
        pw_y = float(spec.get("bw_y", 0.15))
        wall_y = float(spec.get("wall_y", 0.49))
        hx = float(spec.get("gx", px + 0.46))
        goal_local = tuple(spec.get("goal_xy_local", (hx + 0.24, 0.08 * open_side)))

        # Central divider + entry funnel narrowing gently before T-junction arms
        sim.solids.append(sim.box_rotated(_wpt(px, py), (0.04, pw_y, 0.12), theta_rot, red_rgba))
        sim.solids.append(sim.box_rotated(_wpt(0.75, wall_y), (0.85, 0.03, 0.12), theta_rot, red_rgba))
        sim.solids.append(sim.box_rotated(_wpt(0.75, -wall_y), (0.85, 0.03, 0.12), theta_rot, red_rgba))
        # Inner alcove extension behind divider separating the two downstream branches
        sim.solids.append(sim.box_rotated(_wpt(px + 0.34, py), (0.28, 0.03, 0.12), theta_rot, red_rgba))

        # Hidden cross-bulkhead sealing the blocked branch strictly within divider umbra
        u_lo, u_hi = _umbra_half_width_at_x(px, py, pw_y, 0.04, hx)
        hy = min(0.095, max(0.055, 0.22 * (u_hi - u_lo)))
        gy = -float(open_side) * min(0.20, 0.5 * (wall_y - 0.03) + 0.02)
        gy = float(np.clip(gy, u_lo + hy + 0.04, u_hi - hy - 0.04))
        hidden_xy = _wpt(hx, gy)
        sim.solids.append(sim.box_rotated(hidden_xy, (0.03, hy, 0.12), theta_rot, red_rgba))

    elif family == "moving_occluded_hazard":
        sx = float(spec.get("bx", 0.54))
        sy = float(spec.get("by", 0.0))
        sw_y = float(spec.get("bw_y", 0.15))
        wall_y = float(spec.get("wall_y", 0.50))
        hx = float(spec.get("gx", sx + 0.44))
        goal_local = tuple(spec.get("goal_xy_local", (hx + 0.26, 0.0)))

        # Screen occluder + outer walls
        sim.solids.append(sim.box_rotated(_wpt(sx, sy), (0.03, sw_y, 0.12), theta_rot, red_rgba))
        sim.solids.append(sim.box_rotated(_wpt(0.75, wall_y), (0.85, 0.03, 0.12), theta_rot, red_rgba))
        sim.solids.append(sim.box_rotated(_wpt(0.75, -wall_y), (0.85, 0.03, 0.12), theta_rot, red_rgba))

        # Moving hidden hazard starts dead-center behind screen's umbra (identical start position in both variants!)
        # After start_s=0.35s (tick 7), it moves smoothly laterally across onto the blocked lane (-open_side).
        p0_local = (hx, sy)
        dest_y = float(np.clip(sy - float(open_side) * 0.21, -wall_y + 0.14, wall_y - 0.14))
        p1_local = (hx, dest_y)
        p0 = _wpt(p0_local[0], p0_local[1])
        p1 = _wpt(p1_local[0], p1_local[1])
        quat = pb.getQuaternionFromEuler([0.0, 0.0, theta_rot])
        body_id = sim.box_rotated(p0, (0.035, 0.075, 0.12), theta_rot, red_rgba)
        sim.solids.append(body_id)
        sim.dynamic_actors.append({
            "body": body_id,
            "p0": p0,
            "p1": p1,
            "z": 0.12,
            "quat": quat,
            "start_s": float(spec.get("move_start_s", 0.35)),
            "duration_s": float(spec.get("move_duration_s", 1.25)),
            "progress_s": 0.0,
        })
        hidden_xy = p1
    else:
        raise ValueError(f"Unknown E3 world family: {family}")

    sim.goal_xy = _wpt(float(goal_local[0]), float(goal_local[1]))
    sim.hidden_point_xy = hidden_xy
    sim.world_meta = {
        "family": family,
        "variant": variant,
        "seed": seed,
        "open_side": open_side,
        "theta_rot": theta_rot,
        "goal_xy": list(sim.goal_xy),
    }
    sim.packet = None
    sim.queue.clear()
    sim.update_camera()
    return sim


def _build_split_specs(
    split_name: str,
    base_seed: int,
    pairs_per_family: int,
    ood_regime: bool = False,
) -> List[dict]:
    """Deterministically synthesize paired specs stratified across all 3 families."""
    specs: List[dict] = []
    idx = 0
    for f_i, family in enumerate(FAMILIES):
        for p_i in range(pairs_per_family):
            seed = base_seed + f_i * 100 + p_i
            rng = np.random.default_rng(seed * 31 + 17)
            if ood_regime:
                bx = float(rng.uniform(0.47, 0.70))
                by = float(rng.uniform(-0.06, 0.06))
                bw_y = float(rng.uniform(0.12, 0.17))
                wall_y = float(rng.uniform(0.45, 0.56))
                gx = bx + float(rng.uniform(0.40, 0.58))
                theta_rot = float(rng.uniform(-0.32, 0.32))
                goal_off_y = float(rng.uniform(-0.10, 0.10))
                rgb_gain = (float(rng.uniform(0.92, 1.04)), float(rng.uniform(0.92, 1.04)), float(rng.uniform(0.92, 1.04)))
                noise_sigma = float(rng.uniform(0.8, 2.2))
            else:
                bx = float(rng.uniform(0.50, 0.64))
                by = float(rng.uniform(-0.04, 0.04))
                bw_y = float(rng.uniform(0.13, 0.16))
                wall_y = float(rng.uniform(0.46, 0.54))
                gx = bx + float(rng.uniform(0.42, 0.54))
                theta_rot = float(rng.uniform(-0.18, 0.18))
                goal_off_y = float(rng.uniform(-0.06, 0.06))
                rgb_gain = (1.0, 1.0, 1.0)
                noise_sigma = 0.0 if split_name == "train_e3" else 1.0

            goal_x_loc = gx + float(rng.uniform(0.20, 0.34))
            for variant in VARIANTS:
                specs.append({
                    "split": split_name,
                    "pair_id": f"{family}_{seed}",
                    "family": family,
                    "variant": variant,
                    "seed": seed,
                    "horizon": 200,
                    "bx": round(bx, 4),
                    "by": round(by, 4),
                    "bw_x": 0.032,
                    "bw_y": round(bw_y, 4),
                    "wall_y": round(wall_y, 4),
                    "gx": round(gx, 4),
                    "theta_rot": round(theta_rot, 4),
                    "start_yaw_local": 0.0,
                    "goal_xy_local": [round(goal_x_loc, 4), round(goal_off_y, 4)],
                    "rgb_gain": [round(v, 4) for v in rgb_gain],
                    "noise_sigma": round(noise_sigma, 3),
                })
                idx += 1
    return specs


def build_e3_manifests() -> Dict[str, List[dict]]:
    """Build strictly disjoint train_e3, val_e3, and confirm_e3 episode manifests."""
    # Seed ranges: train=9100xx, val=9110xx, confirm=9120xx (far from sealed final 871072..871095 & E/E1/E2)
    return {
        "train_e3": _build_split_specs("train_e3", base_seed=910000, pairs_per_family=6, ood_regime=False),
        "val_e3": _build_split_specs("val_e3", base_seed=911000, pairs_per_family=2, ood_regime=False),
        "confirm_e3": _build_split_specs("confirm_e3", base_seed=912000, pairs_per_family=5, ood_regime=True),
    }


def verify_pair_equivalence(specs: Sequence[dict], pre_reveal_steps: int = 5) -> dict:
    """Verify bit-exact pre-reveal indistinguishability (max_pixel_diff == 0, max_scalar_diff == 0.0)."""
    pairs: Dict[str, Dict[str, dict]] = {}
    for sp in specs:
        pairs.setdefault(sp["pair_id"], {})[sp["variant"]] = sp

    max_px = 0
    max_sc = 0.0
    checked = 0
    bad_pairs = []

    for pid, grp in pairs.items():
        if len(grp) != 2:
            continue
        checked += 1
        pair_px = 0
        pair_sc = 0.0
        traces: Dict[str, Tuple[List[np.ndarray], List[dict]]] = {}
        for var, sp in grp.items():
            with make_phase_e3_world(sp) as sim:
                obs = sim.observe()
                frames = [obs["rgb"].copy()]
                scs = [{k: v for k, v in obs.items() if k != "rgb" and k not in ORACLE_KEYS}]
                for _ in range(pre_reveal_steps):
                    obs = sim.step("forward")
                    frames.append(obs["rgb"].copy())
                    scs.append({k: v for k, v in obs.items() if k != "rgb" and k not in ORACLE_KEYS})
                traces[var] = (frames, scs)
        f_l, s_l = traces[VARIANTS[0]]
        f_r, s_r = traces[VARIANTS[1]]
        for a, b in zip(f_l, f_r):
            pair_px = max(pair_px, int(np.max(np.abs(a.astype(np.int32) - b.astype(np.int32)))))
        for a, b in zip(s_l, s_r):
            for k in a:
                va, vb = a[k], b[k]
                if isinstance(va, (int, float, bool)) and isinstance(vb, (int, float, bool)):
                    pair_sc = max(pair_sc, abs(float(va) - float(vb)))
                elif va != vb:
                    pair_sc = max(pair_sc, 1.0)
        max_px = max(max_px, pair_px)
        max_sc = max(max_sc, pair_sc)
        if pair_px > 0 or pair_sc > 0.0:
            bad_pairs.append({"pair_id": pid, "max_px": pair_px, "max_sc": pair_sc})

    return {
        "checked_pairs": checked,
        "max_pixel_diff": max_px,
        "max_scalar_diff": max_sc,
        "strict_indistinguishable": bool(max_px == 0 and max_sc == 0.0 and checked > 0),
        "bad_pairs": bad_pairs,
    }


def main() -> None:
    out_dir = ROOT / "runs" / "p712-phase-e3"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests = build_e3_manifests()
    summary = {k: len(v) for k, v in manifests.items()}
    eq_val = verify_pair_equivalence(manifests["val_e3"], pre_reveal_steps=5)
    eq_conf = verify_pair_equivalence(manifests["confirm_e3"], pre_reveal_steps=5)
    eq_train = verify_pair_equivalence(manifests["train_e3"], pre_reveal_steps=5)
    res = {
        "counts": summary,
        "families": list(FAMILIES),
        "train_e3_equivalence": eq_train,
        "val_e3_equivalence": eq_val,
        "confirm_e3_equivalence": eq_conf,
    }
    (out_dir / "e3_manifests_and_world_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out_dir / "e3_manifests.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
