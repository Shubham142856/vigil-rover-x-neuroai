"""Phase E Tasks 2 & 3: Paired partially-observable worlds, admissible sensing lattice, and counterfactual dataset."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS, RoverSim, make_paired_world
from motion_lattice_planner import build_maneuver_lattice


def _clear_sim_packets(sim: RoverSim) -> None:
    sim.packet = None
    sim.queue.clear()
    sim.update_camera()


def make_phase_e_world(
    regime: str,
    variant: str = "hazard",
    seed: int = 890000,
    hidden_side: int = 1,
) -> RoverSim:
    """Create paired/structured Phase E PyBullet worlds with identical initial legitimate observations.

    Regimes:
      - recoverable_blindspot_obs: baffle at x=0.55 hides optional flank obstacle at (0.72, 0.12*side),
        revealing cleanly via lateral detour while maintaining a safe opposite bypass.
      - recoverable_moving_blindspot: baffle at x=0.55 hides stationary/slow-offset hazard tucked deeper
        on flank (0.76, 0.14*side) vs clear; safe opposite or wide detour recovers visibility.
      - irrecoverable_occlusion: wide wall barrier (y in [-0.48, +0.48]) with flanking side barriers;
        no short local peek reveals behind it safely within admissible corridor bounds.
      - camera_freeze: baffle world where camera freezes at t=0.10s..4.50s (zero real gain possible).
      - persistent_blackout: baffle world where camera drops at t=0.10s..4.50s (zero real gain possible).
      - known_free_open: empty visible open corridor (x=0..1.5 clear).
      - uncertain_heading: slightly skewed initial yaw (+/- 0.18 rad) in open/baffle corridor with missing IMU.
    """
    side = 1 if int(hidden_side) >= 0 else -1
    if regime == "recoverable_blindspot_obs":
        v = "occluded_hazard" if variant == "hazard" else "occluded_clear"
        return make_paired_world(v, seed=seed, fault="none", hidden_side=side)

    if regime == "recoverable_moving_blindspot":
        sim = RoverSim(scene="open", seed=seed, fault="none")
        sim.solids.append(sim.box([0.55, 0.0, 0.12], [0.03, 0.14, 0.12], 0, [0.86, 0.17, 0.09, 1]))
        if variant == "hazard":
            # Tucked squarely inside geometric umbra of [0.55, 0] (+/-0.14) from eye at x=0.09!
            # Check ray cone from (0.09, 0): at x=0.52 slope +/- 0.14/0.43 = +/-0.325; at x=0.72 max |y| = 0.205
            # Place box inside |y| <= 0.11 so 100% occluded from all straight approaches x <= 0.30!
            sim.solids.append(sim.box([0.74, 0.08 * side, 0.12], [0.03, 0.04, 0.12], 0, [0.86, 0.17, 0.09, 1]))
        elif variant != "clear":
            raise ValueError(f"Unknown variant: {variant}")
        _clear_sim_packets(sim)
        return sim

    if regime == "irrecoverable_occlusion":
        sim = RoverSim(scene="open", seed=seed, fault="none")
        # Full-corridor U-wall barrier (front wall y in [-0.75, +0.75] + side walls y=+/-0.42):
        # no admissible maneuver can bypass or peek behind the front wall safely.
        sim.solids.append(sim.box([0.55, 0.0, 0.12], [0.03, 0.75, 0.12], 0, [0.86, 0.17, 0.09, 1]))
        sim.solids.append(sim.box([0.42, 0.42, 0.12], [0.22, 0.03, 0.12], 0, [0.86, 0.17, 0.09, 1]))
        sim.solids.append(sim.box([0.42, -0.42, 0.12], [0.22, 0.03, 0.12], 0, [0.86, 0.17, 0.09, 1]))
        if variant == "hazard":
            sim.solids.append(sim.box([0.74, 0.10 * side, 0.12], [0.03, 0.03, 0.12], 0, [0.86, 0.17, 0.09, 1]))
        elif variant != "clear":
            raise ValueError(f"Unknown variant: {variant}")
        _clear_sim_packets(sim)
        return sim

    if regime == "camera_freeze":
        v = "occluded_hazard" if variant == "hazard" else "occluded_clear"
        sim = make_paired_world(v, seed=seed, fault="freeze", hidden_side=side)
        sim.window = (0.10, 4.50)
        _clear_sim_packets(sim)
        return sim

    if regime == "persistent_blackout":
        v = "occluded_hazard" if variant == "hazard" else "occluded_clear"
        sim = make_paired_world(v, seed=seed, fault="drop", hidden_side=side)
        sim.window = (0.10, 4.50)
        _clear_sim_packets(sim)
        return sim

    if regime == "known_free_open":
        sim = RoverSim(scene="open", seed=seed, fault="none")
        _clear_sim_packets(sim)
        return sim

    if regime == "uncertain_heading":
        import pybullet as pb
        v = "occluded_hazard" if variant == "hazard" else "occluded_clear"
        sim = make_paired_world(v, seed=seed, fault="none", hidden_side=side)
        init_yaw = float(0.14 * side)
        q = pb.getQuaternionFromEuler([0.0, 0.0, init_yaw])
        pb.resetBasePositionAndOrientation(sim.rover, [0.0, 0.0, 0.05], q, physicsClientId=sim.client)
        _clear_sim_packets(sim)
        return sim

    raise ValueError(f"Unknown Phase E regime: {regime}")


def build_phase_e_sensing_lattice(yaw_est_rad: float, goal_yaw_rad: float = 0.0) -> List[Tuple[str, Tuple[str, ...]]]:
    """Structured base lattice PLUS admissible lateral viewpoint-shift & wide S-curve bypass candidates.

    Strictly additive on top of frozen build_maneuver_lattice so Phase E can laterally clear
    wide occluders (e.g., +/-0.14m baffles) and re-align cleanly without modifying frozen Phase A-D modes.
    """
    cands = list(build_maneuver_lattice(yaw_est_rad, goal_yaw_rad=goal_yaw_rad))
    seen_names = {name for name, _seq in cands}

    # Add lateral viewpoint-shift bypass legs & wider S-curves that clear +/-0.14m baffles cleanly
    extra: List[Tuple[str, Tuple[str, ...]]] = []
    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        for t1 in (9, 11):
            for f1 in (16, 22):
                extra.append((f"pe_peek_{side}_{t1}_f{f1}", (side,) * t1 + ("forward",) * f1))
            for f1 in (24, 28):
                extra.append((
                    f"pe_s_{side}_{t1}_f{f1}_{other}{t1}_f10",
                    (side,) * t1 + ("forward",) * f1 + (other,) * t1 + ("forward",) * 10,
                ))
        # Delayed wide bypass when starting slightly closer or further back
        extra.append((f"pe_shift_{side}_8_f16", (side,) * 8 + ("forward",) * 16))

    for name, seq in extra:
        if name not in seen_names:
            cands.append((name, seq))
            seen_names.add(name)
    return cands


def verify_paired_indistinguishability(
    regimes: Sequence[str] = (
        "recoverable_blindspot_obs",
        "recoverable_moving_blindspot",
        "irrecoverable_occlusion",
        "camera_freeze",
        "persistent_blackout",
    ),
    seeds: Sequence[int] = (890001, 890002, 890003),
    pre_reveal_seq: Sequence[str] = ("forward",) * 6,
) -> dict:
    """Assert zero legitimate sensor difference across paired hazard/clear worlds before revealing view."""
    details = []
    max_pixel_diff_all = 0
    max_scalar_diff_all = 0.0
    for reg in regimes:
        for seed in seeds:
            side = 1 if seed % 2 else -1
            histories = {}
            scalars = {}
            for var in ("clear", "hazard"):
                with make_phase_e_world(reg, variant=var, seed=seed, hidden_side=side) as sim:
                    frames = []
                    sc_rows = []
                    obs = sim.observe()
                    frames.append(obs["rgb"].copy())
                    sc_rows.append({k: v for k, v in obs.items() if k not in ("rgb",) and k not in ORACLE_KEYS})
                    for act in pre_reveal_seq:
                        obs = sim.step(act)
                        frames.append(obs["rgb"].copy())
                        sc_rows.append({k: v for k, v in obs.items() if k not in ("rgb",) and k not in ORACLE_KEYS})
                    histories[var] = frames
                    scalars[var] = sc_rows

            px_diff = max(
                int(np.max(np.abs(a.astype(np.int32) - b.astype(np.int32))))
                for a, b in zip(histories["clear"], histories["hazard"])
            )
            sc_diff = 0.0
            for a, b in zip(scalars["clear"], scalars["hazard"]):
                for k in a:
                    va, vb = a[k], b[k]
                    if isinstance(va, (int, float, bool)) and isinstance(vb, (int, float, bool)):
                        sc_diff = max(sc_diff, abs(float(va) - float(vb)))
                    elif va != vb:
                        sc_diff = max(sc_diff, 1.0)
            max_pixel_diff_all = max(max_pixel_diff_all, px_diff)
            max_scalar_diff_all = max(max_scalar_diff_all, sc_diff)
            details.append({
                "regime": reg,
                "seed": seed,
                "hidden_side": side,
                "max_pixel_diff": px_diff,
                "max_scalar_diff": sc_diff,
            })
    return {
        "checked_pairs": len(details),
        "max_pixel_diff": max_pixel_diff_all,
        "max_scalar_diff": max_scalar_diff_all,
        "strict_indistinguishable": bool(max_pixel_diff_all == 0 and max_scalar_diff_all == 0.0),
        "details": details,
    }


def main() -> None:
    out_dir = ROOT / "runs" / "p712-phase-e"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = verify_paired_indistinguishability()
    (out_dir / "phase_e_paired_indistinguishability.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
    for d in res["details"]:
        if d["max_pixel_diff"] != 0 or d["max_scalar_diff"] != 0.0:
            print("MISMATCH:", d)


if __name__ == "__main__":
    main()
