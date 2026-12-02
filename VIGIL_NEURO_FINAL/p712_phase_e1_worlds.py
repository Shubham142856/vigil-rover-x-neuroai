"""Phase E.1 Task 2: Discriminative paired blind-spot benchmark where fixed blind bypasses fail.

Provides `make_discriminative_gate_world(variant, seed, fault="none")`:
  - Center baffle at x=0.55 (y in [-0.14, +0.14]) occludes region behind it.
  - Symmetric corridor chute walls at x=0.35 (y=+/-0.425) and x=1.10 (y=+/-0.385) prevent
    unbounded outside detouring.
  - Hidden back gate at x=0.92, y=-0.15*open_side (half_y=0.08) sits completely inside the
    geometric umbra of the center baffle during initial approach (max_pixel_diff == 0 across
    initial frames), while completely blocking one flank downstream of x=0.80 so any fixed blind
    bypass solves at most 50% of paired worlds.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS, RoverSim


def make_discriminative_gate_world(
    variant: str = "left_open_right_blocked",
    seed: int = 895000,
    fault: str = "none",
    gate_x: float = 1.10,
) -> RoverSim:
    """Create paired hidden-gate world where left vs right bypass viability is hidden initially."""
    if variant == "left_open_right_blocked":
        open_side = 1
    elif variant == "right_open_left_blocked":
        open_side = -1
    else:
        raise ValueError(f"Unknown discriminative gate variant: {variant}")

    sim = RoverSim(scene="open", seed=seed, fault=fault, fault_start_s=0.10, fault_end_s=4.50)
    # Center foreground occluder at x=0.55
    sim.solids.append(sim.box([0.55, 0.0, 0.12], [0.03, 0.14, 0.12], 0, [0.86, 0.17, 0.09, 1]))
    # Symmetric entrance corridor walls (+/-0.50) & narrowed downstream bypass bounds (+/-0.44)
    sim.solids.append(sim.box([0.35, 0.50, 0.12], [0.40, 0.03, 0.12], 0, [0.86, 0.17, 0.09, 1]))
    sim.solids.append(sim.box([0.35, -0.50, 0.12], [0.40, 0.03, 0.12], 0, [0.86, 0.17, 0.09, 1]))
    sim.solids.append(sim.box([1.22, 0.44, 0.12], [0.40, 0.03, 0.12], 0, [0.86, 0.17, 0.09, 1]))
    sim.solids.append(sim.box([1.22, -0.44, 0.12], [0.40, 0.03, 0.12], 0, [0.86, 0.17, 0.09, 1]))
    # Hidden flank gate strictly inside center baffle's umbra (|y| <= 0.28m at x=1.10) with 0.49m cross-aisle
    sim.solids.append(sim.box([gate_x, -0.18 * open_side, 0.12], [0.03, 0.095, 0.12], 0, [0.86, 0.17, 0.09, 1]))
    sim.packet = None
    sim.queue.clear()
    sim.update_camera()
    return sim


def verify_discriminative_pairs(
    seeds: Sequence[int] = (895000, 895001, 895002),
    pre_reveal_steps: int = 6,
) -> dict:
    """Verify bit-exact pre-reveal indistinguishability AND that blind bypasses fail >= 50%."""
    max_px = 0
    max_sc = 0.0
    blind_stats = {"blind_right_pass": 0, "blind_left_pass": 0, "total": 0}
    for seed in seeds:
        histories = {}
        scalars = {}
        for var in ("left_open_right_blocked", "right_open_left_blocked"):
            with make_discriminative_gate_world(var, seed=seed) as sim:
                obs = sim.observe()
                frames = [obs["rgb"].copy()]
                scs = [{k: v for k, v in obs.items() if k != "rgb" and k not in ORACLE_KEYS}]
                for _ in range(pre_reveal_steps):
                    obs = sim.step("forward")
                    frames.append(obs["rgb"].copy())
                    scs.append({k: v for k, v in obs.items() if k != "rgb" and k not in ORACLE_KEYS})
                histories[var] = frames
                scalars[var] = scs

            blind_stats["total"] += 1
            for name, go, opp in (("blind_right_pass", "right", "left"), ("blind_left_pass", "left", "right")):
                seq = [go] * 10 + ["forward"] * 30 + [opp] * 10 + ["forward"] * 56
                with make_discriminative_gate_world(var, seed=seed) as sim:
                    for a in seq:
                        sim.step(a)
                    ev = sim.evaluator()
                    if (not ev["body_contact"]) and ev["x_m"] >= 1.12:
                        blind_stats[name] += 1

        max_px = max(
            max_px,
            max(
                int(np.max(np.abs(a.astype(np.int32) - b.astype(np.int32))))
                for a, b in zip(histories["left_open_right_blocked"], histories["right_open_left_blocked"])
            ),
        )
        for a, b in zip(scalars["left_open_right_blocked"], scalars["right_open_left_blocked"]):
            for k in a:
                va, vb = a[k], b[k]
                if isinstance(va, (int, float, bool)) and isinstance(vb, (int, float, bool)):
                    max_sc = max(max_sc, abs(float(va) - float(vb)))
                elif va != vb:
                    max_sc = max(max_sc, 1.0)

    return {
        "checked_pairs": len(seeds),
        "max_pixel_diff": max_px,
        "max_scalar_diff": max_sc,
        "strict_indistinguishable": bool(max_px == 0 and max_sc == 0.0),
        "blind_bypass_results": blind_stats,
        "blind_max_pass_rate": max(blind_stats["blind_right_pass"], blind_stats["blind_left_pass"]) / max(blind_stats["total"], 1),
    }


def main() -> None:
    out_dir = ROOT / "runs" / "p712-phase-e1"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = verify_discriminative_pairs()
    (out_dir / "discriminative_world_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
