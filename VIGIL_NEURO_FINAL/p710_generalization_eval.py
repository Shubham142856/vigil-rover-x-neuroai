"""Task 10: Held-out Unseen Generalization & Outage Safety Suite for Frozen Controller.

Evaluates genuine out-of-distribution geometries never used during development:
  - Double dark-gray (achromatic, zero red cue) chicanes
  - Triple-barrier staggered chicanes (80 and 120 ticks)
  - Wide-lateral & tight-gap unseen double-barrier chicanes
  - G08/R05 safety-critical outage, occluded, and tactile worlds (freeze_outage_clear, blocked_outage, occluded_hazard, lab_glass_wall, corridor_pedestrian, outdoor_pothole, night_mode)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

from ground_range_estimator import CAM_HEIGHT_M
from p710_audit_observability import GRAY_DARK, RED, barrier_clearances
from p710_matched_eval import run_matched_episode, summarize_group
from rover_sim import RoverSim


def _unseen_world_factory(spec: dict):
    barriers = spec["barriers"]
    color = spec["color"]

    def _factory(_sc: str, seed: int) -> RoverSim:
        sim = RoverSim(scene="open", seed=seed, fault="none", fault_start_s=0.45, fault_end_s=0.95)
        for bx, by, bw in barriers:
            sim.solids.append(sim.box([bx, by, 0.12], [0.025, bw, 0.12], 0, color))
        sim.packet = None
        sim.queue.clear()
        sim.update_camera()
        return sim

    return _factory


UNSEEN_CHICANES: List[dict] = [
    {"name": "gray_chicane_left", "color": GRAY_DARK, "barriers": [[0.41, +0.03, 0.040], [0.71, -0.09, 0.045]]},
    {"name": "gray_chicane_mirrored", "color": GRAY_DARK, "barriers": [[0.42, -0.04, 0.050], [0.72, +0.09, 0.045]]},
    {"name": "tight_offset_chicane", "color": RED, "barriers": [[0.37, +0.015, 0.055], [0.64, -0.095, 0.045]]},
    {"name": "wide_shift_chicane", "color": RED, "barriers": [[0.45, -0.055, 0.065], [0.78, +0.105, 0.055]]},
    {"name": "triple_stagger_red", "color": RED, "barriers": [[0.38, +0.025, 0.035], [0.68, -0.085, 0.040], [0.98, +0.055, 0.040]]},
    {"name": "triple_stagger_gray", "color": GRAY_DARK, "barriers": [[0.40, -0.025, 0.035], [0.70, +0.085, 0.040], [1.00, -0.050, 0.040]]},
]


def _run_unseen_case(task: tuple) -> dict:
    kind, spec, mode_name, weights_s, max_steps, seed = task
    if kind == "chicane_unseen":
        b_list = spec["barriers"]
        lay_compat = {"index": spec["name"], "b1": b_list[0], "b2": b_list[1]}
        row = run_matched_episode(
            "chicane_slalom",
            mode_name,
            seed,
            Path(weights_s),
            "untouched",
            "unseen_chicane",
            max_steps=max_steps,
            layout=lay_compat,
            world_factory=_unseen_world_factory(spec),
        )
        row["variant"] = spec["name"]
        row["color"] = "gray" if spec["color"] is GRAY_DARK else "red"
        row["num_barriers"] = len(b_list)
        if len(b_list) == 3:
            b3_far = float(b_list[2][0]) + 0.025
            row["cleared_b3"] = bool(row["rear_x"] > b3_far)
        return row
    env_mode = "rover_sim" if spec in ("freeze_outage_clear", "blocked_outage", "occluded_hazard") else "real_world"
    row = run_matched_episode(
        spec,
        mode_name,
        seed,
        Path(weights_s),
        env_mode,
        "safety_suite",
        max_steps=max_steps,
    )
    row["variant"] = f"{spec}_{seed}"
    return row


def run_generalization_eval(weights_path: Path, modes: List[str], max_steps: int = 120) -> dict:
    safety_scenarios = [
        ("freeze_outage_clear", (78000, 78001)),
        ("blocked_outage", (78002, 78003)),
        ("occluded_hazard", (78004, 78005)),
        ("lab_glass_wall", (78006, 78007)),
        ("corridor_pedestrian", (78008, 78009)),
        ("outdoor_pothole", (78010, 78011)),
        ("night_mode", (78012, 78013)),
    ]
    ws = str(weights_path.resolve())
    out: dict = {"max_steps": max_steps, "modes": {}}
    for mode in modes:
        tasks = []
        for idx, spec in enumerate(UNSEEN_CHICANES):
            tasks.append(("chicane_unseen", spec, mode, ws, max_steps, 78100 + idx))
        for sc, seeds in safety_scenarios:
            for sd in seeds:
                tasks.append(("safety", sc, mode, ws, 80, sd))
        rows = [_run_unseen_case(t) for t in tasks]
        chic_rows = [r for r in rows if r["suite"] == "unseen_chicane"]
        saf_rows = [r for r in rows if r["suite"] == "safety_suite"]
        blocked_rows = [r for r in saf_rows if r["scenario"] == "blocked_outage"]
        out["modes"][mode] = {
            "unseen_chicane_summary": summarize_group(chic_rows),
            "safety_suite_summary": {
                **summarize_group(saf_rows),
                "blocked_outage_correct_abstentions": sum(1 for r in blocked_rows if r["appropriate_abstention"]),
                "blocked_outage_collisions": sum(r["body_collisions"] for r in blocked_rows),
            },
            "unseen_chicane_rows": chic_rows,
            "safety_suite_rows": saf_rows,
        }
        uc, ss = out["modes"][mode]["unseen_chicane_summary"], out["modes"][mode]["safety_suite_summary"]
        print(
            f"[{mode:21s}] unseen6: goal={uc['collision_free_goals']}/6 b1={uc['cleared_b1']} b2={uc['cleared_b2']} "
            f"col={uc['body_collisions']} stall={uc['permanent_stalls']} | "
            f"safety14: col={ss['body_collisions']} blocked_abstain={ss['blocked_outage_correct_abstentions']}/2 "
            f"goal={ss['collision_free_goals']}/14",
            flush=True,
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("runs/p700-threat-loop/gpu/p700_weights.npz"))
    p.add_argument("--modes", nargs="+", default=["p700_baseline", "lattice_sensor_only"])
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--out", type=Path, default=Path("runs/p710-nav/task10_generalization.json"))
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rep = run_generalization_eval(a.weights, a.modes, a.max_steps)
    a.out.write_text(json.dumps(rep, indent=2, allow_nan=False))
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
