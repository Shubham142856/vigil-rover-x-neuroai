"""Does a usable first-barrier bypass exist on the held-out chicane layouts, from states the candidate reaches?

Usable = contact-free through the braking tail, rear of the rover passes barrier 1's far x edge,
and one further forward segment (then brake) is also contact-free ("safe next move").
Simulator branches are evaluator-only; they say nothing yet about what the rover could perceive.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import pybullet as pb

from p700_threat_loop_trial import ROOT, _assets, _layout_factory, chicane_layout

SEG = 6           # ticks per maneuver segment (same as the protected action duration)
TAIL = 18         # braking ticks after the last segment


FOLLOW = 5       # max forward segments after the S-shape while waiting for the rear to clear barrier 1


def maneuvers():
    """Approach prefix (0-4 forward segments) + S-shape (turn a, forward f, counter-turn b)."""
    moves = []
    for p, side, a, f, b in product(range(5), ("left", "right"), (1, 2), (1, 2, 3), (0, 1, 2)):
        other = "right" if side == "left" else "left"
        moves.append(("forward",) * p + (side,) * a + ("forward",) * f + (other,) * b)
    return moves


def branch(sim, moves, initial, barrier_x, extra=0):
    """Run the plan, then forward segments until the rear clears barrier 1 (max FOLLOW), plus `extra`, then brake."""
    def contact():
        return sim.evaluator()["body_contact_events"] > initial["body_contact_events"]

    def rear():
        return pb.getAABB(sim.rover, physicsClientId=sim.client)[0][0]

    plan = list(moves)
    for cmd in plan:
        for _ in range(SEG):
            sim.step(cmd)
            if contact():
                return True, 0.0, False, len(plan)
    follow = 0
    while rear() <= barrier_x and follow < FOLLOW:
        follow += 1
        for _ in range(SEG):
            sim.step("forward")
            if contact():
                return True, 0.0, False, len(plan) + follow
    cleared = rear() > barrier_x
    for _ in range(extra * SEG):
        sim.step("forward")
        if contact():
            return True, 0.0, cleared, len(plan) + follow + extra
    for _ in range(TAIL):
        sim.step("brake")
        if contact():
            return True, 0.0, cleared, len(plan) + follow + extra
    return False, sim.evaluator()["x_m"] - initial["x_m"], cleared, len(plan) + follow + extra


def probe(sim, barrier_x):
    initial = sim.evaluator()
    saved = pb.saveState(physicsClientId=sim.client)
    fields = ("tick", "speed", "turn", "events", "touch")
    values = [getattr(sim, k) for k in fields]

    def restore():
        pb.restoreState(saved, physicsClientId=sim.client)
        for k, v in zip(fields, values):
            setattr(sim, k, v)

    found = []
    try:
        with patch.object(sim, "update_camera", lambda: None):
            for moves in maneuvers():
                restore()
                hit, gain, cleared, segments = branch(sim, moves, initial, barrier_x)
                if not hit and cleared:
                    restore()
                    next_hit, _, _, _ = branch(sim, moves, initial, barrier_x, extra=1)
                    found.append(dict(moves=" ".join(m[0] for m in moves), segments=segments,
                                      gain_m=round(gain, 3), safe_next=not next_hit))
    finally:
        restore()
        pb.removeState(saved, physicsClientId=sim.client)
    return found


def run_layout(index):
    from footprint_turn_checker import FootprintTurnChecker
    from p69_matched_eval import run_p69_episode
    from safety_arbitrator_v2 import ArbitrationConfig
    s = _assets()
    layout = chicane_layout(index)
    barrier_x = layout["b1"][0] + 0.025
    states, trace = [], []

    def observe(sim, belief, step, action, reason, preds):
        if step % 8 or sim.evaluator()["body_contact"]:
            return
        ev = sim.evaluator()
        if ev["x_m"] - 0.106 > barrier_x:  # already past barrier 1
            return
        found = probe(sim, barrier_x)
        usable = [f for f in found if f["safe_next"]]
        states.append(dict(step=step, action=action, reason=reason, x=round(ev["x_m"], 3), y=round(ev["y_m"], 3),
                           clearing=len(found), usable=len(usable),
                           best=max(usable, key=lambda f: f["gain_m"]) if usable else None,
                           first_move_matches=bool(usable) and any(f["moves"][0] == action[0] for f in usable)))

    summary = run_p69_episode("chicane_slalom", s["config"], 77000 + index, s["assets"], s["compass"], "untouched",
                              s["ensemble"], s["variant"], s["recovery"], "holdout", decision_observer=observe,
                              decision_trace=trace,
                              turn_checker=FootprintTurnChecker(check_approach=True, refresh_visible=True),
                              arbitration_config=replace(ArbitrationConfig(), threat_turn_limit=6),
                              world_factory=_layout_factory(layout))
    return dict(layout=layout, summary={k: summary[k] for k in ("body_collisions", "goal_completion", "permanent_stall", "dist_m")},
                actions="".join(d["action"][0] for d in trace), states=states)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layouts", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", type=Path, default=Path("runs/p700-threat-loop/gpu/p700_weights.npz"))
    a = p.parse_args()
    import os
    os.environ["P700_WEIGHTS"] = str(a.weights.resolve())
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(run_layout, range(a.layouts)))
    (ROOT / "bypass_check.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(f"{'lay':>3} {'b1 x,y,hw':>20} {'dist':>5} {'states':>6} {'w/usable':>8} {'last usable':>11}  best")
    for r in rows:
        L, st = r["layout"], r["states"]
        u = [s for s in st if s["usable"]]
        best = max((s["best"] for s in u), key=lambda b: b["gain_m"], default=None)
        print(f"{L['index']:>3} {str([round(v, 3) for v in L['b1']]):>20} {r['summary']['dist_m']:5.2f} {len(st):>6} "
              f"{len(u):>8} {str(u[-1]['step'] if u else '-'):>11}  {best}")
    have = sum(any(s["usable"] for s in r["states"]) for r in rows)
    print(f"layouts with a usable bypass from a visited state: {have}/{len(rows)}")


if __name__ == "__main__":
    main()
