"""HARDCODED demo controller (studio only): open-loop action scripts per scene.

Honesty label: these scripts were found by grid search over simple plan shapes on development seeds, using designer
knowledge that the corridor pedestrian follows a fixed, seed-independent figure-eight. At run time the script reads NO
sensors and NO evaluator truth; it just replays actions. It is not perception, not learning, and not a validated
controller. P7.10 remains the frozen operational baseline.

Search:  python -B studio_backend/scripted_dodge.py search corridor_pedestrian
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLANS_FILE = HERE / "scripted_plans.json"
STEPS = 80


def expand(plan: Dict) -> List[str]:
    """plan: turn side s (+1 left), turn a ticks, forward b, counter-turn a, forward d, brake until T, forward e."""
    t1, t2 = ("left", "right") if plan["s"] > 0 else ("right", "left")
    seq = [t1] * plan["a"] + ["forward"] * plan["b"] + [t2] * plan["a"] + ["forward"] * plan["d"]
    seq += ["brake"] * max(0, plan["T"] - len(seq)) + ["forward"] * plan["e"]
    seq += ["brake"] * max(0, STEPS - len(seq))
    return seq[:STEPS]


def load_plans() -> Dict[str, List[str]]:
    if not PLANS_FILE.exists():
        return {}
    data = json.loads(PLANS_FILE.read_text())
    return {k: expand(v["plan"]) for k, v in data.items()}


def _episode(args) -> Tuple[str, int, bool, int, float, float]:
    scene, seed, plan = args
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT.parent)
    from closed_loop_benchmark import build_scenario
    from evaluation_metrics_v2 import SCENARIO_SPECS
    gx = SCENARIO_SPECS[scene]["goal_x"]
    with build_scenario(scene, seed, env_mode="real_world") as sim:
        sim.observe()
        for a in expand(plan):
            sim.step(a)
        ev = sim.evaluator()
    col = int(ev["body_contact_events"])
    return json.dumps(plan, sort_keys=True), seed, bool(ev["x_m"] >= gx and col == 0), col, ev["x_m"], ev["y_m"]


def _score(pool, scene, plans, seeds):
    out = pool.map(_episode, [(scene, s, p) for p in plans for s in seeds], chunksize=4)
    agg: Dict[str, List] = {}
    for key, seed, clean, col, x, y in out:
        agg.setdefault(key, []).append((clean, col, x, y))
    return sorted(((sum(c for c, *_ in v), -sum(k > 0 for _, k, *_ in v), json.loads(key), v) for key, v in agg.items()),
                  key=lambda t: (t[0], t[1]), reverse=True)


def search(scene: str, base: int) -> None:
    grid = [dict(s=s, a=a, b=b, d=d, T=T, e=e) for s, a, b, d, T, e in itertools.product(
        (1, -1), (8, 11, 14), (6, 10, 14, 18), (2, 6, 10), (50, 62, 70, 74), (0, 3, 6))]
    with get_context("spawn").Pool(12) as pool:
        r1 = _score(pool, scene, grid, [base, base + 1, base + 2])
        print(f"stage1 {len(grid)} plans x 3 seeds; best {r1[0][0]}/3")
        top = [p for _, _, p, _ in r1[:15]]
        r2 = _score(pool, scene, top, list(range(base, base + 20)))
        best = r2[0]
        print("stage2 top-5 on 20 dev seeds:", [(c, -k, p) for c, k, p, _ in r2[:5]])
        r3 = _score(pool, scene, [best[2]], list(range(base + 100, base + 140)))
    c3, k3, p3, v3 = r3[0]
    print(f"HELD-OUT 40 seeds: clean {c3}/40, contact episodes {-k3}; plan {p3}")
    data = json.loads(PLANS_FILE.read_text()) if PLANS_FILE.exists() else {}
    data[scene] = {"plan": p3, "dev20_clean": best[0], "heldout40_clean": c3, "heldout40_contact_eps": -k3,
                   "note": "hardcoded open-loop script; grid-searched on dev seeds base..base+19, checked on base+100..139"}
    PLANS_FILE.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "search":
        scene = sys.argv[2]
        base = {"corridor_pedestrian": 75100, "warehouse_forklift_cross": 75000, "outdoor_pothole": 75200,
                "night_mode": 75300}[scene]
        search(scene, base)
