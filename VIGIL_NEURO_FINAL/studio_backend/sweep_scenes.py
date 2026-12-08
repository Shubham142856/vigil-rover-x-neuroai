"""Failure sweep: run a controller on every studio scene x N seeds x episode lengths, 12 CPU workers.

Uses the exact world builders and episode runner the studio backend uses. Development seeds only
(scene base seed + 0..N-1); sealed seeds 871072..871095 are never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT.parent)

SCENES = {  # mirrors server.SCENES
    "warehouse_forklift_cross": ("real_world", 75000),
    "corridor_pedestrian": ("real_world", 75100),
    "outdoor_pothole": ("real_world", 75200),
    "night_mode": ("real_world", 75300),
    "chicane_slalom": ("untouched", 77003),
}
SEALED = set(range(871072, 871096))
KEEP = ("outcome", "success", "collision_free_goal_completion", "body_collisions", "whisker_events", "x_m", "y_m",
        "abstained", "brake_ticks", "actions", "ctrl_mean_ms", "ctrl_p95_ms", "missed_50ms_deadlines",
        "sup_overrides", "sup_odom_x")
SUP_VARIANTS = {"p710_sup": {}, "p710_sup100": {"odom_scale": 1.00, "goal_margin_m": 0.02},
                "p710_sup107": {"odom_scale": 1.07, "goal_margin_m": 0.01}, "p710_sup115": {"odom_scale": 1.15, "goal_margin_m": 0.0}}


def _job(task):
    scene, seed, steps, controller = task
    import p710_matched_eval as pme
    from closed_loop_benchmark import build_scenario
    from p69_targeted_dataset import build_p69_world
    env_mode = SCENES[scene][0]

    def factory(sc, sd):
        if env_mode == "untouched":
            return build_p69_world(sc, sd)
        return build_scenario(sc, sd, env_mode=env_mode)

    t0 = time.time()
    sup_holder = {}
    if controller == "p710":
        wf = factory
    elif controller.startswith("p710_sup"):
        from evaluation_metrics_v2 import SCENARIO_SPECS
        from studio_backend.supervisor import SupervisedCtx
        goal_x = SCENARIO_SPECS.get(scene, {"goal_x": 0.6})["goal_x"]
        kw = SUP_VARIANTS[controller]

        def wf(sc, sd):
            ctx = SupervisedCtx(factory(sc, sd), goal_x, **kw)
            sup_holder["ctx"] = ctx
            return ctx
    else:
        raise ValueError(controller)
    rec = pme.run_matched_episode(scene, "lattice_sensor_only", seed, pme_weights(), env_mode, "sweep",
                                  max_steps=steps, world_factory=wf)
    if "ctx" in sup_holder:
        s = sup_holder["ctx"].supervisor
        rec["sup_overrides"] = s.overrides
        rec["sup_odom_x"] = round(s.x, 3)
    out = {k: rec.get(k) for k in KEEP if k in rec}
    out.update(scene=scene, seed=seed, steps=steps, controller=controller, wall_s=round(time.time() - t0, 2))
    return out


def pme_weights():
    return ROOT.parent / "runs" / "p700-threat-loop" / "gpu" / "p700_weights.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-offset", type=int, default=0, help="100 = held-out dev seeds (base+100..)")
    ap.add_argument("--steps", default="80,120")
    ap.add_argument("--controller", default="p710")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = [(sc, base + i, int(st), a.controller) for sc, (_, base) in SCENES.items()
             for i in range(a.seed_offset, a.seed_offset + a.seeds) for st in a.steps.split(",")]
    assert not any(t[1] in SEALED for t in tasks)
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_job, tasks, chunksize=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    agg = defaultdict(lambda: defaultdict(int))
    for r in rows:
        g = agg[(r["scene"], r["steps"])]
        g["n"] += 1
        g["goal_no_contact"] += bool(r.get("collision_free_goal_completion"))
        g["contact"] += int((r.get("body_collisions") or 0) > 0)
        g["goal_x_reached"] += r.get("outcome") not in (None,) and bool(r.get("success"))
    print(f"{len(rows)} episodes in {time.time()-t0:.0f}s  controller={a.controller}")
    for (sc, st), g in sorted(agg.items()):
        print(f"{sc:26s} steps={st:3d}  clean-goal {g['goal_no_contact']:2d}/{g['n']}  contact {g['contact']:2d}/{g['n']}")
    outs = defaultdict(int)
    for r in rows:
        outs[(r["scene"], r["steps"], r.get("outcome"))] += 1
    print(json.dumps({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(outs.items(), key=str)}, indent=0))


if __name__ == "__main__":
    main()




