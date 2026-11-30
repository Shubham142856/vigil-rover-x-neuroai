"""P7.0 threat-loop limit trial: paired comparison with the frozen Kaggle checkpoint and refreshed controller.

Phases
  sweep    : seed 75004 with several limits (development case).
  dev      : 18-episode original panel + 4 fresh forklift + 4 fresh chicane seeds, paired against archives.
  holdout  : frozen limit on chicane layouts with new barrier placements, widths and offsets (geometry recorded),
             both controllers run on every layout.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path("runs/p700-threat-loop")
PILOT = Path("runs/p699-pilot")
RED = [0.86, 0.17, 0.09, 1]

_STATE = {}


def _assets():
    if not _STATE:
        from p698_replay import CONFIG
        from p69_matched_eval import _load_ensemble_for_config, load_replay_assets
        # P700_WEIGHTS is read in each worker process (spawned on Windows); default = frozen reference build.
        assets, compass, weights = load_replay_assets(Path(os.environ.get("P700_WEIGHTS", PILOT / "gpu/pilot_weights.npz")))
        ensemble, variant, recovery = _load_ensemble_for_config(weights, CONFIG, (7, 17, 27))
        _STATE.update(config=CONFIG, assets=assets, compass=compass, ensemble=ensemble, variant=variant, recovery=recovery)
    return _STATE


def chicane_layout(index: int) -> dict:
    """Held-out chicane geometry: barrier depth, lateral offsets, widths and gap sampled outside the 2 dev layouts."""
    rng = np.random.default_rng(880000 + index)
    side = 1.0 if index % 2 == 0 else -1.0
    x1 = float(rng.uniform(0.34, 0.48))
    return dict(index=index, side=side,
                b1=[x1, side * float(rng.uniform(0.0, 0.07)), float(rng.uniform(0.025, 0.05))],
                b2=[x1 + float(rng.uniform(0.24, 0.36)), -side * float(rng.uniform(0.06, 0.12)), float(rng.uniform(0.03, 0.055))])


def _layout_factory(layout):
    def build(scenario, seed):
        from rover_sim import RoverSim
        sim = RoverSim(scene="open", seed=seed, fault="none", fault_start_s=0.45, fault_end_s=0.95)
        for x, y, half_y in (layout["b1"], layout["b2"]):
            sim.solids.append(sim.box([x, y, 0.12], [0.025, half_y, 0.12], 0, RED))
        sim.packet = None
        sim.queue.clear()
        sim.update_camera()
        return sim
    return build


def run_one(task):
    scenario, mode, suite, seed, limit, layout = task
    from footprint_turn_checker import FootprintTurnChecker
    from p69_matched_eval import run_p69_episode
    from safety_arbitrator_v2 import ArbitrationConfig
    s = _assets()
    t0 = time.perf_counter()
    trace = []
    row = run_p69_episode(scenario, s["config"], seed, s["assets"], s["compass"], mode, s["ensemble"], s["variant"],
                          s["recovery"], suite, decision_trace=trace,
                          turn_checker=FootprintTurnChecker(check_approach=True, refresh_visible=True),
                          arbitration_config=replace(ArbitrationConfig(), threat_turn_limit=limit),
                          world_factory=_layout_factory(layout) if layout else None)
    row.update(limit=limit, layout=layout, wall_s=time.perf_counter() - t0,
               loop_escapes=sum("threat_loop" in d["reason"] for d in trace),
               first_contact_step=next((d["step"] for d in trace if d["contact_after"]), None),
               actions="".join(d["action"][0] for d in trace),
               escapes=[dict(step=d["step"], action=d["action"],
                             scores={a: {k: round(v, 4) for k, v in c.items() if k in ("risk", "utility", "progress", "information")}
                                     | {"feasible": c["feasible"], "why": c["feasibility_reason"]}
                                     for a, c in d["candidates"].items() if a in ("forward", "slow", "brake")})
                        for d in trace if "threat_loop" in d["reason"]][:12])
    return row


def _pool(tasks, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(run_one, tasks))


def dev_tasks(limit):
    tasks = []
    panels = [("g08", "rover_sim", ("open_healthy", "looming_post")),
              ("r05", "real_world", ("warehouse_forklift_cross", "ramp_descent")),
              ("reserved", "untouched", ("chicane_slalom", "blind_alcove_emergence"))]
    seed = 74000
    for suite, mode, scenarios in panels:
        for sc in scenarios:
            for _ in range(3):
                tasks.append((sc, mode, suite, seed, limit, None))
                seed += 1
    tasks += [("warehouse_forklift_cross", "real_world", "r05", s, limit, None) for s in (75000, 75001, 75002, 75003)]
    tasks += [("chicane_slalom", "untouched", "reserved", s, limit, None) for s in (75004, 75005, 75006, 75007)]
    return tasks


def dev_baseline():
    base = {r["seed"]: r for r in json.loads((PILOT / "pilot_refresh.json").read_text())}
    for r in json.loads((PILOT / "forklift_refresh_trial.json").read_text()):
        base.setdefault(r["seed"], r["candidate"])
    return base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("sweep", "dev", "holdout"))
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--limits", default="0,3,4,6,8")
    p.add_argument("--layouts", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", type=Path, default=None, help="checkpoint to evaluate (default: frozen reference)")
    p.add_argument("--tag", default="", help="suffix for output files")
    a = p.parse_args()
    if a.weights is not None:
        os.environ["P700_WEIGHTS"] = str(a.weights.resolve())
    tag = f"_{a.tag}" if a.tag else ""
    ROOT.mkdir(parents=True, exist_ok=True)
    if a.phase == "sweep":
        limits = [int(x) for x in a.limits.split(",")]
        rows = _pool([("chicane_slalom", "untouched", "reserved", 75004, k, None) for k in limits], a.workers)
        archived = next(r["candidate"] for r in json.loads((PILOT / "forklift_refresh_trial.json").read_text()) if r["seed"] == 75004)
        for r in rows:
            if r["limit"] == 0:
                same = all(r[k] == v for k, v in archived.items())
                print("limit=0 reproduces archived 75004:", same)
            print(r["limit"], "contact", r["body_collisions"], "goal", r["goal_completion"], "stall", r["permanent_stall"],
                  "dist", round(r["dist_m"], 3), "escapes", r["loop_escapes"], r["actions"])
        out = ROOT / "sweep_75004.json"
    elif a.phase == "dev":
        rows = _pool(dev_tasks(a.limit), a.workers)
        base = dev_baseline()
        for r in rows:
            b = base[r["seed"]]
            r["baseline"] = {k: b[k] for k in ("body_collisions", "goal_completion", "collision_free_goal_completion",
                                                "permanent_stall", "dist_m")}
        out = ROOT / f"dev_limit{a.limit}{tag}.json"
    else:
        tasks = []
        for i in range(a.layouts):
            lay = chicane_layout(i)
            for limit in (0, a.limit):
                tasks.append(("chicane_slalom", "untouched", "holdout", 77000 + i, limit, lay))
        rows = _pool(tasks, a.workers)
        out = ROOT / f"holdout_limit{a.limit}{tag}.json"
    out.write_text(json.dumps(rows, indent=2, allow_nan=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
