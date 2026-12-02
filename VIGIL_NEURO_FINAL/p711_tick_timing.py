"""Time both controllers on forklift 74007, from integrity check to action return."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import json
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

import p710_matched_eval as ev
from motion_lattice_planner import MotionLatticePlanner
from p711_crossing import MotionConfirmedPlanner


def profile(planner, steps):
    ticks = []
    stages = {}
    start = cpu_start = 0

    def timed(name, function):
        def call(*args, **kwargs):
            nonlocal start, cpu_start
            before = perf_counter_ns()
            if name == "integrity":
                stages.clear()
                start, cpu_start = before, thread_time_ns()
            result = function(*args, **kwargs)
            after = perf_counter_ns()
            stages[name] = (after - before) / 1e6
            if name == "planner":
                ticks.append(dict(tick=len(ticks), wall_ms=(after-start)/1e6,
                                  thread_cpu_ms=(thread_time_ns()-cpu_start)/1e6,
                                  stages_ms=stages.copy(), action=result[0], reason=result[1]))
            return result
        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(ev, "MotionLatticePlanner", planner))
        for name, owner, method in (
            ("integrity", ev.ObservationIntegrityMonitor, "step"),
            ("vision", ev.DualPathwayT4T5Vision, "step"),
            ("ground_range", ev, "estimate_ground_contact_clearance"),
            ("belief", ev.FactorizedSpatialBelief, "update"),
            ("occupancy", ev.SensorLocalOccupancyMap, "update"),
            ("planner", planner, "step"),
        ):
            stack.enter_context(patch.object(owner, method, timed(name, getattr(owner, method))))
        row = ev.run_matched_episode("warehouse_forklift_cross", "lattice_sensor_only", 74007,
                                     Path("runs/p700-threat-loop/gpu/p700_weights.npz"),
                                     "real_world", "tick_profile", steps)
    misses = [t for t in ticks if t["wall_ms"] > 50]
    totals = Counter()
    for tick in misses:
        totals.update(tick["stages_ms"])
        totals["other"] += tick["wall_ms"] - sum(tick["stages_ms"].values())
    print(planner.__name__, "over-budget ticks:", len(misses),
          "stage milliseconds summed on those ticks:", dict(totals.most_common()), flush=True)
    return dict(episode=row, ticks=ticks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120, choices=range(1, 121), metavar="1..120")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/p711-safety"))
    args = parser.parse_args()
    steps = args.steps
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {p.__name__: profile(p, steps) for p in (MotionLatticePlanner, MotionConfirmedPlanner)}
    out = args.output_dir / f"tick-profile-74007-{steps}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(out.resolve())
