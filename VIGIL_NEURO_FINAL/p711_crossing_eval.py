"""Run P7.11 candidate comparisons using the unchanged P7.10 evaluation."""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import p710_matched_eval as evaluator
from p711_crossing import CrossingPlanner, RetinalPlanner, CombinedPlanner, MotionConfirmedPlanner
from motion_lattice_planner import MotionLatticePlanner


class ShadowPlanner(CrossingPlanner):
    """Record what the tracker sees without affecting any reference action."""
    def step(self, obs, occ, belief, integrity, vis, *args, **kwargs):
        self.trace_alert = self.crossing(obs, occ, integrity, vis)
        self.crossing_alert = False
        self.trace["would_brake"] = bool(self.trace_alert)
        return MotionLatticePlanner.step(self, obs, occ, belief, integrity, vis, *args, **kwargs)


ROOT = Path("runs/p711-safety")
WEIGHTS = Path("runs/p700-threat-loop/gpu/p700_weights.npz")


def panel_tasks(panel):
    if panel == "static":
        tasks = evaluator.holdout_tasks_list("lattice_sensor_only", str(WEIGHTS), 80)
    else:
        tasks = [(sc,"lattice_sensor_only",seed,str(WEIGHTS),"real_world","known_contacts",120,None)
                 for sc, seeds in (("corridor_pedestrian",(78008,78009)),
                                   ("warehouse_forklift_cross",(74007,75000))) for seed in seeds]

    return tasks


def episode(panel, planner, task):
    sc, mode, seed, weights, env, suite, ticks, layout = task
    trace = []
    frames = []
    stops = Counter()
    class Recorded(planner):
        def step(self, obs, occ_map, belief_snap, integrity, vis_out, *args, **kwargs):
            action, reason = super().step(obs, occ_map, belief_snap, integrity, vis_out, *args, **kwargs)
            if reason.startswith("p711:"):
                stops[reason.split("=")[0]] += 1
            if panel != "static":
                frames.append(obs["rgb"].copy())
                trace.append(dict(time_s=obs["time_s"],capture_s=obs["capture_s"], yaw=occ_map.pose[2],
                                  speed=occ_map.speed, gyro_z=integrity.imu_gyro_z, vision=vis_out,
                                  action=action, reason=reason, **self.trace))
            return action, reason
    with patch.object(evaluator,"MotionLatticePlanner",Recorded):
        row = evaluator.run_matched_episode(sc, mode, seed, Path(weights), env, suite, ticks, layout)
    if frames:
        np.savez_compressed(ROOT/f"{planner.__name__}-{seed}.npz",rgb=np.stack(frames))
        row["trace"] = trace
    row["supervisor_reasons"] = dict(stops)
    return row


def measure_deadlines(planner, output=None):
    """Serial sensor-to-action timing without diagnostics or frame recording."""
    rows = []
    for panel in ("contacts", "static"):
        for sc, mode, seed, weights, env, suite, ticks, layout in panel_tasks(panel):
            with patch.object(evaluator, "MotionLatticePlanner", planner):
                row = evaluator.run_matched_episode(sc, mode, seed, Path(weights), env, suite, ticks, layout)
            rows.append(row)
            if output is None:
                output = ROOT / f"{planner.__name__}-deadlines.json"
            temp = output.with_suffix(".partial")
            temp.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            temp.replace(output)
            print(seed, row["ctrl_p95_ms"], row["missed_50ms_deadlines"], flush=True)


def run(panel, modes, workers):
    jobs = [(p, task) for p in modes for task in panel_tasks(panel)]
    reports = {p: [] for p in modes}
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = {pool.submit(episode, panel, p, task): p for p, task in jobs}
        for future in as_completed(futures):
            planner = futures[future]
            row = future.result()
            reports[planner].append(row)
            print(planner.__name__, row["seed"], row["body_collisions"], row["x_m"], flush=True)
            output = ROOT/f"{planner.__name__}-{panel}.json"
            temporary = output.with_suffix(".partial")
            temporary.write_text(json.dumps(sorted(reports[planner],key=lambda r:r["seed"]),indent=1),encoding="utf-8")
            temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel",choices=("static","contacts","deadlines"))
    modes = {"tracker": CrossingPlanner, "bio": RetinalPlanner, "combined": CombinedPlanner,
             "confirmed": MotionConfirmedPlanner, "reference": ShadowPlanner}
    parser.add_argument("--mode", choices=[*modes, "all"], default="tracker")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--fresh-check", action="store_true",
                        help="Compare a new confirmed-controller timing run with saved paired trajectories")
    parser.add_argument("--timing-output-dir", type=Path,
                        help="Write serial deadline reports here and read references from runs/p711-safety")
    args = parser.parse_args()
    if args.timing_output_dir and args.panel != "deadlines":
        parser.error("--timing-output-dir requires the deadlines panel")
    timing_dir = args.timing_output_dir or ROOT
    if args.panel == "deadlines":
        timing_dir.mkdir(parents=True, exist_ok=True)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.fresh_check:
        if args.panel != "deadlines" or args.mode != "confirmed":
            parser.error("--fresh-check requires deadlines --mode confirmed")
        output = timing_dir / "MotionConfirmedPlanner-cache-check.json"
        measure_deadlines(MotionConfirmedPlanner, output)
        rows = json.loads(output.read_text())
        refs = {}
        for panel in ("contacts", "static"):
            for row in json.loads((ROOT / f"MotionConfirmedPlanner-{panel}.json").read_text()):
                refs[row["seed"]] = row
        fields = ("actions", "body_collisions", "collision_free_goal_completion",
                  "permanent_stall", "cleared_b1", "cleared_b2")
        if len(rows) != 20 or {r["seed"] for r in rows} != refs.keys():
            raise SystemExit("Incomplete paired comparison")
        changed = [r["seed"] for r in rows if any(r.get(k) != refs[r["seed"]].get(k) for k in fields)]
        worst = max(r["ctrl_p95_ms"] for r in rows)
        misses = sum(r["missed_50ms_deadlines"] for r in rows)
        print(f"Changed trajectories: {changed}; worst episode p95: {worst:.2f} ms; missed deadlines: {misses}")
        print(output.resolve())
        raise SystemExit(int(bool(changed) or worst >= 50))
    if args.panel == "deadlines":
        if args.mode == "all":
            parser.error("Select one controller for a serial timing run")
        planner = modes[args.mode]
        measure_deadlines(planner, timing_dir / f"{planner.__name__}-deadlines.json")
    else:
        run(args.panel, list(modes.values()) if args.mode == "all" else [modes[args.mode]], args.workers)
