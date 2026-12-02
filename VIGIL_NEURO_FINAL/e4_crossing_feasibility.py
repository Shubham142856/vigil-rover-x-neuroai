"""Evaluate a predeclared wait/forward sweep and identify contact partners in frozen replays."""
import argparse
import gzip
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import e4_g41_eval as ev
from e4_crossing_recovery import archive_source


def replay(job):
    spec, commands, wait, out = job
    name = spec["name"]
    events = []
    ticks = []
    with ev.build_env_from_spec(spec) as sim:
        dynamic = {o.body_id for o in sim._dynamic_objs}
        original = ev.pb.getContactPoints
        for tick in range(spec["horizon"]):
            sim.observe()
            action = commands[tick] if commands else ("brake" if tick < wait else "forward")
            kinds = set()

            def contact(*args, **kwargs):
                points = original(*args, **kwargs)
                if points and len(args) >= 2 and args[0] == sim.rover and args[1] in sim.solids:
                    kinds.add("moving" if args[1] in dynamic else "static")
                return points

            with patch.object(ev.pb, "getContactPoints", contact):
                sim.step(action)
            state = sim.evaluator()
            if kinds:
                events.append([tick, sorted(kinds)])
            distance = math.dist(spec["goal_xy"], (state["x_m"], state["y_m"]))
            ticks.append(dict(t=tick, action=action, x=state["x_m"], y=state["y_m"],
                              distance=distance, contacts=state["body_contact_events"]))
            goal = distance <= spec["goal_tol_m"] and not state["body_contact_events"]
            if goal:
                break
    key = "frozen" if commands else str(wait)
    with gzip.open(out / f"{name}_{key}.json.gz", "wt") as stream:
        json.dump(ticks, stream)
    return dict(name=name, policy=key, goal=goal, ticks=tick+1, distance=distance,
                contacts=state["body_contact_events"], observed_contact_partners=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery_run", type=Path)
    args = parser.parse_args()
    parent = args.recovery_run.resolve()
    out = parent / "physical_feasibility"
    out.mkdir()
    archive_source(out)
    specs = json.loads((parent / "manifest.json").read_text())
    baseline = {r["name"]: r for r in json.loads((parent / "results.json").read_text()) if not r["duration"]}
    jobs = []
    for s in specs:
        jobs.append((s, baseline[s["name"]]["actions"], None, out))
        jobs.extend((s, None, wait, out) for wait in range(0, 81, 5))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(replay, jobs))
    for r in rows:
        if r["policy"] == "frozen":
            b = baseline[r["name"]]
            assert r["contacts"] == b["contacts"] and round(r["distance"], 4) == b["final_dist_to_goal_m"]
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    (out / "SHA256.json").write_text(json.dumps(hashes, indent=2))
    print(out)


if __name__ == "__main__":
    main()
