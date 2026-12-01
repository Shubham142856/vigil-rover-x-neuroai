"""Offline contact identity, stopping-time measurement and matched physics branches."""
import json
from pathlib import Path

import pybullet as pb

from closed_loop_benchmark import build_scenario

ROOT = Path("runs/p711-safety")


def investigate(row):
    seed = row["seed"]
    trace = row["trace"]
    keys = ("visible", "confirmed", "would_brake")
    first = {key: next((i for i,t in enumerate(trace) if t.get(key)), None) for key in keys}
    # Prefer the first actual predicted intersection. If it never occurs, bound
    # avoidability using the first motion evidence, explicitly labeled as such.
    start = first["would_brake"] if first["would_brake"] is not None else first["confirmed"]
    with build_scenario(row["scenario"], seed, "real_world") as sim:
        states = []
        branches = {}
        impact = None
        for i,d in enumerate(trace):
            if i == start:
                saved = pb.saveState(physicsClientId=sim.client)
                snapshot = sim.snapshot_state()
                try:
                    for cmd in ("brake","slow","left","right"):
                        stop = None
                        before = sim.evaluator()["body_contact_events"]
                        for tick in range(len(trace)-i):
                            sim.step(cmd if tick < 6 else "brake")
                            ev = sim.evaluator()
                            if stop is None and ev["speed_m_s"] <= .01:
                                stop = (tick+1)*.05
                        branches[cmd] = dict(contact_events=ev["body_contact_events"]-before,
                                             time_to_rest_s=stop,end_x_m=ev["x_m"])
                        pb.restoreState(saved,physicsClientId=sim.client)
                        sim.restore_state(snapshot)
                finally:
                    pb.removeState(saved,physicsClientId=sim.client)
            ev = sim.evaluator()
            states.append(dict(time_s=d["time_s"], speed_m_s=ev["speed_m_s"],
                               contact_events=ev["body_contact_events"]))
            sim.step(d["action"])
            if impact is None and sim.evaluator()["body_contact_events"]:
                ids = [obj.body_id for obj in sim._dynamic_objs]
                impact = dict(tick=i+1,time_s=(i+1)*.05,
                              moving_actor=any(pb.getContactPoints(sim.rover,actor,physicsClientId=sim.client)
                                               for actor in ids))
        if sim.evaluator()["body_contact_events"] != row["body_collisions"]:
            raise RuntimeError("Replay contact event count disagrees with recorded run")
    margin = None
    if impact and branches and branches["brake"]["time_to_rest_s"] is not None:
        margin = impact["time_s"] - start*.05 - branches["brake"]["time_to_rest_s"] - .05
    return dict(seed=seed,first_tick=first,branch_tick=start,impact=impact,branches=branches,
                brake_margin_with_one_tick_latency_s=margin,reference_physics=states)


if __name__ == "__main__":
    source = json.loads((ROOT/"ShadowPlanner-contacts.json").read_text())
    if len(source) != 4:
        raise RuntimeError("Four completed reference replays required")
    (ROOT/"crossing_forensics.json").write_text(json.dumps([investigate(r) for r in source],indent=1))
