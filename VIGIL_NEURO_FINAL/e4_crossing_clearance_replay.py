"""Offline paired clearance diagnosis on development or validation crossing cases."""
import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pybullet as pb

import e4_bio_crossing_eval as ev
from e4_bio_crossing_worlds import build_crossing_env, offline_eval_crossing_state

SOURCE = ev.ROOT / "runs/e4-bio-crossing-20261203-020200"
SCORED = ("forward",) * 8 + ("brake",) * 72


def physical_rollout(spec, actions, expected):
    """Replay a candidate in an independent simulator, verifying the actual branch state."""
    with build_crossing_env(spec) as sim:
        for act in actions:
            sim.observe()
            sim.step(act)
        state = sim.evaluator()
        for k in ("x_m", "y_m", "yaw_rad", "speed_m_s", "body_contact_events"):
            if abs(state[k] - expected[k]) > 1e-8:
                raise RuntimeError(f"Physical branch prefix mismatch: {k}")
        dist = lambda s: math.dist(spec["goal_xy"], (s["x_m"], s["y_m"]))
        prefix = None
        for i, act in enumerate(SCORED[:spec["horizon"] - len(actions)], 1):
            sim.observe()
            sim.step(act)
            end = sim.evaluator()
            if i == 8:
                prefix = dict(progress_m=dist(state)-dist(end), contacts=end["body_contact_events"])
        return dict(prefix=prefix, simulated_ticks=i, end_contacts=end["body_contact_events"])


def mask_box(x, y, box, margin):
    lo, hi = box
    return ((x >= lo[0]-margin) & (x <= hi[0]+margin) &
            (y >= lo[1]-margin) & (y <= hi[1]+margin))


def run(spec, intervene=None):
    history = []
    decisions = []
    capture = {}
    evidence = []
    events = []
    target = None
    saw_occupied = False
    map_class, planner_class = ev.SensorLocalOccupancyMap, ev.BioCrossingPlanner

    def world(s):
        capture["sim"] = build_crossing_env(s)
        return capture["sim"]

    class Map(map_class):
        def update(self, *args, **kwargs):
            nonlocal saw_occupied, target
            ret = super().update(*args, **kwargs)
            t = len(decisions)
            sim = capture["sim"]
            occupied = offline_eval_crossing_state(sim, spec)["corridor_occupied_eval"]
            if not events or occupied != events[-1]["occupied"]:
                events.append(dict(t=t, occupied=bool(occupied)))
            saw_occupied |= occupied
            now = self.last_time_s
            # Record past footprints in the estimated-map frame at observation time.
            (rx, ry, _), yaw = sim.pose()
            ox, oy, oyaw = self.pose
            dx, dy = self.xs[:, None]-ox, self.ys[None, :]-oy
            c, s = math.cos(yaw-oyaw), math.sin(yaw-oyaw)
            x, y = rx+c*dx-s*dy, ry+s*dx+c*dy
            dynamic = np.zeros(self.log_odds.shape, dtype=bool)
            for obj in sim._dynamic_objs:
                dynamic |= mask_box(x, y, pb.getAABB(obj.body_id, physicsClientId=sim.client), 0)
            if "past" not in capture:
                capture["past"] = dynamic.copy()
            state = sim.evaluator()
            check = (saw_occupied and not occupied and not state["body_contact_events"]
                     and t+8 <= spec["horizon"] and target is None)
            if check:
                result = self.evaluate_batch([("fwd_8", SCORED)], now=now)[0][2]
                if not evidence or not result["safe"] or intervene == t:
                    trial = physical_rollout(spec, history, state)
                    eligible = trial["prefix"]["contacts"] == 0 and trial["prefix"]["progress_m"] > 0.01
                    if eligible:
                        current = np.zeros_like(dynamic)
                        for body in sim.solids:
                            current |= mask_box(x, y, pb.getAABB(body, physicsClientId=sim.client), self.res_m)
                        stale = (capture["past"] & ~current & (self.cell_states(now) == 2)
                                 & (now-self.last_obs_s >= 0.10))
                        event = dict(t=t, physical=trial, map_safe_before=bool(result["safe"]),
                                     stale_cells=int(stale.sum()), map_safe_after=bool(result["safe"]))
                        if not evidence:
                            evidence.append(event)
                        # Require physical safety over the entire padded comparison as well.
                        if (not result["safe"] and trial["simulated_ticks"] == 80
                                and trial["end_contacts"] == 0 and stale.any()):
                            target = t
                            if evidence[-1]["t"] != t:
                                evidence.append(event)
                            if intervene == t:
                                self.log_odds[stale] = 0.0
                                self.last_obs_s[stale] = -np.inf
                                event["map_safe_after"] = bool(self.evaluate_batch([("fwd_8", SCORED)], now=now)[0][2]["safe"])
            capture["past"] |= dynamic
            return ret

    class Planner(planner_class):
        def step(self, *args, **kwargs):
            t = len(decisions)
            inspect_tick = any(e["t"] == t for e in evidence)
            row = dict(t=t)
            def profile(frame, event, arg):
                if event == "return" and frame.f_code is planner_class.step.__code__:
                    loc = frame.f_locals
                    preds = loc.get("learned_map") or {}
                    row["scored"] = {name: dict(total=float(j), prediction=preds.get(name))
                                     for j,name,*_ in loc.get("scored", [])
                                     if name in ("fwd_8","hold_brake")}
                    row["dynamic_threat"] = bool(loc.get("dyn_loom", False))
            previous = sys.getprofile()
            if inspect_tick:
                sys.setprofile(profile)
            try:
                act, reason = super().step(*args, **kwargs)
            finally:
                if inspect_tick:
                    sys.setprofile(previous)
            history.append(act)
            decisions.append(dict(row, action=act, reason=reason))
            return act, reason

    with patch.object(ev,"build_crossing_env",world), patch.object(ev,"SensorLocalOccupancyMap",Map), patch.object(ev,"BioCrossingPlanner",Planner):
        r = ev.run_bio_crossing_episode(spec,"Full_T4T5","Full_T4T5",SOURCE/"checkpoints/weights_Full_T4T5_rep0.npz",
                                        deadline_ms=float("inf"))
    return dict(events=events, opportunities=evidence, target=target, decisions=decisions,
                goal=r["goal_reached"], contacts=r["contacts"], first_contact=r["first_contact_tick"],
                distance=r["final_dist_to_goal_m"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev_r05_canonical","val"], default="dev_r05_canonical")
    parser.add_argument("--limit", type=int)
    args=parser.parse_args()
    specs=json.loads((SOURCE/"manifest.json").read_text())[args.split]
    specs=[s for s in specs if s.get("dynamic") or not s.get("custom_layout",True)]
    if args.limit is not None:
        if args.limit < 1: parser.error("--limit must be positive")
        specs=specs[:args.limit]
    out=ev.ROOT/"runs"/("clearance-replay-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir()
    print(out, flush=True)
    lines=[]
    for spec in specs:
        a=run(spec)
        tick=a["target"]
        b=run(spec,tick) if tick is not None else None
        if b is not None:
            assert b["target"] == tick and a["decisions"][:tick] == b["decisions"][:tick]
        dif=next((i for i,(x,y) in enumerate(zip(a["decisions"],b["decisions"])) if x["action"]!=y["action"]),None) if b else None
        report=dict(spec=spec,baseline=a,branch=b,first_action_change=dif)
        (out/(spec["name"]+".json")).write_text(json.dumps(report,indent=2))
        first=a["opportunities"][0]["t"] if a["opportunities"] else None
        line=f"{spec['name']} first_feasible={first} intervention={tick} action_change={dif} baseline_goal={a['goal']} baseline_contacts={a['contacts']}"
        if b: line+=f" branch_goal={b['goal']} branch_contacts={b['contacts']}"
        lines.append(line)
        print(line,flush=True)
        (out/"summary.txt").write_text("\n".join(lines)+"\n")
    files=[Path(__file__), SOURCE/"manifest.json",SOURCE/"checkpoints/weights_Full_T4T5_rep0.npz",*out.iterdir()]
    (out/"SHA256.json").write_text(json.dumps({str(p.relative_to(ev.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))


if __name__=="__main__":
    main()
