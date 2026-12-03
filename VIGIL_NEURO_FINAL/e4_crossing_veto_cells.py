"""Attribute archived validation vetoes using the frozen occupancy rollout."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pybullet as pb
import e4_bio_crossing_eval as ev
from e4_crossing_clearance_replay import SCORED, mask_box
from p710_audit_observability import detect_column_ground_points


def diagnose(report, wanted=None, rendered=None):
    spec = report["spec"]
    baseline = report["baseline"]
    target = baseline["target"]
    occ = ev.SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    belief = ev.FactorizedSpatialBelief(max_age_s=0.6)
    monitor = ev.ObservationIntegrityMonitor()
    past = np.zeros_like(occ.log_odds, dtype=bool)
    writer = np.zeros_like(occ.log_odds, dtype=int)
    prev = "brake"
    sources = {}
    with ev.build_crossing_env(spec) as sim:
        for t in range(target + 1):
            obs = sim.observe()
            ir = monitor.step(obs, imu_enabled=True)
            bs = belief.update(obs, delta_yaw_rad=ir.delta_yaw_rad,
                               heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)
            before = occ.log_odds.copy()
            last_line = 0
            def watch(frame, event, arg):
                nonlocal last_line
                if wanted and frame.f_code is detect_column_ground_points.__code__:
                    if event == "return":
                        sources["bottom"] = frame.f_locals["v_bot_arr"]
                    return watch
                if frame.f_code is not occ.update.__func__.__code__:
                    return None
                if event in ("line", "return"):
                    if wanted and frame.f_lineno == 308 and event == "line":
                        v = frame.f_locals
                        cols = v["det"]["hit_cols"][v["ok_d"]][v["ok_h"]]
                        for i,j,u in zip(v["ix_h"],v["iy_h"],cols):
                            if (i,j) not in wanted:
                                continue
                            image = rendered[round(float(obs["capture_s"]), 8)]
                            row = int(sources["bottom"][u])
                            model = sim._sensor_model
                            shift = round(model.cam.shutter_px_per_rad_s * image["yaw_rate"] * row/96)
                            sy,sx = model._distortion_map[row,(int(u)-shift)%128]
                            rr,cc = int(round(float(sy))),int(round(float(sx)))
                            body = int(image["seg"][rr,cc])
                            depth = float(image["depth"][rr,cc])
                            z = 8*.015/(8-(8-.015)*depth)
                            kind = "actor" if body in {obj.body_id for obj in sim._dynamic_objs} else "static" if body in sim.solids else "other"
                            sources[i,j] = dict(t=t,pixel=[int(u),row],body=body,kind=kind,
                                                optical_depth_m=z,estimated_rover_forward_m=float(v["det"]["hit_depth_m"][np.searchsorted(v["det"]["hit_cols"],u)]))
                    writer[occ.log_odds > before] = last_line
                    before[:] = occ.log_odds
                    last_line = frame.f_lineno
                return watch
            old_trace = sys.gettrace()
            sys.settrace(watch)
            try:
                occ.update(obs, prev, bs, ir, compute_metrics=False)
            finally:
                sys.settrace(old_trace)
            (rx, ry, _), yaw = sim.pose()
            ox, oy, heading = occ.pose
            c, s = math.cos(yaw-heading), math.sin(yaw-heading)
            dx, dy = occ.xs[:, None]-ox, occ.ys[None, :]-oy
            x, y = rx+c*dx-s*dy, ry+s*dx+c*dy
            dynamic = np.zeros_like(past)
            for obj in sim._dynamic_objs:
                dynamic |= mask_box(x, y, pb.getAABB(obj.body_id, physicsClientId=sim.client), 0)
            if t < target:
                past |= dynamic
                prev = baseline["decisions"][t]["action"]
                sim.step(prev)
        solid = np.zeros_like(past)
        for body in sim.solids:
            solid |= mask_box(x, y, pb.getAABB(body, physicsClientId=sim.client), occ.res_m)
        now = obs["time_s"]
        removed = past & ~solid & (occ.cell_states(now)==2) & (now-occ.last_obs_s >= .1)
        assert removed.sum() == baseline["opportunities"][-1]["stale_cells"]
        cells = []

        def record(frame, event, arg):
            if event == "return" and frame.f_code is occ.evaluate_batch.__func__.__code__:
                v = frame.f_locals
                ids, counts = np.unique(v["flat_idx"][v["vals"] == 2], return_counts=True)
                for index, count in zip(ids, counts):
                    i, j = divmod(int(index), occ.ny)
                    cells.append(dict(index=[i,j], samples=int(count), age_s=float(now-occ.last_obs_s[i,j]),
                                      last_direct_hit=sources.get((i,j)),
                                      last_increase_line=int(writer[i,j]),
                                      world_xy=[float(x[i,j]),float(y[i,j])], past_actor=bool(past[i,j]),
                                      near_current_solid=bool(solid[i,j]), removed=bool(removed[i,j])))
        previous = sys.getprofile()
        sys.setprofile(record)
        try:
            result = occ.evaluate_batch([("fwd_8", SCORED)], now=now)[0][2]
        finally:
            sys.setprofile(previous)
        assert cells and sum(r["samples"] for r in cells) == result["occupied_hits"]
        return dict(name=spec["name"], tick=target, cells=cells)


def trace_pixels(job):
    report, wanted = job
    render = pb.getCameraImage
    rendered = {}
    from real_world_env import RealWorldEnv
    original = RealWorldEnv.render
    current = {}
    def stamp(sim):
        current.update(time=round(sim._tick/sim.CTRL_HZ,8), yaw_rate=sim._angular_velocity())
        return original(sim)
    def capture(*args, **kwargs):
        result = render(*args, **kwargs)
        rendered[current["time"]] = dict(depth=np.asarray(result[3]), seg=np.asarray(result[4]), yaw_rate=current["yaw_rate"])
        return result
    with patch.object(pb, "getCameraImage", capture), patch.object(RealWorldEnv,"render",stamp):
        return diagnose(report, wanted, rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pixels", action="store_true")
    args = parser.parse_args()
    reports = [json.loads(p.read_text()) for p in sorted(args.run.glob("va*.json"))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(diagnose, [r for r in reports if r["baseline"]["target"] is not None]))
    assert rows
    if args.pixels:
        reports_by_name = {r["spec"]["name"]:r for r in reports}
        jobs = [(reports_by_name[r["name"]], {tuple(c["index"]) for c in r["cells"]}) for r in rows]
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(trace_pixels,jobs))
    out = args.run/("veto_pixels.json" if args.pixels else "veto_cells.json")
    out.write_text(json.dumps(rows,indent=2))
    print(len(rows), "vetoes", out)
    print(Counter((c["near_current_solid"], c["past_actor"], c["removed"])
                  for row in rows for c in row["cells"]))
