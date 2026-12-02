"""Offline matched-prefix crossing interventions. No oracle information enters Arm A."""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

import e4_g41_eval as ev
from e4_g41_evidence import archive_source


def run_trial(job):
    spec, start, duration, out = job
    key = f"{spec['name']}_{start}_{duration}"
    trace = out / (key + ".json.gz")
    features = []
    processed = {}
    visible_pixels = {}
    base_env = ev.RealWorldEnv
    base_vision = ev.DualPathwayT4T5Vision
    base_planner = ev.ExperimentalG41Planner

    class WitnessEnv(base_env):
        def render(self):
            render_image = ev.pb.getCameraImage

            def witness(*args, **kwargs):
                result = render_image(*args, **kwargs)
                ids = [obj.body_id for obj in self._dynamic_objs]
                segmentation = np.asarray(result[4])
                visible_pixels[self._tick / self.CTRL_HZ] = int(np.isin(segmentation & 0xffffff, ids).sum())
                return result

            with patch.object(ev.pb, "getCameraImage", witness):
                return super().render()

    class WitnessVision(base_vision):
        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            processed["output"] = result
            return result

    class BranchPlanner(base_planner):
        def step(self, obs, occ, belief, integrity, vision, goal, **kwargs):
            tick = self._tick_counter
            action, reason = super().step(obs, occ, belief, integrity, vision, goal, **kwargs)
            fresh = processed.pop("output", None) is vision
            if fresh:
                processed["capture"] = obs.get("capture_s")
            source = processed.get("capture")
            vector = vision.get("spatial_bio_13") if source is not None else None
            features.append(dict(proposed_action=action, feature_capture_s=source,
                                 feature_present=vector is not None, feature_fresh=fresh,
                                 spatial_bio_13=list(map(float, vector)) if vector is not None else None,
                                 evaluator_dynamic_pixels=visible_pixels.get(obs.get("capture_s"))))
            if start <= tick < start + duration:
                self.base.plan.clear()
                return "brake", "offline_brake_intervention"
            return action, reason

    with patch.object(ev, "ExperimentalG41Planner", BranchPlanner), patch.object(
        ev, "RealWorldEnv", WitnessEnv
    ), patch.object(ev, "DualPathwayT4T5Vision", WitnessVision):
        result = ev.run_g41_episode(spec, "A", trace_path=trace, record_candidates=False,
                                    record_replay=duration == 0)
    if duration == 0:
        np.savez_compressed(out / (key + "_frames.npz"), frames=result.pop("replay_frames"))
        result.pop("replay_trace")
    with gzip.open(trace, "rt") as stream:
        record = json.load(stream)
    for row, measured in zip(record["ticks"], features, strict=True):
        row.update(measured)
        if row["feature_capture_s"] is None:
            for name in ("raw_lplc2", "residual_lplc2", "residual_lc4", "lateral_imbalance"):
                row[name] = None
    with gzip.open(trace, "wt") as stream:
        json.dump(record, stream)
    ticks = record["ticks"]
    result = {k: result[k] for k in ("goal_reached", "contacts", "final_dist_to_goal_m", "actions")}
    result.update(name=spec["name"], start=start, duration=duration, trace=trace.name,
                  first_contact=next((r["t"] for r in ticks if r["contacts"]), None),
                  first_visible_fresh=next((r["t"] for r in ticks if r["feature_fresh"]
                                            and (r["evaluator_dynamic_pixels"] or 0) > 0), None))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = ev.ROOT / "runs" / ("crossing-recovery-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir()
    archive_source(out)
    specs = [s for s in ev.build_g41_manifest() if s["capability"] == "goal_across_moving_traffic"]
    assert len(specs) == 2
    (out / "manifest.json").write_text(json.dumps(specs, indent=2))
    rows = [run_trial((s, -1, 0, out)) for s in specs]
    jobs = []
    for s, baseline in zip(specs, rows):
        archived = ev.ROOT / "runs/g41-20261203-004000/traces" / (s["name"] + "_armA.json.gz")
        with gzip.open(archived, "rt") as stream:
            assert baseline["actions"] == [r["selected_action"] for r in json.load(stream)["ticks"]]
        contact = baseline["first_contact"]
        jobs.extend((s, contact - lead, duration, out) for lead in (5, 15, 30, 45)
                    for duration in (10, 30, 60))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.extend(pool.map(run_trial, jobs))
    baselines = {r["name"]: r for r in rows if r["duration"] == 0}
    for r in rows:
        baseline = baselines[r["name"]]
        pos = max(0, r["start"])
        assert r["actions"][:pos] == baseline["actions"][:pos]
        if r["duration"]:
            assert all(a == "brake" for a in r["actions"][pos:pos+r["duration"]])
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    (out / "SHA256.json").write_text(json.dumps(hashes, indent=2))
    print(out)


if __name__ == "__main__":
    main()
