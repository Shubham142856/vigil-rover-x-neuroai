"""Replay the frozen planner, introducing a 64-tick straight candidate at tick 5."""
import gzip
import inspect
import json
import sys
from pathlib import Path
from unittest.mock import patch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "VIGIL_NEURO_FINAL"))
import e4_g4_audit as audit
import e4_g2_planner as planner

original_step = planner.ExperimentalE4G2Planner.step
original_lattice = planner.build_extended_general_lattice
lines, start = inspect.getsourcelines(original_step)
score_line = start + next(i for i, s in enumerate(lines) if "scored.append(" in s)


def probe(spec):
    tick = -1
    scores = {}

    def lattice(*args, **kwargs):
        candidates = original_lattice(*args, **kwargs)
        if tick >= 5:
            candidates.append(("probe_forward_64", ("forward",) * 64))
        return candidates

    def trace(frame, event, arg):
        if frame.f_code is not original_step.__code__:
            return None
        if event == "line" and frame.f_lineno == score_line:
            v = frame.f_locals
            scores[v["nm"]] = {k: float(v[k]) for k in (
                "j_total", "goal_prog", "yaw_err", "clr", "unk_frac", "time_cost", "voi", "sense_cost"
            )}
        return trace

    def step(*args, **kwargs):
        nonlocal tick
        tick += 1
        if tick != 5:
            return original_step(*args, **kwargs)
        sys.settrace(trace)
        try:
            return original_step(*args, **kwargs)
        finally:
            sys.settrace(None)

    name = spec["name"]
    path = OUT / "traces" / f"{name}_C_ext_orig.json.gz"
    with gzip.open(path, "rt") as stream:
        baseline = json.load(stream)["ticks"]
    with patch.object(planner, "build_extended_general_lattice", lattice), patch.object(
        planner.ExperimentalE4G2Planner, "step", step
    ):
        run = audit.run_episode(spec, "C_ext_orig", trace_path=OUT / f"{name}_probe.json.gz")
    ticks = run.pop("tick_logs_summary")
    run.pop("actions")
    for k in list(run):
        if "ms" in k:
            del run[k]
    assert baseline[:5] == json.loads(json.dumps(ticks[:5]))
    return dict(result=run, baseline_tick5=baseline[5], probe_tick5=ticks[5], scores=scores)


if __name__ == "__main__":
    results = {s["name"]: probe(s) for s in audit.CAPABILITY_SUITE_MANIFEST
               if s["name"] in {"cap_2a_distant_open", "cap_3_behind_obstacle"}}
    (OUT / "horizon_probe.json").write_text(json.dumps(results, indent=2))
