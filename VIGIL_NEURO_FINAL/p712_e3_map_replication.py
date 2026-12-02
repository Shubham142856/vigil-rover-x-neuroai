"""Bidirectional occupancy-estimator transplants on the archived E.3 action-divergent subset."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
import numpy as np

from p712_phase_e3_eval import _load_models, _run_episode

ROOT = Path("runs/p712-phase-e3")
KEYS = ("actions", "goal", "collisions", "along_goal_m", "ticks_used")


def identity(row):
    return row["seed"], row["variant"]


def probe_case(job):
    spec, archive, arm = job
    start = archive[arm]["first_reveal_tick"]
    end = archive[arm]["first_changed_tick_vs_actual"]
    assert start is not None and start <= end
    models = _load_models(ROOT)
    states = {}
    runs = {}
    applied = {}

    def run(recipient, donor=None):
        label = recipient if donor is None else f"{recipient}_with_{donor}_map"
        applied[label] = []
        def transplant(t, occ, actions, pose):
            if not start <= t <= end:
                return occ
            pos = np.r_[pose[0], pose[1]]
            if donor is None:
                states[recipient,t] = tuple(actions), pos, deepcopy(occ)
                return occ
            prefix, expected_pose, saved = states[donor,t]
            if tuple(actions) != prefix:
                return occ
            np.testing.assert_allclose(pos,expected_pose,rtol=0,atol=1e-10)
            applied[label].append(t)
            return deepcopy(saved)
        result = _run_episode("E_learned_relational", spec, models, deadline_ms=float("inf"),
                              cf_arm=recipient, map_probe=transplant)
        runs[label] = {k:result[k] for k in KEYS}

    for a in ("actual",arm):
        run(a)
        for k in KEYS[1:]:
            if runs[a][k] != archive[a][k]:
                raise ValueError(f"Baseline mismatch {identity(spec)} {a} {k}")
    def first(a,b):
        return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
    if first(runs["actual"]["actions"],runs[arm]["actions"])!=end:
        raise ValueError("Archived divergence did not reproduce")
    for recipient,donor in (("actual","actual"),(arm,arm),(arm,"actual"),("actual",arm)):
        run(recipient,donor)
        label=f"{recipient}_with_{donor}_map"
        if recipient==donor and runs[label]!=runs[recipient]:
            raise ValueError("Self-transplant changed trajectory")
        if not applied[label]:
            raise ValueError("No aligned donor states")
    return dict(seed=spec["seed"],family=spec["family"],variant=spec["variant"],arm=arm,
                reveal=start,divergence=end,runs=runs,transplanted_ticks=applied)


if __name__=="__main__":
    archive=json.loads((ROOT/"confirm_e3_eval.json").read_text())["seeking_vs_use"]["rows"]
    specs={identity(s):s for s in json.loads((ROOT/"e3_manifests.json").read_text())["confirm_e3"]}
    jobs=[(specs[identity(r)],{x["cf_arm"]:x for x in archive if identity(x)==identity(r)},r["cf_arm"])
          for r in archive if r["cf_arm"] in ("withheld","sustained_withheld")
          and r["first_changed_tick_vs_actual"] is not None]
    with ProcessPoolExecutor(max_workers=min(4,len(jobs))) as pool:
        cases=list(pool.map(probe_case,jobs))
    out=ROOT/"map-swap-replication"
    out.mkdir(exist_ok=True)
    (out/"results.json").write_text(json.dumps(cases,indent=2))
    lines=["# Occupancy-map swap replication", "",
           "All archived single-frame and sustained withholding comparisons with an executed-action difference are included. "
           "The donor map replaces the full occupancy estimator immediately after its sensor update, from first reveal through the original first action divergence. "
           "Only identical action prefixes and aligned physical poses are eligible. Subsequent simulation runs freely.", "",
           "| Seed | Mask | Divergence tick | Actual / masked actions | Actual map into masked / masked map into actual actions at that tick | Goals: actual / masked / actual map into masked / masked map into actual | Contacts in the same order |",
           "|---|---|---:|---|---|---|---|"]
    for c in cases:
        m=c["arm"]; t=c["divergence"]; rs=c["runs"]
        r=[rs[k] for k in ("actual",m,f"{m}_with_actual_map",f"actual_with_{m}_map")]
        act=[x["actions"][t] if t<len(x["actions"]) else "ended" for x in r]
        lines.append(f"| {c['seed']} | {m} | {t} | {' / '.join(act[:2])} | {' / '.join(act[2:])} | "
                     + " / ".join(str(int(x["goal"])) for x in r)+" | "+" / ".join(str(x["collisions"]) for x in r)+" |")
    lines+=["","All historical baseline goals, contact-event counts, reported progress, duration and first action divergence reproduced. Both self-swaps preserved full action sequences and outcomes in every comparison. "
            "This is a conditional mechanism test on selected action-divergent cases. Two window lengths on one seed are dependent observations. A whole-estimator transplant does not isolate individual grid cells, neural activity, or deliberate information seeking."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
