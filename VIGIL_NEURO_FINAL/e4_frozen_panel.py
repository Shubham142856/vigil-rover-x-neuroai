"""Reevaluate frozen E.3 policies; audit sensor and action parity against explicit actual."""
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from e4_delivery_witness import witness
from p712_phase_e3_eval import MODELS, ROOT, _load_models

SOURCE = ROOT / "runs/p712-phase-e3"
OUT = ROOT / "runs/e4-g0-corrected"


def init():
    global models
    models = _load_models(SOURCE)


def replay(job):
    name, spec = job
    actual = witness(spec, models, None, name)
    control = witness(spec, models, "actual", name)
    # The first-reveal detector runs every fresh tick on the explicit actual path.
    if actual != control or actual["wrong_fresh"] or any(r["native"] != r["delivered"] for r in actual["records"]):
        raise RuntimeError(f"Native/actual parity failure {name} {spec}")
    filename = f"{name}-{spec['seed']}-{spec['variant']}.json.gz"
    with gzip.open(OUT/filename, "wt", encoding="utf-8") as stream:
        json.dump(dict(model=name, spec=spec, ordinary=actual, explicit_actual_equal=True),stream)
    return dict(model=name, seed=spec["seed"], variant=spec["variant"], family=spec["family"],
                goal=actual["goal"], collisions=actual["collisions"], progress=actual["progress"], trace=filename)


def main():
    OUT.mkdir(exist_ok=True)
    specs=json.loads((SOURCE/"e3_manifests.json").read_text())["confirm_e3"]
    archive=json.loads((SOURCE/"confirm_e3_eval.json").read_text())["raw_rows"]
    with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
        rows=list(pool.map(replay,[(name,s) for name in MODELS for s in specs]))
    summary={}
    for name in MODELS:
        old={(r["seed"],r["variant"]):r for r in archive[name]}
        selected=[r for r in rows if r["model"]==name]
        assert len(selected)==len(old)==30
        for r in selected:
            previous=old[r["seed"],r["variant"]]
            r.update(previous_goal=previous["goal"],previous_collisions=previous["collisions"])
        summary[name]=dict(old=sum(r["previous_goal"] for r in selected),new=sum(r["goal"] for r in selected),
                           gained=sum(r["goal"] and not r["previous_goal"] for r in selected),
                           lost=sum(r["previous_goal"] and not r["goal"] for r in selected),
                           old_contacts=sum(r["previous_collisions"] for r in selected),contacts=sum(r["collisions"] for r in selected))
    (OUT/"leaderboard.json").write_text(json.dumps(dict(summary=summary,episodes=rows),indent=2))
    print(json.dumps(summary))
    sources=[*SOURCE.glob("weights*.npz"),ROOT/"runs/p712-phase-d/weights_cond_D.npz",ROOT/"runs/p712-phase-e/weights_phase_e_rec.npz", SOURCE/"e3_manifests.json",SOURCE/"confirm_e3_eval.json"]
    (OUT/"inputs.json").write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))
    (OUT/"evaluator.diff").write_bytes(subprocess.check_output(["git","diff","HEAD","--","VIGIL_NEURO_FINAL/p712_phase_e3_eval.py"],cwd=ROOT))


if __name__=="__main__":
    main()
