"""Recount the saved E.4 panel and record a synchronized replay with the final evaluator."""
from pathlib import Path
import gzip
import hashlib
import json
import subprocess
import numpy as np

from e4_frozen_panel import OUT, SOURCE, ROOT, MODELS
from p712_phase_e3_eval import _run_episode, _load_models


def main():
    panel=json.loads((OUT/"leaderboard.json").read_text())
    old=json.loads((SOURCE/"confirm_e3_eval.json").read_text())["raw_rows"]
    manifest=json.loads((SOURCE/"e3_manifests.json").read_text())["confirm_e3"]
    expected={(s["seed"],s["variant"]) for s in manifest}
    assert not any(871072<=s["seed"]<=871095 for s in manifest)
    lines=["# E.4-G0 frozen-controller development panel","",
           "Ordinary execution now delivers native sensor observations; obstacle visibility checks no longer control camera refresh. "
           "The explicit actual arm also passes native observations through. Only declared visual interventions can replace pixels. "
           "The sham edits a disjoint region and preserves target pixels. Historical sham results describe the previous implementation.","",
           "| Controller | Old goals | Corrected goals | Gains | Losses | Old contact events | Corrected contact events |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    total_ticks=0
    for model in MODELS:
        prev={(r["seed"],r["variant"]):r for r in old[model]}
        runs=[r for r in panel["episodes"] if r["model"]==model]
        assert len(runs)==len(expected) and {(r["seed"],r["variant"]) for r in runs}==expected
        pairs=[]
        for r in runs:
            with gzip.open(OUT/r["trace"],"rt") as stream:raw=json.load(stream)
            trial=raw["ordinary"]
            assert raw["explicit_actual_equal"] and trial["wrong_fresh"]==0
            assert all(t["native"]==t["delivered"] and t["native_capture"]==t["capture"] for t in trial["records"])
            assert (trial["goal"],trial["collisions"])==(r["goal"],r["collisions"])
            pairs.append((prev[r["seed"],r["variant"]],trial))
            total_ticks+=len(trial["records"])
        values=dict(old=sum(x["goal"] for x,y in pairs),new=sum(y["goal"] for x,y in pairs),
                    gained=sum(not x["goal"] and y["goal"] for x,y in pairs),lost=sum(x["goal"] and not y["goal"] for x,y in pairs),
                    old_contacts=sum(x["collisions"] for x,y in pairs),contacts=sum(y["collisions"] for x,y in pairs))
        assert values==panel["summary"][model]
        lines.append("| "+model+" | "+" | ".join(str(v) for v in values.values())+" |")
    freeze=json.loads((OUT/"freeze.json").read_text())["git_commit"]
    hashes=json.loads((OUT/"inputs.json").read_text())
    for path,h in hashes.items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
        source=subprocess.check_output(["git","show",freeze+":"+Path(path).as_posix()],cwd=ROOT)
        assert source==(ROOT/path).read_bytes() or source.replace(b"\n",b"\r\n")== (ROOT/path).read_bytes()
    spec=manifest[0]
    models=_load_models(SOURCE)
    for arm in (None,"actual"):
        row=_run_episode("E_learned_relational",spec,models,deadline_ms=float("inf"),record_replay=True,cf_arm=arm)
        name="ordinary" if arm is None else arm
        np.savez_compressed(OUT/f"representative-{name}.npz",rgb=row.pop("replay_frames"))
        (OUT/f"representative-{name}.json").write_text(json.dumps(row))
        if arm is None:
            native=row
        else:
            assert native["actions"]==row["actions"] and native["replay_trace"]==row["replay_trace"]
    lines+=["",f"The audit recounted {len(panel['episodes'])} controller/episode combinations and {total_ticks} ordinary observation ticks. "
            "All ordinary image hashes, capture identities, action sequences and physical outcomes passed the actual-arm comparison. "
            "Model files and manifests matched the frozen Git revision. The 30 episodes are development data; they are reused across controllers.",
            "","The per-tick gzip files, mutation output, evaluator diff, historical source, representative camera/trajectory replays and test logs accompany this report. "
            "This was a behavioral reevaluation with timing constraints disabled. It supplies no new operational latency estimate.",
            "","### Reproduce from D:\\rover","","~~~powershell",
            r".\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p test_e4_delivery.py -v",
            r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_delivery_mutations.py",
            r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_frozen_panel.py",
            r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_delivery_report.py","~~~"]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
