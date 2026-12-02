"""Independent black-box capture-to-monitor witness for ordinary and explicit E.3 delivery."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from p712_phase_e3_eval import ROOT, _load_models, _run_episode
import p712_phase_e3_eval as evaluator


def digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def witness(spec, models, arm, model_name="E_learned_relational"):
    native = {}
    records = []
    factory = evaluator.make_phase_e3_world
    monitor = evaluator.ObservationIntegrityMonitor.step

    def world(*args, **kwargs):
        sim = factory(*args, **kwargs)
        observe = sim.observe

        def capture():
            obs = observe()
            native.update(rgb=digest(obs["rgb"]), capture=obs["capture_s"])
            return obs
        sim.observe = capture
        return sim

    def receive(instance, obs, *args, **kwargs):
        integrity = monitor(instance, obs, *args, **kwargs)
        records.append(dict(tick=len(records), capture=obs["capture_s"], native_capture=native["capture"], delivery=obs.get("delivery_s"), age=obs.get("frame_age_s"), valid=obs["frame_valid"],
                            native=native["rgb"], delivered=digest(obs["rgb"]), healthy=bool(integrity.camera_healthy)))
        return integrity

    with patch.object(evaluator, "make_phase_e3_world", world), patch.object(evaluator.ObservationIntegrityMonitor, "step", receive):
        result = _run_episode(model_name, spec, models, deadline_ms=float("inf"), cf_arm=arm)
    fresh = [r for i,r in enumerate(records) if i == 0 or r["capture"] != records[i-1]["capture"]]
    wrong = [r for r in fresh if r["native"] != r["delivered"]]
    return dict(first_reveal=result["first_reveal_tick"], fresh_captures=len(fresh), wrong_fresh=len(wrong),
                first_wrong=wrong[0]["tick"] if wrong else None, goal=result["goal"], actions=result["actions"], collisions=result["collisions"], progress=result["along_goal_m"], records=records)


if __name__ == "__main__":
    source=ROOT/"runs/p712-phase-e3"
    spec=next(s for s in json.loads((source/"e3_manifests.json").read_text())["confirm_e3"]
              if s["seed"]==912000 and s["variant"]=="left_open_right_blocked")
    models=_load_models(source)
    results={name:witness(spec,models,arm) for name,arm in (("ordinary",None),("explicit_actual","actual"))}
    out=ROOT/"runs/e4-g0-corrected"
    out.mkdir(exist_ok=True)
    for name,r in results.items():
        print(name,{k:v for k,v in r.items() if k!="records"})
    (out/"delivery-witness.json").write_text(json.dumps({"spec":spec,"results":results},indent=2))
