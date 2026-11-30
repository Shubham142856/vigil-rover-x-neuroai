"""Verify the returned checkpoint and summarize paired reserved-seed evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controllers", action="store_true", help="Compare both weight sets with both controllers")
    args = parser.parse_args()
    root = Path("runs/p699-pilot")
    def read(name):
        return json.loads((root / name).read_text())

    training = read("gpu/training.json")
    for name in ("train.npz", "val.npz", "frozen.npz", "train_p69_gpu.py"):
        digest = hashlib.sha256((root / "upload" / name).read_bytes()).hexdigest()
        if digest != training["inputs"][name]:
            raise ValueError(f"Kaggle input mismatch for {name}")
    with np.load(root / "upload/frozen.npz") as frozen, np.load(root / "gpu/pilot_weights.npz") as fitted:
        if set(frozen.files) != set(fitted.files):
            raise ValueError("Checkpoint field mismatch")
        changed = [k for k in frozen.files if not np.array_equal(frozen[k], fitted[k])]
        expected = {f"Full_Bio_Modular__s{s}__{p}" for s in (7, 17, 27)
                    for p in ("hu0_w", "hu0_b", "hu2_w", "hu2_b")}
        if set(changed) != expected:
            raise ValueError(f"Unexpected set of trained tensors: {changed}")

    rows = {model: read(f"{model}_episodes.json") for model in ("frozen", "pilot")}
    if args.controllers:
        rows.update({f"{model}_footprint": read(f"{model}_footprint.json") for model in ("frozen", "pilot")})
    keys = [[(r["suite"], r["scenario"], r["seed"]) for r in values] for values in rows.values()]
    if len(keys[0]) != 18 or len(set(keys[0])) != 18 or any(k != keys[0] for k in keys[1:]):
        raise ValueError("Paired evaluation panel mismatch")

    def metrics(values):
        return dict(episodes=len(values), collision_episodes=sum(r["body_collisions"] > 0 for r in values),
                    contact_events=sum(r["body_collisions"] for r in values),
                    collision_free_goals=sum(r["collision_free_goal_completion"] for r in values),
                    goals=sum(r["goal_completion"] for r in values), stalls=sum(r["permanent_stall"] for r in values),
                    mean_x_m=float(np.mean([r["x_m"] for r in values])))
    result = dict(device=training["device"], changed_tensors=sorted(changed), models={})
    for model, values in rows.items():
        checkpoint = model.removesuffix("_footprint")
        result["models"][model] = dict(offline=read(f"{checkpoint}_offline.json"), total=metrics(values),
                                       by_scenario={sc: metrics([r for r in values if r["scenario"] == sc])
                                                    for sc in sorted({r["scenario"] for r in values})})
    filename = "controller_comparison.json" if args.controllers else "comparison.json"
    (root / filename).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
