"""Compare frozen learned rankings with candidate-independent predictions per decision."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "VIGIL_NEURO_FINAL"))
import p712_phase_e3_eval as ev


def main():
    source = ROOT / "runs/p712-phase-e3"
    specs = json.loads((source / "e3_manifests.json").read_text())["confirm_e3"]
    name = "E_learned_relational"
    models = ev._load_models(source)
    model = models[name]
    predict = model.predict_candidates
    partial = OUT / "learned_probe.json"
    results = json.loads(partial.read_text()) if partial.exists() else []
    done = {(r["pair_id"], r["variant"], r["condition"]) for r in results}
    for spec in specs:
        for flat in (False, True):
            condition = "flat" if flat else "trained"
            if (spec["pair_id"], spec["variant"], condition) in done:
                continue
            calls = 0

            def measured(*args):
                nonlocal calls
                calls += 1
                outputs = predict(*args)
                if flat:
                    return {k: np.full_like(v, np.mean(v)) for k, v in outputs.items()}
                return outputs

            with patch.object(model, "predict_candidates", measured):
                result = ev._run_episode(name, spec, models, deadline_ms=float("inf"))
            result.update(condition=condition, prediction_calls=calls)
            results.append(result)
            partial.write_text(json.dumps(results, indent=2))
    for trained, flat in zip(results[::2], results[1::2]):
        print(trained["seed"], trained["variant"], trained["goal"], flat["goal"],
              trained["actions"] != flat["actions"], trained["collisions"], flat["collisions"],
              trained["prediction_calls"], flat["prediction_calls"])


if __name__ == "__main__":
    main()
