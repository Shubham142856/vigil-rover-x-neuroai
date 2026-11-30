"""Replay selected frozen P6.9 gate episodes and label candidate actions after arbitration."""
import csv
import json
from collections import Counter
from pathlib import Path

from p69_matched_eval import ACTIONS, _load_ensemble_for_config, load_replay_assets, run_p69_episode
from pilot_dataset_v3 import rollout_multi_horizon_branches

CONFIG = "P69_Full_Bio_Modular"
CASES = [
    ("g08", "open_healthy", 0),
    ("g08", "looming_post", 0),
    ("g08", "occluded_hazard", 0),
    ("untouched", "chicane_slalom", 9001),
    ("untouched", "chicane_slalom", 9002),
    ("untouched", "blind_alcove_emergence", 9000),
]


def main():
    assets, compass, weights = load_replay_assets(Path("runs/p69-models/p69_weights.npz"))
    ensemble, variant, recovery = _load_ensemble_for_config(weights, CONFIG, (7, 17, 27))
    with Path("runs/p69-closed-loop/episodes_p69.csv").open() as stream:
        archive = {(r["suite"], r["scenario"], int(r["seed"])): r for r in csv.DictReader(stream)
                   if r["config"] == CONFIG}
    output = Path("runs/p698-replay")
    output.mkdir(exist_ok=True)
    results = []
    for suite, scenario, seed in CASES:
        samples = []
        trace = []
        decisions = Counter()
        first_contact = None

        def observe(sim, belief, step, action, reason, predictions):
            nonlocal first_contact
            decisions[(action, reason)] += 1
            if first_contact is None and sim.evaluator()["body_contact"]:
                first_contact = step
            collision_probe = scenario == "chicane_slalom" and seed == 9002 and step in (28, 32)
            first_sample = not samples and (scenario == "open_healthy" or action != "forward")
            if predictions is None or not (first_sample or collision_probe):
                return
            branches = rollout_multi_horizon_branches(sim, list(ACTIONS), belief)
            samples.append(dict(step=step, action=action, reason=reason, candidates={
                a: dict(r_prot=predictions[a]["r_prot"], c03=predictions[a]["r_cum"][0],
                        protected_contact=b["protected_body_contact"], contact03=b["continue_risk_bins"][0],
                        min_clearance_m=b["protected_min_clearance_m"], progress_m=b["protected_progress_m"])
                for a, b in branches.items()
            }))

        row = run_p69_episode(scenario, CONFIG, seed, assets, compass,
                              "rover_sim" if suite == "g08" else "untouched",
                              ensemble, variant, recovery, suite, decision_observer=observe, decision_trace=trace)
        frozen = archive[suite, scenario, seed]
        for field, value in row.items():
            matches = abs(value - float(frozen[field])) < 1e-8 if isinstance(value, float) else str(value) == frozen[field]
            if not matches:
                raise AssertionError((scenario, seed, field, value, frozen[field]))
        results.append(dict(episode=row, trace=trace, first_observed_contact_step=first_contact, samples=samples,
                            decisions=[dict(action=a, reason=r, steps=n) for (a, r), n in decisions.items()]))
        print(scenario, seed, "matched", flush=True)
    (output / "replay.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
