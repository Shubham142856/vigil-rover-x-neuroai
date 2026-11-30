"""Paired camera-memory refresh trial with fixed Kaggle weights."""
import json
from footprint_turn_checker import FootprintTurnChecker
from p699_forklift_diagnosis import CONFIG, ROOT
from p69_matched_eval import _load_ensemble_for_config, load_replay_assets, run_p69_episode


def main():
    assets, compass, weights = load_replay_assets(ROOT / "gpu/pilot_weights.npz")
    ensemble, variant, recovery = _load_ensemble_for_config(weights, CONFIG, (7, 17, 27))
    rows = []
    archived = json.loads((ROOT / "pilot_footprint.json").read_text())
    for sc, suite, mode, seeds in (
        ("warehouse_forklift_cross", "r05", "real_world", (74006, 74007, 74008, 75000, 75001, 75002, 75003)),
        ("chicane_slalom", "reserved", "untouched", (74012, 74013, 74014, 75004, 75005, 75006, 75007)),
    ):
        for seed in seeds:
            args = (sc, CONFIG, seed, assets, compass, mode, ensemble, variant, recovery, suite)
            prior = next((r for r in archived if r["seed"] == seed), None)
            if prior is None:
                prior = run_p69_episode(*args, turn_checker=FootprintTurnChecker(check_approach=True))
            candidate = run_p69_episode(*args, turn_checker=FootprintTurnChecker(check_approach=True, refresh_visible=True))
            rows.append(dict(seed=seed, scenario=sc, prior=prior, candidate=candidate))
            print(seed, candidate["body_collisions"], candidate["goal_completion"], flush=True)
    (ROOT / "forklift_refresh_trial.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
