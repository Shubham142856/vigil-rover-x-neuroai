"""Compare frozen and GPU-fitted utility heads with a fixed controller and reserved seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
from footprint_turn_checker import FootprintTurnChecker
from p698_replay import CONFIG
from p69_matched_eval import ACTIONS, _load_ensemble_for_config, load_replay_assets, run_p69_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--offline-only", action="store_true")
    mode_group.add_argument("--footprint", action="store_true", help="Enable the experimental approach and turn checks")
    mode_group.add_argument("--refresh-visible", action="store_true", help="Enable footprint checks with visual memory refresh")
    args = parser.parse_args()
    assets, compass, weights = load_replay_assets(args.weights)
    ensemble, variant, recovery = _load_ensemble_for_config(weights, CONFIG, (7, 17, 27))
    if len(ensemble.policies) != 3:
        raise ValueError("Expected all three ensemble members")
    if args.offline_only:
        with np.load("runs/p699-pilot/branches/test.npz", allow_pickle=False) as d:
            progress, gain, relative = [], [], []
            for i, seq in enumerate(d["X"]):
                preds = ensemble.predict_actions(seq)
                action = ACTIONS[d["action"][i]]
                progress.append(preds[action]["progress"] - d["y_progress_protected"][i])
                gain.append(preds[action]["delta_u"] - d["y_signed_delta_u"][i])
                if action == "forward":
                    brake_index = i + ACTIONS.index("brake")
                    assert np.array_equal(seq, d["X"][brake_index]) and d["action"][brake_index] == ACTIONS.index("brake")
                    relative.append(preds[action]["progress"] - preds["brake"]["progress"]
                                    - (d["y_progress_protected"][i] - d["y_progress_protected"][brake_index]))
            result = dict(rows=len(progress), progress_mae_m=float(np.mean(np.abs(progress))),
                          gain_mae=float(np.mean(np.abs(gain))), forward_vs_brake_mae_m=float(np.mean(np.abs(relative))))
    else:
        result = []
        panels = [("g08", "rover_sim", ("open_healthy", "looming_post")),
                  ("r05", "real_world", ("warehouse_forklift_cross", "ramp_descent")),
                  ("reserved", "untouched", ("chicane_slalom", "blind_alcove_emergence"))]
        for suite, mode, scenarios in panels:
            for scenario in scenarios:
                for _ in range(3):
                    seed = 74000 + len(result)
                    checker = None
                    if args.footprint or args.refresh_visible:
                        checker = FootprintTurnChecker(check_approach=True, refresh_visible=args.refresh_visible)
                    row = run_p69_episode(scenario, CONFIG, seed, assets, compass, mode, ensemble, variant,
                                          recovery, suite, turn_checker=checker)
                    result.append(row)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
