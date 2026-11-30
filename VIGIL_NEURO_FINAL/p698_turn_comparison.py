"""Paired frozen-policy comparison and shadow evaluation at measured branch states."""
import argparse
import json
from pathlib import Path

import numpy as np

from footprint_turn_checker import FootprintTurnChecker
from pilot_dataset_v3 import ACTIONS, rollout_multi_horizon_branches
from safety_arbitrator_v2 import ActionFeasibilityChecker
from p698_development_checks import build_offset_world
from p698_replay import CONFIG
from p69_matched_eval import load_replay_assets, _load_ensemble_for_config, run_p69_episode


class ShadowTurnChecker(FootprintTurnChecker):
    def feasible_actions(self, actions, belief_snap, obs, integrity, speed_m_s):
        candidate = super().feasible_actions(actions, belief_snap, obs, integrity, speed_m_s)
        self.vetoes = [a for a, (_, reason) in candidate.items() if reason == "turn_footprint_overlap"]
        # Return the original check on the frozen trajectory.
        return ActionFeasibilityChecker.feasible_actions(self, actions, belief_snap, obs, integrity, speed_m_s)

    def observe_motion(self, *args):
        self.vetoes = []
        super().observe_motion(*args)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation-only", action="store_true")
    mode.add_argument("--probe-fallbacks", action="store_true")
    mode.add_argument("--approach-trial", action="store_true",
                        help="Compare the approach and turn checker with the original controller on both six-layout panels")
    mode.add_argument("--approach-replay", action="store_true", help="Replay the approach checker on the archived and development panel")
    mode.add_argument("--probe-residual", action="store_true", help="Label the approach trial actions immediately before remaining contacts")
    options = parser.parse_args()
    assets, compass, weights = load_replay_assets(Path("runs/p69-models/p69_weights.npz"))
    ensemble, variant, recovery = _load_ensemble_for_config(weights, CONFIG, (7, 17, 27))
    if options.probe_fallbacks or options.probe_residual:
        out = Path("runs/p698-development")
        source = "approach_trial.json" if options.probe_residual else "turn_validation.json"
        trials = json.loads((out / source).read_text())
        probes = []
        for trial in trials:
            divergence = trial["first_divergence"]
            if options.probe_residual and trial["contact_decisions"]:
                target = trial["contact_decisions"][0]["step"]
                probe_steps = range(max(0, target - 3), target + 1)
            elif options.probe_residual or divergence is None:
                continue
            else:
                target = divergence["candidate"]["step"]
                count = 6 if trial["seed"] == 51001 else 1
                probe_steps = range(target - count + 1, target + 1)
            def observe(sim, belief, step, action, reason, predictions):
                if step in probe_steps:
                    branches = rollout_multi_horizon_branches(sim, list(ACTIONS), belief)
                    probes.append(dict(seed=trial["seed"], step=step, action=action, branches=branches))

            def build(sc, s):
                return build_offset_world(trial["posts"], s)

            row = run_p69_episode("offset_posts", CONFIG, trial["seed"], assets, compass, "rover_sim",
                                  ensemble, variant, recovery, "validation", world_factory=build,
                                  turn_checker=FootprintTurnChecker(check_approach=options.probe_residual), decision_observer=observe)
            if row != trial["candidate"]:
                raise AssertionError("Fallback probing changed the paired outcome")
        name = "residual_branches.json" if options.probe_residual else "fallback_branches.json"
        (out / name).write_text(json.dumps(probes, indent=2, allow_nan=False) + "\n")
        return
    if options.validation_only or options.approach_trial:
        rows = []
        seeds = list(range(51000, 51006))
        if options.approach_trial:
            seeds.extend(range(61000, 61006))
        for seed in seeds:
            rng = np.random.default_rng(seed)
            side = (-1, 1)[seed % 2]
            x = float(rng.uniform(0.35, 0.55))
            posts = [(x, side * rng.uniform(0.02, 0.10), rng.uniform(0.025, 0.05)),
                     (x + rng.uniform(0.22, 0.35), -side * rng.uniform(0.06, 0.13), 0.035)]
            def build(sc, s):
                return build_offset_world(posts, s)

            args = ("offset_posts", CONFIG, seed, assets, compass, "rover_sim", ensemble, variant, recovery, "validation")
            baseline_trace, candidate_trace = [], []
            baseline = run_p69_episode(*args, world_factory=build, decision_trace=baseline_trace)
            changed = run_p69_episode(*args, world_factory=build, turn_checker=FootprintTurnChecker(check_approach=options.approach_trial), decision_trace=candidate_trace)
            divergence = next((a["step"] for a, b in zip(baseline_trace, candidate_trace)
                               if a["action"] != b["action"]), None)
            rows.append(dict(seed=seed, posts=posts, baseline=baseline, candidate=changed,
                             first_divergence=None if divergence is None else
                             dict(baseline=baseline_trace[divergence], candidate=candidate_trace[divergence]),
                             contact_decisions=[d for d in candidate_trace if d["contact_after"]]))
            print(seed, baseline["body_collisions"], changed["body_collisions"], flush=True)
        output = Path("runs/p698-development")
        output.mkdir(exist_ok=True)
        filename = "approach_trial.json" if options.approach_trial else "turn_validation.json"
        (output / filename).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        return
    development = json.loads(Path("runs/p698-development/branch_checks.json").read_text())
    archived = json.loads(Path("runs/p698-replay/replay.json").read_text())
    rows = []
    for item in development + archived:
        baseline = item["episode"]
        scenario, seed, suite = (baseline[k] for k in ("scenario", "seed", "suite"))
        build = (lambda sc, s: build_offset_world(item["posts"], s)) if "posts" in item else None
        args = (scenario, CONFIG, seed, assets, compass, "rover_sim", ensemble, variant, recovery, suite)
        checker = ShadowTurnChecker(check_approach=options.approach_replay)
        vetoes = {}

        def record(sim, belief, step, action, reason, predictions):
            vetoes[step] = list(checker.vetoes)

        frozen = run_p69_episode(*args, world_factory=build, turn_checker=checker, decision_observer=record)
        if frozen != baseline:
            raise AssertionError((seed, scenario, "shadow diverged"))
        changed = run_p69_episode(*args, world_factory=build, turn_checker=FootprintTurnChecker(check_approach=options.approach_replay))
        probes = []
        for sample in item["samples"]:
            if sample.get("kind") == "detour" or "verified_detour_" in sample.get("reason", ""):
                action = sample["action"]
                probes.append(dict(step=sample["step"], action=action,
                                   contact=sample["candidates"][action]["protected_contact"],
                                   blocked=action in vetoes[sample["step"]]))
        rows.append(dict(scenario=scenario, seed=seed, baseline=baseline, candidate=changed,
                         selected_detour_probes=probes, veto_steps=sum(bool(v) for v in vetoes.values())))
        print(scenario, seed, baseline["body_collisions"], changed["body_collisions"], flush=True)
    name = "approach_replay.json" if options.approach_replay else "turn_comparison.json"
    out = Path("runs/p698-development") / name
    out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
