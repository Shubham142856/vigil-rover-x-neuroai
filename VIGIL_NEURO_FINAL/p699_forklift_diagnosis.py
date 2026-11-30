"""Matched forklift diagnostics. Simulator geometry is used only by the evaluator."""
import json
from pathlib import Path

import pybullet as pb

from footprint_turn_checker import FootprintTurnChecker
from p698_replay import CONFIG
from p69_matched_eval import ACTIONS, _load_ensemble_for_config, load_replay_assets, run_p69_episode
from pilot_dataset_v3 import rollout_multi_horizon_branches

ROOT = Path("runs/p699-pilot")


class AgeProbe(FootprintTurnChecker):
    def observe_motion(self, obs, previous, dt, healthy):
        self.old_only = []
        super().observe_motion(obs, previous, dt, healthy)

    def feasible_actions(self, actions, belief_snap, obs, integrity, speed_m_s):
        full = super().feasible_actions(actions, belief_snap, obs, integrity, speed_m_s)
        history = self.sightings
        diagnostics = self.last_diagnostics
        try:
            self.sightings = [(t, pts) for t, pts in history if obs["time_s"] - t <= 0.15]
            recent = super().feasible_actions(actions, belief_snap, obs, integrity, speed_m_s)
        finally:
            self.sightings = history
            self.last_diagnostics = diagnostics
        self.old_only = [a for a in actions if not full[a][0] and recent[a][0]]
        return full


def main():
    assets, compass, weights = load_replay_assets(ROOT / "gpu/pilot_weights.npz")
    ensemble, variant, recovery = _load_ensemble_for_config(weights, CONFIG, (7, 17, 27))
    results = []
    for seed in (74007, 74008):
        args = ("warehouse_forklift_cross", CONFIG, seed, assets, compass, "real_world", ensemble, variant, recovery, "r05")
        reference = []
        baseline = run_p69_episode(*args, decision_trace=reference)
        checker = AgeProbe(check_approach=True)
        steps, probes, trace = [], [], []
        first_difference = None
        def observe(sim, belief, step, action, reason, preds):
            nonlocal first_difference
            cart = pb.getAABB(sim._dynamic_objs[0].body, physicsClientId=sim.client)
            rover = pb.getAABB(sim.rover, physicsClientId=sim.client)
            clear = cart[1][1] < rover[0][1] or cart[0][1] > rover[1][1]
            steps.append(dict(step=step, cart_clear_y=clear, old_only=list(checker.old_only), action=action))
            if first_difference is None and action != reference[step]["action"]:
                first_difference = step
            if first_difference is not None and (step == first_difference or
                    (len(probes) == 1 and clear and "forward" in checker.old_only)):
                br = rollout_multi_horizon_branches(sim, list(ACTIONS), belief)
                probes.append(dict(step=step, original_action=reference[step]["action"], action=action,
                                   branches={a: dict(contact=b["protected_body_contact"], progress=b["protected_progress_m"])
                                             for a, b in br.items()}))
        checked = run_p69_episode(*args, turn_checker=checker, decision_observer=observe, decision_trace=trace)
        for name, row in (("pilot_episodes", baseline), ("pilot_footprint", checked)):
            archived = json.loads((ROOT / (name + ".json")).read_text())
            assert row == next(r for r in archived if r["seed"] == seed)
        results.append(dict(seed=seed, first_difference=first_difference, steps=steps, probes=probes, trace=trace))
    (ROOT / "forklift_diagnosis.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
