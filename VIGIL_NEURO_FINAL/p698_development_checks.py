"""Development-only matched branch checks on six mirrored, offset-post layouts."""
import json
from pathlib import Path

from p698_replay import CONFIG
from p69_matched_eval import ACTIONS, _load_ensemble_for_config, load_replay_assets, run_p69_episode
from pilot_dataset_v3 import rollout_multi_horizon_branches
from rover_sim import RoverSim


def build_offset_world(layout, world_seed):
    sim = RoverSim(scene="open", seed=world_seed, fault="none")
    for x, y, width in layout:
        sim.solids.append(sim.box([x, y, 0.12], [0.025, width, 0.12], 0, [0.86, 0.17, 0.09, 1]))
    sim.packet = None
    sim.queue.clear()
    sim.update_camera()
    return sim


def evaluate(seed, layout, assets, compass, ensemble, variant, recovery):
    def build(scenario, world_seed):
        return build_offset_world(layout, world_seed)

    samples = []
    trace = []
    brake_streak = 0
    last_guard = -100
    guard_count = 0
    brake_sampled = False

    def observe(sim, belief, step, action, reason, predictions):
        nonlocal brake_streak, brake_sampled, last_guard, guard_count
        brake_streak = brake_streak + 1 if action == "brake" else 0
        if predictions is None or sim.evaluator()["body_contact"]:
            return
        guard = "verified_detour_" in reason and guard_count < 2 and step - last_guard >= 4
        stalled = brake_streak >= 4 and not brake_sampled
        if not (guard or stalled):
            return
        if guard:
            last_guard = step
            guard_count += 1
        if stalled:
            brake_sampled = True
        branches = rollout_multi_horizon_branches(sim, list(ACTIONS), belief)
        candidates = {}
        for a, branch in branches.items():
            p = predictions[a]
            candidates[a] = dict(predicted_progress_vs_brake=p["progress"] - predictions["brake"]["progress"],
                                 measured_progress_vs_brake=branch["protected_progress_m"] - branches["brake"]["protected_progress_m"],
                                 predicted_gain_vs_brake=p["delta_u"] - predictions["brake"]["delta_u"],
                                 measured_gain_vs_brake=branch["signed_info_gain"],
                                 protected_contact=branch["protected_body_contact"])
        samples.append(dict(step=step, kind="detour" if guard else "braking", action=action, candidates=candidates))

    args = ("offset_posts", CONFIG, seed, assets, compass, "rover_sim", ensemble, variant, recovery, "development")
    baseline = run_p69_episode(*args, world_factory=build)
    episode = run_p69_episode(*args, decision_observer=observe, decision_trace=trace, world_factory=build)
    if baseline != episode:
        raise AssertionError(f"Branch instrumentation changed the episode at seed {seed}")
    for sample in samples:
        decision = trace[sample["step"]]
        sample["decision"] = decision
    return dict(seed=seed, posts=layout, episode=episode, samples=samples)


def summarize(results):
    turns = {a: dict(approved=0, contact=0, selected=0, selected_contact=0) for a in ("left", "right")}
    brakes = []
    for result in results:
        for sample in result["samples"]:
            if sample["kind"] == "braking":
                brakes.append(sample)
                continue
            for a, counts in turns.items():
                candidate = sample["decision"]["candidates"][a]
                if "detour_score" in candidate:
                    contact = sample["candidates"][a]["protected_contact"]
                    selected = a == sample["action"]
                    counts["approved"] += 1
                    counts["contact"] += int(contact)
                    counts["selected"] += int(selected)
                    counts["selected_contact"] += int(selected and contact)
    metrics = {}
    for a in ("forward", "slow"):
        rows = [s["candidates"][a] for s in brakes]
        if rows:
            metrics[a] = {key: sum(row[key] for row in rows) / len(rows)
                          for key in ("predicted_progress_vs_brake", "measured_progress_vs_brake",
                                      "predicted_gain_vs_brake", "measured_gain_vs_brake")}
            metrics[a]["protected_contacts"] = sum(row["protected_contact"] for row in rows)
    return dict(layouts=len(results), braking_states=len(brakes), turns=turns, braking_means=metrics)


def main():
    assets, compass, weights = load_replay_assets(Path("runs/p69-models/p69_weights.npz"))
    ensemble, variant, recovery = _load_ensemble_for_config(weights, CONFIG, (7, 17, 27))
    results = []
    for i, (x, offset, width) in enumerate([(0.375, 0.045, 0.035), (0.425, 0.065, 0.045), (0.49, 0.085, 0.04)]):
        for j, side in enumerate((-1, 1)):
            layout = [(x, side * offset, width), (x + 0.28, -side * 0.105, 0.035)]
            seed = 41000 + i * 2 + j
            results.append(evaluate(seed, layout, assets, compass, ensemble, variant, recovery))
            print(seed, len(results[-1]["samples"]), "probes; paired episode matched", flush=True)
    out = Path("runs/p698-development")
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summarize(results), indent=2, allow_nan=False) + "\n")
    (out / "branch_checks.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
