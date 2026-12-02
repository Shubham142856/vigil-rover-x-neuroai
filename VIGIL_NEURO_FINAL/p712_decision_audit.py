"""Audit the P7.12 pilot and collect training-only, counterfactual decision states."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from p712_dataset import ACTIONS, episode_tasks, intervene, write_arrays, write_json

# Assigned before collection. Different variants of a base world stay together.
# Reserved families are for the next experiment, not retroactive historical holdouts.
FAMILIES = {
    "train": (("corridor_pedestrian", "real_world"), ("close_static", "p69"),
              ("close_occluded_hazard", "p69"), ("open_healthy", "rover_sim")),
    "validation": (("lab_glass_wall", "real_world"),),
    "calibration": (("warehouse_forklift_cross", "real_world"),),
    "final": (("blind_alcove_emergence", "p69"), ("ramp_descent", "real_world")),
}
TICKS = tuple(range(8, 57, 8))


def manifest():
    rows = []
    for split, families in FAMILIES.items():
        for family, backend in families:
            for _ in range(12):
                rows.append(dict(split=split, scenario=family, backend=backend, seed=871000 + len(rows)))
    return rows


def summarize_states(data):
    rows = []
    order = np.lexsort((data["action"], data["tick"], data["episode_id"]))
    if len(order) % len(ACTIONS):
        raise ValueError("Incomplete action group")
    for ix in order.reshape(-1, len(ACTIONS)):
        seed, tick = int(data["episode_id"][ix[0]]), int(data["tick"][ix[0]])
        if (not np.all(data["episode_id"][ix] == seed) or not np.all(data["tick"][ix] == tick)
                or not np.array_equal(data["action"][ix], np.arange(len(ACTIONS)))
                or not np.all(data["X"][ix] == data["X"][ix[0]])):
            raise ValueError("Actions must share an episode, tick and observation")
        hits = data["protected_body_contact"][ix]
        state = "mixed" if hits.any() else "all_contact_free"
        if hits.all():
            state = "all_contact"
        rows.append(dict(seed=seed, tick=tick, state=state,
                         contact_free=[a for a, hit in zip(ACTIONS, hits) if not hit]))
    return rows


def collect_one(row):
    return intervene((row["scenario"], row["seed"], row["backend"], 64), TICKS)


def blindspot_probe(seed=11):
    from blindspot_dataset import make_paired_world
    from pilot_dataset_v3 import rollout_multi_horizon_branches
    from spatial_belief_v2 import FactorizedSpatialBelief

    histories = []
    contacts = {}
    for variant in ("occluded_clear", "occluded_hazard"):
        with make_paired_world(variant, seed=seed) as sim:
            belief = FactorizedSpatialBelief()
            obs = sim.observe()
            history = [obs]
            belief.update(obs)
            for _ in range(6):
                obs = sim.step("forward")
                belief.update(obs, action_cmd="forward")
                history.append(obs)
            histories.append(history)
            outcomes = rollout_multi_horizon_branches(sim, ACTIONS, belief, sensor_only_heading=True)
            contacts[variant] = {a: outcomes[a]["protected_body_contact"] for a in ACTIONS}
    equal = all(a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
                for a, b in zip(*histories))
    differences = [a for a in ACTIONS if contacts["occluded_clear"][a] != contacts["occluded_hazard"][a]]
    return dict(seed=seed, identical_observations=equal, protected_contacts=contacts,
                differing_contact_actions=differences, demonstrated_risk_ambiguity=bool(equal and differences))


def audit(root):
    source = Path("runs/p712/full")
    meta = json.loads((source / "audit.json").read_text())
    families = {s: {r["scenario"] for r in meta["episodes"] if r["split"] == s}
                for s in ("train", "val", "test")}
    report = {"pilot_family_overlap": {}, "pilot_states": {}}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        report["pilot_family_overlap"][f"{a}_{b}"] = sorted(families[a] & families[b])
    for s in families:
        with np.load(source / f"{s}.npz") as data:
            report["pilot_states"][s] = dict(Counter(r["state"] for r in summarize_states(data)))
    task = next(t for t in episode_tasks() if t[1] == 70036)
    trace = intervene(task, tuple(range(24, 57, 4)))
    write_arrays(root / "development-trace-70036.npz", trace)
    report["training_trace"] = summarize_states(trace)
    report["blindspot_probe"] = blindspot_probe()
    write_json(root / "decision-audit.json", report)
    return report


def _collect_rows(episodes, workers):
    """Run paired intervention collection over manifest rows and summarize decisions."""
    states = []
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, data in zip(episodes, pool.map(collect_one, episodes)):
            data["scenario"] = np.full(len(data["X"]), row["scenario"])
            states.extend(summarize_states(data))
            parts.append(data)
            print(row["scenario"], row["seed"], flush=True)
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    report = {"states": dict(Counter(r["state"] for r in states)),
              "episodes_with_mixed_states": sorted({r["seed"] for r in states if r["state"] == "mixed"}),
              "decisions": states}
    return merged, report


def train_panel(root, workers):
    episodes = [r for r in manifest() if r["split"] == "train"]
    merged, report = _collect_rows(episodes, workers)
    write_arrays(root / "train.npz", merged)
    write_json(root / "training-decisions.json", report)
    return {k: v for k, v in report.items() if k != "decisions"}


def collect_manifest_split(manifest_path, out_dir, split_name, workers, limit=None, allow_final=False):
    """Collect a reserved manifest split without altering manifest assignments."""
    if split_name == "final" and not allow_final:
        raise ValueError("Refusing to unseal 'final' split without explicit allow_final=True")
    loaded = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    episodes = [r for r in loaded["episodes"] if r["split"] == split_name]
    if limit is not None:
        episodes = episodes[:limit]
    if not episodes:
        raise ValueError(f"No episodes found for split={split_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    merged, report = _collect_rows(episodes, workers)
    out_name = "val.npz" if split_name == "validation" else ("cal.npz" if split_name == "calibration" else f"{split_name}.npz")
    write_arrays(out_dir / out_name, merged)
    write_json(out_dir / f"{split_name}-decisions.json", report)
    return {k: v for k, v in report.items() if k != "decisions"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "train-panel", "collect-split"))
    parser.add_argument("--split", choices=("validation", "calibration", "final"))
    parser.add_argument("--manifest", type=Path, default=Path("runs/p712-fallback/manifest.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-final", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/p712-fallback"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "collect-split":
        if not args.split:
            parser.error("--split is required for stage=collect-split")
        print(collect_manifest_split(args.manifest, args.out, args.split, args.workers, args.limit, args.allow_final))
    else:
        write_json(args.out / "manifest.json", dict(episodes=manifest(), ticks=TICKS, actions=list(ACTIONS),
                   protected_action_ticks=6, total_ticks=48, controller="P7.10 sensor-only"))
        print(audit(args.out) if args.stage == "audit" else train_panel(args.out, args.workers))
