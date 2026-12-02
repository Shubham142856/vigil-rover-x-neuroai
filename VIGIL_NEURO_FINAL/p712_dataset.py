"""P7.12 grouped splits, historical leakage audit and paired PyBullet interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from p710_collect_bio_dataset import ACTIONS, _collect_episode, episode_tasks
from pilot_dataset_v3 import rollout_multi_horizon_branches


SPLITS = ("train", "val", "test")
STEPS = (8, 32, 56)
PROXY_KEYS = ("y_risk_horizons", "y_risk_protected", "y_progress_protected", "y_signed_delta_u")


def episode_manifest():
    tasks = episode_tasks()
    seeds = [task[1] for task in tasks]
    if len(set(seeds)) != 60 or len(seeds) != 60:
        raise ValueError('Expected the 60 distinct P7.10 episode seeds')
    shuffled = np.random.default_rng(712).permutation(seeds)
    assignments = dict(zip(shuffled, ["train"] * 48 + ["val"] * 6 + ["test"] * 6))
    return {seed: assignments[seed] for seed in seeds}


def comparison(parts):
    histories = {split: [sha256(x.tobytes()).digest() for x in part["X"]]
                 for split, part in parts.items()}
    result = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        seen = set(histories[left])
        result[f"{right}_rows_with_history_in_{left}"] = sum(h in seen for h in histories[right])
        if "episode_id" in parts[left]:
            result[f"{left}_{right}_shared_episodes"] = sorted(
                set(parts[left]["episode_id"].tolist()) & set(parts[right]["episode_id"].tolist()))
    return result


def write_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def write_arrays(path, arrays):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def historical(source, out):
    # Invert the exact permutation of the frozen collector. Its first sampled
    # history has nine populated frames; every subsequent history has more.
    manifest = episode_manifest()
    old = {}
    for split in SPLITS:
        with np.load(source / f"{split}.npz", allow_pickle=False) as data:
            old[split] = dict(data)
    n = sum(len(p["X"]) for p in old.values())
    if n != 7570 or [len(old[s]["X"]) for s in SPLITS] != [6056, 757, 757]:
        raise ValueError("Expected the frozen 7,570-row P7.10 corpus")
    inverse = np.argsort(np.random.default_rng(710).permutation(n))
    ordered = {k: np.concatenate([old[s][k] for s in SPLITS])[inverse] for k in old["train"]}
    groups = ordered["X"].reshape(-1, len(ACTIONS), 24, 24)
    if not np.all(groups == groups[:, :1]) or not np.all(
            ordered["action"].reshape(-1, len(ACTIONS)) == np.arange(len(ACTIONS))):
        raise ValueError("Could not recover original decision groups")
    lengths = np.any(groups[:, 0] != 0, axis=-1).sum(axis=1)
    starts = np.flatnonzero(lengths == 9)
    if len(starts) != len(manifest) or starts[0] != 0 or np.any(lengths < 9):
        raise ValueError("Unexpected episode boundaries")
    sizes = np.diff(np.append(starts, len(groups)))
    ids = np.repeat(list(manifest), sizes * len(ACTIONS))
    ordered["episode_id"] = ids
    ordered["decision_index"] = np.repeat(np.concatenate([np.arange(size) for size in sizes]), len(ACTIONS))
    for key in PROXY_KEYS:
        ordered["planner_" + key] = ordered.pop(key)
    new = {}
    for split in SPLITS:
        index = np.isin(ids, [seed for seed in manifest if manifest[seed] == split])
        new[split] = {key: value[index] for key, value in ordered.items()}
    report = {"source": str(source), "before": comparison(old), "after": comparison(new),
              "splits": {s: {"episodes": len(set(p["episode_id"])), "rows": len(p["X"])}
                         for s, p in new.items()},
              "episodes": [{"episode_id": seed, "scenario": scenario, "split": manifest[seed],
                            "decisions": int(size)} for (scenario, seed, _, _), size in zip(episode_tasks(), sizes)],
              "labels": "Historical planner proxies. Physical contacts were not recorded in these archives."}
    if any(report["after"].values()):
        raise ValueError(f"Overlapping partitions: {report['after']}")
    out.mkdir(parents=True, exist_ok=True)
    for split, arrays in new.items():
        write_arrays(out / f"{split}.npz", arrays)
    write_json(out / "audit.json", report)
    return report


def intervene(task, decision_steps=STEPS):
    records = []
    ticks = []
    initial_contacts = []
    def observe(step, sim, belief):
        initial_contact = bool(sim.evaluator()["body_contact"])
        outcomes = rollout_multi_horizon_branches(sim, list(ACTIONS), belief, sensor_only_heading=True)
        for action in ACTIONS:
            initial_contacts.append(initial_contact)
            ticks.append(step)
            records.append(outcomes[action])
    x, actions, risk, protected, progress, delta = _collect_episode(
        task, branch_observer=observe, decision_steps=decision_steps)
    result = dict(X=np.stack(x), action=np.asarray(actions), tick=np.asarray(ticks),
                  episode_id=np.full(len(x), task[1]), planner_y_risk_horizons=risk,
                  planner_y_risk_protected=protected, planner_y_progress_protected=progress,
                  planner_y_signed_delta_u=delta)
    for key in ("protected_body_contact", "protected_whisker_contact", "protected_progress_m",
                "camera_healthy_end", "signed_info_gain", "continue_risk_bins", "safe_recover"):
        result[key] = np.asarray([row[key] for row in records])
    result["contact_at_start"] = np.asarray(initial_contacts)
    result["protected_time_to_contact_s"] = np.asarray([
        np.nan if r["protected_time_to_contact_s"] is None else r["protected_time_to_contact_s"]
        for r in records
    ])
    return result


def collect(out, workers, smoke):
    manifest = episode_manifest()
    tasks = episode_tasks()
    if smoke:
        # Exercise a moving world in each partition.
        tasks = [next(t for t in tasks if manifest[t[1]] == s and t[2] == "real_world") for s in SPLITS]
    out.mkdir(parents=True, exist_ok=True)
    shards = {s: [] for s in SPLITS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task, arrays in zip(tasks, pool.map(intervene, tasks)):
            shards[manifest[task[1]]].append(arrays)
    parts = {s: {k: np.concatenate([p[k] for p in group]) for k in group[0]}
             for s, group in shards.items()}
    overlaps = comparison(parts)
    if any(overlaps.values()):
        raise ValueError(f"Overlapping intervention partitions: {overlaps}")
    counts = {}
    for split, data in parts.items():
        hits = data["protected_body_contact"]
        flagged = data["planner_y_risk_protected"] >= 0.5
        counts[split] = dict(episodes=len(set(data["episode_id"])), rows=len(hits),
                             contacts=int(hits.sum()), contacts_at_start=int(data["contact_at_start"].sum()),
                             contacts_from_clear_start=int((hits & ~data["contact_at_start"]).sum()),
                             healthy_camera_end=int(data["camera_healthy_end"].sum()),
                             proxy_flagged=int(flagged.sum()), proxy_false_positives=int((flagged & ~hits).sum()),
                             proxy_false_negatives=int((~flagged & hits).sum()))
        write_arrays(out / f"{split}.npz", data)
    report = dict(scope="smoke" if smoke else "full", splits=counts, overlap=overlaps,
                  actions=list(ACTIONS), ticks=STEPS, action_ticks=6, total_branch_ticks=48,
                  episodes=[dict(seed=t[1], scenario=t[0], split=manifest[t[1]]) for t in tasks])
    write_json(out / "audit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("historical", "smoke", "full"))
    parser.add_argument("--root", type=Path, default=Path("runs/p712"))
    parser.add_argument("--source", type=Path, default=Path("runs/p710-gpu/input"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    destination = args.root / args.mode
    report = (historical(args.source, destination) if args.mode == "historical"
              else collect(destination, args.workers, args.mode == "smoke"))
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))
