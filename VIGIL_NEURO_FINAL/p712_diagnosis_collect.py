"""Stage 1: Preregistered dev_v2 collection, tick-completeness check, and cal reconciliation."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from blindspot_dataset import ORACLE_KEYS, SectorBelief
from closed_loop_benchmark import build_scenario
from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p69_targeted_dataset import build_p69_world
from p710_collect_bio_dataset import ACTIONS
from p711_crossing import ground_observation
from p712_dataset import write_arrays, write_json
from p712_learning_gate import sha256_file
from pilot_dataset_v3 import DT_CTRL_S, HORIZON_STEPS, extract_features_v3, rollout_multi_horizon_branches
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision


REPO_ROOT = Path(__file__).resolve().parent.parent

DEV_V2_SPEC = [
    {"scenario": "warehouse_forklift_cross", "backend": "real_world", "seeds": list(range(872000, 872012)),
     "max_steps": 120, "ticks": (64, 72, 80, 88, 96, 104, 112)},
    {"scenario": "looming_post", "backend": "rover_sim", "seeds": list(range(872012, 872024)),
     "max_steps": 64, "ticks": (16, 24, 32, 40, 48, 56)},
]


def dev_v2_manifest_rows() -> List[dict]:
    """Return the preregistered dev_v2 manifest rows (seeds 872000..872023)."""
    rows = []
    for block in DEV_V2_SPEC:
        for seed in block["seeds"]:
            rows.append({
                "split": "dev_v2",
                "scenario": block["scenario"],
                "backend": block["backend"],
                "seed": int(seed),
                "max_steps": int(block["max_steps"]),
                "ticks": list(block["ticks"]),
            })
    return rows


def collect_verified_episode(row: dict) -> dict:
    """Roll out sensor-only P7.10 controller, verify all requested ticks fire, and branch."""
    scenario = row["scenario"]
    seed = int(row["seed"])
    backend = row["backend"]
    max_steps = int(row["max_steps"])
    ticks = tuple(int(t) for t in row["ticks"])
    if not ticks or max_steps <= max(ticks):
        raise ValueError(f"max_steps={max_steps} cannot reach max requested tick {max(ticks)}")

    bel1 = SectorBelief(max_age_s=0.45)
    bel2 = FactorizedSpatialBelief(max_age_s=0.60)
    occ = SensorLocalOccupancyMap()
    pl = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
    mon = ObservationIntegrityMonitor(max_freeze_probes=2)
    vis = DualPathwayT4T5Vision()

    hist: List[np.ndarray] = []
    lstate = None
    last_cap = None
    prev_t = 0.0
    prev_action = "brake"
    vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}

    Xs, acts, ep_ids, tick_arr, start_hits = [], [], [], [], []
    prot_hits, new_prot_hits, tact_hits, prot_ttc, cont_bins, prog_m, info_g = [], [], [], [], [], [], []
    within_budget, new_within_budget, beyond_budget, exceeds_budget = [], [], [], []
    obs_extras = []
    visited_ticks: List[int] = []
    branch_horizon_steps = int(HORIZON_STEPS[-1])  # 48 steps = 2.40 s

    ctx = build_p69_world(scenario, seed) if backend == "p69" else build_scenario(scenario, seed, env_mode=backend)
    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            if not ORACLE_KEYS.isdisjoint(obs):
                raise AssertionError("Oracle field leaked into observation")
            dt = max(0.05, obs["time_s"] - prev_t)
            prev_t = obs["time_s"]
            rep = mon.step(obs, imu_enabled=True)
            s1 = bel1.update(obs)
            if obs["capture_s"] != last_cap:
                dt_b = 0.1 if last_cap is None else max(0.05, obs["capture_s"] - last_cap)
                vis_out = vis.step(obs["rgb"], dt_b, rep.imu_gyro_z, rep.imu_gyro_y)
                ipm_out = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0) if rep.camera_healthy else {
                    "obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False
                }
                last_cap = obs["capture_s"]
            s2 = bel2.update(
                obs,
                delta_yaw_rad=rep.delta_yaw_rad,
                heading_unc_delta_rad=rep.heading_uncertainty_delta_rad,
                compass_conc=bel2.compass_conc,
                action_cmd=prev_action,
                visual_motion_stable=bool(rep.camera_healthy and abs(float(vis_out.get("residual_lc4", 0.0))) < 0.18),
            )
            f_v3, lstate = extract_features_v3(obs, s1, s2, vis_out, ipm_out, lstate, dt)
            f_v3[14] = 0.0
            hist.append(f_v3)
            occ.update(obs, prev_action, s2, rep, compute_metrics=False)

            if step in ticks:
                visited_ticks.append(step)
                seq = np.zeros((24, 24), dtype=np.float32)
                recent = hist[-24:]
                seq[-len(recent):] = np.stack(recent)

                # Extract raw sensor observability signals outside 24x24 (for Stage 3 comparison).
                g_obs = ground_observation(obs["rgb"]) if rep.camera_healthy else None
                g_extra = np.array([
                    1.0 if g_obs is not None else 0.0,
                    float(g_obs[0][0]) if g_obs is not None else 4.0,
                    float(g_obs[0][1]) if g_obs is not None else 0.0,
                    float(g_obs[1]) if g_obs is not None else 0.0,
                    float(vis_out.get("lateral_imbalance", 0.0)),
                ], dtype=np.float32)

                init_contact = bool(sim.evaluator()["body_contact"])
                outcomes = rollout_multi_horizon_branches(sim, list(ACTIONS), bel2, sensor_only_heading=True)
                rem_s = float((max_steps - step) * DT_CTRL_S)
                over_budget = bool(step + branch_horizon_steps > max_steps)

                for a_idx, a_name in enumerate(ACTIONS):
                    out = outcomes[a_name]
                    hit = bool(out["protected_body_contact"])
                    new_hit = bool(hit and not init_contact)
                    w_hit = bool(out["protected_whisker_contact"])
                    ttc = out["protected_time_to_contact_s"]
                    ttc_val = np.nan if ttc is None else float(ttc)
                    hit_in_budget = bool(hit and ttc is not None and float(ttc) <= rem_s + 1e-9)
                    new_in_budget = bool(new_hit and ttc is not None and float(ttc) <= rem_s + 1e-9)
                    hit_beyond_budget = bool(hit and not hit_in_budget)

                    Xs.append(seq)
                    acts.append(a_idx)
                    ep_ids.append(seed)
                    tick_arr.append(step)
                    start_hits.append(init_contact)
                    prot_hits.append(hit)
                    new_prot_hits.append(new_hit)
                    tact_hits.append(w_hit)
                    prot_ttc.append(ttc_val)
                    cont_bins.append(out["continue_risk_bins"])
                    prog_m.append(float(out["protected_progress_m"]))
                    info_g.append(float(out["signed_info_gain"]))
                    within_budget.append(hit_in_budget)
                    new_within_budget.append(new_in_budget)
                    beyond_budget.append(hit_beyond_budget)
                    exceeds_budget.append(over_budget)
                    obs_extras.append(g_extra)

            action, _ = pl.step(obs, occ, s2, rep, vis_out, prev_action=prev_action, ipm_out=ipm_out)
            prev_action = action
            obs = sim.step(action)

    # Hard failure if any requested decision tick was silently skipped.
    if visited_ticks != sorted(ticks):
        raise RuntimeError(f"Requested ticks {sorted(ticks)} != visited {visited_ticks} on seed {seed}")

    return {
        "X": np.stack(Xs).astype(np.float32),
        "action": np.asarray(acts, dtype=np.int64),
        "episode_id": np.asarray(ep_ids, dtype=np.int64),
        "tick": np.asarray(tick_arr, dtype=np.int64),
        "scenario": np.full(len(Xs), scenario),
        "contact_at_start": np.asarray(start_hits, dtype=bool),
        "protected_body_contact": np.asarray(prot_hits, dtype=bool),
        "new_protected_body_contact": np.asarray(new_prot_hits, dtype=bool),
        "protected_whisker_contact": np.asarray(tact_hits, dtype=bool),
        "protected_time_to_contact_s": np.asarray(prot_ttc, dtype=np.float64),
        "continue_risk_bins": np.asarray(cont_bins, dtype=np.float64),
        "protected_progress_m": np.asarray(prog_m, dtype=np.float64),
        "signed_info_gain": np.asarray(info_g, dtype=np.float64),
        "protected_body_contact_within_budget": np.asarray(within_budget, dtype=bool),
        "new_protected_body_contact_within_budget": np.asarray(new_within_budget, dtype=bool),
        "protected_body_contact_beyond_budget": np.asarray(beyond_budget, dtype=bool),
        "exceeds_episode_budget": np.asarray(exceeds_budget, dtype=bool),
        "sensor_extra_5": np.stack(obs_extras).astype(np.float32),
    }


def reconcile_and_collect(out_dir: Path, workers: int = 6) -> dict:
    """Collect dev_v2, reconcile calibration window mismatch, and audit decision states."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = dev_v2_manifest_rows()
    manifest = {
        "name": "dev_v2",
        "rollout_controller": "P7.10_sensor_only",
        "protected_action_ticks": 6,
        "protected_brake_ticks": 42,
        "episodes": rows,
    }
    write_json(out_dir / "dev_v2_manifest.json", manifest)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(collect_verified_episode, rows))

    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    write_arrays(out_dir / "dev_v2.npz", merged)

    # Check history leakage against prior train/val/cal archives.
    dev_hashes = {sha256(x.tobytes()).digest() for x in merged["X"]}
    prior_overlap = {}
    for name, rel in (
        ("train", REPO_ROOT / "runs/p712-fallback/train.npz"),
        ("validation", REPO_ROOT / "runs/p712-learning-gate/partitions/val.npz"),
        ("calibration", REPO_ROOT / "runs/p712-learning-gate/partitions/cal.npz"),
    ):
        if rel.exists():
            with np.load(rel, allow_pickle=False) as d:
                h_other = {sha256(x.tobytes()).digest() for x in d["X"]}
                ep_other = set(int(e) for e in d["episode_id"].tolist())
            prior_overlap[name] = {
                "shared_episodes": sorted(ep_other & {int(r["seed"]) for r in rows}),
                "shared_histories": len(dev_hashes & h_other),
            }

    # Summarize full horizon vs within-budget outcomes per scenario.
    n_actions = len(ACTIONS)
    order = np.lexsort((merged["action"], merged["tick"], merged["episode_id"]))
    groups = order.reshape(-1, n_actions)
    by_scenario: Dict[str, dict] = {}
    decision_records = []
    for ix in groups:
        sc = str(merged["scenario"][ix[0]])
        seed = int(merged["episode_id"][ix[0]])
        tick = int(merged["tick"][ix[0]])
        hits_full = merged["protected_body_contact"][ix]
        hits_new = merged["new_protected_body_contact"][ix]
        hits_budg = merged["protected_body_contact_within_budget"][ix]
        hits_new_budg = merged["new_protected_body_contact_within_budget"][ix]
        hits_beyond = merged["protected_body_contact_beyond_budget"][ix]
        hits_tact = merged["protected_whisker_contact"][ix]
        start_c = bool(merged["contact_at_start"][ix[0]])
        state_full = "all_tested_contact" if hits_full.all() else ("mixed" if hits_full.any() else "all_contact_free")
        state_new = (
            "started_in_contact" if start_c else (
                "all_tested_new_contact" if hits_new.all() else ("mixed_new_contact" if hits_new.any() else "all_new_contact_free")
            )
        )
        state_budg = "all_tested_contact" if hits_budg.all() else ("mixed" if hits_budg.any() else "all_contact_free")
        bucket = by_scenario.setdefault(sc, {
            "episodes": set(), "decisions": 0, "rows": 0,
            "full_states": Counter(), "new_only_states": Counter(), "within_budget_states": Counter(),
            "mixed_episodes_full": set(), "mixed_episodes_new": set(), "mixed_episodes_budget": set(),
            "contacts_full": 0, "new_contacts_full": 0, "tactile_contacts_full": 0,
            "contacts_within_budget": 0, "new_contacts_within_budget": 0, "contacts_beyond_budget": 0,
            "contacts_at_start": 0, "rows_exceeding_budget": 0,
        })
        bucket["episodes"].add(seed)
        bucket["decisions"] += 1
        bucket["rows"] += n_actions
        bucket["full_states"][state_full] += 1
        bucket["new_only_states"][state_new] += 1
        bucket["within_budget_states"][state_budg] += 1
        if state_full == "mixed":
            bucket["mixed_episodes_full"].add(seed)
        if state_new == "mixed_new_contact":
            bucket["mixed_episodes_new"].add(seed)
        if state_budg == "mixed":
            bucket["mixed_episodes_budget"].add(seed)
        bucket["contacts_full"] += int(hits_full.sum())
        bucket["new_contacts_full"] += int(hits_new.sum())
        bucket["tactile_contacts_full"] += int(hits_tact.sum())
        bucket["contacts_within_budget"] += int(hits_budg.sum())
        bucket["new_contacts_within_budget"] += int(hits_new_budg.sum())
        bucket["contacts_beyond_budget"] += int(hits_beyond.sum())
        bucket["contacts_at_start"] += int(merged["contact_at_start"][ix].sum())
        bucket["rows_exceeding_budget"] += int(merged["exceeds_episode_budget"][ix].sum())

        decision_records.append({
            "rollout_controller": "P7.10_sensor_only",
            "scenario": sc,
            "seed": seed,
            "tick": tick,
            "history_sha256": sha256(merged["X"][ix[0]].tobytes()).hexdigest(),
            "contact_at_start": start_c,
            "exceeds_episode_budget": bool(merged["exceeds_episode_budget"][ix[0]]),
            "state_full_48t": state_full,
            "state_new_contact": state_new,
            "state_within_budget": state_budg,
            "contact_free_actions_full": [ACTIONS[k] for k, h in enumerate(hits_full) if not h],
        })

    serializable_sc = {}
    for sc, b in by_scenario.items():
        serializable_sc[sc] = {
            "episodes": len(b["episodes"]),
            "decisions": b["decisions"],
            "rows": b["rows"],
            "full_states": dict(b["full_states"]),
            "new_only_states": dict(b["new_only_states"]),
            "within_budget_states": dict(b["within_budget_states"]),
            "mixed_distinct_episodes_full": len(b["mixed_episodes_full"]),
            "mixed_episode_ids_full": sorted(b["mixed_episodes_full"]),
            "mixed_distinct_episodes_new": len(b["mixed_episodes_new"]),
            "mixed_distinct_episodes_budget": len(b["mixed_episodes_budget"]),
            "contacts_full": b["contacts_full"],
            "new_contacts_full": b["new_contacts_full"],
            "tactile_contacts_full": b["tactile_contacts_full"],
            "contacts_within_budget": b["contacts_within_budget"],
            "new_contacts_within_budget": b["new_contacts_within_budget"],
            "contacts_beyond_budget": b["contacts_beyond_budget"],
            "contacts_at_start": b["contacts_at_start"],
            "rows_exceeding_budget": b["rows_exceeding_budget"],
        }

    # Reconcile calibration contradiction using saved closed-loop comparison if available.
    cal_reconciliation = {"cal_npz_ticks": [8, 16, 24, 32, 40, 48, 56], "cal_npz_contacts": 0}
    comp_path = REPO_ROOT / "runs/p712-learning-gate/closed_loop_comparison.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        cal_eps = [e for e in comp["episodes"] if e["eval_group"] == "calibration" and e["mode"] == "lattice_sensor_only"]
        cal_reconciliation["closed_loop_120t_sensor_only_collisions"] = sum(int(e["body_collisions"]) for e in cal_eps)
        cal_reconciliation["closed_loop_120t_episodes_with_collision"] = sum(e["body_collisions"] > 0 for e in cal_eps)
    ft_path = REPO_ROOT / "runs/p712-learning-gate/failure_trace.json"
    if ft_path.exists():
        ft = json.loads(ft_path.read_text(encoding="utf-8"))["unseen_calibration_failure"]
        cal_reconciliation["seed_871068_p712_first_collision_tick"] = ft["p712_first_collision_tick"]

    audit = {
        "dev_v2_npz_sha256": sha256_file(out_dir / "dev_v2.npz"),
        "dev_v2_manifest_sha256": sha256_file(out_dir / "dev_v2_manifest.json"),
        "calibration_reconciliation": cal_reconciliation,
        "prior_split_overlap": prior_overlap,
        "by_scenario": serializable_sc,
        "decisions": decision_records,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "dev_v2_audit.json", audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/p712-transfer-diagnosis")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    rep = reconcile_and_collect(args.out_dir, workers=args.workers)
    print(json.dumps({
        "out": str(args.out_dir / "dev_v2_audit.json"),
        "calibration_reconciliation": rep["calibration_reconciliation"],
        "prior_split_overlap": rep["prior_split_overlap"],
        "by_scenario": rep["by_scenario"],
        "elapsed_s": rep["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
