"""Stage 4: Path A state-coverage repair and single-pass fresh confirmation evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from blindspot_dataset import ORACLE_KEYS, SectorBelief
from camera_escape import Network
from closed_loop_benchmark import build_scenario
from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p69_matched_eval import _load_ensemble_for_config, load_replay_assets
from p710_collect_bio_dataset import ACTIONS
from p711_crossing import MotionConfirmedPlanner
from p712_dataset import write_arrays, write_json
from p712_diagnosis_causal import _SensorPipeline, run_paired_diagnosis_episode
from p712_diagnosis_collect import REPO_ROOT, collect_verified_episode
from p712_learning_gate import sha256_file
from p712_models import evaluate_predictions, load_split_dict, predict_portable_checkpoint
from pilot_dataset_v3 import extract_features_v3, rollout_multi_horizon_branches
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision


SELECTION_RULE = (
    "Select Path A (state coverage) because dev_v2 warehouse_forklift_cross showed "
    "95.7% missed contacts (recall@0.50 = 4.29%, AP = 0.428) when trained solely on train.npz "
    "(0 forklift episodes, 0 ticks > 56). Collect training-only trajectories from both frozen "
    "policies (sensor_only and bio_p712) on disjoint seeds 874000..874023, retrain BioModularCUDA "
    "with identical architecture/budget, and evaluate once on fresh frozen confirmation panel dev_confirm."
)


def confirmation_manifest() -> dict:
    """Return preregistered fresh confirmation panel (seeds 873000..873035, strictly non-overlapping)."""
    episodes = []
    for seed in range(873000, 873012):
        episodes.append({
            "split": "dev_confirm", "scenario": "warehouse_forklift_cross", "backend": "real_world",
            "seed": seed, "max_steps": 120, "ticks": [64, 72, 80, 88, 96, 104, 112],
        })
    for seed in range(873012, 873024):
        episodes.append({
            "split": "dev_confirm", "scenario": "looming_post", "backend": "rover_sim",
            "seed": seed, "max_steps": 64, "ticks": [16, 24, 32, 40, 48, 56],
        })
    for seed in range(873024, 873036):
        episodes.append({
            "split": "dev_confirm_static", "scenario": "lab_glass_wall", "backend": "real_world",
            "seed": seed, "max_steps": 80, "ticks": [8, 16, 24, 32, 40, 48, 56],
        })
    return {
        "name": "dev_confirm",
        "selection_rule": SELECTION_RULE,
        "sealed_final_seeds": "871072..871095 (untouched)",
        "metrics": ["collision_free_goal_completion", "body_collisions", "permanent_stall", "mixed_selection", "AP", "recall@0.50", "Brier"],
        "episodes": episodes,
    }


def augmented_train_manifest() -> List[dict]:
    """New training-only episodes (874000..874023) collected under BOTH sensor_only and bio_p712."""
    rows = []
    for i, seed in enumerate(range(874000, 874016)):
        rows.append({
            "scenario": "warehouse_forklift_cross", "backend": "real_world", "seed": seed,
            "max_steps": 120, "ticks": [64, 72, 80, 88, 96, 104, 112],
            "policy_mode": "sensor_only" if i % 2 == 0 else "bio_p712",
        })
    for i, seed in enumerate(range(874016, 874024)):
        rows.append({
            "scenario": "corridor_pedestrian", "backend": "real_world", "seed": seed,
            "max_steps": 64, "ticks": [24, 32, 40, 48, 56],
            "policy_mode": "sensor_only" if i % 2 == 0 else "bio_p712",
        })
    return rows


def _collect_train_episode_with_policy(row: dict) -> dict:
    """Collect training rows under either frozen sensor_only or frozen bio_p712 rollout policy."""
    if row["policy_mode"] == "sensor_only":
        return collect_verified_episode(row)

    scenario, seed, backend = row["scenario"], int(row["seed"]), row["backend"]
    max_steps, ticks = int(row["max_steps"]), tuple(int(t) for t in row["ticks"])
    assets, compass, arr = load_replay_assets(REPO_ROOT / "runs/p712-learning-gate/train_run/p712_weights.npz")
    ens, var, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
    pipe = _SensorPipeline(compass, use_nn=True)
    pl = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))

    Xs, acts, ep_ids, tick_arr, start_hits = [], [], [], [], []
    prot_hits, prot_ttc, cont_bins, prog_m, info_g = [], [], [], [], []
    visited = []

    with build_scenario(scenario, seed, env_mode=backend) as sim:
        obs = sim.observe()
        for step in range(max_steps):
            snap_v2, rep, seq = pipe.step_sensors(obs)
            m4 = m8 = None
            if step >= 8 and seq is not None:
                raw = ens.predict_actions(seq)
                from p69_matched_eval import build_p6_arbitration_inputs
                m4, m8 = build_p6_arbitration_inputs(raw, var, use_recovery=use_rec)
                for ak in m8:
                    m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))

            if step in ticks:
                visited.append(step)
                init_c = bool(sim.evaluator()["body_contact"])
                outcomes = rollout_multi_horizon_branches(sim, list(ACTIONS), pipe.bel2, sensor_only_heading=True)
                for a_idx, a_name in enumerate(ACTIONS):
                    o = outcomes[a_name]
                    ttc = o["protected_time_to_contact_s"]
                    Xs.append(seq)
                    acts.append(a_idx)
                    ep_ids.append(seed)
                    tick_arr.append(step)
                    start_hits.append(init_c)
                    prot_hits.append(bool(o["protected_body_contact"]))
                    prot_ttc.append(np.nan if ttc is None else float(ttc))
                    cont_bins.append(o["continue_risk_bins"])
                    prog_m.append(float(o["protected_progress_m"]))
                    info_g.append(float(o["signed_info_gain"]))

            action, _ = pl.step(obs, pipe.occ, snap_v2, rep, pipe.vis_out, m4, m8,
                                prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
            pipe.mon.record_action(action, outage_active=(not rep.camera_healthy))
            pipe.prev_action = action
            obs = sim.step(action)

    if visited != sorted(ticks):
        raise RuntimeError(f"Skipped ticks on seed {seed}: {visited}")

    return {
        "X": np.stack(Xs).astype(np.float32),
        "action": np.asarray(acts, dtype=np.int64),
        "episode_id": np.asarray(ep_ids, dtype=np.int64),
        "tick": np.asarray(tick_arr, dtype=np.int64),
        "contact_at_start": np.asarray(start_hits, dtype=bool),
        "protected_body_contact": np.asarray(prot_hits, dtype=bool),
        "protected_time_to_contact_s": np.asarray(prot_ttc, dtype=np.float64),
        "continue_risk_bins": np.asarray(cont_bins, dtype=np.float64),
        "protected_progress_m": np.asarray(prog_m, dtype=np.float64),
        "signed_info_gain": np.asarray(info_g, dtype=np.float64),
    }


def build_augmented_train(out_dir: Path, workers: int = 6) -> dict:
    """Freeze confirmation manifest, collect new training-only trajectories, and merge with train.npz."""
    out_dir.mkdir(parents=True, exist_ok=True)
    c_manifest = confirmation_manifest()
    write_json(out_dir / "confirmation_manifest.json", c_manifest)

    aug_rows = augmented_train_manifest()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_collect_train_episode_with_policy, aug_rows))

    base_train = load_split_dict(REPO_ROOT / "runs/p712-fallback/train.npz")
    keys = ("X", "action", "episode_id", "tick", "contact_at_start", "protected_body_contact",
            "protected_time_to_contact_s", "continue_risk_bins", "protected_progress_m", "signed_info_gain")
    merged = {k: np.concatenate([base_train[k]] + [p[k] for p in parts]) for k in keys}
    out_npz = out_dir / "train_repair_v2.npz"
    write_arrays(out_npz, merged)
    info = {
        "train_repair_v2_sha256": sha256_file(out_npz),
        "base_rows": int(len(base_train["X"])),
        "added_rows": int(sum(len(p["X"]) for p in parts)),
        "total_rows": int(len(merged["X"])),
        "total_episodes": len(set(merged["episode_id"].tolist())),
        "total_contacts": int(merged["protected_body_contact"].sum()),
    }
    write_json(out_dir / "train_repair_v2_summary.json", info)
    return info


def _run_confirm_closed_loop_episode(task: Tuple[str, int, str, int, str, Optional[str]]) -> dict:
    """Run one matched closed-loop episode on the confirmation panel for a single controller."""
    ctrl_name, seed, scenario, max_steps, backend, weights_s = task
    assets, compass, arr = load_replay_assets(Path(weights_s) if weights_s else REPO_ROOT / "runs/p710-gpu/p710_weights.npz")
    ens = var = None
    use_rec = False
    if weights_s:
        ens, var, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
    _ = Network(assets["npz"], assets["labels"])

    pipe = _SensorPipeline(compass, use_nn=(ens is not None))
    if ctrl_name == "p711_motion_confirmed":
        pl = MotionConfirmedPlanner(LatticePlannerConfig(mode="sensor_only"))
    elif ens is not None:
        pl = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))
    else:
        pl = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))

    actions_seq: List[str] = []
    abstained = False
    with build_scenario(scenario, seed, env_mode=backend) as sim:
        obs = sim.observe()
        for step in range(max_steps):
            snap_v2, rep, seq = pipe.step_sensors(obs)
            m4 = m8 = None
            if ens is not None and step >= 8 and seq is not None:
                raw = ens.predict_actions(seq)
                from p69_matched_eval import build_p6_arbitration_inputs
                m4, m8 = build_p6_arbitration_inputs(raw, var, use_recovery=use_rec)
                for ak in m8:
                    m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))
            action, rsn = pl.step(obs, pipe.occ, snap_v2, rep, pipe.vis_out, m4, m8,
                                  prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
            if "abstain" in rsn:
                abstained = True
            pipe.mon.record_action(action, outage_active=(not rep.camera_healthy))
            pipe.prev_action = action
            actions_seq.append(action)
            obs = sim.step(action)
        ev = sim.evaluator()

    from evaluation_metrics_v2 import classify_episode
    rec = classify_episode(
        scenario=scenario, x_m=ev["x_m"], y_m=ev["y_m"],
        body_collisions=int(ev["body_contact_events"]), whisker_events=pipe.whisker_events,
        abstained=abstained, outage_steps=pipe.outage_steps, actions_seq=actions_seq,
        u_task_start=float(pipe.u_start or 0.0), u_task_end=float(pipe.u_end),
    )
    rec.update(controller=ctrl_name, seed=seed)
    return rec


def evaluate_confirmation(out_dir: Path, repair_weights: Path, workers: int = 6) -> dict:
    """Evaluate frozen baseline, P7.11, pre-repair P7.12, and Path A repair once on dev_confirm."""
    t0 = time.perf_counter()
    c_manifest = confirmation_manifest()
    # 1. Collect offline ground-truth dev_confirm arrays for forklift & looming_post.
    off_rows = [r for r in c_manifest["episodes"] if r["split"] == "dev_confirm"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(collect_verified_episode, off_rows))
    dev_confirm_npz = out_dir / "dev_confirm.npz"
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    write_arrays(dev_confirm_npz, merged)

    train_base = load_split_dict(REPO_ROOT / "runs/p712-fallback/train.npz")
    train_prev = float(np.mean(train_base["protected_body_contact"].astype(bool)))
    pre_w = REPO_ROOT / "runs/p712-learning-gate/train_run/p712_weights.npz"
    p_pre = predict_portable_checkpoint(pre_w, merged)
    p_rep = predict_portable_checkpoint(repair_weights, merged)

    offline = {}
    for sc in ("warehouse_forklift_cross", "looming_post"):
        m = merged["scenario"] == sc
        sub = {k: v[m] for k, v in merged.items()}
        offline[sc] = {
            "p712_pre_repair": evaluate_predictions(sub, p_pre[m], train_prev),
            "p712_path_a_repair": evaluate_predictions(sub, p_rep[m], train_prev),
        }

    # 2. Matched closed-loop confirmation across all 36 confirmation episodes (forklift, post, glass_wall).
    controllers = [
        ("p710_sensor_only", None),
        ("p711_motion_confirmed", None),
        ("p712_pre_repair", str(pre_w)),
        ("p712_path_a_repair", str(repair_weights)),
    ]
    tasks = [
        (cname, int(r["seed"]), r["scenario"], int(r["max_steps"]), r["backend"], w_s)
        for cname, w_s in controllers
        for r in c_manifest["episodes"]
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cl_rows = list(pool.map(_run_confirm_closed_loop_episode, tasks))

    cl_summary = {}
    for sc in ("warehouse_forklift_cross", "looming_post", "lab_glass_wall"):
        cl_summary[sc] = {}
        for cname, _ in controllers:
            sub = [r for r in cl_rows if r["scenario"] == sc and r["controller"] == cname]
            cl_summary[sc][cname] = {
                "episodes": len(sub),
                "goals": sum(int(r["collision_free_goal_completion"]) for r in sub),
                "collisions": sum(int(r["body_collisions"] > 0) for r in sub),
                "stalls": sum(int(r["permanent_stall"]) for r in sub),
                "mean_x_m": round(float(np.mean([r["x_m"] for r in sub])), 4),
            }

    # Paired seed-level gains/losses vs p710_sensor_only and p712_pre_repair.
    paired_vs = {}
    for ref_name in ("p710_sensor_only", "p712_pre_repair"):
        gains = losses = ties = 0
        for r_rep in [x for x in cl_rows if x["controller"] == "p712_path_a_repair"]:
            r_ref = next(x for x in cl_rows if x["controller"] == ref_name and x["seed"] == r_rep["seed"])
            g_rep = int(r_rep["collision_free_goal_completion"])
            g_ref = int(r_ref["collision_free_goal_completion"])
            c_rep = int(r_rep["body_collisions"] > 0)
            c_ref = int(r_ref["body_collisions"] > 0)
            # Better if fewer collisions, or equal collisions and more goals.
            if (c_rep < c_ref) or (c_rep == c_ref and g_rep > g_ref):
                gains += 1
            elif (c_rep > c_ref) or (c_rep == c_ref and g_rep < g_ref):
                losses += 1
            else:
                ties += 1
        paired_vs[f"repair_vs_{ref_name}"] = {"gains": gains, "losses": losses, "ties": ties}

    report = {
        "dev_confirm_npz_sha256": sha256_file(dev_confirm_npz),
        "repair_weights_sha256": sha256_file(repair_weights),
        "pre_repair_weights_sha256": sha256_file(pre_w),
        "offline_metrics": offline,
        "closed_loop_summary": cl_summary,
        "paired_seed_comparison": paired_vs,
        "episodes": cl_rows,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "confirmation_results.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect-train", "confirm"))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/p712-transfer-diagnosis")
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "runs/p712-transfer-diagnosis/repair_train/p712_repair_weights.npz")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    if args.stage == "collect-train":
        print(json.dumps(build_augmented_train(args.out_dir, workers=args.workers), indent=2))
    else:
        rep = evaluate_confirmation(args.out_dir, args.weights, workers=args.workers)
        print(json.dumps({
            "out": str(args.out_dir / "confirmation_results.json"),
            "closed_loop_summary": rep["closed_loop_summary"],
            "paired_seed_comparison": rep["paired_seed_comparison"],
            "forklift_offline_pre_vs_repair": {
                k: {
                    "ap": rep["offline_metrics"]["warehouse_forklift_cross"][k]["row_metrics"]["average_precision"],
                    "rec50": rep["offline_metrics"]["warehouse_forklift_cross"][k]["row_metrics"]["thresh_0_50"]["recall"],
                    "brier": rep["offline_metrics"]["warehouse_forklift_cross"][k]["row_metrics"]["brier"],
                    "mixed": f"{rep['offline_metrics']['warehouse_forklift_cross'][k]['mixed_decisions']['primary_contact_free_numerator']}/{rep['offline_metrics']['warehouse_forklift_cross'][k]['mixed_decisions']['denominator']}",
                }
                for k in ("p712_pre_repair", "p712_path_a_repair")
            },
            "elapsed_s": rep["elapsed_s"],
        }, indent=2))


if __name__ == "__main__":
    main()
