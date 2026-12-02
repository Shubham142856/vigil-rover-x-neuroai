"""Hour 1-2 integrity audit, end-to-end sample trace, and partition collection for P7.12."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p69_matched_eval import _load_ensemble_for_config, build_p6_arbitration_inputs, load_replay_assets
from p710_collect_bio_dataset import ACTIONS, _collect_episode
from p712_decision_audit import TICKS, collect_one, summarize_states
from p712_dataset import write_arrays, write_json
from pilot_dataset_v3 import DT_CTRL_S, HORIZON_STEPS, extract_features_v3, rollout_multi_horizon_branches
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision
from blindspot_dataset import ORACLE_KEYS, SectorBelief
from closed_loop_benchmark import build_scenario
from p69_targeted_dataset import build_p69_world


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading large archives into RAM."""
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance(repo_root: Path, input_paths: List[Path]) -> dict:
    """Capture Git revision, working-tree status, package versions, and input hashes."""
    def _git(*args: str) -> str:
        out = subprocess.check_output(["git", *args], cwd=repo_root, text=True, stderr=subprocess.STDOUT)
        return out.strip()

    import scipy
    return {
        "git_head": _git("rev-parse", "HEAD"),
        "git_status": _git("status", "--short", "--branch").splitlines(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pybullet_module": pb.__file__,
        },
        "inputs_sha256": {str(p): sha256_file(p) for p in input_paths if p.exists()},
    }


def audit_split_arrays(npz_path: Path, manifest_json: Path, expected_split: str = "train") -> dict:
    """Independently verify all structural, label, and manifest invariants of one split archive."""
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    ep_rows = manifest["episodes"]
    split_eps: Dict[str, set] = {}
    split_fams: Dict[str, set] = {}
    seed_to_scenario: Dict[int, str] = {}
    for row in ep_rows:
        split_eps.setdefault(row["split"], set()).add(int(row["seed"]))
        split_fams.setdefault(row["split"], set()).add(row["scenario"])
        seed_to_scenario[int(row["seed"])] = row["scenario"]

    ep_overlaps = {}
    fam_overlaps = {}
    split_names = sorted(split_eps)
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            ep_overlaps[f"{a}_{b}"] = sorted(split_eps[a] & split_eps[b])
            fam_overlaps[f"{a}_{b}"] = sorted(split_fams[a] & split_fams[b])

    with np.load(npz_path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}

    n_rows = int(len(data["X"]))
    order = np.lexsort((data["action"], data["tick"], data["episode_id"]))
    n_actions = len(ACTIONS)
    if n_rows % n_actions != 0:
        raise ValueError(f"Row count {n_rows} is not divisible by {n_actions}")

    groups = order.reshape(-1, n_actions)
    decision_states = Counter()
    mixed_eps = set()
    all_contact_eps = set()
    contact_eps = set()
    invalid_ttc = []
    history_mismatches = 0
    action_order_mismatches = 0
    seen_episodes = set()
    seen_scenarios = set()

    max_branch_s = float(HORIZON_STEPS[-1] * DT_CTRL_S) + 1e-9
    for ix in groups:
        ep_id = int(data["episode_id"][ix[0]])
        tick = int(data["tick"][ix[0]])
        seen_episodes.add(ep_id)
        seen_scenarios.add(seed_to_scenario.get(ep_id, "unknown"))
        if not np.all(data["episode_id"][ix] == ep_id) or not np.all(data["tick"][ix] == tick):
            raise ValueError("Decision group spans multiple episodes or ticks")
        if not np.array_equal(data["action"][ix], np.arange(n_actions)):
            action_order_mismatches += 1
        # Every action within a decision must observe the exact same pre-action history.
        if not np.all(data["X"][ix] == data["X"][ix[0]]):
            history_mismatches += 1

        hits = data["protected_body_contact"][ix].astype(bool)
        if hits.any():
            contact_eps.add(ep_id)
        if hits.all():
            decision_states["all_contact"] += 1
            all_contact_eps.add(ep_id)
        elif hits.any():
            decision_states["mixed"] += 1
            mixed_eps.add(ep_id)
        else:
            decision_states["all_contact_free"] += 1

        for row_idx in ix:
            hit = bool(data["protected_body_contact"][row_idx])
            start_hit = bool(data["contact_at_start"][row_idx])
            ttc = float(data["protected_time_to_contact_s"][row_idx])
            if start_hit and not hit:
                invalid_ttc.append((ep_id, tick, int(data["action"][row_idx]), "start_hit_without_hit"))
            elif start_hit and not (np.isfinite(ttc) and abs(ttc) < 1e-9):
                invalid_ttc.append((ep_id, tick, int(data["action"][row_idx]), f"start_hit_ttc={ttc}"))
            elif hit and not start_hit and not (np.isfinite(ttc) and 0.0 < ttc <= max_branch_s):
                invalid_ttc.append((ep_id, tick, int(data["action"][row_idx]), f"new_hit_ttc={ttc}"))
            elif not hit and not np.isnan(ttc):
                invalid_ttc.append((ep_id, tick, int(data["action"][row_idx]), f"clear_ttc={ttc}"))

    # Verify feat_v3[14] (time_s mask) is identically zero across all rows.
    feat14_max_abs = float(np.max(np.abs(data["X"][:, :, 14])))
    unexpected_eps = sorted(seen_episodes - split_eps.get(expected_split, set()))
    return {
        "npz_path": str(npz_path),
        "npz_sha256": sha256_file(npz_path),
        "manifest_sha256": sha256_file(manifest_json),
        "manifest_episode_counts": {s: len(v) for s, v in split_eps.items()},
        "manifest_shared_episodes": ep_overlaps,
        "manifest_shared_families": fam_overlaps,
        "expected_split": expected_split,
        "unexpected_episodes_for_split": unexpected_eps,
        "episodes": len(seen_episodes),
        "expected_episodes_in_manifest": len(split_eps.get(expected_split, set())),
        "scenarios": sorted(seen_scenarios),
        "decisions": int(len(groups)),
        "rows": n_rows,
        "decision_states": dict(decision_states),
        "mixed_distinct_episodes": len(mixed_eps),
        "mixed_episode_ids": sorted(mixed_eps),
        "all_contact_distinct_episodes": len(all_contact_eps),
        "contact_distinct_episodes": len(contact_eps),
        "total_protected_contacts": int(data["protected_body_contact"].sum()),
        "contacts_at_start": int(data["contact_at_start"].sum()),
        "contacts_from_clear_start": int((data["protected_body_contact"] & ~data["contact_at_start"]).sum()),
        "history_mismatches_within_decision": history_mismatches,
        "action_order_mismatches": action_order_mismatches,
        "invalid_ttc_count": len(invalid_ttc),
        "invalid_ttc_samples": invalid_ttc[:10],
        "feat14_time_s_max_abs": feat14_max_abs,
    }


def audit_train_panel(train_npz: Path, manifest_json: Path) -> dict:
    """Backwards-compatible wrapper auditing the training split."""
    rep = audit_split_arrays(train_npz, manifest_json, expected_split="train")
    rep["train_npz_sha256"] = rep["npz_sha256"]
    rep["expected_train_episodes_in_manifest"] = rep["expected_episodes_in_manifest"]
    return rep


def audit_partitions(split_paths: Dict[str, Path], manifest_json: Path) -> dict:
    """Audit train/validation/calibration partitions for leakage and supported metrics."""
    per_split = {}
    histories = {}
    ep_sets = {}
    fam_sets = {}
    for split_name, path in split_paths.items():
        rep = audit_split_arrays(path, manifest_json, expected_split=split_name)
        per_split[split_name] = rep
        fam_sets[split_name] = set(rep["scenarios"])
        with np.load(path, allow_pickle=False) as d:
            ep_sets[split_name] = set(int(x) for x in d["episode_id"].tolist())
            histories[split_name] = [sha256(x.tobytes()).digest() for x in d["X"]]

    cross = {}
    names = list(split_paths.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            seen_a = set(histories[a])
            seen_b = set(histories[b])
            cross[f"{a}__{b}"] = {
                "shared_episode_ids": sorted(ep_sets[a] & ep_sets[b]),
                "shared_scenarios": sorted(fam_sets[a] & fam_sets[b]),
                f"{b}_rows_with_history_in_{a}": sum(h in seen_a for h in histories[b]),
                f"{a}_rows_with_history_in_{b}": sum(h in seen_b for h in histories[a]),
            }

    metric_support = {}
    for split_name, rep in per_split.items():
        pos = rep["total_protected_contacts"]
        mixed_n = rep["decision_states"].get("mixed", 0)
        mixed_eps = rep["mixed_distinct_episodes"]
        metric_support[split_name] = {
            "supports_row_brier": rep["rows"] > 0,
            "supports_recall_ap": pos > 0,
            "supports_mixed_decision_selection": mixed_n > 0,
            "supports_episode_clustered_ci": mixed_eps >= 6,
            "note": (
                "Supported for row & mixed-decision evaluation"
                if (pos > 0 and mixed_n > 0 and mixed_eps >= 6)
                else "Zero or sparse informative episodes/contacts; mixed-decision and/or positive metrics unsupported or limited"
            ),
        }

    return {
        "splits": per_split,
        "cross_partition_checks": cross,
        "metric_support": metric_support,
        "final_partition_sealed": True,
    }


def trace_one_sample_end_to_end(
    train_npz: Path,
    manifest_json: Path,
    weights_npz: Path,
    target_seed: int = 871000,
    target_tick: int = 32,
) -> dict:
    """Trace one mixed-outcome decision end-to-end across dataset, PyBullet rollback, and planner."""
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    ep_meta = next(r for r in manifest["episodes"] if int(r["seed"]) == target_seed)
    scenario, backend = ep_meta["scenario"], ep_meta["backend"]

    with np.load(train_npz, allow_pickle=False) as d:
        mask = (d["episode_id"] == target_seed) & (d["tick"] == target_tick)
        ix = np.where(mask)[0]
        ix = ix[np.argsort(d["action"][ix])]
        saved_X = d["X"][ix[0]].copy()
        saved_contacts = {ACTIONS[int(d["action"][i])]: bool(d["protected_body_contact"][i]) for i in ix}
        saved_ttc = {
            ACTIONS[int(d["action"][i])]: (None if np.isnan(d["protected_time_to_contact_s"][i]) else float(d["protected_time_to_contact_s"][i]))
            for i in ix
        }

    # Load historical P7.10 checkpoint cleanly to verify checkpoint -> score -> action separation.
    _, _, arr = load_replay_assets(weights_npz)
    ensemble, variant, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
    if ensemble is None:
        raise RuntimeError(f"Failed to load P69_Full_Bio_Modular from {weights_npz}")

    bel1 = SectorBelief(max_age_s=0.45)
    bel2 = FactorizedSpatialBelief(max_age_s=0.60)
    occ = SensorLocalOccupancyMap()
    pl_sensor = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
    pl_bio_term = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))
    pl_bio_veto = MotionLatticePlanner(LatticePlannerConfig(mode="bio_raw_veto"))
    mon = ObservationIntegrityMonitor(max_freeze_probes=2)
    vis = DualPathwayT4T5Vision()

    hist: List[np.ndarray] = []
    lstate = None
    last_cap = None
    prev_t = 0.0
    prev_action = "brake"
    vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}

    ctx = build_p69_world(scenario, target_seed) if backend == "p69" else build_scenario(scenario, target_seed, env_mode=backend)
    with ctx as sim:
        obs = sim.observe()
        for step in range(target_tick + 2):
            if not ORACLE_KEYS.isdisjoint(obs):
                raise AssertionError("Oracle key leaked into observation")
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

            if step == target_tick:
                seq = np.zeros((24, 24), dtype=np.float32)
                recent = hist[-24:]
                seq[-len(recent):] = np.stack(recent)
                replayed_hist_diff = float(np.max(np.abs(seq - saved_X)))

                # Cross-check forward vs reverse action evaluation and exact parent state restoration.
                eval_before = sim.evaluator()
                rgb_before = obs["rgb"].copy()
                cap_before = float(obs["capture_s"])
                fwd_outcomes = rollout_multi_horizon_branches(sim, list(ACTIONS), bel2, sensor_only_heading=True)
                rev_outcomes = rollout_multi_horizon_branches(sim, list(reversed(ACTIONS)), bel2, sensor_only_heading=True)
                eval_after = sim.evaluator()
                obs_after = sim.observe()

                # Score same observation history through neural policy and planner modes.
                raw_preds = ensemble.predict_actions(seq)
                m4_preds, m8_preds = build_p6_arbitration_inputs(raw_preds, variant, use_recovery=use_rec)
                for a_k in m8_preds:
                    m8_preds[a_k]["delta_u_std"] = float(raw_preds[a_k].get("delta_u_std", 0.0))

                # Evaluate planner candidate scores directly without mutating shared occ state.
                lat = build_maneuver_lattice(float(occ.pose[2]), goal_yaw_rad=0.0)
                ev_list = occ.evaluate_batch(lat, now=float(obs["time_s"]))
                u_task = float(s2["task_uncertainty"])
                best_direct = max((float(r["progress_x_m"]) for _, seq_c, r in ev_list if r["safe"] and seq_c[0] in ("forward", "slow")), default=0.0)

                def _rank(planner_obj: MotionLatticePlanner, m4, m8) -> List[dict]:
                    rows = []
                    for cname, cseq, cres in ev_list:
                        ok, sc, rsn = planner_obj._score_candidate(cname, cseq, cres, u_task, False, best_direct, m4, m8)
                        rows.append({"name": cname, "a0": cseq[0], "ok": bool(ok), "score": round(float(sc), 6), "reason": rsn})
                    rows.sort(key=lambda r: (not r["ok"], -r["score"]))
                    return rows

                rank_sensor = _rank(pl_sensor, None, None)
                rank_term = _rank(pl_bio_term, m4_preds, m8_preds)
                rank_veto = _rank(pl_bio_veto, m4_preds, m8_preds)

                # Step matched planner copies to verify actual executed action.
                pl_s_act, pl_s_rsn = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only")).step(
                    obs, occ, s2, rep, vis_out, None, None, prev_action=prev_action, ipm_out=ipm_out)
                pl_t_act, pl_t_rsn = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal")).step(
                    obs, occ, s2, rep, vis_out, m4_preds, m8_preds, prev_action=prev_action, ipm_out=ipm_out)
                pl_v_act, pl_v_rsn = MotionLatticePlanner(LatticePlannerConfig(mode="bio_raw_veto")).step(
                    obs, occ, s2, rep, vis_out, m4_preds, m8_preds, prev_action=prev_action, ipm_out=ipm_out)

                # Verify parent rollout continues cleanly after branch restoration.
                next_action, _ = pl_sensor.step(obs, occ, s2, rep, vis_out, prev_action=prev_action, ipm_out=ipm_out)
                prev_action = next_action
                obs_next = sim.step(next_action)
                ev_next = sim.evaluator()
                break

            action, _ = pl_sensor.step(obs, occ, s2, rep, vis_out, prev_action=prev_action, ipm_out=ipm_out)
            prev_action = action
            obs = sim.step(action)

    # Compare reverse-order outcomes cleanly without NaN equality pitfalls.
    fwd_vs_rev_exact = True
    for a in ACTIONS:
        for k, v in fwd_outcomes[a].items():
            rv = rev_outcomes[a][k]
            if v != rv and not (isinstance(v, float) and np.isnan(v) and isinstance(rv, float) and np.isnan(rv)):
                fwd_vs_rev_exact = False

    return {
        "sample_key": {"scenario": scenario, "backend": backend, "episode_id": target_seed, "tick": target_tick},
        "replayed_history_max_abs_diff": replayed_hist_diff,
        "saved_protected_body_contact": saved_contacts,
        "saved_protected_time_to_contact_s": saved_ttc,
        "forward_vs_reverse_branch_outcomes_identical": fwd_vs_rev_exact,
        "parent_state_restored": {
            "evaluator_identical": eval_before == eval_after,
            "capture_s_identical": cap_before == float(obs_after["capture_s"]),
            "rgb_identical": bool(np.array_equal(rgb_before, obs_after["rgb"])),
            "next_step_resumed_tick": int(obs_next["time_s"] * 20.0 + 0.5),
            "next_step_x_m": float(ev_next["x_m"]),
        },
        "checkpoint_loaded": {"weights_path": str(weights_npz), "weights_sha256": sha256_file(weights_npz), "variant": variant},
        "neural_predictions_by_action": {
            a: {"r_prot": round(float(raw_preds[a]["r_prot"]), 5), "r_cum_03s": round(float(raw_preds[a]["r_cum"][1]), 5),
                "progress": round(float(raw_preds[a]["progress"]), 5), "delta_u": round(float(raw_preds[a]["delta_u"]), 5)}
            for a in ACTIONS
        },
        "score_and_action_separation": {
            "sensor_only": {"top_candidate": rank_sensor[0], "executed_action": pl_s_act, "reason": pl_s_rsn},
            "bio_terminal": {
                "top_candidate": rank_term[0],
                "executed_action": pl_t_act,
                "reason": pl_t_rsn,
                "score_changed_vs_sensor": rank_term[0]["score"] != rank_sensor[0]["score"],
                "top_rank_changed_vs_sensor": rank_term[0]["name"] != rank_sensor[0]["name"],
                "executed_action_changed_vs_sensor": pl_t_act != pl_s_act,
            },
            "bio_raw_veto": {
                "top_candidate": rank_veto[0],
                "executed_action": pl_v_act,
                "reason": pl_v_rsn,
                "score_changed_vs_sensor": rank_veto[0]["score"] != rank_sensor[0]["score"],
                "top_rank_changed_vs_sensor": rank_veto[0]["name"] != rank_sensor[0]["name"],
                "executed_action_changed_vs_sensor": pl_v_act != pl_s_act,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    h1 = sub.add_parser("hour1")
    h1.add_argument("--out-dir", type=Path, default=Path("runs/p712-learning-gate"))
    h2 = sub.add_parser("hour2")
    h2.add_argument("--out-dir", type=Path, default=Path("runs/p712-learning-gate"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "hour1":
        t0 = time.perf_counter()
        train_npz = Path("runs/p712-fallback/train.npz")
        manifest_json = Path("runs/p712-fallback/manifest.json")
        weights_npz = Path("runs/p710-gpu/p710_weights.npz")
        report = {
            "provenance": collect_provenance(Path("."), [train_npz, manifest_json, weights_npz]),
            "train_integrity": audit_train_panel(train_npz, manifest_json),
            "end_to_end_trace": trace_one_sample_end_to_end(train_npz, manifest_json, weights_npz),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        out_path = args.out_dir / "hour1_integrity.json"
        write_json(out_path, report)
        print(json.dumps({
            "out": str(out_path),
            "episodes": report["train_integrity"]["episodes"],
            "decisions": report["train_integrity"]["decisions"],
            "rows": report["train_integrity"]["rows"],
            "decision_states": report["train_integrity"]["decision_states"],
            "mixed_distinct_episodes": report["train_integrity"]["mixed_distinct_episodes"],
            "forward_vs_reverse_exact": report["end_to_end_trace"]["forward_vs_reverse_branch_outcomes_identical"],
            "replayed_history_max_abs_diff": report["end_to_end_trace"]["replayed_history_max_abs_diff"],
            "elapsed_s": report["elapsed_s"],
        }, indent=2))
    elif args.cmd == "hour2":
        t0 = time.perf_counter()
        manifest_json = Path("runs/p712-fallback/manifest.json")
        split_paths = {
            "train": Path("runs/p712-fallback/train.npz"),
            "validation": args.out_dir / "partitions" / "val.npz",
            "calibration": args.out_dir / "partitions" / "cal.npz",
        }
        audit_rep = audit_partitions(split_paths, manifest_json)
        audit_rep["provenance"] = collect_provenance(Path("."), list(split_paths.values()) + [manifest_json])
        audit_rep["elapsed_s"] = round(time.perf_counter() - t0, 3)
        out_path = args.out_dir / "partition_audit.json"
        write_json(out_path, audit_rep)
        print(json.dumps({
            "out": str(out_path),
            "cross_partition_checks": audit_rep["cross_partition_checks"],
            "metric_support": audit_rep["metric_support"],
            "elapsed_s": audit_rep["elapsed_s"],
        }, indent=2))


if __name__ == "__main__":
    main()
