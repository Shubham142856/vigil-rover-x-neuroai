"""E.4 Biological Directional-Motion Crossing Evaluation, Validation & Report Builder.

Evaluates Planner_Only alongside matched replicates of Full_T4T5, Dir_Ablated,
and Conv_Motion on held-out independent layout families, approaching/departing phase
sweeps, mirrored crossing twins, ego-rotation and stationary-detour controls, and
zero-shot canonical R05 scenes. Includes recording/reversed/failure counterfactuals,
1-worker 50 ms timing, .json.gz traces, source archival via archive_source, and SHA256.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_bio_crossing_dataset import build_and_save_datasets
from e4_bio_crossing_features import (
    CHANNEL_INVENTORY,
    ConvOpticalFlowEstimator,
    MODES,
    MotionHistoryBuffer,
    assemble_state_by_mode,
    extract_shared_base_state,
)
from e4_bio_crossing_planner import BioCrossingPlanner, CHECKPOINT_CONTRACT
from e4_bio_crossing_train import PortableBioCrossingPredictor, train_all_replicates
from e4_bio_crossing_worlds import (
    build_bio_crossing_benchmark_splits,
    build_crossing_env,
    offline_eval_crossing_state,
)
from e4_g41_evidence import archive_source, bio_channels
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
)
from p712_phase_e3_geometry import compute_goal_corridor_roi


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def run_bio_crossing_episode(
    spec: dict,
    arm_label: str,
    mode: Optional[str] = None,
    ckpt_path: Optional[Path] = None,
    replicate_idx: int = 0,
    trace_path: Optional[Path] = None,
    replay_path: Optional[Path] = None,
    reverse_rankings: bool = False,
    force_prediction_failure: bool = False,
    deadline_ms: float = 48.0,
) -> dict:
    """Run one complete closed-loop episode under frozen common planner and optional predictor."""
    predictor = None
    if mode is not None and ckpt_path is not None:
        w = np.load(ckpt_path, allow_pickle=False)
        predictor = PortableBioCrossingPredictor({k: w[k] for k in w.files}, mode=mode)

    recorded_calls: List[dict] = []
    rec_cb = recorded_calls.append if (reverse_rankings or force_prediction_failure or trace_path is not None) else None

    vis = DualPathwayT4T5Vision()
    conv = ConvOpticalFlowEstimator()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    hist = MotionHistoryBuffer()
    planner = BioCrossingPlanner(
        predictor=predictor,
        mode_name=arm_label,
        total_budget_ms=deadline_ms,
        reverse_rankings=reverse_rankings,
        force_prediction_failure=force_prediction_failure,
        recording_callback=rec_cb,
    )

    horizon = int(spec["horizon"])
    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    goal_tol = float(spec.get("goal_tol_m", 0.22))
    prev = "brake"
    last_cap = None
    vo = {
        "raw_lplc2": 0.0,
        "residual_lplc2": 0.0,
        "residual_lc4": 0.0,
        "lateral_imbalance": 0.0,
        "spatial_bio_13": np.zeros(13, dtype=np.float32),
    }
    conv_13 = np.zeros(13, dtype=np.float32)

    lat_total: List[float] = []
    lat_planner: List[float] = []
    acts: List[str] = []
    tick_logs: List[dict] = []
    replay_frames: List[np.ndarray] = []
    contact_partners = set()
    first_contact_tick: Optional[int] = None
    first_clear_tick: Optional[int] = None
    has_dynamic = bool(spec.get("dynamic") is not None or not spec.get("custom_layout", True))

    goal_reached = False
    time_to_goal: Optional[int] = None
    corridor_occupied_hist: List[bool] = []
    speeds: List[float] = []

    with build_crossing_env(spec) as sim:
        dyn_ids = {o.body_id for o in sim._dynamic_objs}
        orig_contacts = pb.getContactPoints
        prev_dyn_xy: Optional[Tuple[float, float]] = None

        for t in range(horizon):
            t0 = perf_counter()
            obs = sim.observe()
            irep = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh = bool(irep.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                conv_13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                last_cap = cap
            bs = sb2.update(
                obs,
                delta_yaw_rad=irep.delta_yaw_rad,
                heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                action_cmd=prev,
            )
            occ.update(obs, prev, bs, irep, compute_metrics=False)
            hist.update(
                cap_s=cap,
                camera_healthy=bool(irep.camera_healthy),
                bio_13=np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None,
                conv_13=conv_13 if last_cap is not None else None,
                gyro_z=float(irep.imu_gyro_z),
                speed=float(occ.speed),
            )
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
                if irep.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            state_vec = None
            if mode is not None:
                roi = compute_goal_corridor_roi(occ, goal_xy, now=float(obs["time_s"]))
                shared = extract_shared_base_state(obs, occ, roi, vo, ipm, irep)
                state_vec = assemble_state_by_mode(shared, hist, is_fresh_now=is_fresh)[mode]

            p_trace: dict = {}
            tp0 = perf_counter()
            act, reason = planner.step(
                obs, occ, bs, irep, vo, goal_xy,
                prev_action=prev, ipm_out=ipm, state_vec=state_vec,
                deadline_ms=deadline_ms, trace_out=p_trace if trace_path is not None else None,
            )
            tp1 = perf_counter()
            lat_planner.append((tp1 - tp0) * 1000.0)
            lat_total.append((tp1 - t0) * 1000.0)

            # Strictly offline evaluation-only truth logging (never read by planner/predictor)
            eval_truth = offline_eval_crossing_state(sim, spec, prev_pos=prev_dyn_xy)
            if eval_truth["dyn_actors"]:
                prev_dyn_xy = (eval_truth["dyn_actors"][0]["x"], eval_truth["dyn_actors"][0]["y"])
            corr_occ = bool(eval_truth["corridor_occupied_eval"])
            corridor_occupied_hist.append(corr_occ)
            if has_dynamic and (not corr_occ) and first_clear_tick is None:
                first_clear_tick = t

            tick_partners = set()
            if dyn_ids:
                # Track contact partners cleanly during physics step via existing contact inspection pattern
                def _wrap_cp(*args, **kwargs):
                    pts = orig_contacts(*args, **kwargs)
                    if pts and len(args) >= 2 and args[0] == sim.rover and args[1] in sim.solids:
                        kind = "moving" if args[1] in dyn_ids else "static"
                        tick_partners.add(kind)
                        contact_partners.add(kind)
                    return pts

                orig_fn = pb.getContactPoints
                pb.getContactPoints = _wrap_cp
                try:
                    sim.step(act)
                finally:
                    pb.getContactPoints = orig_fn
            else:
                sim.step(act)
                if sim.evaluator()["body_contact"]:
                    tick_partners.add("static")
                    contact_partners.add("static")

            ev = sim.evaluator()
            acts.append(act)
            speeds.append(float(ev["speed_m_s"]))
            if first_contact_tick is None and int(ev["body_contact_events"]) > 0:
                first_contact_tick = t
            dist = math.hypot(goal_xy[0] - float(ev["x_m"]), goal_xy[1] - float(ev["y_m"]))

            if replay_path is not None and (t % 2 == 0 or (dist <= goal_tol and int(ev["body_contact_events"]) == 0)):
                replay_frames.append(obs["rgb"].copy())

            if trace_path is not None:
                tick_logs.append({
                    "t": t,
                    "selected_action": act,
                    "selected_plan": planner.base.plan_name,
                    "reason": reason,
                    "capture_s": cap,
                    "feature_capture_s": last_cap,
                    "feature_present": last_cap is not None,
                    "feature_fresh": is_fresh,
                    "spatial_bio_13": bio_channels(vo, last_cap),
                    "conv_flow_13": conv_13.round(4).tolist() if last_cap is not None else None,
                    "speed": round(float(ev["speed_m_s"]), 4),
                    "dist_to_goal": round(dist, 4),
                    "contacts": int(ev["body_contact_events"]),
                    "corridor_occupied_eval": corr_occ,
                    "contact_partners": sorted(tick_partners),
                    "learned_head_calls": planner.learned_head_calls,
                    "protection_reason": p_trace.get("protection_reason"),
                })

            prev = act
            if dist <= goal_tol and int(ev["body_contact_events"]) == 0:
                goal_reached = True
                time_to_goal = t + 1
                break

        ev_end = sim.evaluator()
        final_dist = math.hypot(goal_xy[0] - float(ev_end["x_m"]), goal_xy[1] - float(ev_end["y_m"]))

    # Behavioral timing & needless wait metrics computed strictly post-episode
    needless_stops = 0
    delay_after_clear = 0
    yielded_once = any(a == "brake" for a in acts)
    for t_i, (a_i, c_occ, spd_i) in enumerate(zip(acts, corridor_occupied_hist, speeds)):
        if (not c_occ) and (a_i == "brake" or (yielded_once and spd_i < 0.03 and a_i != "forward")):
            if first_clear_tick is not None and t_i >= first_clear_tick:
                delay_after_clear += 1
        if (not c_occ) and a_i == "brake":
            needless_stops += 1

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace_path, "wt", encoding="utf-8") as gz:
            json.dump({"spec": spec, "arm_label": arm_label, "mode": mode, "ticks": tick_logs}, gz)

    if replay_path is not None:
        replay_path.parent.mkdir(parents=True, exist_ok=True)
        frames = np.stack(replay_frames, axis=0) if replay_frames else np.zeros((0, 96, 128, 3), dtype=np.uint8)
        np.savez_compressed(replay_path, frames=frames)

    return {
        "name": spec["name"],
        "split": spec["split"],
        "layout_family": spec["layout_family"],
        "pair_id": spec["pair_id"],
        "mirror_sign": spec["mirror_sign"],
        "regime": spec["regime"],
        "appearance": spec["appearance"],
        "arm_label": arm_label,
        "mode": mode or "Planner_Only",
        "replicate_idx": int(replicate_idx),
        "goal_reached": bool(goal_reached),
        "contacts": int(ev_end["body_contact_events"]),
        "contact_episode": int(ev_end["body_contact_events"]) > 0,
        "contact_partners": sorted(contact_partners),
        "first_contact_tick": first_contact_tick,
        "time_to_goal_ticks": time_to_goal,
        "ticks_run": len(acts),
        "final_dist_to_goal_m": round(float(final_dist), 4),
        "first_clear_tick_eval": first_clear_tick,
        "delay_after_clearance_ticks": int(delay_after_clear),
        "needless_stops": int(needless_stops),
        "learned_head_calls": int(planner.learned_head_calls),
        "learned_prediction_failures": int(planner.learned_prediction_failures),
        "p95_total_ms": round(float(np.percentile(lat_total, 95)), 3) if lat_total else 0.0,
        "max_total_ms": round(float(np.max(lat_total)), 3) if lat_total else 0.0,
        "max_planner_ms": round(float(np.max(lat_planner)), 3) if lat_planner else 0.0,
        "missed_50ms": int(sum(1 for x in lat_total if x > 50.0)),
        "actions": acts,
        "sample_recorded_calls": recorded_calls[:2],
    }


def _eval_worker(job: Tuple[dict, str, Optional[str], Optional[str], int, Optional[str], Optional[str]]) -> dict:
    spec, arm_label, mode, ckpt_str, rep_idx, trace_str, replay_str = job
    return run_bio_crossing_episode(
        spec,
        arm_label=arm_label,
        mode=mode,
        ckpt_path=Path(ckpt_str) if ckpt_str else None,
        replicate_idx=rep_idx,
        trace_path=Path(trace_str) if trace_str else None,
        replay_path=Path(replay_str) if replay_str else None,
    )


def _paired_bootstrap_by_pair(rows_a: List[dict], rows_b: List[dict], key: str = "goal_reached") -> dict:
    """Cluster-paired bootstrap on (pair_id, replicate) comparing Model A minus Model B."""
    map_a = {(r["name"], r["replicate_idx"]): r for r in rows_a}
    map_b = {(r["name"], r["replicate_idx"]): r for r in rows_b}
    pair_diffs: Dict[str, List[float]] = {}
    wins = losses = ties = 0
    for k, ra in map_a.items():
        # Match against corresponding replicate (or rep0 for Planner_Only)
        rb = map_b.get(k) or map_b.get((ra["name"], 0))
        va = 1.0 if (isinstance(ra[key], bool) and ra[key]) else (-float(ra[key]) if key in ("contacts", "delay_after_clearance_ticks", "needless_stops") else float(ra[key]))
        vb = 1.0 if (isinstance(rb[key], bool) and rb[key]) else (-float(rb[key]) if key in ("contacts", "delay_after_clearance_ticks", "needless_stops") else float(rb[key]))
        if ra["goal_reached"] and not rb["goal_reached"]:
            wins += 1
        elif rb["goal_reached"] and not ra["goal_reached"]:
            losses += 1
        else:
            ties += 1
        pid = ra["pair_id"]
        pair_diffs.setdefault(pid, []).append(float(ra["goal_reached"]) - float(rb["goal_reached"]))

    means = np.array([float(np.mean(v)) for v in pair_diffs.values()], dtype=np.float64)
    rng = np.random.default_rng(71299)
    n_p = max(len(means), 1)
    boots = np.mean(means[rng.integers(0, n_p, size=(2000, n_p))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_pairs": int(len(pair_diffs)),
        "mean_pair_goal_diff": round(float(np.mean(means)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "episode_wins": int(wins),
        "episode_losses": int(losses),
        "episode_ties": int(ties),
        "net": int(wins - losses),
    }


def _summarize_slice(rows: List[dict]) -> dict:
    n = max(len(rows), 1)
    goals = [r for r in rows if r["goal_reached"]]
    return {
        "episodes": len(rows),
        "cf_goals": len(goals),
        "cf_goal_rate": round(len(goals) / n, 4),
        "total_contacts": int(sum(r["contacts"] for r in rows)),
        "contact_episodes": int(sum(1 for r in rows if r["contact_episode"])),
        "moving_contact_episodes": int(sum(1 for r in rows if "moving" in r["contact_partners"])),
        "mean_delay_after_clearance_ticks": round(float(np.mean([r["delay_after_clearance_ticks"] for r in rows])), 2),
        "mean_needless_stops": round(float(np.mean([r["needless_stops"] for r in rows])), 2),
        "mean_time_to_goal_ticks": round(float(np.mean([r["time_to_goal_ticks"] for r in goals])), 2) if goals else None,
        "diverged_vs_planner_only": int(sum(1 for r in rows if r.get("first_action_divergence_tick") is not None)),
    }


def run_model_call_validations(eval_specs: List[dict], ckpt_path: Path) -> List[dict]:
    """Validate model calls via recording evaluator, reversed rankings, and forced failure."""
    probe_specs = [
        next(s for s in eval_specs if s["regime"] == "approaching_conflict"),
        next(s for s in eval_specs if s["regime"] == "departing_clear"),
        next(s for s in eval_specs if s["regime"] == "ctrl_ego_rotation_static"),
        next(s for s in eval_specs if s["regime"] == "ctrl_stationary_detour"),
    ]
    validations = []
    for sp in probe_specs:
        r_norm = run_bio_crossing_episode(sp, arm_label="Full_T4T5_val", mode="Full_T4T5", ckpt_path=ckpt_path)
        r_rev = run_bio_crossing_episode(sp, arm_label="Full_T4T5_rev", mode="Full_T4T5", ckpt_path=ckpt_path, reverse_rankings=True)
        r_fail = run_bio_crossing_episode(sp, arm_label="Full_T4T5_fail", mode="Full_T4T5", ckpt_path=ckpt_path, force_prediction_failure=True)
        r_base = run_bio_crossing_episode(sp, arm_label="Planner_Only", mode=None, ckpt_path=None)

        div_rev = next((i for i, (a, b) in enumerate(zip(r_norm["actions"], r_rev["actions"])) if a != b), None)
        div_fail_vs_norm = next((i for i, (a, b) in enumerate(zip(r_norm["actions"], r_fail["actions"])) if a != b), None)
        exact_fail_fallback = (r_fail["actions"] == r_base["actions"])

        validations.append({
            "case": sp["name"],
            "regime": sp["regime"],
            "normal_calls": r_norm["learned_head_calls"],
            "normal_goal": r_norm["goal_reached"],
            "normal_contacts": r_norm["contacts"],
            "reversed_first_divergent_tick": div_rev,
            "reversed_goal": r_rev["goal_reached"],
            "reversed_contacts": r_rev["contacts"],
            "forced_failure_count": r_fail["learned_prediction_failures"],
            "forced_failure_matches_planner_only": bool(exact_fail_fallback),
            "forced_failure_diverged_from_learned_tick": div_fail_vs_norm,
            "forced_failure_goal": r_fail["goal_reached"],
            "recorded_sample": r_norm["sample_recorded_calls"][:1],
        })
    return validations


def build_report(run_dir: Path, workers: int = 12) -> None:
    """Execute complete biological directional-motion benchmark and write deliverables."""
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    archive_source(run_dir)

    splits = build_bio_crossing_benchmark_splits()
    (run_dir / "manifest.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (run_dir / "channel_inventory.json").write_text(
        json.dumps({"contract": CHECKPOINT_CONTRACT, "inventory": CHANNEL_INVENTORY}, indent=2),
        encoding="utf-8",
    )

    ds_npz = run_dir / "data" / "bio_crossing_dataset.npz"
    if not ds_npz.is_file():
        ds_summary = build_and_save_datasets(run_dir / "data", workers=workers)
    else:
        ds = np.load(ds_npz, allow_pickle=False)
        ds_summary = {
            "dataset_npz": str(ds_npz),
            "train_rows": int(len(ds["train_Y"])),
            "val_rows": int(len(ds["val_Y"])),
            "train_risk_rate": round(float(np.mean(ds["train_Y"][:, 0])), 4),
            "val_risk_rate": round(float(np.mean(ds["val_Y"][:, 0])), 4),
        }

    ckpt_dir = run_dir / "checkpoints"
    if not (ckpt_dir / "training_summary.json").is_file():
        tr_summary = train_all_replicates(ds_npz, ckpt_dir)
    else:
        tr_summary = json.loads((ckpt_dir / "training_summary.json").read_text(encoding="utf-8"))

    eval_specs = splits["test"] + splits["controls"] + splits["dev_r05_canonical"]
    jobs = []
    # Representative episodes saved with .json.gz traces and .npz visual replays (rep0)
    rep_trace_names = {
        splits["test"][0]["name"],
        splits["test"][2]["name"],
        splits["test"][16]["name"],
        splits["test"][18]["name"],
        splits["controls"][0]["name"],
        splits["controls"][1]["name"],
        "cap_5a_moving_pedestrian",
        "cap_5b_moving_forklift",
    }

    for sp in eval_specs:
        tr_p = str(run_dir / "traces" / f"{sp['name']}__Planner_Only.json.gz") if sp["name"] in rep_trace_names else None
        rp_p = str(run_dir / "replays" / f"{sp['name']}__Planner_Only.npz") if sp["name"] in rep_trace_names else None
        jobs.append((sp, "Planner_Only", None, None, 0, tr_p, rp_p))

        for rep_idx in range(len(tr_summary["replicate_seeds"])):
            for mode in MODES:
                ckpt = ckpt_dir / f"weights_{mode}_rep{rep_idx}.npz"
                tr_m = str(run_dir / "traces" / f"{sp['name']}__{mode}_rep{rep_idx}.json.gz") if (rep_idx == 0 and sp["name"] in rep_trace_names) else None
                rp_m = str(run_dir / "replays" / f"{sp['name']}__{mode}_rep{rep_idx}.npz") if (rep_idx == 0 and mode == "Full_T4T5" and sp["name"] in rep_trace_names) else None
                jobs.append((sp, mode, mode, str(ckpt), rep_idx, tr_m, rp_m))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        all_rows = list(pool.map(_eval_worker, jobs))

    # Compute exact first_action_divergence_tick vs paired Planner_Only baseline
    base_actions = {r["name"]: r["actions"] for r in all_rows if r["arm_label"] == "Planner_Only"}
    for r in all_rows:
        if r["arm_label"] == "Planner_Only":
            r["first_action_divergence_tick"] = None
        else:
            ref = base_actions[r["name"]]
            r["first_action_divergence_tick"] = next(
                (i for i, (a, b) in enumerate(zip(r["actions"], ref)) if a != b),
                None if len(r["actions"]) == len(ref) else min(len(r["actions"]), len(ref)),
            )

    (run_dir / "raw_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    # Separate 1-worker uncontended 50 ms serial timing on balanced slice (12 episodes per arm, rep0)
    timing_specs = splits["test"][:6:2] + splits["test"][16:22:2] + splits["controls"][:4] + splits["dev_r05_canonical"]
    timing_rows: List[dict] = []
    for sp in timing_specs:
        timing_rows.append(run_bio_crossing_episode(sp, arm_label="Planner_Only", mode=None, ckpt_path=None))
        for mode in MODES:
            timing_rows.append(
                run_bio_crossing_episode(
                    sp,
                    arm_label=mode,
                    mode=mode,
                    ckpt_path=ckpt_dir / f"weights_{mode}_rep0.npz",
                    replicate_idx=0,
                )
            )
    timing_summary = {}
    for lbl in ("Planner_Only",) + MODES:
        sub = [t for t in timing_rows if t["arm_label"] == lbl]
        timing_summary[lbl] = {
            "episodes": len(sub),
            "worst_p95_ms": round(max(x["p95_total_ms"] for x in sub), 3),
            "max_total_ms": round(max(x["max_total_ms"] for x in sub), 3),
            "max_planner_ms": round(max(x["max_planner_ms"] for x in sub), 3),
            "missed_50ms_total": int(sum(x["missed_50ms"] for x in sub)),
        }
    (run_dir / "timing_50ms_serial.json").write_text(json.dumps({"rows": timing_rows, "summary": timing_summary}, indent=2), encoding="utf-8")

    # Model-call validation counterfactuals on rep0 Full_T4T5
    validations = run_model_call_validations(eval_specs, ckpt_dir / "weights_Full_T4T5_rep0.npz")
    (run_dir / "model_validations.json").write_text(json.dumps(validations, indent=2), encoding="utf-8")

    # Structured summaries by split, regime, layout family, and replicate
    by_arm: Dict[str, dict] = {}
    for lbl in ("Planner_Only",) + MODES:
        sub = [r for r in all_rows if r["arm_label"] == lbl]
        test_sub = [r for r in sub if r["split"] == "test"]
        ctrl_sub = [r for r in sub if r["split"] == "controls"]
        r05_sub = [r for r in sub if r["split"] == "dev_r05_canonical"]
        by_arm[lbl] = {
            "held_out_test_all": _summarize_slice(test_sub),
            "approaching_conflict": _summarize_slice([r for r in test_sub if r["regime"] == "approaching_conflict"]),
            "departing_clear": _summarize_slice([r for r in test_sub if r["regime"] == "departing_clear"]),
            "controls_all": _summarize_slice(ctrl_sub),
            "ctrl_ego_rotation": _summarize_slice([r for r in ctrl_sub if r["regime"] == "ctrl_ego_rotation_static"]),
            "ctrl_stationary_detour": _summarize_slice([r for r in ctrl_sub if r["regime"] == "ctrl_stationary_detour"]),
            "dev_r05_canonical": _summarize_slice(r05_sub),
            "by_layout_family": {
                fam: _summarize_slice([r for r in test_sub if r["layout_family"] == fam])
                for fam in sorted({r["layout_family"] for r in test_sub})
            },
            "by_replicate": {
                str(rep_i): _summarize_slice([r for r in test_sub if r["replicate_idx"] == rep_i])
                for rep_i in sorted({r["replicate_idx"] for r in test_sub})
            },
        }

    test_bio = [r for r in all_rows if r["arm_label"] == "Full_T4T5" and r["split"] == "test"]
    test_abl = [r for r in all_rows if r["arm_label"] == "Dir_Ablated" and r["split"] == "test"]
    test_conv = [r for r in all_rows if r["arm_label"] == "Conv_Motion" and r["split"] == "test"]
    test_base = [r for r in all_rows if r["arm_label"] == "Planner_Only" and r["split"] == "test"]

    paired_effects = {
        "Full_T4T5_vs_Planner_Only": _paired_bootstrap_by_pair(test_bio, test_base),
        "Full_T4T5_vs_Dir_Ablated": _paired_bootstrap_by_pair(test_bio, test_abl),
        "Full_T4T5_vs_Conv_Motion": _paired_bootstrap_by_pair(test_bio, test_conv),
        "Dir_Ablated_vs_Planner_Only": _paired_bootstrap_by_pair(test_abl, test_base),
        "Conv_Motion_vs_Planner_Only": _paired_bootstrap_by_pair(test_conv, test_base),
    }

    summary = {
        "dataset": ds_summary,
        "training": tr_summary,
        "contract": CHECKPOINT_CONTRACT,
        "channel_inventory": CHANNEL_INVENTORY,
        "by_arm": by_arm,
        "paired_effects_test": paired_effects,
        "timing_summary": timing_summary,
        "validations": validations,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build human-readable markdown REPORT.md strictly from verified JSON outputs
    md: List[str] = []
    md.append("# VIGIL Rover X — Biological T4/T5 Directional-Motion Crossing Experiment\n")
    md.append(f"- **Run Directory:** `{run_dir.relative_to(ROOT).as_posix()}` | **Dataset:** `{ds_summary['train_rows']}` train / `{ds_summary['val_rows']}` val prefix rollouts (`risk_rate`: train `{ds_summary['train_risk_rate']}`, val `{ds_summary['val_risk_rate']}`).")
    md.append(f"- **Contract:** Base=`{CHECKPOINT_CONTRACT['base_planner']}`, `STATE_DIM={CHECKPOINT_CONTRACT['state_dim']}`, `CAND_DIM={CHECKPOINT_CONTRACT['cand_dim']}`, validated action prefix=`{CHECKPOINT_CONTRACT['prefix_ticks']}` ticks (`{CHECKPOINT_CONTRACT['prefix_dt_s']} s`), `{len(tr_summary['replicate_seeds'])}` identifiable replicates per learned arm.\n")

    md.append("## 1. Held-Out Validation Metrics (Disjoint `val` Layout Families)")
    md.append("| Model | Mean Val Risk AP | Mean Val Util Pearson | Mean Val Prog Pearson | Mirror Abs Diff (Util) |")
    md.append("|---|---:|---:|---:|---:|")
    for m in MODES:
        vm = tr_summary["by_mode_mean"][m]
        md.append(f"| `{m}` | {vm['val_risk_ap_mean']} | {vm['val_util_pearson_mean']} | {vm['val_prog_pearson_mean']} | {vm['mirror_abs_diff_util_mean']} |")
    md.append("")

    md.append("## 2. Held-Out Unseen Crossing Layouts (`N = 48` Episodes × Replicates)")
    md.append("| Arm | CF Goals (All Test) | Approaching Conflict Goals | Departing Clear Goals | Contact Episodes | Moving Contact Ep | Mean Delay After Clear (t) | Mean Needless Stops (t) | Diverged vs Base |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lbl in ("Planner_Only",) + MODES:
        a = by_arm[lbl]["held_out_test_all"]
        ap = by_arm[lbl]["approaching_conflict"]
        dp = by_arm[lbl]["departing_clear"]
        md.append(
            f"| `{lbl}` | **{a['cf_goals']}/{a['episodes']}** ({a['cf_goal_rate']*100:.1f}%) | "
            f"{ap['cf_goals']}/{ap['episodes']} ({ap['cf_goal_rate']*100:.1f}%) | "
            f"{dp['cf_goals']}/{dp['episodes']} ({dp['cf_goal_rate']*100:.1f}%) | "
            f"{a['contact_episodes']} | {a['moving_contact_episodes']} | {a['mean_delay_after_clearance_ticks']} | "
            f"{a['mean_needless_stops']} | {a['diverged_vs_planner_only']} |"
        )
    md.append("")

    md.append("## 3. Controls & Canonical Zero-Shot R05 Probes")
    md.append("| Arm | Ego-Rot Static Goals | Static Detour Goals | Controls Needless Stops | R05 Canonical Goals | R05 Contacts |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for lbl in ("Planner_Only",) + MODES:
        er = by_arm[lbl]["ctrl_ego_rotation"]
        sd = by_arm[lbl]["ctrl_stationary_detour"]
        ca = by_arm[lbl]["controls_all"]
        r5 = by_arm[lbl]["dev_r05_canonical"]
        md.append(
            f"| `{lbl}` | {er['cf_goals']}/{er['episodes']} | {sd['cf_goals']}/{sd['episodes']} | "
            f"{ca['mean_needless_stops']} | {r5['cf_goals']}/{r5['episodes']} | {r5['total_contacts']} |"
        )
    md.append("")

    md.append("## 4. Paired Cluster Comparisons & Family Breakdown (`Test`)")
    for comp, pe in paired_effects.items():
        md.append(f"- **`{comp}`:** `mean_pair_diff={pe['mean_pair_goal_diff']}` (95% CI `{pe['ci95']}` over `{pe['n_pairs']}` layout pairs; episode W/L/T=`{pe['episode_wins']}/{pe['episode_losses']}/{pe['episode_ties']}`).")
    md.append("")
    md.append("| Layout Family | `Planner_Only` | `Full_T4T5` | `Dir_Ablated` | `Conv_Motion` |")
    md.append("|---|---|---|---|---|")
    for fam in sorted(by_arm["Full_T4T5"]["by_layout_family"].keys()):
        cols = [
            f"{by_arm[lbl]['by_layout_family'][fam]['cf_goals']}/{by_arm[lbl]['by_layout_family'][fam]['episodes']} (colEp={by_arm[lbl]['by_layout_family'][fam]['contact_episodes']})"
            for lbl in ("Planner_Only",) + MODES
        ]
        md.append(f"| `{fam}` | " + " | ".join(cols) + " |")
    md.append("")

    md.append("## 5. Model Call Validations (Recording / Reversed / Forced Failure)")
    for v in validations:
        md.append(
            f"- **`{v['case']}` ({v['regime']}):** calls=`{v['normal_calls']}`, normal=`G={v['normal_goal']}, col={v['normal_contacts']}` | "
            f"reversed_div_tick=`{v['reversed_first_divergent_tick']}` (`G={v['reversed_goal']}, col={v['reversed_contacts']}`) | "
            f"forced_fail_count=`{v['forced_failure_count']}` (exact_fallback_to_base=`{v['forced_failure_matches_planner_only']}`)."
        )
    md.append("")

    md.append("## 6. 1-Worker Serial 50 ms Timing (`rep0`)")
    md.append("| Arm | Worst Ep p95 (ms) | Max Total (ms) | Max Planner (ms) | Missed 50 ms |")
    md.append("|---|---:|---:|---:|---:|")
    for lbl in ("Planner_Only",) + MODES:
        ts = timing_summary[lbl]
        md.append(f"| `{lbl}` | {ts['worst_p95_ms']} | {ts['max_total_ms']} | {ts['max_planner_ms']} | {ts['missed_50ms_total']} |")
    md.append("")

    (run_dir / "REPORT.md").write_text("\n".join(md), encoding="utf-8")

    # Complete SHA256 manifest including .json.gz traces, checkpoints, dataset, and G41/Bio modules
    hashes: Dict[str, str] = {}
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256.json":
            hashes[p.relative_to(ROOT).as_posix()] = _sha256(p)
    for p in sorted(PKG.glob("*e4_bio_crossing*.py")):
        hashes[p.relative_to(ROOT).as_posix()] = _sha256(p)
    (run_dir / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    out = args.run_dir or (ROOT / "runs" / ("e4-bio-crossing-" + datetime.now().strftime("%Y%m%d-%H%M%S")))
    build_report(out, workers=args.workers)
    print(out)


if __name__ == "__main__":
    main()
