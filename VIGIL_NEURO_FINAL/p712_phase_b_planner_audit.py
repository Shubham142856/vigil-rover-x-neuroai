"""Phase B: Planner integration audit before any retraining (dev_v2 + seed 871068).

Compares neural scoring enabled vs disabled under identical sensor processing,
candidate generation, and protective supervision (both P7.10 and P7.11 guards),
logs full per-candidate utility terms & continuation counterfactuals on key
disagreements, and isolates the mechanism of closed-loop degradation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

from closed_loop_benchmark import build_scenario
from evaluation_metrics_v2 import classify_episode
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p69_matched_eval import _load_ensemble_for_config, build_p6_arbitration_inputs, load_replay_assets
from p69_targeted_dataset import build_p69_world
from p710_collect_bio_dataset import ACTIONS
from p711_crossing import MotionConfirmedPlanner
from p712_dataset import write_json
from p712_diagnosis_causal import _SensorPipeline, _rollout_remaining
from p712_diagnosis_collect import REPO_ROOT, dev_v2_manifest_rows
from p712_learning_gate import sha256_file
from pilot_dataset_v3 import rollout_multi_horizon_branches
from safety_arbitrator_v2 import compute_arbitrated_risk, uncertainty_weight


ORIG_WEIGHTS = REPO_ROOT / "runs/p712-learning-gate/train_run/p712_weights.npz"
REPAIR_WEIGHTS = REPO_ROOT / "runs/p712-transfer-diagnosis/repair_train/p712_weights.npz"


def _decompose_candidate_terms(
    pl: MotionLatticePlanner,
    name: str,
    seq: Tuple[str, ...],
    res: dict,
    u_task: float,
    dyn_loom: bool,
    best_direct_prog: float,
    m4_preds: Optional[Dict[str, dict]],
    m8_preds: Optional[Dict[str, dict]],
    fp_samples: int,
) -> dict:
    """Compute exact individual geometry and biological utility terms for one candidate."""
    cfg = pl.cfg
    # Evaluate pure geometric score first using an identical sensor_only config clone.
    ok_geom, geom_j, geom_rsn = MotionLatticePlanner(
        LatticePlannerConfig(
            mode="sensor_only",
            replan_interval=cfg.replan_interval,
            w_progress_x=cfg.w_progress_x,
            w_lateral_y=cfg.w_lateral_y,
            w_heading_yaw=cfg.w_heading_yaw,
            w_clearance=cfg.w_clearance,
            w_unknown_frac=cfg.w_unknown_frac,
            w_time_steps=cfg.w_time_steps,
            w_turns=cfg.w_turns,
            w_info_gain=cfg.w_info_gain,
        )
    )._score_candidate(name, seq, res, u_task, dyn_loom, best_direct_prog, None, None, fp_samples=fp_samples)
    ok_bio, bio_j, bio_rsn = pl._score_candidate(
        name, seq, res, u_task, dyn_loom, best_direct_prog, m4_preds, m8_preds, fp_samples=fp_samples
    )

    a0 = seq[0]
    prog_bio = du_cons = r4 = r8 = r_arb = w_u = soft_pen = prog_term = info_term = 0.0
    if m4_preds is not None and m8_preds is not None and ok_geom:
        r4 = float(m4_preds[a0]["contact_prob"])
        r8 = float(m8_preds[a0]["contact_prob"])
        r_arb = float(compute_arbitrated_risk(r4, r8, 0.50))
        prog_bio = float(m8_preds[a0].get("progress", 0.0))
        du_hat = float(m8_preds[a0].get("delta_u", m8_preds[a0].get("recover_prob", 0.0) - 0.35))
        du_std = float(m8_preds[a0].get("delta_u_std", 0.0))
        du_cons = du_hat - 0.50 * max(0.0, du_std)
        w_u = float(uncertainty_weight(u_task))
        prog_term = cfg.bio_prog_weight * prog_bio
        info_term = cfg.bio_info_weight * w_u * du_cons
        risk_scale = 0.25 if (res["min_clearance_m"] >= 0.04 and a0 in ("left", "right")) else 0.70
        soft_pen = cfg.bio_risk_weight * r_arb * risk_scale

    return {
        "candidate": name,
        "seq_len": len(seq),
        "a0": a0,
        "seq": list(seq),
        "feasible_geom": bool(ok_geom),
        "feasible_bio": bool(ok_bio),
        "geom_reason": geom_rsn,
        "bio_reason": bio_rsn,
        "progress_x_m": round(float(res["progress_x_m"]), 4),
        "min_clearance_m": round(float(res["min_clearance_m"]), 4),
        "info_gain_cells": int(res["info_gain_cells"]),
        "geom_j": round(float(geom_j), 5) if ok_geom else None,
        "r4_prot": round(r4, 4),
        "r8_prot": round(r8, 4),
        "r_arb": round(r_arb, 4),
        "prog_bio": round(prog_bio, 4),
        "du_cons": round(du_cons, 4),
        "bio_prog_term": round(prog_term, 5),
        "bio_info_term": round(info_term, 5),
        "bio_risk_term": round(-soft_pen, 5),
        "bio_j": round(float(bio_j), 5) if ok_bio else None,
    }


def _make_planner(planner_cls_name: str, cfg: LatticePlannerConfig):
    if planner_cls_name == "p711":
        return MotionConfirmedPlanner(cfg)
    return MotionLatticePlanner(cfg)


def _run_episode_with_cfg(
    scenario: str,
    seed: int,
    backend: str,
    max_steps: int,
    planner_cls_name: str,
    cfg: LatticePlannerConfig,
    weights_path: Optional[Path] = None,
) -> dict:
    """Run one episode with arbitrary LatticePlannerConfig and optional frozen neural weights."""
    use_nn = weights_path is not None and cfg.mode != "sensor_only"
    assets, compass, arr = load_replay_assets(weights_path if weights_path is not None else ORIG_WEIGHTS)
    ens, var, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27)) if use_nn else (None, "none", False)

    pipe = _SensorPipeline(compass, use_nn=use_nn)
    pl = _make_planner(planner_cls_name, cfg)
    actions_seq: List[str] = []
    reasons_seq: List[str] = []
    abstained = False
    persist_steps = 0
    invalidations = 0
    protective_steps = 0
    first_col_tick = None

    ctx = build_p69_world(scenario, seed) if backend == "p69" else build_scenario(scenario, seed, env_mode=backend)
    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            snap_v2, rep, seq = pipe.step_sensors(obs)
            m4 = m8 = None
            if ens is not None and step >= 8 and seq is not None:
                raw = ens.predict_actions(seq)
                m4, m8 = build_p6_arbitration_inputs(raw, var, use_recovery=use_rec)
                for ak in m8:
                    m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))

            act, rsn = pl.step(obs, pipe.occ, snap_v2, rep, pipe.vis_out, m4, m8,
                               prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
            if rsn.startswith("p7_1:persist"):
                persist_steps += 1
            if "plan_invalidated_occupied" in getattr(pl, "last_replan_reason", "") and not rsn.startswith("p7_1:persist"):
                invalidations += 1
            if any(k in rsn for k in ("emergency", "tactile", "abstain", "loom", "outage", "predicted_crossing", "braking_to_rest")):
                protective_steps += 1
            if "abstain" in rsn:
                abstained = True

            pipe.mon.record_action(act, outage_active=(not rep.camera_healthy))
            pipe.prev_action = act
            actions_seq.append(act)
            reasons_seq.append(rsn)
            obs = sim.step(act)
            ev_now = sim.evaluator()
            if first_col_tick is None and ev_now["body_contact_events"] > 0:
                first_col_tick = step
        ev = sim.evaluator()

    rec = classify_episode(
        scenario=scenario, x_m=ev["x_m"], y_m=ev["y_m"],
        body_collisions=int(ev["body_contact_events"]), whisker_events=pipe.whisker_events,
        abstained=abstained, outage_steps=pipe.outage_steps, actions_seq=actions_seq,
        u_task_start=float(pipe.u_start or 0.0), u_task_end=float(pipe.u_end),
    )
    rec.update(
        first_collision_tick=first_col_tick,
        replan_count=int(pl.replan_count),
        persist_steps=persist_steps,
        queue_invalidations=invalidations,
        protective_steps=protective_steps,
        actions_seq=actions_seq,
        reasons_seq=reasons_seq,
    )
    return rec


def trace_decision_detail(
    scenario: str,
    seed: int,
    backend: str,
    max_steps: int,
    weights_path: Path,
    target_ticks: Optional[List[int]] = None,
) -> dict:
    """Trace every replan / disagreement decision with full Phase B record schema."""
    assets, compass, arr = load_replay_assets(weights_path)
    ens, var, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))

    # Run native trajectories to find first disagreement & collect native outcomes.
    nat_s = _run_episode_with_cfg(scenario, seed, backend, max_steps, "p710", LatticePlannerConfig(mode="sensor_only"), None)
    nat_b = _run_episode_with_cfg(scenario, seed, backend, max_steps, "p710", LatticePlannerConfig(mode="bio_terminal"), weights_path)
    first_disagree = next((i for i, (a, b) in enumerate(zip(nat_s["actions_seq"], nat_b["actions_seq"])) if a != b), None)

    audit_ticks = set(target_ticks or [])
    if first_disagree is not None:
        audit_ticks.add(first_disagree)
    if not audit_ticks:
        audit_ticks = {8, 24}

    pipe = _SensorPipeline(compass, use_nn=True)
    pl_sensor = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
    pl_bio = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))

    records: List[dict] = []
    ctx = build_p69_world(scenario, seed) if backend == "p69" else build_scenario(scenario, seed, env_mode=backend)
    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            snap_v2, rep, seq = pipe.step_sensors(obs)
            m4 = m8 = None
            if step >= 8 and seq is not None:
                raw = ens.predict_actions(seq)
                m4, m8 = build_p6_arbitration_inputs(raw, var, use_recovery=use_rec)
                for ak in m8:
                    m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))

            if step in audit_ticks:
                now = float(obs["time_s"])
                u_task = float(snap_v2.get("task_uncertainty", 0.3))
                _, dyn_loom, threat_rsn = pl_bio._dynamic_threat_check(
                    obs, snap_v2, rep, pipe.vis_out, pipe.occ.speed, pipe.prev_action, ipm_out=pipe.ipm_out
                )
                lattice = build_maneuver_lattice(float(pipe.occ.pose[2]), goal_yaw_rad=0.0)
                evaluated = pipe.occ.evaluate_batch(lattice, now=now)
                best_direct_prog = max(
                    (float(res["progress_x_m"]) for nm, _sq, res in evaluated if nm.startswith("fwd_") and res["safe"]),
                    default=0.0,
                )
                fp_n = getattr(pipe.occ, "fp_sample_count", 16)
                cands = [
                    _decompose_candidate_terms(pl_bio, nm, sq, res, u_task, dyn_loom, best_direct_prog, m4, m8, fp_n)
                    for nm, sq, res in evaluated
                ]
                geom_ranked = sorted([c for c in cands if c["feasible_geom"]], key=lambda c: c["geom_j"], reverse=True)
                bio_ranked = sorted([c for c in cands if c["feasible_bio"]], key=lambda c: c["bio_j"], reverse=True)
                for idx_r, c in enumerate(geom_ranked, 1):
                    c["geom_rank"] = idx_r
                for idx_r, c in enumerate(bio_ranked, 1):
                    c["bio_rank"] = idx_r

                # Also snapshot state to measure 6+42 protected outcomes AND top-2 maneuver continuations.
                pb_st = pb.saveState(physicsClientId=sim.client)
                s_snap = sim.snapshot_state() if hasattr(sim, "snapshot_state") else {}
                try:
                    pb.restoreState(pb_st, physicsClientId=sim.client)
                    if hasattr(sim, "restore_state"):
                        sim.restore_state(s_snap)
                    prot = rollout_multi_horizon_branches(sim, list(ACTIONS), deepcopy(pipe.bel2), sensor_only_heading=True)

                    cont_outcomes = {}
                    top_to_eval = []
                    if geom_ranked:
                        top_to_eval.append(("top_geom", geom_ranked[0]["candidate"], tuple(geom_ranked[0]["seq"])))
                    if bio_ranked and (not geom_ranked or bio_ranked[0]["candidate"] != geom_ranked[0]["candidate"]):
                        top_to_eval.append(("top_bio", bio_ranked[0]["candidate"], tuple(bio_ranked[0]["seq"])))
                    for lbl, c_name, c_seq in top_to_eval:
                        pb.restoreState(pb_st, physicsClientId=sim.client)
                        if hasattr(sim, "restore_state"):
                            sim.restore_state(s_snap)
                        c_rec = _rollout_remaining(
                            sim, deepcopy(pipe), deepcopy(pl_sensor), scenario, step, max_steps,
                            nat_s["actions_seq"][:step], forced_prefix=list(c_seq[:6]),
                            force_replan_after_forced=True, expected_init_obs=obs,
                        )
                        cont_outcomes[lbl] = {
                            "candidate": c_name,
                            "a0": c_seq[0],
                            "body_collisions": int(c_rec["body_collisions"]),
                            "first_collision_tick": c_rec["first_collision_tick"],
                            "goal_completed": bool(c_rec["collision_free_goal_completion"]),
                            "x_m": round(float(c_rec["x_m"]), 4),
                        }
                finally:
                    pb.restoreState(pb_st, physicsClientId=sim.client)
                    if hasattr(sim, "restore_state"):
                        sim.restore_state(s_snap)
                    pb.removeState(pb_st, physicsClientId=sim.client)

                records.append({
                    "tick": step,
                    "sensor_belief": {
                        "pose": [round(float(v), 4) for v in pipe.occ.pose],
                        "speed_m_s": round(float(pipe.occ.speed), 4),
                        "u_task": round(u_task, 4),
                        "dyn_loom": bool(dyn_loom),
                        "threat_rsn": threat_rsn,
                        "ipm_clear_m": round(float(pipe.ipm_out.get("estimated_clearance_m", 4.0)), 4),
                        "lateral_imbalance": round(float(pipe.vis_out.get("lateral_imbalance", 0.0)), 4),
                    },
                    "measured_protected_6_plus_42": {
                        a: {
                            "protected_body_contact": bool(prot[a]["protected_body_contact"]),
                            "ttc_s": prot[a]["protected_time_to_contact_s"],
                        }
                        for a in ACTIONS
                    },
                    "top_candidates_geom": geom_ranked[:5],
                    "top_candidates_bio": bio_ranked[:5],
                    "continuation_conditioned_6t_sensor_only": cont_outcomes,
                    "selected_sensor_maneuver": pl_sensor.plan_name if not nat_s["reasons_seq"][step].startswith("p7_1:persist") else nat_s["reasons_seq"][step],
                    "selected_bio_maneuver": bio_ranked[0]["candidate"] if bio_ranked else None,
                    "executed_sensor": nat_s["actions_seq"][step],
                    "executed_bio": nat_b["actions_seq"][step],
                    "protective_override_sensor": any(k in nat_s["reasons_seq"][step] for k in ("emergency", "tactile", "abstain", "loom")),
                    "protective_override_bio": any(k in nat_b["reasons_seq"][step] for k in ("emergency", "tactile", "abstain", "loom")),
                })

            # Step following sensor_only up to first disagreement so state stays aligned.
            act_s = nat_s["actions_seq"][step]
            pl_sensor.step(obs, pipe.occ, snap_v2, rep, pipe.vis_out, None, None, prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
            pl_bio.step(obs, pipe.occ, snap_v2, rep, pipe.vis_out, m4, m8, prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
            pipe.mon.record_action(act_s, outage_active=(not rep.camera_healthy))
            pipe.prev_action = act_s
            obs = sim.step(act_s)
            if first_disagree is not None and step >= first_disagree:
                break

    return {
        "scenario": scenario,
        "seed": seed,
        "weights": str(weights_path.relative_to(REPO_ROOT)),
        "first_disagree_tick": first_disagree,
        "native_sensor_only": {
            "goal": bool(nat_s["collision_free_goal_completion"]),
            "body_collisions": int(nat_s["body_collisions"]),
            "first_collision_tick": nat_s["first_collision_tick"],
            "x_m": round(float(nat_s["x_m"]), 4),
            "replan_count": nat_s["replan_count"],
            "persist_steps": nat_s["persist_steps"],
            "queue_invalidations": nat_s["queue_invalidations"],
        },
        "native_bio_terminal": {
            "goal": bool(nat_b["collision_free_goal_completion"]),
            "body_collisions": int(nat_b["body_collisions"]),
            "first_collision_tick": nat_b["first_collision_tick"],
            "x_m": round(float(nat_b["x_m"]), 4),
            "replan_count": nat_b["replan_count"],
            "persist_steps": nat_b["persist_steps"],
            "queue_invalidations": nat_b["queue_invalidations"],
        },
        "decisions": records,
    }


def _eval_variant_episode(task: tuple) -> dict:
    """Worker entrypoint for factorial integration ablations on dev_v2."""
    variant_name, planner_cls, cfg_dict, weights_str, scenario, seed, backend, max_steps = task
    cfg = LatticePlannerConfig(**cfg_dict)
    w_path = Path(weights_str) if weights_str else None
    rec = _run_episode_with_cfg(scenario, seed, backend, max_steps, planner_cls, cfg, w_path)
    return {
        "variant": variant_name,
        "scenario": scenario,
        "seed": seed,
        "goal": bool(rec["collision_free_goal_completion"]),
        "body_collisions": int(rec["body_collisions"]),
        "stalls": bool(rec["permanent_stall"]),
        "x_m": float(rec["x_m"]),
        "first_collision_tick": rec["first_collision_tick"],
        "replan_count": rec["replan_count"],
        "persist_steps": rec["persist_steps"],
        "queue_invalidations": rec["queue_invalidations"],
        "protective_steps": rec["protective_steps"],
    }


def run_phase_b_audit(out_dir: Path, workers: int = 6) -> dict:
    """Run Phase B decision trace on 871068 + factorial planner-term isolation on dev_v2."""
    t0 = time.perf_counter()
    trace_871068_orig = trace_decision_detail("warehouse_forklift_cross", 871068, "real_world", 120, ORIG_WEIGHTS, [26])
    trace_871068_repair = trace_decision_detail("warehouse_forklift_cross", 871068, "real_world", 120, REPAIR_WEIGHTS, [26])

    # Factorial planner-term isolation on dev_v2 (identical sensor pipeline + protective guards):
    # Isolate progress term, info-gain term, and asymmetric soft risk penalty across both frozen checkpoints.
    variants = [
        ("P710_sensor_only", "p710", {"mode": "sensor_only"}, None),
        ("P711_sensor_only", "p711", {"mode": "sensor_only"}, None),
        ("P712_orig_full_bio_term", "p710", {"mode": "bio_terminal"}, str(ORIG_WEIGHTS)),
        ("P712_repair_full_bio_term", "p710", {"mode": "bio_terminal"}, str(REPAIR_WEIGHTS)),
        ("P711_plus_repair_bio_term", "p711", {"mode": "bio_terminal"}, str(REPAIR_WEIGHTS)),
        ("P712_repair_risk_only_no_prog_info", "p710", {"mode": "bio_terminal", "bio_prog_weight": 0.0, "bio_info_weight": 0.0}, str(REPAIR_WEIGHTS)),
        ("P712_repair_info_only_no_risk_prog", "p710", {"mode": "bio_terminal", "bio_prog_weight": 0.0, "bio_risk_weight": 0.0}, str(REPAIR_WEIGHTS)),
        ("P712_repair_prog_only_no_risk_info", "p710", {"mode": "bio_terminal", "bio_risk_weight": 0.0, "bio_info_weight": 0.0}, str(REPAIR_WEIGHTS)),
    ]
    rows = dev_v2_manifest_rows()
    tasks = []
    for v_name, p_cls, cfg_d, w_s in variants:
        for r in rows:
            tasks.append((v_name, p_cls, cfg_d, w_s, r["scenario"], int(r["seed"]), r["backend"], int(r["max_steps"])))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_eval_variant_episode, tasks))

    summary: Dict[str, dict] = {}
    sensor_by_seed = {r["seed"]: r for r in results if r["variant"] == "P710_sensor_only"}
    for v_name, *_ in variants:
        v_rows = [r for r in results if r["variant"] == v_name]
        by_sc = {}
        for sc in ("warehouse_forklift_cross", "looming_post"):
            sr = [r for r in v_rows if r["scenario"] == sc]
            gains = sum((r["goal"] and not sensor_by_seed[r["seed"]]["goal"]) for r in sr)
            losses = sum((not r["goal"] and sensor_by_seed[r["seed"]]["goal"]) for r in sr)
            by_sc[sc] = {
                "episodes": len(sr),
                "goals": sum(int(r["goal"]) for r in sr),
                "collisions": sum(int(r["body_collisions"] > 0) for r in sr),
                "stalls": sum(int(r["stalls"]) for r in sr),
                "mean_x_m": round(float(np.mean([r["x_m"] for r in sr])), 4),
                "mean_replans": round(float(np.mean([r["replan_count"] for r in sr])), 2),
                "mean_persist": round(float(np.mean([r["persist_steps"] for r in sr])), 2),
                "mean_invalidations": round(float(np.mean([r["queue_invalidations"] for r in sr])), 2),
                "paired_vs_p710_gains": gains,
                "paired_vs_p710_losses": losses,
            }
        summary[v_name] = by_sc

    out = {
        "orig_weights_sha256": sha256_file(ORIG_WEIGHTS),
        "repair_weights_sha256": sha256_file(REPAIR_WEIGHTS),
        "seed_871068_orig": trace_871068_orig,
        "seed_871068_repair": trace_871068_repair,
        "dev_v2_factorial_summary": summary,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "phase_b_planner_audit.json", out)
    return out


def run_repair_screening(out_dir: Path, workers: int = 6) -> dict:
    """Screen Phase B scoring & persistence repair hypotheses strictly on dev_v2 + 871068."""
    t0 = time.perf_counter()
    variants = [
        ("P710_sensor_only", "p710", {"mode": "sensor_only"}, None),
        ("P711_sensor_only", "p711", {"mode": "sensor_only"}, None),
        ("R1_sym_excess_orig", "p710", {"mode": "bio_terminal", "bio_symmetric_excess_risk": True}, str(ORIG_WEIGHTS)),
        ("R1_sym_excess_repair", "p710", {"mode": "bio_terminal", "bio_symmetric_excess_risk": True}, str(REPAIR_WEIGHTS)),
        ("R1_p711_sym_excess_repair", "p711", {"mode": "bio_terminal", "bio_symmetric_excess_risk": True}, str(REPAIR_WEIGHTS)),
        ("R2_replan4_repair", "p710", {"mode": "bio_terminal", "replan_interval": 4}, str(REPAIR_WEIGHTS)),
        ("R3_prog_info_orig", "p710", {"mode": "bio_terminal", "bio_risk_weight": 0.0}, str(ORIG_WEIGHTS)),
        ("R3_prog_info_repair", "p710", {"mode": "bio_terminal", "bio_risk_weight": 0.0}, str(REPAIR_WEIGHTS)),
    ]
    rows = dev_v2_manifest_rows()
    tasks = []
    for vn, pc, cd, ws in variants:
        for r in rows:
            tasks.append((vn, pc, cd, ws, r["scenario"], int(r["seed"]), r["backend"], int(r["max_steps"])))
        tasks.append((vn, pc, cd, ws, "warehouse_forklift_cross", 871068, "real_world", 120))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_eval_variant_episode, tasks))

    sensor_by_seed = {r["seed"]: r for r in res if r["variant"] == "P710_sensor_only"}
    summary = {}
    for vn, *_ in variants:
        vr = [r for r in res if r["variant"] == vn and r["seed"] != 871068]
        s871 = next(r for r in res if r["variant"] == vn and r["seed"] == 871068)
        by_sc = {}
        for sc in ("warehouse_forklift_cross", "looming_post"):
            sr = [r for r in vr if r["scenario"] == sc]
            by_sc[sc] = {
                "goals": sum(int(r["goal"]) for r in sr),
                "episodes": len(sr),
                "collisions": sum(int(r["body_collisions"] > 0) for r in sr),
                "stalls": sum(int(r["stalls"]) for r in sr),
                "mean_x_m": round(float(np.mean([r["x_m"] for r in sr])), 4),
                "paired_vs_p710_gains": sum(r["goal"] and not sensor_by_seed[r["seed"]]["goal"] for r in sr),
                "paired_vs_p710_losses": sum(not r["goal"] and sensor_by_seed[r["seed"]]["goal"] for r in sr),
            }
        by_sc["seed_871068"] = {
            "goal": s871["goal"],
            "body_collisions": s871["body_collisions"],
            "first_collision_tick": s871["first_collision_tick"],
            "x_m": round(float(s871["x_m"]), 4),
        }
        summary[vn] = by_sc

    out = {"summary": summary, "elapsed_s": round(time.perf_counter() - t0, 3)}
    write_json(out_dir / "phase_b_repair_screening.json", out)
    return out


def run_selected_repair_verification(out_dir: Path, workers: int = 6) -> dict:
    """Verify the selected Phase B repair (bio_symmetric_excess_risk=True) via:
    1) Restored-state paired intervention at first disagreement (legacy bio_terminal vs R1 repair on 871068),
    2) Frozen forward evaluation on dev_confirm (873000..873035, 36 episodes) vs P7.10/P7.11/legacy P7.12.
    """
    t0 = time.perf_counter()
    from p712_repair import confirmation_manifest

    assets, compass, arr = load_replay_assets(REPAIR_WEIGHTS)
    ens, var, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
    nat_leg = _run_episode_with_cfg("warehouse_forklift_cross", 871068, "real_world", 120, "p710", LatticePlannerConfig(mode="bio_terminal"), REPAIR_WEIGHTS)
    nat_r1 = _run_episode_with_cfg("warehouse_forklift_cross", 871068, "real_world", 120, "p710", LatticePlannerConfig(mode="bio_terminal", bio_symmetric_excess_risk=True), REPAIR_WEIGHTS)
    t_div = next((i for i, (a, b) in enumerate(zip(nat_leg["actions_seq"], nat_r1["actions_seq"])) if a != b), None)

    iv_871068 = None
    if t_div is not None:
        pipe = _SensorPipeline(compass, use_nn=True)
        pl_leg = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))
        pl_r1 = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal", bio_symmetric_excess_risk=True))
        with build_scenario("warehouse_forklift_cross", 871068, env_mode="real_world") as sim:
            obs = sim.observe()
            for step in range(t_div):
                sv2, rep, seq = pipe.step_sensors(obs)
                raw = ens.predict_actions(seq) if (step >= 8 and seq is not None) else None
                m4, m8 = (build_p6_arbitration_inputs(raw, var, use_recovery=use_rec) if raw else (None, None))
                if m8:
                    for ak in m8:
                        m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))
                al, _ = pl_leg.step(obs, pipe.occ, sv2, rep, pipe.vis_out, m4, m8, prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
                ar, _ = pl_r1.step(obs, pipe.occ, sv2, rep, pipe.vis_out, m4, m8, prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
                assert al == ar == nat_leg["actions_seq"][step]
                pipe.mon.record_action(al, outage_active=(not rep.camera_healthy))
                pipe.prev_action = al
                obs = sim.step(al)
            sv2, rep, seq = pipe.step_sensors(obs)
            pb_st = pb.saveState(physicsClientId=sim.client)
            s_snap = sim.snapshot_state()
            saved_pipe = deepcopy(pipe)
            saved_pl_r1 = deepcopy(pl_r1)
            pl_sensor = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
            a_leg = nat_leg["actions_seq"][t_div]
            a_r1 = nat_r1["actions_seq"][t_div]
            prefix = nat_leg["actions_seq"][:t_div]
            try:
                pb.restoreState(pb_st, physicsClientId=sim.client)
                sim.restore_state(s_snap)
                v_r1 = _rollout_remaining(
                    sim, deepcopy(saved_pipe), deepcopy(saved_pl_r1), "warehouse_forklift_cross",
                    t_div, 120, prefix, ensemble=ens, variant=var, use_recovery=use_rec,
                    forced_prefix=None, expected_init_obs=obs,
                )
                restoration_exact = (
                    bool(v_r1["init_obs_match"])
                    and v_r1["actions_seq"] == nat_r1["actions_seq"]
                    and abs(v_r1["x_m"] - nat_r1["x_m"]) < 1e-9
                    and v_r1["body_collisions"] == nat_r1["body_collisions"]
                )
                pb.restoreState(pb_st, physicsClientId=sim.client)
                sim.restore_state(s_snap)
                c_leg = _rollout_remaining(
                    sim, deepcopy(saved_pipe), deepcopy(pl_sensor), "warehouse_forklift_cross",
                    t_div, 120, prefix, forced_prefix=[a_leg] * 6, force_replan_after_forced=True, expected_init_obs=obs,
                )
                pb.restoreState(pb_st, physicsClientId=sim.client)
                sim.restore_state(s_snap)
                c_r1 = _rollout_remaining(
                    sim, deepcopy(saved_pipe), deepcopy(pl_sensor), "warehouse_forklift_cross",
                    t_div, 120, prefix, forced_prefix=[a_r1] * 6, force_replan_after_forced=True, expected_init_obs=obs,
                )
                iv_871068 = {
                    "disagree_tick": t_div,
                    "restoration_exact": restoration_exact,
                    "legacy_action": a_leg,
                    "r1_action": a_r1,
                    "common_continuation_legacy": {"col": c_leg["body_collisions"], "goal": bool(c_leg["collision_free_goal_completion"]), "x_m": round(c_leg["x_m"], 4)},
                    "common_continuation_r1": {"col": c_r1["body_collisions"], "goal": bool(c_r1["collision_free_goal_completion"]), "x_m": round(c_r1["x_m"], 4)},
                    "native_legacy": {"col": nat_leg["body_collisions"], "goal": bool(nat_leg["collision_free_goal_completion"]), "x_m": round(nat_leg["x_m"], 4)},
                    "native_r1": {"col": nat_r1["body_collisions"], "goal": bool(nat_r1["collision_free_goal_completion"]), "x_m": round(nat_r1["x_m"], 4)},
                }
            finally:
                pb.removeState(pb_st, physicsClientId=sim.client)

    conf_eps = confirmation_manifest()["episodes"]
    conf_variants = [
        ("P710_sensor_only", "p710", {"mode": "sensor_only"}, None),
        ("P711_sensor_only", "p711", {"mode": "sensor_only"}, None),
        ("P712_repair_legacy", "p710", {"mode": "bio_terminal"}, str(REPAIR_WEIGHTS)),
        ("P712_orig_R1_sym_excess", "p710", {"mode": "bio_terminal", "bio_symmetric_excess_risk": True}, str(ORIG_WEIGHTS)),
        ("P712_repair_R1_sym_excess", "p710", {"mode": "bio_terminal", "bio_symmetric_excess_risk": True}, str(REPAIR_WEIGHTS)),
        ("P711_plus_repair_R1", "p711", {"mode": "bio_terminal", "bio_symmetric_excess_risk": True}, str(REPAIR_WEIGHTS)),
    ]
    tasks = [
        (vn, pc, cd, ws, r["scenario"], int(r["seed"]), r["backend"], int(r["max_steps"]))
        for vn, pc, cd, ws in conf_variants for r in conf_eps
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_eval_variant_episode, tasks))

    p710_by_seed = {r["seed"]: r for r in res if r["variant"] == "P710_sensor_only"}
    leg_by_seed = {r["seed"]: r for r in res if r["variant"] == "P712_repair_legacy"}
    conf_summary = {}
    for vn, *_ in conf_variants:
        vr = [r for r in res if r["variant"] == vn]
        by_sc = {}
        for sc in ("warehouse_forklift_cross", "looming_post", "lab_glass_wall"):
            sr = [r for r in vr if r["scenario"] == sc]
            by_sc[sc] = {
                "episodes": len(sr),
                "goals": sum(int(r["goal"]) for r in sr),
                "collisions": sum(int(r["body_collisions"] > 0) for r in sr),
                "stalls": sum(int(r["stalls"]) for r in sr),
                "mean_x_m": round(float(np.mean([r["x_m"] for r in sr])), 4),
            }
        by_sc["all_36_paired_vs_p710"] = {
            "gains": sum(r["goal"] and not p710_by_seed[r["seed"]]["goal"] for r in vr),
            "losses": sum(not r["goal"] and p710_by_seed[r["seed"]]["goal"] for r in vr),
            "ties": sum(r["goal"] == p710_by_seed[r["seed"]]["goal"] for r in vr),
        }
        by_sc["all_36_paired_vs_legacy_repair"] = {
            "gains": sum(r["goal"] and not leg_by_seed[r["seed"]]["goal"] for r in vr),
            "losses": sum(not r["goal"] and leg_by_seed[r["seed"]]["goal"] for r in vr),
            "ties": sum(r["goal"] == leg_by_seed[r["seed"]]["goal"] for r in vr),
        }
        conf_summary[vn] = by_sc

    out = {
        "selected_repair": "bio_symmetric_excess_risk=True (soft_risk_pen = bio_risk_weight * max(0.0, r4 - 0.50))",
        "seed_871068_restored_intervention": iv_871068,
        "dev_confirm_summary": conf_summary,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "phase_b_repair_verification.json", out)
    return out


def run_single_worker_timing(out_dir: Path) -> dict:
    """Measure single-worker 20 Hz control latency (50 ms budget) across P7.10, P7.11, and P7.12+R1."""
    from time import perf_counter_ns
    assets, compass, arr = load_replay_assets(REPAIR_WEIGHTS)
    ens, var, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
    configs = [
        ("P710_sensor_only", "p710", LatticePlannerConfig(mode="sensor_only"), False),
        ("P711_motion_confirmed", "p711", LatticePlannerConfig(mode="sensor_only"), False),
        ("P712_repair_R1", "p710", LatticePlannerConfig(mode="bio_terminal", bio_symmetric_excess_risk=True), True),
    ]
    bench_eps = [
        ("warehouse_forklift_cross", 871068, "real_world", 120),
        ("warehouse_forklift_cross", 872000, "real_world", 120),
        ("looming_post", 872012, "rover_sim", 64),
    ]
    report = {}
    for name, p_cls, cfg, use_nn in configs:
        lat_ms = []
        overruns = 0
        for sc, sd, bk, steps in bench_eps:
            pipe = _SensorPipeline(compass, use_nn=use_nn)
            pl = _make_planner(p_cls, cfg)
            ctx = build_scenario(sc, sd, env_mode=bk)
            with ctx as sim:
                obs = sim.observe()
                for step in range(steps):
                    t_start = perf_counter_ns()
                    sv2, rep, seq = pipe.step_sensors(obs)
                    m4 = m8 = None
                    if use_nn and step >= 8 and seq is not None:
                        raw = ens.predict_actions(seq)
                        m4, m8 = build_p6_arbitration_inputs(raw, var, use_recovery=use_rec)
                        for ak in m8:
                            m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))
                    act, _ = pl.step(obs, pipe.occ, sv2, rep, pipe.vis_out, m4, m8, prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
                    elapsed_ms = (perf_counter_ns() - t_start) / 1e6
                    lat_ms.append(elapsed_ms)
                    if elapsed_ms > 50.0:
                        overruns += 1
                    pipe.mon.record_action(act, outage_active=(not rep.camera_healthy))
                    pipe.prev_action = act
                    obs = sim.step(act)
        arr_ms = np.asarray(lat_ms, dtype=np.float64)
        report[name] = {
            "total_ticks": int(arr_ms.size),
            "budget_ms": 50.0,
            "missed_deadlines": int(overruns),
            "p50_ms": round(float(np.percentile(arr_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(arr_ms, 95)), 3),
            "p99_ms": round(float(np.percentile(arr_ms, 99)), 3),
            "max_ms": round(float(np.max(arr_ms)), 3),
        }
    write_json(out_dir / "phase_b_operational_timing.json", report)
    return report


def write_phase_ab_ledger(out_dir: Path) -> dict:
    """Assemble machine-readable Phase A & Phase B decision ledger with artifact SHA-256 hashes."""
    dev_audit = json.loads((out_dir / "dev_v2_audit.json").read_text(encoding="utf-8"))
    causal = json.loads((out_dir / "causal_and_stage3_audit.json").read_text(encoding="utf-8"))
    pb_audit = json.loads((out_dir / "phase_b_planner_audit.json").read_text(encoding="utf-8"))
    pb_screen = json.loads((out_dir / "phase_b_repair_screening.json").read_text(encoding="utf-8"))
    pb_ver = json.loads((out_dir / "phase_b_repair_verification.json").read_text(encoding="utf-8"))
    pb_tim = json.loads((out_dir / "phase_b_operational_timing.json").read_text(encoding="utf-8"))

    hashes = {}
    for rel in (
        "VIGIL_NEURO_FINAL/real_world_env.py",
        "VIGIL_NEURO_FINAL/motion_lattice_planner.py",
        "VIGIL_NEURO_FINAL/p712_diagnosis_collect.py",
        "VIGIL_NEURO_FINAL/p712_diagnosis_causal.py",
        "VIGIL_NEURO_FINAL/p712_phase_b_planner_audit.py",
        "VIGIL_NEURO_FINAL/p712_repair.py",
        "VIGIL_NEURO_FINAL/test_p712_diagnosis.py",
        "runs/p712-learning-gate/train_run/p712_weights.npz",
        "runs/p712-transfer-diagnosis/repair_train/p712_weights.npz",
        "runs/p712-transfer-diagnosis/dev_v2.npz",
        "runs/p712-transfer-diagnosis/train_repair_v2.npz",
        "runs/p712-transfer-diagnosis/dev_confirm.npz",
    ):
        p = REPO_ROOT / rel
        if p.exists():
            hashes[rel] = sha256_file(p)

    rv_cnt = causal["restoration_verified_count"]
    dis_cnt = causal["disagreement_count"]
    ledger = {
        "promotion_decision": (
            "REJECT both frozen P7.12 checkpoints for operational promotion; retain P7.10 "
            "sensor_only and P7.11 MotionConfirmedPlanner as references; keep sealed final seeds 871072..871095 untouched."
        ),
        "authorized_phases_completed": [
            "Phase A (Experimental Integrity)",
            "Phase B (Planner Integration Before Retraining)",
        ],
        "selected_next_experiment": (
            "Phase C: Maneuver-conditioned supervised prediction R_theta(b_t, tau, H) "
            "with fixed 24x24 representation first."
        ),
        "phase_a_integrity": {
            "restoration_verified": f"{rv_cnt}/{dis_cnt}",
            "root_causes_fixed": [
                "RealWorldEnv.observe() whisker RNG side effect cached per (tick, raw_left, raw_right) and snapshot/restore extended to rng_state, motor, whisker_cache",
                "_rollout_remaining force_replan_after_forced fixed from nonexistent _plan=() to planner.plan=[]",
            ],
            "dev_v2_by_scenario": dev_audit["by_scenario"],
            "q2_q3_verified_disagreements": causal["q2_q3_disagreement_summary"],
        },
        "phase_b_planner_integration": {
            "factorial_dev_v2_summary": pb_audit["dev_v2_factorial_summary"],
            "repair_screening_dev_v2_and_871068": pb_screen["summary"],
            "selected_repair": pb_ver["selected_repair"],
            "seed_871068_restored_intervention": pb_ver["seed_871068_restored_intervention"],
            "dev_confirm_36ep_comparison": pb_ver["dev_confirm_summary"],
            "single_worker_timing_20hz": pb_tim,
        },
        "artifact_sha256": hashes,
    }
    write_json(out_dir / "decision_ledger.json", ledger)
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/p712-transfer-diagnosis")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--smoke", action="store_true", help="Only trace seed 871068.")
    parser.add_argument("--screen-repairs", action="store_true", help="Screen Phase B repair options on dev_v2 + 871068.")
    parser.add_argument("--verify-repair", action="store_true", help="Verify selected R1 repair via restoration + dev_confirm.")
    parser.add_argument("--timing", action="store_true", help="Measure single-worker 20 Hz operational latency.")
    parser.add_argument("--write-ledger", action="store_true", help="Write consolidated Phase A/B decision_ledger.json.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        tr = trace_decision_detail("warehouse_forklift_cross", 871068, "real_world", 120, ORIG_WEIGHTS, [26])
        write_json(args.out_dir / "phase_b_smoke_871068.json", tr)
        print(json.dumps({
            "first_disagree_tick": tr["first_disagree_tick"],
            "native_sensor": tr["native_sensor_only"],
            "native_bio": tr["native_bio_terminal"],
            "top_geom_1": tr["decisions"][0]["top_candidates_geom"][0] if tr["decisions"] else None,
            "top_bio_1": tr["decisions"][0]["top_candidates_bio"][0] if tr["decisions"] else None,
        }, indent=2))
        return
    if args.screen_repairs:
        rep = run_repair_screening(args.out_dir, workers=args.workers)
        print(json.dumps(rep, indent=2))
        return
    if args.verify_repair:
        rep = run_selected_repair_verification(args.out_dir, workers=args.workers)
        print(json.dumps(rep, indent=2))
        return
    if args.timing:
        rep = run_single_worker_timing(args.out_dir)
        print(json.dumps(rep, indent=2))
        return
    if args.write_ledger:
        rep = write_phase_ab_ledger(args.out_dir)
        print(json.dumps({"out": str(args.out_dir / "decision_ledger.json"), "artifact_sha256": rep["artifact_sha256"]}, indent=2))
        return
    rep = run_phase_b_audit(args.out_dir, workers=args.workers)
    print(json.dumps({"out": str(args.out_dir / "phase_b_planner_audit.json"), "summary": rep["dev_v2_factorial_summary"], "elapsed_s": rep["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
