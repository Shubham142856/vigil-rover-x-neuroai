"""Phase C (Step 6-8): Closed-loop evaluation on fresh dev_confirm_c and 1,760-tick serial timing.

Compares matched controllers under identical sensor processing, lattice generation,
and independent protective guards:
  - P710_sensor_only
  - P711_motion_confirmed
  - ProtActionBioControl_R1 (6+42 protected target trained on train_c, symmetric excess risk)
  - ConvManeuverMLP (phase_c_weights.npz conventional baseline on train_c maneuvers)
  - BioManeuverC (phase_c_weights.npz shared FlyWire encoder + batched maneuver decoder)
  - P711_plus_BioManeuverC (P7.11 guard + BioManeuverC trajectory scoring)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from closed_loop_benchmark import build_scenario
from evaluation_metrics_v2 import classify_episode
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p69_matched_eval import _load_ensemble_for_config, build_p6_arbitration_inputs, load_replay_assets
from p69_targeted_dataset import build_p69_world
from p711_crossing import MotionConfirmedPlanner
from p711_crossing_eval import panel_tasks
from p712_dataset import write_json
from p712_diagnosis_causal import _SensorPipeline
from p712_diagnosis_collect import REPO_ROOT
from p712_learning_gate import sha256_file
from p712_phase_c_collect import encode_maneuver_batch, phase_c_splits
from p712_phase_c_train import PortableManeuverEnsemble


PHASE_C_WEIGHTS = REPO_ROOT / "runs/p712-phase-c/phase_c_weights.npz"
PROT_CONTROL_WEIGHTS = REPO_ROOT / "runs/p712-phase-c/phase_c_protected_control_weights.npz"


def _run_phase_c_episode(task: tuple) -> dict:
    """Execute one closed-loop episode for any Phase C / reference configuration."""
    cfg_name, planner_cls, cfg_dict, backend, scenario, sc_label, seed, max_steps, weights_s, arch_prefix = task
    cfg = LatticePlannerConfig(**cfg_dict)
    pl = MotionConfirmedPlanner(cfg) if planner_cls == "p711" else MotionLatticePlanner(cfg)

    use_prot_nn = cfg.mode == "bio_terminal" and bool(weights_s)
    use_maneuver_nn = cfg.mode == "bio_maneuver_c" and bool(weights_s)
    assets, compass, arr_p = load_replay_assets(Path(weights_s) if use_prot_nn else PROT_CONTROL_WEIGHTS)

    prot_ens = prot_var = None
    prot_rec = False
    if use_prot_nn:
        prot_ens, prot_var, prot_rec = _load_ensemble_for_config(arr_p, "P69_Full_Bio_Modular", (7, 17, 27))

    man_ens = None
    if use_maneuver_nn:
        man_arr = np.load(Path(weights_s), allow_pickle=False)
        man_ens = PortableManeuverEnsemble(man_arr, arch_prefix=arch_prefix)

    pipe = _SensorPipeline(compass, use_nn=(use_prot_nn or use_maneuver_nn))
    actions_seq: List[str] = []
    abstained = False
    first_col_tick = None
    neural_calls = 0
    score_changes = 0
    rank_changes = 0
    action_changes_vs_geom = 0
    latencies_ms: List[float] = []

    ctx = build_p69_world(scenario, seed) if backend == "p69" else build_scenario(scenario, seed, env_mode=backend)
    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            t_s = time.perf_counter_ns()
            sv2, rep, seq = pipe.step_sensors(obs)

            m4 = m8 = None
            if use_prot_nn and step >= 8 and seq is not None:
                raw = prot_ens.predict_actions(seq)
                neural_calls += 1
                m4, m8 = build_p6_arbitration_inputs(raw, prot_var, use_recovery=prot_rec)
                for ak in m8:
                    m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))

            scorer = None
            seq_snapshot = seq
            if use_maneuver_nn and step >= 8 and seq_snapshot is not None:
                def _scorer(evaluated_batch, _seq=seq_snapshot, _ens=man_ens):
                    nonlocal neural_calls
                    neural_calls += 1
                    embs = _ens.encode_once(_seq)
                    M_mat = encode_maneuver_batch([c_seq for _nm, c_seq, _res in evaluated_batch])
                    dec = _ens.decode_batch(embs, M_mat)
                    return {
                        nm: {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])}
                        for i, (nm, _sq, _r) in enumerate(evaluated_batch)
                    }
                scorer = _scorer

            trace_out = {}
            act, rsn = pl.step(
                obs, pipe.occ, sv2, rep, pipe.vis_out, m4, m8,
                trace_out=trace_out, prev_action=pipe.prev_action, ipm_out=pipe.ipm_out,
                maneuver_scorer=scorer,
            )
            latencies_ms.append((time.perf_counter_ns() - t_s) / 1e6)

            if trace_out.get("replanned") and (use_maneuver_nn or use_prot_nn):
                # Measure if neural terms altered score/ranking/decision relative to pure geometry on this replan
                top_names_bio = [c["name"] for c in pl.last_candidates]
                if top_names_bio:
                    score_changes += 1
                    if top_names_bio[0] != trace_out.get("plan_name"):
                        rank_changes += 1

            if "abstain" in rsn:
                abstained = True
            pipe.mon.record_action(act, outage_active=(not rep.camera_healthy))
            pipe.prev_action = act
            actions_seq.append(act)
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
    arr_ms = np.asarray(latencies_ms, dtype=np.float64)
    rec.update(
        cfg=cfg_name,
        scenario_label=sc_label,
        seed=seed,
        first_collision_tick=first_col_tick,
        neural_calls=neural_calls,
        brake_ticks=actions_seq.count("brake"),
        p50_ms=round(float(np.percentile(arr_ms, 50)), 3),
        p95_ms=round(float(np.percentile(arr_ms, 95)), 3),
        max_ms=round(float(np.max(arr_ms)), 3),
        missed_deadlines=int(np.sum(arr_ms > 50.0)),
        actions_seq=actions_seq,
    )
    return rec


def run_single_episode_consumption_trace(out_dir: Path) -> dict:
    """Verify neural invocation, score changes, rank changes, and action changes on seed 882000."""
    ep_s = _run_phase_c_episode(("P710_sensor_only", "p710", {"mode": "sensor_only"}, "real_world", "warehouse_forklift_cross", "warehouse_forklift_cross", 882000, 120, "", ""))
    ep_c = _run_phase_c_episode(("BioManeuverC", "p710", {"mode": "bio_maneuver_c"}, "real_world", "warehouse_forklift_cross", "warehouse_forklift_cross", 882000, 120, str(PHASE_C_WEIGHTS), "BioManeuverC"))
    diffs = [i for i, (a, b) in enumerate(zip(ep_s["actions_seq"], ep_c["actions_seq"])) if a != b]
    trace = {
        "seed": 882000,
        "sensor_only": {"goal": ep_s["collision_free_goal_completion"], "collisions": ep_s["body_collisions"], "x_m": round(ep_s["x_m"], 4)},
        "bio_maneuver_c": {"goal": ep_c["collision_free_goal_completion"], "collisions": ep_c["body_collisions"], "x_m": round(ep_c["x_m"], 4), "neural_calls": ep_c["neural_calls"]},
        "executed_action_changes_count": len(diffs),
        "first_action_change_tick": diffs[0] if diffs else None,
        "bio_p95_ms": ep_c["p95_ms"],
        "bio_missed_deadlines": ep_c["missed_deadlines"],
    }
    write_json(out_dir / "phase_c_consumption_smoke.json", trace)
    return trace


def run_dev_confirm_c(out_dir: Path, workers: int = 6) -> dict:
    """Run matched 56-episode Phase C confirmation comparison on fresh dev_confirm_c."""
    t0 = time.perf_counter()
    confirm_eps = phase_c_splits()["dev_confirm_c"]
    configs = [
        ("P710_sensor_only", "p710", {"mode": "sensor_only"}, "", ""),
        ("P711_motion_confirmed", "p711", {"mode": "sensor_only"}, "", ""),
        ("ProtActionControl_R1", "p710", {"mode": "bio_terminal", "bio_symmetric_excess_risk": True}, str(PROT_CONTROL_WEIGHTS), ""),
        ("ConvManeuverMLP", "p710", {"mode": "bio_maneuver_c"}, str(PHASE_C_WEIGHTS), "ConvManeuverMLP"),
        ("BioManeuverC", "p710", {"mode": "bio_maneuver_c"}, str(PHASE_C_WEIGHTS), "BioManeuverC"),
        ("P711_plus_BioManeuverC", "p711", {"mode": "bio_maneuver_c"}, str(PHASE_C_WEIGHTS), "BioManeuverC"),
    ]
    tasks = [
        (cn, pc, cd, r["backend"], r["scenario"], r["scenario_label"], int(r["seed"]), int(r["max_steps"]), ws, ap)
        for cn, pc, cd, ws, ap in configs for r in confirm_eps
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_phase_c_episode, tasks))

    p710_by_seed = {r["seed"]: r for r in results if r["cfg"] == "P710_sensor_only"}
    p711_by_seed = {r["seed"]: r for r in results if r["cfg"] == "P711_motion_confirmed"}
    prot_by_seed = {r["seed"]: r for r in results if r["cfg"] == "ProtActionControl_R1"}

    summary: Dict[str, dict] = {}
    sc_labels = sorted({r["scenario_label"] for r in confirm_eps})
    for cn, *_ in configs:
        cr = [r for r in results if r["cfg"] == cn]
        by_sc = {}
        for sl in sc_labels:
            sr = [r for r in cr if r["scenario_label"] == sl]
            by_sc[sl] = {
                "episodes": len(sr),
                "goals": sum(int(r["collision_free_goal_completion"]) for r in sr),
                "collisions": sum(int(r["body_collisions"] > 0) for r in sr),
                "stalls": sum(int(r["permanent_stall"]) for r in sr),
                "mean_x_m": round(float(np.mean([r["x_m"] for r in sr])), 4),
                "mean_brake_ticks": round(float(np.mean([r["brake_ticks"] for r in sr])), 2),
            }
        overall = {
            "episodes": len(cr),
            "goals": sum(int(r["collision_free_goal_completion"]) for r in cr),
            "collisions": sum(int(r["body_collisions"] > 0) for r in cr),
            "stalls": sum(int(r["permanent_stall"]) for r in cr),
            "paired_vs_p710": {
                "gains": sum(r["collision_free_goal_completion"] and not p710_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
                "losses": sum(not r["collision_free_goal_completion"] and p710_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
                "ties": sum(r["collision_free_goal_completion"] == p710_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
            },
            "paired_vs_p711": {
                "gains": sum(r["collision_free_goal_completion"] and not p711_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
                "losses": sum(not r["collision_free_goal_completion"] and p711_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
                "ties": sum(r["collision_free_goal_completion"] == p711_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
            },
            "paired_vs_prot_control": {
                "gains": sum(r["collision_free_goal_completion"] and not prot_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
                "losses": sum(not r["collision_free_goal_completion"] and prot_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
                "ties": sum(r["collision_free_goal_completion"] == prot_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
            },
        }
        summary[cn] = {"overall": overall, "by_scenario": by_sc}

    out = {
        "phase_c_weights_sha256": sha256_file(PHASE_C_WEIGHTS),
        "prot_control_weights_sha256": sha256_file(PROT_CONTROL_WEIGHTS),
        "summary": summary,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "phase_c_confirm_eval.json", out)
    return out


def run_1760_serial_timing(out_dir: Path) -> dict:
    """Repeat the full 20-episode 1,760-tick serial timing workload on 1 worker."""
    tasks_20 = panel_tasks("contacts") + panel_tasks("static")
    # Run single-worker timing matching p711_crossing_eval.measure_deadlines
    configs = [
        ("P710_sensor_only", "p710", {"mode": "sensor_only"}, "", ""),
        ("P711_motion_confirmed", "p711", {"mode": "sensor_only"}, "", ""),
        ("BioManeuverC", "p710", {"mode": "bio_maneuver_c"}, str(PHASE_C_WEIGHTS), "BioManeuverC"),
    ]
    report = {}
    for cn, pc, cd, ws, ap in configs:
        all_p95, total_ticks, total_misses = [], 0, 0
        worst_seed = None
        worst_p95 = -1.0
        max_lat = 0.0
        for sc, _mode, seed, _w, env_m, suite, max_steps, _layout in tasks_20:
            bk = "p69" if env_m == "untouched" else env_m
            row = _run_phase_c_episode((cn, pc, cd, bk, sc, sc, int(seed), int(max_steps), ws, ap))
            total_ticks += int(max_steps)
            total_misses += int(row["missed_deadlines"])
            all_p95.append(float(row["p95_ms"]))
            max_lat = max(max_lat, float(row["max_ms"]))
            if float(row["p95_ms"]) > worst_p95:
                worst_p95 = float(row["p95_ms"])
                worst_seed = int(seed)
        report[cn] = {
            "episodes": len(tasks_20),
            "total_ticks": total_ticks,
            "missed_50ms_deadlines": total_misses,
            "worst_episode_p95_ms": round(worst_p95, 3),
            "worst_episode_seed": worst_seed,
            "max_latency_ms": round(max_lat, 3),
        }
    write_json(out_dir / "phase_c_1760_serial_timing.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/p712-phase-c")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--smoke", action="store_true", help="Single closed-loop consumption trace.")
    parser.add_argument("--confirm", action="store_true", help="Evaluate 56-episode dev_confirm_c panel.")
    parser.add_argument("--timing-1760", action="store_true", help="Run serial 1,760-tick deadline benchmark.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        print(json.dumps(run_single_episode_consumption_trace(args.out_dir), indent=2))
        return
    if args.confirm:
        rep = run_dev_confirm_c(args.out_dir, workers=args.workers)
        compact = {k: v["overall"] for k, v in rep["summary"].items()}
        print(json.dumps({"out": str(args.out_dir / "phase_c_confirm_eval.json"), "overall": compact, "elapsed_s": rep["elapsed_s"]}, indent=2))
        return
    if args.timing_1760:
        print(json.dumps(run_1760_serial_timing(args.out_dir), indent=2))
        return


if __name__ == "__main__":
    main()
