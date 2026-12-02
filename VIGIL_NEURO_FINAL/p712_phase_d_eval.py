"""Phase D (Task 5 & Task 6): Matched closed-loop evaluation on fresh dev_confirm_d
(64 episodes across 9 scenarios) and full 1,760-tick serial deadline timing.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np

from closed_loop_benchmark import build_scenario
from evaluation_metrics_v2 import classify_episode
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p69_matched_eval import load_replay_assets
from p69_targeted_dataset import build_p69_world
from p711_crossing import MotionConfirmedPlanner
from p711_crossing_eval import panel_tasks
from p712_dataset import write_json
from p712_diagnosis_causal import _SensorPipeline
from p712_diagnosis_collect import REPO_ROOT
from p712_learning_gate import sha256_file
from p712_phase_c_collect import encode_maneuver_batch
from p712_phase_c_eval import PHASE_C_WEIGHTS, PROT_CONTROL_WEIGHTS
from p712_phase_c_train import PortableManeuverEnsemble
from p712_phase_d_belief import DYN_TRACK_DIM, SPATIAL_BIO_DIM, ProbabilisticDynamicTracker, dev_confirm_d_manifest


PHASE_D_DIR = REPO_ROOT / "runs/p712-phase-d"


def _run_phase_d_episode(task: tuple) -> dict:
    """Execute one closed-loop episode for any A/B/C/D representation or reference."""
    cfg_name, planner_cls, mode, cond, backend, scenario, sc_label, seed, max_steps, weights_s, arch_prefix = task
    pl = MotionConfirmedPlanner(LatticePlannerConfig(mode=mode)) if planner_cls == "p711" else MotionLatticePlanner(LatticePlannerConfig(mode=mode))

    use_nn = (mode == "bio_maneuver_c") and bool(weights_s)
    man_ens = PortableManeuverEnsemble(np.load(Path(weights_s), allow_pickle=False), arch_prefix=arch_prefix) if use_nn else None
    _, compass, _ = load_replay_assets(PROT_CONTROL_WEIGHTS)

    pipe = _SensorPipeline(compass, use_nn=use_nn)
    trk = ProbabilisticDynamicTracker() if cond in ("C", "D") else None
    hist_sp: List[np.ndarray] = []
    hist_tk: List[np.ndarray] = []

    actions_seq: List[str] = []
    abstained = False
    first_col_tick = None
    neural_calls = 0
    latencies_ms: List[float] = []
    prev_t = 0.0

    ctx = build_p69_world(scenario, seed) if backend == "p69" else build_scenario(scenario, seed, env_mode=backend)
    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            t_s = time.perf_counter_ns()
            dt = max(0.05, obs["time_s"] - prev_t)
            prev_t = obs["time_s"]
            sv2, rep, seq24 = pipe.step_sensors(obs)

            seq_in = None
            if use_nn and seq24 is not None:
                if cond in ("B", "D"):
                    sp13 = np.asarray(pipe.vis_out.get("spatial_bio_13", (0.0,) * SPATIAL_BIO_DIM), dtype=np.float32)
                    hist_sp.append(sp13)
                    seq_sp = np.zeros((24, SPATIAL_BIO_DIM), dtype=np.float32)
                    rec_sp = hist_sp[-24:]
                    seq_sp[-len(rec_sp):] = np.stack(rec_sp)
                if cond in ("C", "D"):
                    tk16 = trk.step(obs, pipe.occ, rep, dt)
                    hist_tk.append(tk16)
                    seq_tk = np.zeros((24, DYN_TRACK_DIM), dtype=np.float32)
                    rec_tk = hist_tk[-24:]
                    seq_tk[-len(rec_tk):] = np.stack(rec_tk)

                if step >= 8:
                    if cond == "A":
                        seq_in = seq24
                    elif cond == "B":
                        seq_in = np.concatenate([seq24, seq_sp], axis=-1)
                    elif cond == "C":
                        seq_in = np.concatenate([seq24, seq_tk], axis=-1)
                    else:
                        seq_in = np.concatenate([seq24, seq_sp, seq_tk], axis=-1)

            scorer = None
            if use_nn and seq_in is not None:
                def _scorer(evaluated_batch, _s=seq_in, _e=man_ens):
                    nonlocal neural_calls
                    neural_calls += 1
                    embs = _e.encode_once(_s)
                    M_mat = encode_maneuver_batch([c_seq for _nm, c_seq, _res in evaluated_batch])
                    dec = _e.decode_batch(embs, M_mat)
                    return {
                        nm: {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])}
                        for i, (nm, _sq, _r) in enumerate(evaluated_batch)
                    }
                scorer = _scorer

            act, rsn = pl.step(
                obs, pipe.occ, sv2, rep, pipe.vis_out, None, None,
                prev_action=pipe.prev_action, ipm_out=pipe.ipm_out, maneuver_scorer=scorer,
            )
            latencies_ms.append((time.perf_counter_ns() - t_s) / 1e6)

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


def run_dev_confirm_d(out_dir: Path, workers: int = 6) -> dict:
    """Run fresh 64-episode confirmation panel across all A/B/C/D models and P7.10/P7.11 references."""
    t0 = time.perf_counter()
    rows = dev_confirm_d_manifest()
    configs = [
        ("P710_sensor_only", "p710", "sensor_only", "A", "", ""),
        ("P711_motion_confirmed", "p711", "sensor_only", "A", "", ""),
        ("Cond_A_Bio_24", "p710", "bio_maneuver_c", "A", str(PHASE_C_WEIGHTS), "BioManeuverC"),
        ("Cond_B_Bio_37", "p710", "bio_maneuver_c", "B", str(PHASE_D_DIR / "weights_cond_B.npz"), "BioManeuverC"),
        ("Cond_C_Bio_40", "p710", "bio_maneuver_c", "C", str(PHASE_D_DIR / "weights_cond_C.npz"), "BioManeuverC"),
        ("Cond_D_Bio_53", "p710", "bio_maneuver_c", "D", str(PHASE_D_DIR / "weights_cond_D.npz"), "BioManeuverC"),
        ("Cond_D_Conv_53", "p710", "bio_maneuver_c", "D", str(PHASE_D_DIR / "weights_cond_D.npz"), "ConvManeuverMLP"),
        ("P711_plus_Cond_C_Bio", "p711", "bio_maneuver_c", "C", str(PHASE_D_DIR / "weights_cond_C.npz"), "BioManeuverC"),
        ("P711_plus_Cond_D_Bio", "p711", "bio_maneuver_c", "D", str(PHASE_D_DIR / "weights_cond_D.npz"), "BioManeuverC"),
    ]
    tasks = [
        (cn, pc, md, cd, r["backend"], r["scenario"], r["scenario_label"], int(r["seed"]), int(r["max_steps"]), ws, ap)
        for cn, pc, md, cd, ws, ap in configs for r in rows
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_phase_d_episode, tasks))

    p710_by_seed = {r["seed"]: r for r in results if r["cfg"] == "P710_sensor_only"}
    p711_by_seed = {r["seed"]: r for r in results if r["cfg"] == "P711_motion_confirmed"}
    a_by_seed = {r["seed"]: r for r in results if r["cfg"] == "Cond_A_Bio_24"}
    sc_labels = sorted({r["scenario_label"] for r in rows})

    summary: Dict[str, dict] = {}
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
            "paired_vs_cond_a_24": {
                "gains": sum(r["collision_free_goal_completion"] and not a_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
                "losses": sum(not r["collision_free_goal_completion"] and a_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
                "ties": sum(r["collision_free_goal_completion"] == a_by_seed[r["seed"]]["collision_free_goal_completion"] for r in cr),
            },
            "mean_action_changes_vs_p710": round(float(np.mean([
                sum(a != b for a, b in zip(r["actions_seq"], p710_by_seed[r["seed"]]["actions_seq"]))
                for r in cr
            ])), 2),
        }
        summary[cn] = {"overall": overall, "by_scenario": by_sc}

    out = {"summary": summary, "elapsed_s": round(time.perf_counter() - t0, 3)}
    write_json(out_dir / "phase_d_confirm_eval.json", out)
    return out


def run_1760_serial_timing_d(out_dir: Path) -> dict:
    """Measure Cond_D_Bio_53 and P711_plus_Cond_D_Bio on exact 1,760-tick serial timing."""
    tasks_20 = panel_tasks("contacts") + panel_tasks("static")
    configs = [
        ("Cond_C_Bio_40", "p710", "bio_maneuver_c", "C", str(PHASE_D_DIR / "weights_cond_C.npz"), "BioManeuverC"),
        ("P711_plus_Cond_C_Bio", "p711", "bio_maneuver_c", "C", str(PHASE_D_DIR / "weights_cond_C.npz"), "BioManeuverC"),
        ("Cond_D_Bio_53", "p710", "bio_maneuver_c", "D", str(PHASE_D_DIR / "weights_cond_D.npz"), "BioManeuverC"),
        ("P711_plus_Cond_D_Bio", "p711", "bio_maneuver_c", "D", str(PHASE_D_DIR / "weights_cond_D.npz"), "BioManeuverC"),
    ]
    report = {}
    for cn, pc, md, cd, ws, ap in configs:
        all_p95, total_ticks, total_misses = [], 0, 0
        worst_seed = None
        worst_p95 = -1.0
        max_lat = 0.0
        for sc, _mode, seed, _w, env_m, _suite, max_steps, _layout in tasks_20:
            bk = "p69" if env_m == "untouched" else env_m
            row = _run_phase_d_episode((cn, pc, md, cd, bk, sc, sc, int(seed), int(max_steps), ws, ap))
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
    write_json(out_dir / "phase_d_1760_serial_timing.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PHASE_D_DIR)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--timing-1760", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.confirm:
        rep = run_dev_confirm_d(args.out_dir, workers=args.workers)
        print(json.dumps({
            "out": str(args.out_dir / "phase_d_confirm_eval.json"),
            "overall": {k: v["overall"] for k, v in rep["summary"].items()},
            "elapsed_s": rep["elapsed_s"],
        }, indent=2))
    if args.timing_1760:
        print(json.dumps(run_1760_serial_timing_d(args.out_dir), indent=2))


if __name__ == "__main__":
    main()
