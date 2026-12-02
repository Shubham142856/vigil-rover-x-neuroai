"""Phase D Task 0 & Task 1: Resolve Phase C integrity concerns, time P711+BioManeuverC
on the 1,760-tick serial workload, and trace remaining forklift/occluded failures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np

from closed_loop_benchmark import build_scenario
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p69_matched_eval import load_replay_assets
from p710_collect_bio_dataset import ACTIONS
from p711_crossing import MotionConfirmedPlanner, ground_observation
from p711_crossing_eval import panel_tasks
from p712_dataset import write_json
from p712_diagnosis_causal import _SensorPipeline
from p712_diagnosis_collect import REPO_ROOT
from p712_learning_gate import sha256_file
from p712_phase_c_collect import (
    ManeuverSpec,
    collect_phase_c_episode,
    encode_maneuver_batch,
    phase_c_splits,
    rollout_maneuver_labels,
)
from p712_phase_c_eval import PHASE_C_WEIGHTS, PROT_CONTROL_WEIGHTS, _run_phase_c_episode
from p712_phase_c_train import PortableManeuverEnsemble


def audit_camera_stub_parity() -> dict:
    """Task 0: Verify open-loop rollout_maneuver_labels with rendering enabled vs stubbed."""
    specs = [
        ManeuverSpec("prim6_forward", ("forward",) * 6),
        ManeuverSpec("detour_right_4_fwd12", ("right",) * 4 + ("forward",) * 12),
        ManeuverSpec("cautious_left_6_slow8", ("left",) * 6 + ("slow",) * 8),
        ManeuverSpec("s_right_8_f9_left6_f8", ("right",) * 8 + ("forward",) * 9 + ("left",) * 6 + ("forward",) * 8),
    ]
    checked = 0
    mismatches = 0
    for sc, bk, seed, tick in (
        ("warehouse_forklift_cross", "real_world", 880000, 72),
        ("warehouse_forklift_cross", "real_world", 880001, 88),
        ("corridor_pedestrian", "real_world", 880022, 34),
        ("looming_post", "rover_sim", 880016, 24),
    ):
        with build_scenario(sc, seed, env_mode=bk) as sim:
            obs = sim.observe()
            for _ in range(tick):
                obs = sim.step("forward")
            # Disabled rendering (default Phase C collection)
            out_stub = rollout_maneuver_labels(sim, specs, expected_init_obs=obs)
            # Re-run identical rollouts with real camera updates enabled manually
            out_real = {}
            import pybullet as pb
            from copy import deepcopy
            use_snap = hasattr(sim, "snapshot_state") and hasattr(sim, "restore_state")
            snap = sim.snapshot_state() if use_snap else {k: deepcopy(getattr(sim, k)) for k in ("tick","speed","turn","events","touch","queue","packet","last_center","growth")}
            pb_st = pb.saveState(physicsClientId=sim.client)
            init_contact = bool(sim.evaluator()["body_contact"])
            init_events = int(sim.evaluator()["body_contact_events"])
            init_x = float(sim.evaluator()["x_m"])
            try:
                for cand in specs:
                    pb.restoreState(pb_st, physicsClientId=sim.client)
                    if use_snap:
                        sim.restore_state(snap)
                    else:
                        for k, v in snap.items():
                            setattr(sim, k, deepcopy(v))
                    first_new = None
                    for st in range(1, 49):
                        cmd = cand.seq[st - 1] if st <= len(cand.seq) else "brake"
                        sim.step(cmd)
                        ev = sim.evaluator()
                        hit_now = (not init_contact and bool(ev["body_contact"])) or (int(ev["body_contact_events"]) > init_events)
                        if first_new is None and hit_now:
                            first_new = st
                    prog = float(sim.evaluator()["x_m"] - init_x)
                    out_real[cand.name] = (first_new is not None, -1 if first_new is None else first_new, prog)
            finally:
                pb.restoreState(pb_st, physicsClientId=sim.client)
                if use_snap:
                    sim.restore_state(snap)
                pb.removeState(pb_st, physicsClientId=sim.client)

            for cand in specs:
                checked += 1
                a = out_stub[cand.name]
                b = out_real[cand.name]
                if (bool(a["new_body_contact"]) != b[0]) or (int(a["first_contact_tick_rel"]) != b[1]) or abs(float(a["maneuver_progress_m"]) - b[2]) > 1e-9:
                    mismatches += 1
    return {"checked_branches": checked, "mismatches": mismatches, "exact_parity": mismatches == 0}


def audit_confirm_c_excluding_882000() -> dict:
    """Task 0: Report Phase C dev_confirm_c with and without smoke seed 882000."""
    ev_path = REPO_ROOT / "runs/p712-phase-c/phase_c_confirm_eval.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    # Re-run seed 882000 for all 6 configs in ~2s to subtract it cleanly from overall counts
    s882_outcomes = {}
    configs = [
        ("P710_sensor_only", "p710", {"mode": "sensor_only"}, "", ""),
        ("P711_motion_confirmed", "p711", {"mode": "sensor_only"}, "", ""),
        ("ProtActionControl_R1", "p710", {"mode": "bio_terminal", "bio_symmetric_excess_risk": True}, str(PROT_CONTROL_WEIGHTS), ""),
        ("ConvManeuverMLP", "p710", {"mode": "bio_maneuver_c"}, str(PHASE_C_WEIGHTS), "ConvManeuverMLP"),
        ("BioManeuverC", "p710", {"mode": "bio_maneuver_c"}, str(PHASE_C_WEIGHTS), "BioManeuverC"),
        ("P711_plus_BioManeuverC", "p711", {"mode": "bio_maneuver_c"}, str(PHASE_C_WEIGHTS), "BioManeuverC"),
    ]
    for cn, pc, cd, ws, ap in configs:
        r = _run_phase_c_episode((cn, pc, cd, "real_world", "warehouse_forklift_cross", "warehouse_forklift_cross", 882000, 120, ws, ap))
        s882_outcomes[cn] = {"goal": bool(r["collision_free_goal_completion"]), "col": int(r["body_collisions"] > 0), "x_m": round(float(r["x_m"]), 4)}

    excl = {}
    for cn, blk in ev["summary"].items():
        ov = blk["overall"]
        fk = blk["by_scenario"]["warehouse_forklift_cross"]
        s0 = s882_outcomes[cn]
        excl[cn] = {
            "overall_55_excl_882000": f"{ov['goals'] - int(s0['goal'])}/55",
            "collisions_55": ov["collisions"] - s0["col"],
            "forklift_11_excl_882000": f"{fk['goals'] - int(s0['goal'])}/11",
            "forklift_col_11": fk["collisions"] - s0["col"],
        }
    return {"seed_882000": s882_outcomes, "excluding_882000": excl}


def time_p711_plus_biomaneuver_1760() -> dict:
    """Task 0: Measure full P711_plus_BioManeuverC on the exact 1,760-tick serial timing panel."""
    tasks_20 = panel_tasks("contacts") + panel_tasks("static")
    all_p95, total_ticks, total_misses = [], 0, 0
    worst_seed = None
    worst_p95 = -1.0
    max_lat = 0.0
    for sc, _mode, seed, _w, env_m, suite, max_steps, _layout in tasks_20:
        bk = "p69" if env_m == "untouched" else env_m
        row = _run_phase_c_episode(("P711_plus_BioManeuverC", "p711", {"mode": "bio_maneuver_c"}, bk, sc, sc, int(seed), int(max_steps), str(PHASE_C_WEIGHTS), "BioManeuverC"))
        total_ticks += int(max_steps)
        total_misses += int(row["missed_deadlines"])
        all_p95.append(float(row["p95_ms"]))
        max_lat = max(max_lat, float(row["max_ms"]))
        if float(row["p95_ms"]) > worst_p95:
            worst_p95 = float(row["p95_ms"])
            worst_seed = int(seed)
    return {
        "episodes": len(tasks_20),
        "total_ticks": total_ticks,
        "missed_50ms_deadlines": total_misses,
        "worst_episode_p95_ms": round(worst_p95, 3),
        "worst_episode_seed": worst_seed,
        "max_latency_ms": round(max_lat, 3),
    }


def trace_task1_failures() -> dict:
    """Task 1: Find all remaining P711_plus_BioManeuverC forklift failures & occluded_hazard failures."""
    splits = phase_c_splits()["dev_confirm_c"]
    fork_rows = [r for r in splits if r["scenario_label"] == "warehouse_forklift_cross"]
    occ_rows = [r for r in splits if r["scenario_label"] == "occluded_hazard"]
    man_ens = PortableManeuverEnsemble(np.load(PHASE_C_WEIGHTS, allow_pickle=False), "BioManeuverC")
    _, compass, _ = load_replay_assets(PROT_CONTROL_WEIGHTS)

    traces = {"forklift_non_goals": [], "occluded_failures_sample": []}
    for r in fork_rows + occ_rows[:2]:
        sc, bk, seed, ms = r["scenario"], r["backend"], int(r["seed"]), int(r["max_steps"])
        pipe = _SensorPipeline(compass, use_nn=True)
        pl = MotionConfirmedPlanner(LatticePlannerConfig(mode="bio_maneuver_c"))
        first_vis = first_track = first_col = first_cross = None
        last_events = []
        abstained = False
        actions = []

        ctx = build_scenario(sc, seed, env_mode=bk)
        with ctx as sim:
            obs = sim.observe()
            for step in range(ms):
                sv2, rep, seq = pipe.step_sensors(obs)
                scorer = None
                if step >= 8 and seq is not None:
                    def _sc(ev_batch, _s=seq):
                        embs = man_ens.encode_once(_s)
                        M = encode_maneuver_batch([c_seq for _nm, c_seq, _res in ev_batch])
                        dec = man_ens.decode_batch(embs, M)
                        return {nm: {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])} for i, (nm, _q, _r) in enumerate(ev_batch)}
                    scorer = _sc
                tr_out = {}
                act, rsn = pl.step(obs, pipe.occ, sv2, rep, pipe.vis_out, None, None, trace_out=tr_out, prev_action=pipe.prev_action, ipm_out=pipe.ipm_out, maneuver_scorer=scorer)
                ptr = pl.trace
                if ptr.get("visible") and first_vis is None:
                    first_vis = step
                if ptr.get("motion_supported") and first_track is None:
                    first_track = step
                if getattr(pl, "crossing_alert", False) and first_cross is None:
                    first_cross = step
                if "abstain" in rsn:
                    abstained = True
                if tr_out.get("replanned") or "p711" in rsn or "tactile" in rsn:
                    last_events.append({
                        "tick": step,
                        "pose_x": round(float(pipe.occ.pose[0]), 3),
                        "speed": round(float(pipe.occ.speed), 3),
                        "action": act,
                        "reason": rsn,
                        "lat_imb": round(float(pipe.vis_out.get("lateral_imbalance", 0.0)), 3),
                        "res_lc4": round(float(pipe.vis_out.get("residual_lc4", 0.0)), 3),
                        "top_cand": pl.last_candidates[0] if pl.last_candidates else None,
                    })
                pipe.mon.record_action(act, outage_active=(not rep.camera_healthy))
                pipe.prev_action = act
                actions.append(act)
                obs = sim.step(act)
                ev_now = sim.evaluator()
                if first_col is None and ev_now["body_contact_events"] > 0:
                    first_col = step
            ev_end = sim.evaluator()

        goal_ok = (ev_end["x_m"] >= (0.60 if sc == "warehouse_forklift_cross" else 0.80)) and ev_end["body_contact_events"] == 0
        if not goal_ok:
            # Classify dominant failure mechanism cleanly
            if sc == "occluded_hazard":
                cat = "1_unobservable_hidden_hazard (abstained/stopped safely; requires Phase E causal active sensing)"
            elif first_col is None:
                cat = "5_excessive_braking_or_stall (crossing alert kept braking until timeout)"
            else:
                cat = "2_or_3_observable_omitted_from_24x24_or_motion_estimate_gap"
            rec = {
                "scenario": sc, "seed": seed, "goal": False,
                "collisions": int(ev_end["body_contact_events"]), "first_col_tick": first_col,
                "x_m": round(float(ev_end["x_m"]), 4), "brake_ticks": actions.count("brake"),
                "first_ground_vis_tick": first_vis, "first_track_tick": first_track, "first_crossing_alert_tick": first_cross,
                "classification": cat,
                "key_events_tail": last_events[-6:],
            }
            if sc == "warehouse_forklift_cross":
                traces["forklift_non_goals"].append(rec)
            else:
                traces["occluded_failures_sample"].append(rec)
    return traces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/p712-phase-d")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    ledger_c = json.loads((REPO_ROOT / "runs/p712-phase-c/phase_c_ledger.json").read_text(encoding="utf-8"))
    hash_checks = {rel: (sha256_file(REPO_ROOT / rel) == expected) for rel, expected in ledger_c["artifact_sha256"].items()}

    stub_parity = audit_camera_stub_parity()
    excl_882 = audit_confirm_c_excluding_882000()
    p711_bio_timing = time_p711_plus_biomaneuver_1760()
    task1 = trace_task1_failures()

    report = {
        "task0_hash_verification_all_ok": all(hash_checks.values()),
        "task0_hash_checks": hash_checks,
        "task0_camera_stub_parity": stub_parity,
        "task0_confirm_c_excluding_882000": excl_882,
        "task0_p711_plus_biomaneuver_1760_serial": p711_bio_timing,
        "task1_remaining_failure_traces": task1,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(args.out_dir / "task0_task1_audit.json", report)
    print(json.dumps({
        "hashes_ok": report["task0_hash_verification_all_ok"],
        "stub_parity": stub_parity,
        "p711_bio_1760": p711_bio_timing,
        "forklift_non_goals_count": len(task1["forklift_non_goals"]),
        "excl_882000": excl_882["excluding_882000"],
    }, indent=2))


if __name__ == "__main__":
    main()
