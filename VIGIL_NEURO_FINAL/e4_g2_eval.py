"""E.4-G2 Controlled 2x2 Sensorimotor Planning Ablation Runner (Tasks 0, 2, 3, 4, 5).

Freezes the verified E.4-G0/G1 baseline, executes the 2x2 factorial ablation on `C_explicit_voi`
across the 30 `confirm_e3` development episodes (`A_orig_orig`, `B_orig_suppress`, `C_ext_orig`,
`D_ext_suppress`), verifies bit-exact Condition A vs frozen `C_explicit_voi` parity, and computes
separate main effects, factorial interaction, maneuver duration & interruption telemetry, and paired
diagnostics without touching frozen weights, thresholds, or sealed `final` (`871072..871095`).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g2_planner import ExperimentalE4G2Planner
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
    extract_features_v3,
)
from p712_phase_e3_geometry import compute_goal_corridor_roi
from p712_phase_e3_worlds import FAMILIES, make_phase_e3_world

CONDITIONS = (
    "A_orig_orig",
    "B_orig_suppress",
    "C_ext_orig",
    "D_ext_suppress",
)

PRIORITY_5 = (
    (912004, "right_open_left_blocked"),
    (912102, "right_open_left_blocked"),
    (912104, "left_open_right_blocked"),
    (912203, "left_open_right_blocked"),
    (912204, "left_open_right_blocked"),
)

CROSS_CONTROLS_7 = (
    (912001, "right_open_left_blocked"),
    (912004, "left_open_right_blocked"),
    (912100, "left_open_right_blocked"),
    (912002, "left_open_right_blocked"),
    (912003, "right_open_left_blocked"),
    (912104, "right_open_left_blocked"),
    (912202, "left_open_right_blocked"),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_task0_freeze(out_dir: Path) -> dict:
    """Verify frozen G0/G1 hashes, manifest isolation, and save Task 0 `inputs.json`."""
    g0_inputs = json.loads((ROOT / "runs" / "e4-g0-corrected" / "inputs.json").read_text())
    g1_hashes = json.loads((ROOT / "runs" / "e4-g1" / "SHA256.json").read_text())

    frozen_files = list(g0_inputs.keys()) + [
        "VIGIL_NEURO_FINAL/p712_phase_e3_geometry.py",
        "VIGIL_NEURO_FINAL/p712_phase_e3_eval.py",
        "VIGIL_NEURO_FINAL/e4_frozen_panel.py",
        "VIGIL_NEURO_FINAL/e4_delivery_witness.py",
        "runs/e4-g0-corrected/leaderboard.json",
        "runs/e4-g1/evidence_summary.json",
        "runs/e4-g1/timing_50ms_serial.json",
    ]
    hashes: Dict[str, str] = {}
    for rel in frozen_files:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen dependency: {rel}")
        actual = _sha256(p)
        if rel in g0_inputs and actual != g0_inputs[rel]:
            raise RuntimeError(f"G0 hash mismatch on {rel}")
        hashes[rel] = actual

    # Verify every artifact listed in runs/e4-g1/SHA256.json still matches on disk
    for rel, expected in g1_hashes.items():
        p = ROOT / rel
        if not p.exists() or _sha256(p) != expected:
            raise RuntimeError(f"G1 SHA256 verification failed on {rel}")

    manifests = json.loads((ROOT / "runs" / "p712-phase-e3" / "e3_manifests.json").read_text())
    confirm = manifests["confirm_e3"]
    if len(confirm) != 30:
        raise RuntimeError(f"Expected 30 confirm_e3 episodes, found {len(confirm)}")
    sealed_final = set(range(871072, 871096))
    for sp in confirm:
        if int(sp["seed"]) in sealed_final:
            raise RuntimeError(f"Sealed final seed leaked into confirm_e3: {sp['seed']}")

    payload = {
        "verified": True,
        "g0_inputs_verified": len(g0_inputs),
        "g1_artifacts_verified": len(g1_hashes),
        "confirm_e3_count": len(confirm),
        "sealed_final_disjoint": True,
        "hashes": hashes,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inputs.json").write_text(json.dumps(payload, indent=2))
    return payload


def run_e4_g2_episode(
    condition: str,
    spec: dict,
    deadline_ms: Optional[float] = float("inf"),
    save_trace_dir: Optional[Path] = None,
) -> dict:
    """Execute one episode under condition A/B/C/D and collect full planning telemetry."""
    horizon = int(spec.get("horizon", 200))
    seed = int(spec["seed"])
    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
    planner = ExperimentalE4G2Planner(condition=condition)

    # Warm NumPy/SciPy paths cleanly outside simulation timing
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    prev = "brake"
    last_cap = None
    last_obs_cap = None
    vo = {
        "raw_lplc2": 0.0,
        "residual_lplc2": 0.0,
        "residual_lc4": 0.0,
        "lateral_imbalance": 0.0,
        "spatial_bio_13": np.zeros(13, dtype=np.float32),
    }

    first_reveal_tick: Optional[int] = None
    reveal_capture_ticks = 0
    max_hidden_px = 0
    u0: Optional[float] = None
    u1 = 0.0
    acts: List[str] = []
    poses: List[Tuple[float, float, float]] = []
    tick_records: List[dict] = []
    stall_ticks = 0
    abstain_ticks = 0
    view_shift_ticks = 0
    unnecessary_sensing_ticks = 0

    # Candidate availability & maneuver duration bookkeeping
    safe_counts: List[int] = []
    zero_safe_ticks = 0
    rej_occ_total = 0
    rej_loom_total = 0
    ext_bypass_ticks = 0
    ext_flank_ticks = 0
    executed_durations: List[int] = []
    cur_plan_ticks = 0
    cur_plan_id: Optional[str] = None
    prev_occ_observed = 0

    with ExitStack() as stack:
        sim = stack.enter_context(make_phase_e3_world(spec))
        neutral = stack.enter_context(make_phase_e3_world(spec))
        hidden_body = neutral.solids.pop()
        pb.removeBody(hidden_body, physicsClientId=neutral.client)
        neutral.dynamic_actors.clear()
        goal_xy = tuple(sim.goal_xy)

        for t in range(horizon):
            obs = sim.observe()

            # Legitimate neutral background mask computed identically to G0 Phase E.3 evaluator
            hidden_px = 0
            if obs["frame_valid"] and obs["capture_s"] != last_obs_cap:
                pos_r, quat_r = pb.getBasePositionAndOrientation(sim.rover, physicsClientId=sim.client)
                pb.resetBasePositionAndOrientation(neutral.rover, pos_r, quat_r, physicsClientId=neutral.client)
                neutral.tick = sim.tick
                bg_rgb = neutral.render()
                image_s = sim.camera_image()
                ids = np.asarray(image_s[4]).reshape(96, 128)
                mask = (ids == sim.solids[-1]) & np.any(obs["rgb"] != bg_rgb, axis=-1)
                hidden_px = int(mask.sum())
                if hidden_px > 0:
                    reveal_capture_ticks += 1
                    max_hidden_px = max(max_hidden_px, hidden_px)
                    if first_reveal_tick is None:
                        first_reveal_tick = t
                last_obs_cap = obs["capture_s"]

            irep = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            if irep.camera_healthy and cap is not None and cap != last_cap:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                last_cap = cap
            s2 = sb2.update(
                obs,
                delta_yaw_rad=irep.delta_yaw_rad,
                heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                res_motion_cols=vo.get("col_flow"),
                action_cmd=prev,
            )
            occ.update(obs, prev, s2, irep, compute_metrics=False)
            if t == 0:
                prev_occ_observed = int(np.sum(occ.cell_states(float(obs["time_s"])) != 0))
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
                if irep.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            roi_now = compute_goal_corridor_roi(occ, goal_xy, now=float(obs["time_s"]))
            if t == 0:
                u0 = float(roi_now["u_task_roi"])
            u1 = float(roi_now["u_task_roi"])

            trace = {}
            n_before_log = len(planner.interruption_log)
            act, reason = planner.step(
                obs, occ, s2, irep, vo, goal_xy, prev_action=prev, ipm_out=ipm, deadline_ms=deadline_ms, trace_out=trace
            )
            new_events = planner.interruption_log[n_before_log:]

            # Track executed duration of contiguous active maneuver allocations
            replanned = bool(trace.get("replanned", False))
            if replanned or (new_events and new_events[-1].outcome == "replaced"):
                if cur_plan_ticks > 0:
                    executed_durations.append(cur_plan_ticks)
                cur_plan_ticks = 1
                cur_plan_id = planner.base.plan_name
            else:
                cur_plan_ticks += 1

            if replanned and "safe_count" in trace:
                sc = int(trace["safe_count"])
                safe_counts.append(sc)
                if sc == 0:
                    zero_safe_ticks += 1
                rej = trace.get("rejected", {})
                rej_occ_total += int(rej.get("occupied_collision", 0))
                rej_loom_total += int(rej.get("dynamic_looming_veto", 0))

            p_name = str(planner.base.plan_name)
            if p_name.startswith("ext_bypass"):
                ext_bypass_ticks += 1
            elif p_name.startswith("ext_flank"):
                ext_flank_ticks += 1

            acts.append(act)
            if "abstain" in reason or act == "brake":
                abstain_ticks += 1
            if planner.last_decision and planner.last_decision.selected_mode == "active_sensing":
                view_shift_ticks += 1
                if roi_now["forward_clear"]:
                    unnecessary_sensing_ticks += 1

            sim.step(act)
            pos_now, yaw_now = sim.pose()
            poses.append((float(pos_now[0]), float(pos_now[1]), float(yaw_now)))
            if sim.speed < 0.03:
                stall_ticks += 1
            prev = act

            if save_trace_dir is not None:
                tick_records.append({
                    "t": t,
                    "action": act,
                    "reason": reason,
                    "pose": [round(float(pos_now[0]), 4), round(float(pos_now[1]), 4), round(float(yaw_now), 4)],
                    "speed": round(float(sim.speed), 4),
                    "plan_name": p_name,
                    "queue_rem": len(planner.base.plan),
                    "trans_in_plan": planner.base.trans_in_plan,
                    "replanned": replanned,
                    "hidden_px": hidden_px,
                    "u_roi": round(u1, 4),
                    "events": [asdict(e) for e in new_events],
                })

            if sim.evaluator()["goal_reached"]:
                break

        if cur_plan_ticks > 0:
            executed_durations.append(cur_plan_ticks)
        occ_observed_final = int(np.sum(occ.cell_states(float(sim.tick) / 20.0) != 0))
        ev = sim.evaluator()

    # Aggregate interruption taxonomy cleanly
    trigger_counts: Dict[str, int] = {}
    suppressed_count = 0
    replaced_count = 0
    protective_triggers = {"whisker", "sensor_outage", "protective_em", "dynamic_loom_interrupt"}
    protective_interruptions = 0
    for e in planner.interruption_log:
        if e.outcome == "suppressed_continue":
            suppressed_count += 1
        elif e.outcome == "replaced":
            replaced_count += 1
            trigger_counts[e.trigger] = trigger_counts.get(e.trigger, 0) + 1
            if e.trigger in protective_triggers:
                protective_interruptions += 1

    # Permanent stall detection (goal missed AND stalled/trapped in final 40-60 ticks)
    tail60_brake = sum(1 for a in acts[-60:] if a == "brake")
    if len(poses) >= 40:
        tail40_disp = math.hypot(poses[-1][0] - poses[-40][0], poses[-1][1] - poses[-40][1])
    else:
        tail40_disp = 0.0
    goal_ok = bool(ev["goal_reached"])
    perm_stall = (not goal_ok) and (tail40_disp <= 0.03 or tail60_brake >= 45)

    trace_rel = f"traces/{condition}-{seed}-{spec['variant']}.json.gz"
    if save_trace_dir is not None:
        save_trace_dir.mkdir(parents=True, exist_ok=True)
        tp = save_trace_dir / f"{condition}-{seed}-{spec['variant']}.json.gz"
        with gzip.open(tp, "wt", encoding="utf-8") as gz:
            json.dump({"condition": condition, "spec": spec, "ticks": tick_records}, gz)

    return {
        "condition": condition,
        "seed": seed,
        "variant": spec["variant"],
        "family": spec["family"],
        "pair_id": spec["pair_id"],
        "goal": goal_ok,
        "collisions": int(ev["body_contact_events"]),
        "contact_episode": int(ev["body_contact_events"]) > 0,
        "along_goal_m": round(float(ev["along_goal_m"]), 4),
        "dist_to_goal_m": round(float(ev["dist_to_goal_m"]), 4),
        "ticks_used": len(acts),
        "permanent_stall": bool(perm_stall),
        "tail40_disp_m": round(float(tail40_disp), 4),
        "tail60_brake": int(tail60_brake),
        "stall_frac": round(stall_ticks / max(len(acts), 1), 4),
        "mean_maneuver_dur": round(float(np.mean(executed_durations)), 3) if executed_durations else 0.0,
        "median_maneuver_dur": round(float(np.median(executed_durations)), 3) if executed_durations else 0.0,
        "max_maneuver_dur": int(max(executed_durations)) if executed_durations else 0,
        "maneuver_count": len(executed_durations),
        "replaced_count": replaced_count,
        "suppressed_periodic_count": suppressed_count,
        "trigger_counts": trigger_counts,
        "protective_interruptions": protective_interruptions,
        "observed_reveal": first_reveal_tick is not None,
        "first_reveal_tick": first_reveal_tick,
        "reveal_capture_ticks": reveal_capture_ticks,
        "max_hidden_px": max_hidden_px,
        "newly_observed_cells": max(0, occ_observed_final - prev_occ_observed),
        "delta_u_roi": round(float((u0 or 0.0) - u1), 4),
        "view_shift_frac": round(view_shift_ticks / max(len(acts), 1), 4),
        "unnecessary_sensing_frac": round(unnecessary_sensing_ticks / max(len(acts), 1), 4),
        "abstain_frac": round(abstain_ticks / max(len(acts), 1), 4),
        "mean_safe_candidates": round(float(np.mean(safe_counts)), 2) if safe_counts else 0.0,
        "zero_safe_replans": zero_safe_ticks,
        "rejected_occupied_total": rej_occ_total,
        "rejected_dyn_loom_total": rej_loom_total,
        "ext_bypass_ticks": ext_bypass_ticks,
        "ext_flank_ticks": ext_flank_ticks,
        "trace_file": trace_rel,
        "actions": acts,
        "executed_durations_raw": executed_durations,
        "interruption_log": [asdict(e) for e in planner.interruption_log],
    }


def _worker_job(job: Tuple[str, dict, str]) -> dict:
    cond, spec, trace_dir_str = job
    return run_e4_g2_episode(cond, spec, deadline_ms=float("inf"), save_trace_dir=Path(trace_dir_str))


def _pair_ci(rows: List[dict]) -> dict:
    by_pair: Dict[str, List[float]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(1.0 if r["goal"] else 0.0)
    pm = np.array([float(np.mean(v)) for v in by_pair.values()], dtype=np.float64)
    rng = np.random.default_rng(71209)
    boots = np.mean(pm[rng.integers(0, len(pm), size=(2000, len(pm)))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": round(float(np.mean(pm)), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}


def _aggregate_condition(rows: List[dict]) -> dict:
    all_durs: List[int] = []
    trig_agg: Dict[str, int] = {}
    for r in rows:
        all_durs.extend(r["executed_durations_raw"])
        for k, v in r["trigger_counts"].items():
            trig_agg[k] = trig_agg.get(k, 0) + v

    by_fam: Dict[str, dict] = {}
    for fam in FAMILIES:
        sub = [r for r in rows if r["family"] == fam]
        by_fam[fam] = {
            "episodes": len(sub),
            "goals": sum(1 for r in sub if r["goal"]),
            "contact_episodes": sum(1 for r in sub if r["contact_episode"]),
            "contact_events": sum(r["collisions"] for r in sub),
            "mean_along_goal_m": round(float(np.mean([r["along_goal_m"] for r in sub])), 4),
            "permanent_stalls": sum(1 for r in sub if r["permanent_stall"]),
            "reveals": sum(1 for r in sub if r["observed_reveal"]),
        }

    return {
        "episodes": len(rows),
        "goals": sum(1 for r in rows if r["goal"]),
        "goal_rate": round(sum(1 for r in rows if r["goal"]) / len(rows), 4),
        "pair_cluster_ci": _pair_ci(rows),
        "contact_episodes": sum(1 for r in rows if r["contact_episode"]),
        "contact_events": sum(r["collisions"] for r in rows),
        "mean_along_goal_m": round(float(np.mean([r["along_goal_m"] for r in rows])), 4),
        "median_along_goal_m": round(float(np.median([r["along_goal_m"] for r in rows])), 4),
        "permanent_stalls": sum(1 for r in rows if r["permanent_stall"]),
        "mean_stall_frac": round(float(np.mean([r["stall_frac"] for r in rows])), 4),
        "mean_maneuver_dur": round(float(np.mean(all_durs)), 3) if all_durs else 0.0,
        "median_maneuver_dur": round(float(np.median(all_durs)), 3) if all_durs else 0.0,
        "max_maneuver_dur": int(max(all_durs)) if all_durs else 0,
        "replaced_total": sum(r["replaced_count"] for r in rows),
        "suppressed_periodic_total": sum(r["suppressed_periodic_count"] for r in rows),
        "protective_interruptions_total": sum(r["protective_interruptions"] for r in rows),
        "trigger_totals": trig_agg,
        "reveals": sum(1 for r in rows if r["observed_reveal"]),
        "mean_reveal_capture_ticks": round(float(np.mean([r["reveal_capture_ticks"] for r in rows])), 2),
        "mean_newly_observed_cells": round(float(np.mean([r["newly_observed_cells"] for r in rows])), 1),
        "mean_delta_u_roi": round(float(np.mean([r["delta_u_roi"] for r in rows])), 4),
        "mean_view_shift_frac": round(float(np.mean([r["view_shift_frac"] for r in rows])), 4),
        "mean_unnecessary_sensing_frac": round(float(np.mean([r["unnecessary_sensing_frac"] for r in rows])), 4),
        "mean_safe_candidates": round(float(np.mean([r["mean_safe_candidates"] for r in rows])), 2),
        "zero_safe_replans_total": sum(r["zero_safe_replans"] for r in rows),
        "rejected_occupied_total": sum(r["rejected_occupied_total"] for r in rows),
        "rejected_dyn_loom_total": sum(r["rejected_dyn_loom_total"] for r in rows),
        "ext_bypass_ticks_total": sum(r["ext_bypass_ticks"] for r in rows),
        "ext_flank_ticks_total": sum(r["ext_flank_ticks"] for r in rows),
        "by_family": by_fam,
    }


def _paired_diff(rows_x: List[dict], rows_ref: List[dict], name_x: str, name_ref: str) -> dict:
    ref_map = {(r["seed"], r["variant"]): r for r in rows_ref}
    gained = []
    lost = []
    ties_win = []
    ties_fail = []
    prog_deltas = []
    contact_deltas = []
    per_episode = []
    for rx in rows_x:
        key = (rx["seed"], rx["variant"])
        rr = ref_map[key]
        dp = round(rx["along_goal_m"] - rr["along_goal_m"], 4)
        dc = rx["collisions"] - rr["collisions"]
        prog_deltas.append(dp)
        contact_deltas.append(dc)
        if rx["goal"] and not rr["goal"]:
            status = "win"
            gained.append(f"{rx['seed']}_{rx['variant']}")
        elif rr["goal"] and not rx["goal"]:
            status = "loss"
            lost.append(f"{rx['seed']}_{rx['variant']}")
        else:
            status = "tie_goal" if rx["goal"] else "tie_fail"
            (ties_win if rx["goal"] else ties_fail).append(f"{rx['seed']}_{rx['variant']}")
        per_episode.append({
            "seed": rx["seed"],
            "variant": rx["variant"],
            "family": rx["family"],
            "status": status,
            "ref_goal": rr["goal"],
            "target_goal": rx["goal"],
            "along_goal_delta_m": dp,
            "contact_delta": dc,
            "ref_reveal": rr["first_reveal_tick"],
            "target_reveal": rx["first_reveal_tick"],
        })
    return {
        "comparison": f"{name_x}_vs_{name_ref}",
        "wins": len(gained),
        "losses": len(lost),
        "ties": len(ties_win) + len(ties_fail),
        "ties_both_goal": len(ties_win),
        "ties_both_fail": len(ties_fail),
        "net_goal_gain": len(gained) - len(lost),
        "gained_episodes": gained,
        "lost_episodes": lost,
        "mean_along_goal_delta_m": round(float(np.mean(prog_deltas)), 4),
        "total_contact_delta": int(sum(contact_deltas)),
        "per_episode": per_episode,
    }


def _verify_condition_a_g0_parity(rows_a: List[dict]) -> dict:
    """Verify bit-exact parity of A_orig_orig vs frozen G0 C_explicit_voi across all 30 episodes."""
    g0_dir = ROOT / "runs" / "e4-g0-corrected"
    exact_actions = 0
    exact_goals = 0
    exact_contacts = 0
    exact_reveals = 0
    mismatches = []
    for r in rows_a:
        gp = g0_dir / f"C_explicit_voi-{r['seed']}-{r['variant']}.json.gz"
        with gzip.open(gp, "rt", encoding="utf-8") as gz:
            g0 = json.load(gz)["ordinary"]
        act_eq = r["actions"] == g0["actions"]
        goal_eq = r["goal"] == bool(g0["goal"])
        cont_eq = r["collisions"] == int(g0["collisions"])
        rev_eq = r["first_reveal_tick"] == g0["first_reveal"]
        if act_eq:
            exact_actions += 1
        if goal_eq:
            exact_goals += 1
        if cont_eq:
            exact_contacts += 1
        if rev_eq:
            exact_reveals += 1
        if not (act_eq and goal_eq and cont_eq and rev_eq):
            mismatches.append({
                "seed": r["seed"],
                "variant": r["variant"],
                "act_eq": act_eq,
                "goal_eq": goal_eq,
                "cont_eq": cont_eq,
                "rev_eq": rev_eq,
            })
    if mismatches:
        raise RuntimeError(f"Condition A parity mismatch vs frozen G0 C_explicit_voi: {mismatches[:3]}")
    return {
        "episodes_checked": len(rows_a),
        "exact_action_sequences": exact_actions,
        "exact_goals": exact_goals,
        "exact_contacts": exact_contacts,
        "exact_first_reveal_ticks": exact_reveals,
        "strict_bit_exact_parity": True,
    }


def main():
    out_dir = ROOT / "runs" / "e4-g2"
    traces_dir = out_dir / "traces"
    print("Task 0: verifying frozen G0/G1 hashes & sealed manifests...")
    task0 = verify_task0_freeze(out_dir)
    print(f"Task 0 verified: {task0['g0_inputs_verified']} G0 inputs, {task0['g1_artifacts_verified']} G1 artifacts, {task0['confirm_e3_count']} confirm_e3 dev episodes.")

    confirm = json.loads((ROOT / "runs" / "p712-phase-e3" / "e3_manifests.json").read_text())["confirm_e3"]
    jobs = [(cond, sp, str(traces_dir)) for cond in CONDITIONS for sp in confirm]
    print(f"Tasks 2-5: running {len(jobs)} untimed episodes across 8 workers...")
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker_job, jobs))

    by_cond: Dict[str, List[dict]] = {c: [] for c in CONDITIONS}
    for r in results:
        by_cond[r["condition"]].append(r)

    print("Verifying strict bit-exact Condition A vs frozen G0 C_explicit_voi parity...")
    parity = _verify_condition_a_g0_parity(by_cond["A_orig_orig"])
    print(f"Parity verified: {parity}")

    cond_summaries = {c: _aggregate_condition(by_cond[c]) for c in CONDITIONS}

    # Explicit factorial ANOVA-style decomposition (Main Effects + Interaction)
    gA = cond_summaries["A_orig_orig"]["goals"]
    gB = cond_summaries["B_orig_suppress"]["goals"]
    gC = cond_summaries["C_ext_orig"]["goals"]
    gD = cond_summaries["D_ext_suppress"]["goals"]
    pA = cond_summaries["A_orig_orig"]["mean_along_goal_m"]
    pB = cond_summaries["B_orig_suppress"]["mean_along_goal_m"]
    pC = cond_summaries["C_ext_orig"]["mean_along_goal_m"]
    pD = cond_summaries["D_ext_suppress"]["mean_along_goal_m"]
    dA = cond_summaries["A_orig_orig"]["mean_maneuver_dur"]
    dB = cond_summaries["B_orig_suppress"]["mean_maneuver_dur"]
    dC = cond_summaries["C_ext_orig"]["mean_maneuver_dur"]
    dD = cond_summaries["D_ext_suppress"]["mean_maneuver_dur"]

    factorial_decomposition = {
        "goals": {
            "A_orig_orig": gA,
            "B_orig_suppress": gB,
            "C_ext_orig": gC,
            "D_ext_suppress": gD,
            "main_effect_suppression_at_orig_B_minus_A": gB - gA,
            "main_effect_suppression_at_ext_D_minus_C": gD - gC,
            "marginal_suppression_effect_mean": round(((gB - gA) + (gD - gC)) / 2.0, 4),
            "main_effect_repertoire_at_orig_C_minus_A": gC - gA,
            "main_effect_repertoire_at_suppress_D_minus_B": gD - gB,
            "marginal_repertoire_effect_mean": round(((gC - gA) + (gD - gB)) / 2.0, 4),
            "interaction_D_minus_C_minus_B_plus_A": (gD - gC) - (gB - gA),
        },
        "mean_along_goal_m": {
            "A": pA, "B": pB, "C": pC, "D": pD,
            "B_minus_A": round(pB - pA, 4),
            "C_minus_A": round(pC - pA, 4),
            "D_minus_A": round(pD - pA, 4),
            "interaction": round((pD - pC) - (pB - pA), 4),
        },
        "mean_maneuver_dur_ticks": {
            "A": dA, "B": dB, "C": dC, "D": dD,
            "B_minus_A": round(dB - dA, 3),
            "C_minus_A": round(dC - dA, 3),
            "D_minus_A": round(dD - dA, 3),
            "interaction": round((dD - dC) - (dB - dA), 3),
        },
    }

    # Priority 5 & Cross-controller control 7 per-episode comparison across A, B, C, D
    idx = {(r["condition"], r["seed"], r["variant"]): r for r in results}
    def _focus_slice(pairs):
        rows_out = []
        for s, v in pairs:
            rec = {"seed": s, "variant": v, "family": idx[("A_orig_orig", s, v)]["family"]}
            for c in CONDITIONS:
                r = idx[(c, s, v)]
                rec[c] = {
                    "goal": r["goal"],
                    "collisions": r["collisions"],
                    "along_goal_m": r["along_goal_m"],
                    "ticks_used": r["ticks_used"],
                    "permanent_stall": r["permanent_stall"],
                    "first_reveal_tick": r["first_reveal_tick"],
                    "mean_maneuver_dur": r["mean_maneuver_dur"],
                    "replaced_count": r["replaced_count"],
                    "suppressed_periodic_count": r["suppressed_periodic_count"],
                    "trigger_counts": r["trigger_counts"],
                    "ext_bypass_ticks": r["ext_bypass_ticks"],
                    "ext_flank_ticks": r["ext_flank_ticks"],
                }
            rows_out.append(rec)
        return rows_out

    paired = {
        "B_vs_A": _paired_diff(by_cond["B_orig_suppress"], by_cond["A_orig_orig"], "B_orig_suppress", "A_orig_orig"),
        "C_vs_A": _paired_diff(by_cond["C_ext_orig"], by_cond["A_orig_orig"], "C_ext_orig", "A_orig_orig"),
        "D_vs_A": _paired_diff(by_cond["D_ext_suppress"], by_cond["A_orig_orig"], "D_ext_suppress", "A_orig_orig"),
        "D_vs_B": _paired_diff(by_cond["D_ext_suppress"], by_cond["B_orig_suppress"], "D_ext_suppress", "B_orig_suppress"),
        "D_vs_C": _paired_diff(by_cond["D_ext_suppress"], by_cond["C_ext_orig"], "D_ext_suppress", "C_ext_orig"),
    }

    manifest_out = {
        "experiment": "VIGIL Rover X E.4-G2",
        "baseline_parity_A_vs_G0": parity,
        "condition_summaries": cond_summaries,
        "factorial_decomposition": factorial_decomposition,
        "priority_5_focus": _focus_slice(PRIORITY_5),
        "cross_controller_controls_7_focus": _focus_slice(CROSS_CONTROLS_7),
    }
    (out_dir / "factorial_manifest.json").write_text(json.dumps(manifest_out, indent=2))
    (out_dir / "paired_comparison_ledger.json").write_text(json.dumps(paired, indent=2))

    interruption_traces = {
        "condition_summaries": {
            c: {
                "replaced_total": cond_summaries[c]["replaced_total"],
                "suppressed_periodic_total": cond_summaries[c]["suppressed_periodic_total"],
                "protective_interruptions_total": cond_summaries[c]["protective_interruptions_total"],
                "trigger_totals": cond_summaries[c]["trigger_totals"],
                "mean_maneuver_dur": cond_summaries[c]["mean_maneuver_dur"],
                "median_maneuver_dur": cond_summaries[c]["median_maneuver_dur"],
                "max_maneuver_dur": cond_summaries[c]["max_maneuver_dur"],
            }
            for c in CONDITIONS
        },
        "priority_5_events": [
            {
                "seed": s,
                "variant": v,
                "events_by_condition": {c: idx[(c, s, v)]["interruption_log"][:60] for c in CONDITIONS},
            }
            for s, v in PRIORITY_5
        ],
        "controls_7_events": [
            {
                "seed": s,
                "variant": v,
                "events_by_condition": {c: idx[(c, s, v)]["interruption_log"][:60] for c in CONDITIONS},
            }
            for s, v in CROSS_CONTROLS_7
        ],
    }
    (out_dir / "maneuver_interruption_traces.json").write_text(json.dumps(interruption_traces, indent=2))

    # Strip large raw per-tick arrays before saving raw_episodes.json
    raw_slim = [
        {k: v for k, v in r.items() if k not in ("actions", "executed_durations_raw", "interruption_log")}
        for r in results
    ]
    (out_dir / "raw_episodes.json").write_text(json.dumps(raw_slim, indent=2))

    print("\n=== E.4-G2 2x2 Factorial Summary ===")
    for c in CONDITIONS:
        s = cond_summaries[c]
        print(
            f"{c:15s} | goals={s['goals']:2d}/30 | contact_eps={s['contact_episodes']:2d} "
            f"| along={s['mean_along_goal_m']:.4f}m | stalls={s['permanent_stalls']:2d} "
            f"| dur={s['mean_maneuver_dur']:.2f}t | replaced={s['replaced_total']:4d} "
            f"| suppressed={s['suppressed_periodic_total']:4d} | reveals={s['reveals']:2d}/30"
        )
    print("Paired vs A:", {k: (v["wins"], v["losses"], v["ties"]) for k, v in paired.items() if k.endswith("_vs_A")})


if __name__ == "__main__":
    main()
