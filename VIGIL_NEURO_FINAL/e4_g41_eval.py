"""E.4-G4.1 Runner: Baseline Freeze, Arm A Parity Verification, 2x2 Factorial, Timing & Replays."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g41_planner import ExperimentalG41Planner
from e4_g41_evidence import archive_source, bio_channels
from e4_g41_protocol import HORIZON_TICKS
ARMS = ("A", "B", "C", "D")
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
)
from real_world_env import RealWorldEnv

BASE_MAP_BOUNDS = {"x_min": -0.45, "x_max": 2.05, "y_min": -1.15, "y_max": 1.15, "res_m": 0.03}

# Static narrow-passage case constructed from existing `corridor` scene (dynamics stripped cleanly)
NARROW_PASSAGE_CASE = {
    "name": "cap_corridor_narrow_static",
    "capability": "narrow_passage",
    "seed": 940700,
    "base_scene": "corridor",
    "strip_dynamics": True,
    "start_pose": [0.0, 0.0, 0.0],
    "goal_xy": [1.35, 0.0],
    "goal_tol_m": 0.22,
    "horizon": 200,
    "unreachable": False,
    "boxes": [
        {"pos": [0.75, 0.42, 0.25], "half": [0.45, 0.03, 0.25], "rgba": [0.72, 0.25, 0.18, 1.0]},
        {"pos": [0.75, -0.42, 0.25], "half": [0.45, 0.03, 0.25], "rgba": [0.72, 0.25, 0.18, 1.0]},
        {"pos": [0.75, 0.0, 0.14], "half": [0.03, 0.12, 0.14], "rgba": [0.82, 0.18, 0.12, 1.0]},
    ],
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _geometry_key(sp: dict) -> str:
    norm = {
        "base_scene": sp["base_scene"],
        "strip_dynamics": bool(sp.get("strip_dynamics", False)),
        "boxes": sp.get("boxes", []),
        "goal_xy": sp["goal_xy"],
        "goal_tol_m": sp.get("goal_tol_m", 0.22),
        "horizon": sp["horizon"],
        "unreachable": bool(sp.get("unreachable", False)),
    }
    return hashlib.sha256(json.dumps(norm, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_g41_manifest() -> List[dict]:
    """Combine existing G4 manifests + corridor narrow static case and tag exact geometry duplicates."""
    n4 = json.loads((ROOT / "runs" / "e4-g4-0" / "novel_4_manifest.json").read_text())
    c8 = json.loads((ROOT / "runs" / "e4-g4-0" / "capability_suite_manifest.json").read_text())
    combined = []
    for src, rows in (("novel_4_manifest", n4), ("capability_suite_manifest", c8), ("g41_handoff_corridor", [NARROW_PASSAGE_CASE])):
        for r in rows:
            item = dict(r)
            item.setdefault("start_pose", [0.0, 0.0, 0.0])
            item.setdefault("strip_dynamics", False)
            item["source_manifest"] = src
            combined.append(item)

    sealed = set(range(871072, 871096))
    seen_geom: Dict[str, str] = {}
    seen_exact: set = set()
    for item in combined:
        if int(item["seed"]) in sealed:
            raise RuntimeError(f"Sealed final seed leaked into manifest: {item['seed']}")
        gk = _geometry_key(item)
        ek = (gk, int(item["seed"]))
        if ek in seen_exact:
            raise RuntimeError(f"Exact duplicate (geometry, seed) found: {item['name']}")
        seen_exact.add(ek)
        item["geometry_key"] = gk
        if gk not in seen_geom:
            seen_geom[gk] = item["name"]
            item["is_primary_physical_case"] = True
            item["duplicate_geometry_of"] = None
        else:
            item["is_primary_physical_case"] = False
            item["duplicate_geometry_of"] = seen_geom[gk]
    return combined


def build_env_from_spec(spec: dict) -> RealWorldEnv:
    sim = RealWorldEnv(scene=spec["base_scene"], seed=int(spec["seed"]), sensor_noise=True)
    if spec.get("strip_dynamics", False):
        for dobj in list(sim._dynamic_objs):
            bid = dobj.body_id
            try:
                pb.removeBody(bid, physicsClientId=sim.client)
            except Exception:
                pass
            if bid in sim._static_bodies:
                sim._static_bodies.remove(bid)
            if bid in sim.solids:
                sim.solids.remove(bid)
        sim._dynamic_objs.clear()
    for b in spec.get("boxes", []):
        bid = sim._box(b["pos"], b["half"], 0.0, b["rgba"])
        sim._static_bodies.append(bid)
        sim.solids.append(bid)
    if spec.get("strip_dynamics", False) or spec.get("boxes"):
        sim._packet = None
        sim._queue.clear()
        sim._update_camera()
    return sim


def record_environment_and_freeze(run_dir: Path) -> dict:
    """Step 1: record HEAD, diffs, software/device details, and SHA256s of protocol & frozen deps."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    status = subprocess.check_output(["git", "status", "--short"], cwd=str(ROOT), text=True).strip()
    archive_source(run_dir)

    files_to_hash = [
        "docs/design/G41_EXECUTION_HANDOFF.md",
        "VIGIL_NEURO_FINAL/e4_g41_protocol.py",
        "VIGIL_NEURO_FINAL/test_e4_g41_protocol.py",
        "VIGIL_NEURO_FINAL/e4_g41_planner.py",
        "VIGIL_NEURO_FINAL/e4_g41_eval.py",
        "VIGIL_NEURO_FINAL/e4_g2_planner.py",
        "VIGIL_NEURO_FINAL/p712_phase_e3_geometry.py",
        "VIGIL_NEURO_FINAL/sensor_occupancy_map.py",
        "VIGIL_NEURO_FINAL/safety_arbitrator_v2.py",
        "VIGIL_NEURO_FINAL/real_world_env.py",
        "runs/e4-g4-0/novel_4_manifest.json",
        "runs/e4-g4-0/capability_suite_manifest.json",
        "runs/p712-phase-e3/weights_e3_relational.npz",
        "runs/p712-phase-e3/weights_e3_conv.npz",
        "runs/p712-phase-e3/weights_e3_rand_enc.npz",
        "runs/p712-phase-d/weights_cond_D.npz",
        "runs/p712-phase-e/weights_phase_e_rec.npz",
        "runs/p712-phase-e3/e3_manifests.json",
    ]
    hashes = {rel: _sha256(ROOT / rel) for rel in files_to_hash if (ROOT / rel).exists()}

    # Verify G2 hashes untouched
    g2_hashes = json.loads((ROOT / "runs" / "e4-g2" / "SHA256.json").read_text())
    for rel, expected in g2_hashes.items():
        if _sha256(ROOT / rel) != expected:
            raise RuntimeError(f"Frozen E4-G2 hash mismatch on {rel}")

    payload = {
        "git_head": head,
        "git_status": status.splitlines(),
        "g2_hashes_verified": len(g2_hashes),
        "sealed_final_seeds": "871072..871095 (untouched)",
        "software": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "numpy": np.__version__,
            "pybullet_api_version": pb.getAPIVersion(),
        },
        "hashes": hashes,
    }
    (run_dir / "environment_and_freeze.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_g41_episode(
    spec: dict,
    arm: str,
    deadline_ms: Optional[float] = float("inf"),
    trace_path: Optional[Path] = None,
    record_candidates: bool = True,
    record_replay: bool = False,
) -> dict:
    from time import perf_counter

    vis = DualPathwayT4T5Vision()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap(**BASE_MAP_BOUNDS)
    planner = ExperimentalG41Planner(
        arm=arm,
        total_budget_ms=44.0 if (deadline_ms is None or math.isinf(deadline_ms)) else float(deadline_ms),
    )
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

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
        "col_flow": None,
        "spatial_bio_13": np.zeros(13, dtype=np.float32),
    }

    lat_total: List[float] = []
    lat_pre: List[float] = []
    lat_planner: List[float] = []
    acts: List[str] = []
    poses: List[Tuple[float, float, float]] = []
    tick_logs: List[dict] = []
    replay_frames: List[np.ndarray] = []
    fallback_ticks = 0
    goal_reached = False
    time_to_goal: Optional[int] = None
    min_dist = float("inf")
    init_rgb_sha256 = None

    with build_env_from_spec(spec) as sim:
        for t in range(horizon):
            t0 = perf_counter()
            obs = sim.observe()
            if t == 0:
                init_rgb_sha256 = hashlib.sha256(obs["rgb"].tobytes()).hexdigest()
            irep = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh = bool(irep.camera_healthy and cap is not None and cap != last_cap)
            fresh_state = "invalid" if not obs.get("frame_valid", False) else ("fresh" if is_fresh else "reused")
            if is_fresh:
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
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad)
                if irep.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            p_trace: dict = {}
            tp0 = perf_counter()
            tp = trace_out=p_trace if (record_candidates or trace_path is not None or record_replay) else None
            act, reason = planner.step(
                obs, occ, s2, irep, vo, goal_xy,
                prev_action=prev, ipm_out=ipm, deadline_ms=deadline_ms,
                trace_out=p_trace if (record_candidates or trace_path is not None or record_replay) else None,
                record_candidates=record_candidates,
            )
            tp1 = perf_counter()
            lat_pre.append((tp0 - t0) * 1000.0)
            lat_planner.append((tp1 - tp0) * 1000.0)
            lat_total.append((tp1 - t0) * 1000.0)
            if "deadline_fallback" in reason:
                fallback_ticks += 1

            sim.step(act)
            ev = sim.evaluator()
            pos = (float(ev["x_m"]), float(ev["y_m"]), float(ev["yaw_rad"]))
            poses.append(pos)
            acts.append(act)
            dist = math.hypot(goal_xy[0] - pos[0], goal_xy[1] - pos[1])
            min_dist = min(min_dist, dist)

            if record_replay and (t % 2 == 0 or (not spec.get("unreachable", False) and dist <= goal_tol)):
                replay_frames.append(obs["rgb"].copy())

            if trace_path is not None or record_replay:
                cf = vo.get("col_flow")
                col_flow_abs = round(float(np.mean(np.abs(cf))), 4) if cf is not None else None
                tick_logs.append({
                    "t": t,
                    "selected_action": act,
                    "selected_plan": planner.base.plan_name,
                    "queue_remaining": len(planner.base.plan),
                    "reason": reason,
                    "mode": planner.last_decision.selected_mode if planner.last_decision else None,
                    "replanned": bool(p_trace.get("replanned", False)),
                    "replan_why": p_trace.get("replan_why"),
                    "capture_s": cap,
                    "frame_valid": bool(obs.get("frame_valid", False)),
                    "frame_age_s": obs.get("frame_age_s"),
                    "fresh_or_stale": fresh_state,
                    "camera_status": irep.camera_status,
                    "camera_healthy": bool(irep.camera_healthy),
                    **{key: round(float(vo[key]), 4) if last_cap is not None and vo.get(key) is not None else None
                       for key in ("raw_lplc2", "residual_lplc2", "residual_lc4", "lateral_imbalance")},
                    "t4_t5_col_flow_abs_mean": col_flow_abs,
                    "feature_capture_s": last_cap,
                    "feature_present": last_cap is not None and vo.get("spatial_bio_13") is not None,
                    "feature_fresh": is_fresh and vo.get("spatial_bio_13") is not None,
                    "spatial_bio_13": bio_channels(vo, last_cap),
                    "odom_pose": [round(float(v), 4) for v in occ.pose],
                    "heading_unc_rad": round(float(occ.heading_unc_rad), 4),
                    "true_pose": [round(v, 4) for v in pos],
                    "speed": round(float(ev["speed_m_s"]), 4),
                    "dist_to_goal": round(dist, 4),
                    "contacts": int(ev["body_contact_events"]),
                    "protection_reason": p_trace.get("protection_reason"),
                    "learned_head_call_count": int(planner.learned_head_calls),
                    "candidates": p_trace.get("candidates"),
                })

            prev = act
            if not spec.get("unreachable", False) and dist <= goal_tol and int(ev["body_contact_events"]) == 0:
                goal_reached = True
                time_to_goal = t + 1
                break

        ev = sim.evaluator()
        final_dist = math.hypot(goal_xy[0] - float(ev["x_m"]), goal_xy[1] - float(ev["y_m"]))

    tail60_brake = sum(1 for a in acts[-60:] if a == "brake")
    tail40_disp = math.hypot(poses[-1][0] - poses[-40][0], poses[-1][1] - poses[-40][1]) if len(poses) >= 40 else 0.0
    perm_stall = (not goal_reached) and (tail40_disp <= 0.03 or tail60_brake >= 45)
    stopped_safely = bool(spec.get("unreachable", False) and (not goal_reached) and int(ev["body_contact_events"]) == 0 and float(ev["speed_m_s"]) < 0.05)

    # Executed maneuver durations & interruption breakdown
    exec_durs: List[int] = []
    cur = 0
    for r_i in tick_logs:
        if r_i["replanned"] or r_i["protection_reason"] in ("whisker", "sensor_outage", "protective_em"):
            if cur > 0:
                exec_durs.append(cur)
            cur = 1
        else:
            cur += 1
    if cur > 0:
        exec_durs.append(cur)

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace_path, "wt", encoding="utf-8") as gz:
            json.dump({"spec": spec, "arm": arm, "horizon_ticks": HORIZON_TICKS, "ticks": tick_logs}, gz)

    out = {
        "name": spec["name"],
        "capability": spec["capability"],
        "is_primary_physical_case": bool(spec.get("is_primary_physical_case", True)),
        "duplicate_geometry_of": spec.get("duplicate_geometry_of"),
        "geometry_key": spec.get("geometry_key"),
        "arm": arm,
        "seed": int(spec["seed"]),
        "goal_xy": list(goal_xy),
        "goal_tol_m": goal_tol,
        "unreachable": bool(spec.get("unreachable", False)),
        "init_rgb_sha256": init_rgb_sha256,
        "goal_reached": goal_reached,
        "stopped_safely_on_blocked": stopped_safely,
        "contacts": int(ev["body_contact_events"]),
        "contact_episode": int(ev["body_contact_events"]) > 0,
        "permanent_stall": perm_stall,
        "time_to_goal_ticks": time_to_goal,
        "ticks_run": len(acts),
        "min_dist_to_goal_m": round(float(min_dist), 4),
        "final_dist_to_goal_m": round(float(final_dist), 4),
        "final_pose": [round(v, 4) for v in poses[-1]],
        "mean_exec_dur": round(float(np.mean(exec_durs)), 3) if exec_durs else 0.0,
        "learned_head_call_count": int(planner.learned_head_calls),
        "p95_total_ms": round(float(np.percentile(lat_total, 95)), 3) if lat_total else 0.0,
        "max_total_ms": round(float(np.max(lat_total)), 3) if lat_total else 0.0,
        "max_pre_ms": round(float(np.max(lat_pre)), 3) if lat_pre else 0.0,
        "max_planner_ms": round(float(np.max(lat_planner)), 3) if lat_planner else 0.0,
        "missed_50ms": int(sum(1 for x in lat_total if x > 50.0)),
        "deadline_fallback_ticks": fallback_ticks,
        "actions": acts,
    }
    if record_replay:
        out["replay_frames"] = np.stack(replay_frames, axis=0) if replay_frames else np.zeros((0, 96, 128, 3), dtype=np.uint8)
        out["replay_trace"] = [
            {k: r[k] for k in ("t", "selected_action", "selected_plan", "reason", "true_pose", "dist_to_goal", "contacts", "protection_reason")}
            for r in tick_logs
        ]
    return out


def verify_arm_a_parity_vs_g40(run_dir: Path) -> dict:
    """Step 3: Verify Arm A reproduces every existing G4 C_ext_orig trace bit-for-bit."""
    g40_dir = ROOT / "runs" / "e4-g4-0"
    n4 = json.loads((g40_dir / "novel_4_manifest.json").read_text())
    c8 = json.loads((g40_dir / "capability_suite_manifest.json").read_text())
    specs = [dict(s, start_pose=[0.0, 0.0, 0.0]) for s in n4 + c8]

    rows = []
    mismatches = []
    for sp in specs:
        ref_trace_p = g40_dir / "traces" / f"{sp['name']}_C_ext_orig.json.gz"
        ref_data = json.load(gzip.open(ref_trace_p, "rt"))
        ref_ticks = ref_data["ticks"]
        ref_acts = [r["act"] for r in ref_ticks]
        ref_contacts = ref_ticks[-1]["contacts"]
        res_file = "novel_4_results.json" if any(x["name"] == sp["name"] for x in n4) else "capability_suite_results.json"
        ref_row = [r for r in json.loads((g40_dir / res_file).read_text()) if r["name"] == sp["name"] and r["condition"] == "C_ext_orig"][0]

        res_a = run_g41_episode(sp, "A", float("inf"), run_dir / "traces" / f"verify_a_{sp['name']}.json.gz", record_candidates=True)
        acts_a = res_a["actions"]
        first_div = next((i for i in range(min(len(acts_a), len(ref_acts))) if acts_a[i] != ref_acts[i]), None)
        if first_div is None and len(acts_a) != len(ref_acts):
            first_div = min(len(acts_a), len(ref_acts))
        goal_ok = res_a["goal_reached"] == bool(ref_row["goal_reached"])
        cont_ok = res_a["contacts"] == int(ref_row["contacts"]) and res_a["contacts"] == int(ref_contacts)
        row = {
            "name": sp["name"],
            "actions_match": first_div is None,
            "first_divergent_tick": first_div,
            "goal_match": goal_ok,
            "contacts_match": cont_ok,
            "ref_ticks": len(ref_acts),
            "arm_a_ticks": len(acts_a),
        }
        rows.append(row)
        if not (first_div is None and goal_ok and cont_ok):
            mismatches.append(row)

    summary = {"cases_checked": len(rows), "all_exact_parity": len(mismatches) == 0, "mismatches": mismatches, "cases": rows}
    (run_dir / "baseline_parity_vs_g40.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if mismatches:
        raise RuntimeError(f"Arm A parity check failed vs frozen G4 traces: {mismatches}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="E.4-G4.1 Execution Runner")
    parser.add_argument("--run-dir", default=None, help="Existing run directory or auto timestamped runs/g41-*")
    parser.add_argument("--phase", choices=("verify_a", "run_all"), required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else (ROOT / "runs" / f"g41-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")

    env_info = record_environment_and_freeze(run_dir)
    print(f"Step 1 recorded freeze: HEAD={env_info['git_head'][:8]}, G2 verified={env_info['g2_hashes_verified']} hashes.")

    parity = verify_arm_a_parity_vs_g40(run_dir)
    print(f"Step 3 Arm A vs G4 C_ext_orig parity: {parity['cases_checked']}/{parity['cases_checked']} exact ({parity['all_exact_parity']}).")
    if args.phase == "verify_a":
        return

    # Step 4: Freeze manifest BEFORE evaluating B-D
    manifest = build_g41_manifest()
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    prim_n = sum(1 for m in manifest if m["is_primary_physical_case"])
    print(f"Step 4 frozen manifest: {len(manifest)} cases ({prim_n} unique physical layouts).")

    raw_rows = []
    for sp in manifest:
        for arm in ("A", "B", "C", "D"):
            tp = run_dir / "traces" / f"{sp['name']}_arm{arm}.json.gz"
            r = run_g41_episode(sp, arm, float("inf"), tp, record_candidates=True)
            r.pop("actions")
            raw_rows.append(r)
            print(
                f"  {sp['name']:28s} | arm={arm} | prim={str(sp['is_primary_physical_case']):5s} | "
                f"goal={str(r['goal_reached']):5s} | blk={str(r['stopped_safely_on_blocked']):5s} | "
                f"col={r['contacts']} | dist={r['final_dist_to_goal_m']:.3f}m | t={r['ticks_run']}"
            )
    (run_dir / "raw_results.json").write_text(json.dumps(raw_rows, indent=2), encoding="utf-8")

    # Distant-open analysis (early turns vs final 40 ticks across A..D)
    dist_open = {}
    for arm in ("A", "B", "C", "D"):
        tr = json.load(gzip.open(run_dir / "traces" / f"cap_2a_distant_open_arm{arm}.json.gz", "rt"))["ticks"]
        early = [r for r in tr if r["t"] < len(tr) - 40]
        last40 = tr[-40:]
        dist_open[arm] = {
            "total_ticks": len(tr),
            "full_action_counts": dict(Counter(r["selected_action"] for r in tr)),
            "early_action_counts": dict(Counter(r["selected_action"] for r in early)),
            "final40_action_counts": dict(Counter(r["selected_action"] for r in last40)),
            "final40_glare_ticks": sum(1 for r in last40 if r["camera_status"] == "glare"),
            "final40_mean_speed": round(float(np.mean([r["speed"] for r in last40])), 4),
            "final40_start_dist": last40[0]["dist_to_goal"] if last40 else None,
            "final40_end_dist": last40[-1]["dist_to_goal"] if last40 else None,
            "final40_last_replans": [
                {
                    "t": r["t"], "plan": r["selected_plan"], "reason": r["reason"],
                    "top3": sorted([(c["name"], round(c["total"], 4)) for c in r["candidates"] if c["total"] is not None], key=lambda x: x[1], reverse=True)[:3],
                }
                for r in last40 if r["replanned"] and r["candidates"]
            ],
            "tick5": [
                {
                    "t": r["t"], "selected_plan": r["selected_plan"],
                    "top5": sorted([(c["name"], round(c["total"], 4), c["evaluated_duration"]) for c in (r["candidates"] or []) if c["total"] is not None], key=lambda x: x[1], reverse=True)[:5],
                }
                for r in tr if r["t"] == 5 and r["candidates"]
            ],
            "first_replan_after_0": [
                {
                    "t": r["t"], "selected_plan": r["selected_plan"], "reason": r["reason"],
                    "top5": sorted([(c["name"], round(c["total"], 4), c["evaluated_duration"]) for c in (r["candidates"] or []) if c["total"] is not None], key=lambda x: x[1], reverse=True)[:5],
                }
                for r in tr if r["t"] > 0 and r["replanned"] and r["candidates"]
            ][:3],
        }
    (run_dir / "distant_open_analysis.json").write_text(json.dumps(dist_open, indent=2), encoding="utf-8")

    # Separate 1-worker uncontended 50 ms timing with diagnostic tracing OFF
    print("Running separate 1-worker 50.0 ms timing (diagnostic tracing OFF)...")
    tm_rows = []
    for sp in manifest:
        for arm in ("A", "B", "C", "D"):
            tr = run_g41_episode(sp, arm, 50.0, None, record_candidates=False)
            tm_rows.append({
                "name": tr["name"], "arm": arm, "ticks": tr["ticks_run"],
                "goal_reached": tr["goal_reached"], "contacts": tr["contacts"],
                "p95_total_ms": tr["p95_total_ms"], "max_total_ms": tr["max_total_ms"],
                "max_pre_ms": tr["max_pre_ms"], "max_planner_ms": tr["max_planner_ms"],
                "missed_50ms": tr["missed_50ms"], "deadline_fallback_ticks": tr["deadline_fallback_ticks"],
            })
    (run_dir / "timing_50ms_serial.json").write_text(json.dumps(tm_rows, indent=2), encoding="utf-8")

    # Representative actual replays (.npz + .json)
    rep_dir = run_dir / "replays"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_targets = [
        "cap_2a_distant_open",
        "cap_3_behind_obstacle",
        "novel_gray_slalom_oblique",
        "cap_5a_moving_pedestrian",
        "cap_corridor_narrow_static",
        "cap_6_blocked_unreachable",
    ]
    sp_map = {sp["name"]: sp for sp in manifest}
    rep_idx = {}
    for nm in rep_targets:
        rep_idx[nm] = {}
        for arm in ("A", "D"):
            res = run_g41_episode(sp_map[nm], arm, float("inf"), None, record_candidates=False, record_replay=True)
            stem = f"{nm}_arm{arm}"
            np.savez_compressed(rep_dir / f"{stem}_frames.npz", frames=res["replay_frames"])
            (rep_dir / f"{stem}_trace.json").write_text(json.dumps({
                "name": nm, "arm": arm, "goal_reached": res["goal_reached"],
                "contacts": res["contacts"], "final_dist_to_goal_m": res["final_dist_to_goal_m"],
                "ticks": res["ticks_run"], "trace": res["replay_trace"],
            }, indent=2), encoding="utf-8")
            rep_idx[nm][arm] = {
                "frames_npz": f"replays/{stem}_frames.npz",
                "trace_json": f"replays/{stem}_trace.json",
                "goal_reached": res["goal_reached"],
                "contacts": res["contacts"],
                "final_dist_to_goal_m": res["final_dist_to_goal_m"],
                "saved_frames": int(res["replay_frames"].shape[0]),
            }
    (rep_dir / "replays_index.json").write_text(json.dumps(rep_idx, indent=2), encoding="utf-8")
    print(f"Finished G4.1 data collection into {run_dir}")


if __name__ == "__main__":
    main()
