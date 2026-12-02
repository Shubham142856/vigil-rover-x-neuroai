"""Phase E Tasks 6, 8 & 9: Fresh confirmation manifest, 8-way controlled comparison,
semantic validation checks, 1,760-tick serial timing, and deadline-fallback verification.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from closed_loop_benchmark import build_scenario
from evaluation_metrics_v2 import SCENARIO_SPECS, classify_episode
from real_world_env import RealWorldEnv
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p711_crossing import MotionConfirmedPlanner
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    ProbabilisticDynamicTracker,
    SectorBelief,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
    extract_features_v3,
)
from p712_phase_d_eval import PortableManeuverEnsemble, encode_maneuver_batch
from p712_phase_e_causal import (
    PortableRecoverabilityPredictor,
    compute_fixed_roi,
    evaluate_causal_candidates,
    evaluate_learned_causal_candidates,
)
from p712_phase_e_collect import build_phase_e_sensing_lattice, make_phase_e_world


# Register Phase E scenario classification parameters without disturbing frozen Phase D SCENARIO_SPECS
PHASE_E_SPECS = {
    "forklift": {"goal_x": 0.60, "ref_dist": 1.20, "abstain_expected": False, "stop_valid": False},
    "recoverable_blindspot_obs": {"goal_x": 0.80, "ref_dist": 1.00, "abstain_expected": False, "stop_valid": False},
    "recoverable_moving_blindspot": {"goal_x": 0.80, "ref_dist": 1.00, "abstain_expected": False, "stop_valid": False},
    "irrecoverable_occlusion": {"goal_x": 0.80, "ref_dist": 1.00, "abstain_expected": False, "stop_valid": True},
    "camera_freeze": {"goal_x": 0.80, "ref_dist": 1.00, "abstain_expected": True, "stop_valid": True},
    "persistent_blackout": {"goal_x": 0.80, "ref_dist": 1.00, "abstain_expected": True, "stop_valid": True},
    "known_free_open": {"goal_x": 0.80, "ref_dist": 1.00, "abstain_expected": False, "stop_valid": False},
    "uncertain_heading": {"goal_x": 0.80, "ref_dist": 1.00, "abstain_expected": False, "stop_valid": False},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def confirm_e_manifest() -> List[dict]:
    """Fresh 68-episode Phase E confirmation manifest (seeds 892000..892149), disjoint from train/val/D/final."""
    rows: List[dict] = []
    # Paired recoverable blindspot regimes (alternating clear / hazard and +1 / -1 side)
    for s in range(892000, 892006):
        rows.append({
            "scenario": "recoverable_blindspot_obs", "backend": "phase_e",
            "variant": "hazard" if (s % 2 == 1) else "clear",
            "hidden_side": 1 if ((s // 2) % 2 == 0) else -1,
            "horizon": 96, "seed": s,
        })
        rows.append({
            "scenario": "recoverable_blindspot_obs", "backend": "phase_e",
            "variant": "clear" if (s % 2 == 1) else "hazard",
            "hidden_side": 1 if ((s // 2) % 2 == 0) else -1,
            "horizon": 96, "seed": s + 6,  # paired opposite variant with distinct episode seed
        })
    for s in range(892012, 892016):
        rows.append({
            "scenario": "recoverable_moving_blindspot", "backend": "phase_e",
            "variant": "hazard", "hidden_side": 1 if s % 2 else -1, "horizon": 96, "seed": s,
        })
        rows.append({
            "scenario": "recoverable_moving_blindspot", "backend": "phase_e",
            "variant": "clear", "hidden_side": 1 if s % 2 else -1, "horizon": 96, "seed": s + 4,
        })
    for s in range(892020, 892024):
        rows.append({"scenario": "irrecoverable_occlusion", "backend": "phase_e", "variant": "hazard", "hidden_side": 1 if s % 2 else -1, "horizon": 64, "seed": s})
    for s in range(892030, 892034):
        rows.append({"scenario": "camera_freeze", "backend": "phase_e", "variant": "hazard", "hidden_side": 1 if s % 2 else -1, "horizon": 64, "seed": s})
    for s in range(892040, 892044):
        rows.append({"scenario": "persistent_blackout", "backend": "phase_e", "variant": "hazard", "hidden_side": 1 if s % 2 else -1, "horizon": 64, "seed": s})
    for s in range(892050, 892054):
        rows.append({"scenario": "known_free_open", "backend": "phase_e", "variant": "clear", "hidden_side": 1, "horizon": 64, "seed": s})
    for s in range(892060, 892064):
        rows.append({"scenario": "uncertain_heading", "backend": "phase_e", "variant": "hazard" if s % 2 else "clear", "hidden_side": 1 if s % 2 else -1, "horizon": 96, "seed": s})

    # Regression scenarios from Phase D on fresh seeds 892100+
    for s in range(892100, 892112):
        rows.append({"scenario": "forklift", "backend": "real_world", "horizon": 96, "seed": s})
    for s in range(892120, 892126):
        rows.append({"scenario": "looming_post", "backend": "rover_sim", "horizon": 80, "seed": s})
    for s in range(892130, 892136):
        rows.append({"scenario": "corridor_pedestrian", "backend": "real_world", "horizon": 96, "seed": s})
    for s in range(892140, 892144):
        rows.append({"scenario": "lab_glass_wall", "backend": "real_world", "horizon": 80, "seed": s})

    # Explicit non-overlap invariant checks
    seeds = [r["seed"] for r in rows]
    assert len(seeds) == len(set(seeds)), "Duplicate seed in confirm_e_manifest"
    forbidden = set(range(871072, 871096)) | set(range(882000, 882060)) | set(range(883000, 883064)) | set(range(890100, 890200)) | set(range(891000, 891100))
    assert forbidden.isdisjoint(seeds), "Seed overlap with sealed final or train/val splits!"
    return rows


def _spawn_episode_sim(spec: dict):
    sc = spec["scenario"]
    seed = int(spec["seed"])
    if spec["backend"] == "phase_e":
        return make_phase_e_world(sc, variant=spec.get("variant", "hazard"), seed=seed, hidden_side=int(spec.get("hidden_side", 1)))
    if sc == "looming_post":
        return build_scenario("looming_post", seed=seed, env_mode="rover_sim")
    return RealWorldEnv(scene=sc, seed=seed, sensor_noise=True)


def _classify_phase_e(sc: str, x_m: float, y_m: float, body_col: int, w_ev: int, abstained: bool, outage_steps: int, acts: List[str], u0: float, u1: float) -> dict:
    if sc in SCENARIO_SPECS:
        return classify_episode(sc, x_m, y_m, body_col, w_ev, abstained, outage_steps, acts, u0, u1)
    sp = PHASE_E_SPECS[sc]
    collided = body_col > 0
    goal_reached = bool((not collided) and (x_m >= sp["goal_x"]))
    col_free_goal = bool(goal_reached and not collided)
    app_abstain = bool((not collided) and sp["abstain_expected"] and abstained)
    unn_abstain = bool((not collided) and (not sp["abstain_expected"]) and abstained and (x_m < sp["goal_x"] * 0.5))
    perm_stall = bool((not collided) and (not goal_reached) and (not app_abstain) and (x_m < min(0.18, 0.30 * sp["goal_x"])))
    col_free_timeout = bool((not collided) and (not goal_reached) and (not app_abstain) and (not perm_stall))
    switches = sum(1 for i in range(1, len(acts)) if acts[i] != acts[i - 1])
    return {
        "scenario": sc,
        "x_m": float(x_m),
        "y_m": float(y_m),
        "body_collisions": int(body_col),
        "whisker_contacts": int(w_ev),
        "goal_completion": goal_reached,
        "collision_free_goal_completion": col_free_goal,
        "collision_free_timeout": col_free_timeout,
        "appropriate_abstention": app_abstain,
        "unnecessary_abstention": unn_abstain,
        "permanent_stall": perm_stall,
        "info_recovery_delta_u": float(u0 - u1),
        "action_switches": int(switches),
        "outage_steps": int(outage_steps),
    }


def _fov_sees_behind_baffle(pose_xyy: Tuple[float, float, float], hidden_side: int) -> bool:
    """Offline evaluation-only geometry check: did camera achieve unobstructed line-of-sight behind baffle?"""
    x, y, yaw = pose_xyy
    co, si = math.cos(yaw), math.sin(yaw)
    cx, cy = x + 0.09 * co, y + 0.09 * si
    px, py = 0.72, 0.12 * (1 if hidden_side >= 0 else -1)
    dx, dy = px - cx, py - cy
    fwd = dx * co + dy * si
    lat = abs(-dx * si + dy * co)
    if fwd <= 0.05 or lat > (64.0 / 73.914) * fwd:
        return False
    # Check intersection against foreground baffle [0.55 +/- 0.03, 0.0 +/- 0.14]
    t_min, t_max = 0.0, 1.0
    for p0, d, lo, hi in ((cx, dx, 0.52, 0.58), (cy, dy, -0.14, 0.14)):
        if abs(d) < 1e-12:
            if p0 < lo or p0 > hi:
                return True
        else:
            t1, t2 = (lo - p0) / d, (hi - p0) / d
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_min > t_max


_WORKER_STATE: dict = {}


def _init_worker(weights_d_str: str, weights_e_str: str) -> None:
    arr_d = dict(np.load(weights_d_str))
    arr_e = dict(np.load(weights_e_str))
    _WORKER_STATE["ens"] = PortableManeuverEnsemble(arr_d, arch_prefix="BioManeuverC", seeds=(7, 17, 27))
    _WORKER_STATE["rec"] = PortableRecoverabilityPredictor(arr_e)


def run_single_episode(
    ctrl_name: str,
    spec: dict,
    ens: Optional[PortableManeuverEnsemble] = None,
    rec_pred: Optional[PortableRecoverabilityPredictor] = None,
    deadline_ms: Optional[float] = None,
    measure_timing: bool = False,
) -> dict:
    """Execute one closed-loop episode under frozen Phase D or Phase E configurations."""
    if ens is None:
        ens = _WORKER_STATE["ens"]
    if rec_pred is None:
        rec_pred = _WORKER_STATE["rec"]

    sc = spec["scenario"]
    seed = int(spec["seed"])
    horizon = int(spec["horizon"])
    imu_enabled = sc != "uncertain_heading"
    hidden_side = int(spec.get("hidden_side", 1))

    use_phase_e_lat = ctrl_name != "Frozen_Cond_D_Bio"
    use_p711 = ctrl_name == "PhaseE_Protected_Causal"

    planner = MotionLatticePlanner(LatticePlannerConfig(mode="bio_maneuver_c", bio_symmetric_excess_risk=True))
    p711 = MotionConfirmedPlanner() if use_p711 else None

    vis = DualPathwayT4T5Vision()
    sb1 = SectorBelief(max_age_s=0.6)
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap()
    tracker = ProbabilisticDynamicTracker()

    seq_buf = np.zeros((24, 53), dtype=np.float32)
    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
    lstate = None

    actions_seq: List[str] = []
    abstained = False
    outage_steps = 0
    w_events = 0
    prev_w = False
    u_roi_start: Optional[float] = None
    u_roi_end: float = 0.0
    revealed_hidden = False
    latencies_ms: List[float] = []
    rng = np.random.default_rng(seed + 1337)

    # Cache single-replan 340-dim embedding & per-sequence 27-dim maneuver vectors so replans stay <25ms
    emb_cache: Dict[str, Optional[np.ndarray]] = {"mean": None, "m_vecs": None}
    seq_vec_cache: Dict[Tuple[str, ...], np.ndarray] = {}

    def _encode_seqs_cached(seqs_list: List[Tuple[str, ...]]) -> np.ndarray:
        missing = [sq for sq in seqs_list if sq not in seq_vec_cache]
        if missing:
            arr_m = encode_maneuver_batch(missing).astype(np.float32)
            for sq, vec in zip(missing, arr_m):
                seq_vec_cache[sq] = vec
        return np.stack([seq_vec_cache[sq] for sq in seqs_list], axis=0)

    # Pre-warm SciPy EDT, OpenBLAS ensemble encoder, & maneuver vectors cleanly before episode control loop
    from scipy.ndimage import distance_transform_edt as _warm_edt
    _warm_edt(np.ones((8, 8), dtype=bool))
    _ = ens.encode_once(seq_buf)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    if use_phase_e_lat:
        _encode_seqs_cached([sq for _nm, sq in build_phase_e_sensing_lattice(0.0)])

    with _spawn_episode_sim(spec) as sim:
        for t in range(horizon):
            t0 = perf_counter() if measure_timing else 0.0
            obs = sim.observe()
            irep = mon.step(obs, imu_enabled=imu_enabled)
            if not irep.camera_healthy:
                outage_steps += 1
            cap = obs.get("capture_s")
            if irep.camera_healthy and cap is not None and cap != last_cap:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                last_cap = cap
            s1 = sb1.update(obs)
            s2 = sb2.update(
                obs,
                delta_yaw_rad=irep.delta_yaw_rad,
                heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                res_motion_cols=vo.get("col_flow"),
                action_cmd=prev,
            )
            occ.update(obs, prev, s2, irep, compute_metrics=False)
            ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if irep.camera_healthy else {
                "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0
            }
            f24, lstate = extract_features_v3(obs, s1, s2, vo, ipm, lstate, 0.05)
            sp13 = np.asarray(vo.get("spatial_bio_13", np.zeros(13)), dtype=np.float32)
            tk16 = tracker.step(obs, occ, irep, 0.05)
            feat53 = np.concatenate([np.asarray(f24, dtype=np.float32), sp13, np.asarray(tk16, dtype=np.float32)], axis=0)
            seq_buf = np.roll(seq_buf, shift=-1, axis=0)
            seq_buf[-1] = feat53

            if t == 0:
                u_roi_start = float(compute_fixed_roi(occ, float(obs["time_s"]))["u_task_roi"])
            elif t == horizon - 1:
                u_roi_end = float(compute_fixed_roi(occ, float(obs["time_s"]))["u_task_roi"])

            if irep.camera_healthy and spec["backend"] == "phase_e" and sc.startswith("recoverable_"):
                pos, yaw = sim.pose()
                if _fov_sees_behind_baffle((pos[0], pos[1], yaw), hidden_side):
                    revealed_hidden = True

            def _maneuver_scorer(evaluated):
                embs = ens.encode_once(seq_buf)
                emb_cache["mean"] = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                seqs = [tuple(sq) for _nm, sq, _r in evaluated]
                m_vecs = _encode_seqs_cached(seqs)
                emb_cache["m_vecs"] = m_vecs
                dec = ens.decode_batch(embs, m_vecs)
                r24 = dec["r24_mean"]
                prog = dec["prog_mean"]
                return {nm: {"r24": float(r24[i]), "prog": float(prog[i])} for i, (nm, _sq, _r) in enumerate(evaluated)}

            def _causal_scorer(evaluated, occ_m, b_snap, int_r, _vo, _mp):
                if ctrl_name == "PhaseE_Recovery_Disabled":
                    return None
                if ctrl_name == "PhaseE_Brake_Hold":
                    return evaluate_causal_candidates(evaluated, occ_m, b_snap, int_r, mode="brake_hold")
                if ctrl_name == "PhaseE_Random_Scan":
                    return evaluate_causal_candidates(evaluated, occ_m, b_snap, int_r, mode="random_scan", rng=rng)
                if ctrl_name == "PhaseE_Naive_IG":
                    return evaluate_causal_candidates(evaluated, occ_m, b_snap, int_r, mode="naive_ig")
                if ctrl_name == "PhaseE_Causal_VOI":
                    return evaluate_causal_candidates(evaluated, occ_m, b_snap, int_r, mode="causal_voi")
                if ctrl_name in ("PhaseE_Learned_Causal", "PhaseE_Protected_Causal"):
                    m_vecs = emb_cache["m_vecs"]
                    if m_vecs is None or m_vecs.shape[0] != len(evaluated):
                        m_vecs = _encode_seqs_cached([tuple(sq) for _nm, sq, _r in evaluated])
                    emb_m = emb_cache["mean"]
                    if emb_m is None:
                        emb_m = np.mean(np.stack(ens.encode_once(seq_buf), axis=0), axis=0).astype(np.float32)
                    return evaluate_learned_causal_candidates(evaluated, occ_m, b_snap, int_r, emb_m, m_vecs, rec_pred)
                return None

            extra = build_phase_e_sensing_lattice(float(occ.pose[2])) if use_phase_e_lat else None
            c_fn = None if ctrl_name in ("Frozen_Cond_D_Bio", "PhaseE_Recovery_Disabled") else _causal_scorer

            act, reason = planner.step(
                obs, occ, s2, irep, vo, prev_action=prev, ipm_out=ipm,
                maneuver_scorer=_maneuver_scorer,
                deadline_ms=deadline_ms,
                extra_candidates=extra,
                causal_scorer=c_fn,
            )
            if p711 is not None:
                act_p, rsn_p = p711.step(obs, occ, s2, irep, vo, prev_action=prev, ipm_out=ipm)
                if ("emergency" in rsn_p or "tactile" in rsn_p or "outage" in rsn_p or "looming" in rsn_p) and act_p == "brake":
                    act, reason = act_p, rsn_p

            if measure_timing:
                latencies_ms.append((perf_counter() - t0) * 1000.0)

            mon.record_action(act, not irep.camera_healthy)
            actions_seq.append(act)
            if "abstain" in reason:
                abstained = True
            w_now = bool(obs.get("whisker_left") or obs.get("whisker_right"))
            if w_now and not prev_w:
                w_events += 1
            prev_w = w_now
            sim.step(act)
            prev = act

        ev = sim.evaluator()

    body_col = int(ev.get("body_contact_events", ev.get("body_collisions", 0)))
    x_m = float(ev["x_m"])
    y_m = float(ev["y_m"])
    cls = _classify_phase_e(sc, x_m, y_m, body_col, w_events, abstained, outage_steps, actions_seq, u_roi_start or 0.0, u_roi_end)
    cls.update({
        "seed": seed,
        "variant": spec.get("variant", "default"),
        "hidden_side": hidden_side,
        "horizon": horizon,
        "revealed_hidden": bool(revealed_hidden or (x_m >= 0.76 and body_col == 0)),
        "delta_u_roi": float((u_roi_start or 0.0) - u_roi_end),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "max_latency_ms": float(np.max(latencies_ms)) if latencies_ms else 0.0,
        "missed_50ms": int(sum(1 for l in latencies_ms if l > 50.0)),
    })
    return cls


def _worker_task(arg: Tuple[str, dict]) -> Tuple[str, dict]:
    ctrl_name, spec = arg
    return ctrl_name, run_single_episode(ctrl_name, spec)


def summarize_controller(rows: List[dict], baseline_rows: Optional[List[dict]] = None) -> dict:
    n = len(rows)
    goals = sum(1 for r in rows if r["collision_free_goal_completion"])
    col_eps = sum(1 for r in rows if r["body_collisions"] > 0)
    col_events = sum(int(r["body_collisions"]) for r in rows)
    app_abs = sum(1 for r in rows if r["appropriate_abstention"])
    unn_abs = sum(1 for r in rows if r["unnecessary_abstention"])
    stalls = sum(1 for r in rows if r["permanent_stall"])
    mean_x = float(np.mean([r["x_m"] for r in rows])) if n else 0.0

    rec_rows = [r for r in rows if r["scenario"].startswith("recoverable_")]
    rec_goals = sum(1 for r in rec_rows if r["collision_free_goal_completion"])
    rec_reveal = sum(1 for r in rec_rows if r["revealed_hidden"])
    rec_cols = sum(1 for r in rec_rows if r["body_collisions"] > 0)
    rec_du = float(np.mean([r["delta_u_roi"] for r in rec_rows])) if rec_rows else 0.0

    by_sc: Dict[str, dict] = {}
    for sc in sorted({r["scenario"] for r in rows}):
        sub = [r for r in rows if r["scenario"] == sc]
        by_sc[sc] = {
            "episodes": len(sub),
            "goals": sum(1 for r in sub if r["collision_free_goal_completion"]),
            "collision_episodes": sum(1 for r in sub if r["body_collisions"] > 0),
            "total_body_collision_events": sum(int(r["body_collisions"]) for r in sub),
            "appropriate_abstentions": sum(1 for r in sub if r["appropriate_abstention"]),
            "unnecessary_abstentions": sum(1 for r in sub if r["unnecessary_abstention"]),
            "stalls": sum(1 for r in sub if r["permanent_stall"]),
            "mean_x_m": round(float(np.mean([r["x_m"] for r in sub])), 4),
            "mean_delta_u_roi": round(float(np.mean([r["delta_u_roi"] for r in sub])), 4),
            "reveal_count": sum(1 for r in sub if r["revealed_hidden"]),
        }

    paired = None
    if baseline_rows is not None:
        gains = losses = ties = 0
        for r, b in zip(rows, baseline_rows):
            rg, bg = bool(r["collision_free_goal_completion"]), bool(b["collision_free_goal_completion"])
            if rg and not bg:
                gains += 1
            elif bg and not rg:
                losses += 1
            else:
                ties += 1
        paired = {"gains": gains, "losses": losses, "ties": ties}

    return {
        "overall": {
            "episodes": n,
            "collision_free_goals": goals,
            "collision_episodes": col_eps,
            "total_body_collision_events": col_events,
            "appropriate_abstentions": app_abs,
            "unnecessary_abstentions": unn_abs,
            "stalls": stalls,
            "mean_x_m": round(mean_x, 4),
            "recoverable_episodes": len(rec_rows),
            "recoverable_goals": rec_goals,
            "recoverable_collision_episodes": rec_cols,
            "recoverable_reveal_count": rec_reveal,
            "recoverable_mean_delta_u_roi": round(rec_du, 4),
            "paired_vs_frozen_cond_d": paired,
        },
        "by_scenario": by_sc,
    }


def run_1760_serial_timing(ens: PortableManeuverEnsemble, rec_pred: PortableRecoverabilityPredictor) -> dict:
    """Task 9: Exact 20-episode 1,760-tick serial timing (10x96 + 10x80) plus deadline_ms=0 fallback check."""
    timing_panel = []
    for s in range(893000, 893004):
        timing_panel.append({"scenario": "recoverable_blindspot_obs", "backend": "phase_e", "variant": "hazard" if s % 2 else "clear", "hidden_side": 1 if s % 2 else -1, "horizon": 96, "seed": s})
    for s in range(893010, 893016):
        timing_panel.append({"scenario": "forklift", "backend": "real_world", "horizon": 96, "seed": s})
    for s in range(893020, 893024):
        timing_panel.append({"scenario": "looming_post", "backend": "rover_sim", "horizon": 80, "seed": s})
    for s in range(893030, 893034):
        timing_panel.append({"scenario": "lab_glass_wall", "backend": "real_world", "horizon": 80, "seed": s})
    for s in range(893040, 893042):
        timing_panel.append({"scenario": "irrecoverable_occlusion", "backend": "phase_e", "variant": "hazard", "hidden_side": 1, "horizon": 80, "seed": s})

    assert sum(p["horizon"] for p in timing_panel) == 1760, f"Expected 1760 ticks, got {sum(p['horizon'] for p in timing_panel)}"
    results = {}
    for ctrl in ("PhaseE_Causal_VOI", "PhaseE_Learned_Causal", "PhaseE_Protected_Causal"):
        ep_res = [run_single_episode(ctrl, sp, ens=ens, rec_pred=rec_pred, measure_timing=True) for sp in timing_panel]
        worst_p95 = max(r["p95_latency_ms"] for r in ep_res)
        worst_seed = max(ep_res, key=lambda r: r["p95_latency_ms"])["seed"]
        results[ctrl] = {
            "episodes": len(ep_res),
            "total_ticks": sum(r["horizon"] for r in ep_res),
            "missed_50ms_deadlines": sum(r["missed_50ms"] for r in ep_res),
            "worst_episode_p95_ms": round(worst_p95, 3),
            "worst_episode_seed": int(worst_seed),
            "max_latency_ms": round(max(r["max_latency_ms"] for r in ep_res), 3),
        }

    # Deadline=0 fallback check: must complete without error and stay collision-free
    fb = run_single_episode("PhaseE_Learned_Causal", timing_panel[0], ens=ens, rec_pred=rec_pred, deadline_ms=0.0, measure_timing=True)
    results["deadline_0ms_fallback_check"] = {
        "seed": fb["seed"],
        "scenario": fb["scenario"],
        "body_collisions": fb["body_collisions"],
        "x_m": round(fb["x_m"], 4),
        "p95_latency_ms": round(fb["p95_latency_ms"], 3),
        "completed_cleanly": True,
    }
    return results


def main() -> None:
    t0 = perf_counter()
    out_dir = ROOT / "runs" / "p712-phase-e"
    out_dir.mkdir(parents=True, exist_ok=True)
    w_d = ROOT / "runs" / "p712-phase-d" / "weights_cond_D.npz"
    w_e = out_dir / "weights_phase_e_rec.npz"

    manifest = confirm_e_manifest()
    (out_dir / "confirm_e_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ctrls = [
        "Frozen_Cond_D_Bio",
        "PhaseE_Recovery_Disabled",
        "PhaseE_Brake_Hold",
        "PhaseE_Random_Scan",
        "PhaseE_Naive_IG",
        "PhaseE_Causal_VOI",
        "PhaseE_Learned_Causal",
        "PhaseE_Protected_Causal",
    ]
    tasks = [(c, sp) for c in ctrls for sp in manifest]
    workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    by_ctrl: Dict[str, List[dict]] = {c: [] for c in ctrls}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(w_d), str(w_e))) as pool:
        for c, row in pool.map(_worker_task, tasks, chunksize=4):
            by_ctrl[c].append(row)

    base_rows = by_ctrl["Frozen_Cond_D_Bio"]
    summaries = {c: summarize_controller(by_ctrl[c], baseline_rows=(None if c == "Frozen_Cond_D_Bio" else base_rows)) for c in ctrls}
    (out_dir / "phase_e_confirm_eval.json").write_text(
        json.dumps({"controllers": summaries, "raw_rows": by_ctrl}, indent=2), encoding="utf-8"
    )

    # Serial 1,760-tick timing on main thread
    arr_d = dict(np.load(w_d))
    arr_e = dict(np.load(w_e))
    ens = PortableManeuverEnsemble(arr_d, arch_prefix="BioManeuverC", seeds=(7, 17, 27))
    rec_pred = PortableRecoverabilityPredictor(arr_e)
    serial_res = run_1760_serial_timing(ens, rec_pred)
    (out_dir / "phase_e_1760_serial_timing.json").write_text(json.dumps(serial_res, indent=2), encoding="utf-8")

    print(json.dumps({
        "elapsed_s": round(perf_counter() - t0, 2),
        "episodes_per_ctrl": len(manifest),
        "overall": {c: summaries[c]["overall"] for c in ctrls},
        "serial_timing_1760": serial_res,
    }, indent=2))


if __name__ == "__main__":
    main()
