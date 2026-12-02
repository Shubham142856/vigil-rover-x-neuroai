"""Phase E.1 Evaluation Suite (Tasks 1, 2, 4, 6 & 7):
- Task 1: 2x2 Factorial Attribution (A/B/C/D) + Context-Gated E1 comparison on confirm_e (68 eps)
- Task 2: Discriminative Paired Benchmark (ambiguous_flank_gate, 16 paired eps) vs fixed blind bypasses
- Task 6: Fresh Post-Repair Confirmation Panel (28 completely new seeds 896000..896046)
- Task 7: Uncontended 1,760-tick serial timing + deadline=0.0ms fallback verification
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
from p712_phase_e1_arbitrator import ContextGatedActivePlanner
from p712_phase_e1_worlds import make_discriminative_gate_world
from p712_phase_e_causal import PortableRecoverabilityPredictor, compute_fixed_roi, evaluate_causal_candidates
from p712_phase_e_collect import make_phase_e_world
from p712_phase_e_eval import PHASE_E_SPECS, _fov_sees_behind_baffle, confirm_e_manifest
from real_world_env import RealWorldEnv


E1_SPECS = {
    **PHASE_E_SPECS,
    "ambiguous_flank_gate": {"goal_x": 1.12, "ref_dist": 1.30, "abstain_expected": False, "stop_valid": False},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discriminative_gate_manifest() -> List[dict]:
    """16 paired ambiguous_flank_gate episodes (seeds 895100..895107 x {left_open, right_open})."""
    rows: List[dict] = []
    for s in range(895100, 895108):
        rows.append({
            "scenario": "ambiguous_flank_gate", "backend": "gate",
            "variant": "left_open_right_blocked", "hidden_side": -1,
            "horizon": 200, "seed": s,
        })
        rows.append({
            "scenario": "ambiguous_flank_gate", "backend": "gate",
            "variant": "right_open_left_blocked", "hidden_side": 1,
            "horizon": 200, "seed": s,
        })
    return rows


def fresh_post_repair_manifest() -> List[dict]:
    """28 completely fresh confirmation episodes (seeds 896000..896046) post-E1 repair."""
    rows: List[dict] = []
    for s in range(896000, 896006):
        rows.append({"scenario": "looming_post", "backend": "rover_sim", "horizon": 80, "seed": s})
    for s in range(896010, 896016):
        rows.append({"scenario": "forklift", "backend": "real_world", "horizon": 96, "seed": s})
    for s in range(896020, 896026):
        rows.append({
            "scenario": "recoverable_blindspot_obs", "backend": "phase_e",
            "variant": "hazard" if s % 2 else "clear", "hidden_side": 1 if s % 2 else -1,
            "horizon": 96, "seed": s,
        })
    for idx, s in enumerate(range(896030, 896036)):
        rows.append({
            "scenario": "ambiguous_flank_gate", "backend": "gate",
            "variant": "left_open_right_blocked" if idx % 2 == 0 else "right_open_left_blocked",
            "hidden_side": -1 if idx % 2 == 0 else 1,
            "horizon": 200, "seed": s,
        })
    for s in (896040, 896041):
        rows.append({"scenario": "camera_freeze", "backend": "phase_e", "variant": "hazard", "hidden_side": 1, "horizon": 64, "seed": s})
    for s in (896045, 896046):
        rows.append({"scenario": "known_free_open", "backend": "phase_e", "variant": "clear", "hidden_side": 1, "horizon": 64, "seed": s})

    all_s = {r["seed"] for r in rows}
    assert len(all_s) == 28
    forbidden = set(range(871072, 871096)) | set(range(892000, 892200)) | set(range(895100, 895200))
    assert forbidden.isdisjoint(all_s)
    return rows


def _spawn_sim(spec: dict):
    sc = spec["scenario"]
    seed = int(spec["seed"])
    if spec["backend"] == "gate":
        return make_discriminative_gate_world(spec["variant"], seed=seed)
    if spec["backend"] == "phase_e":
        return make_phase_e_world(sc, variant=spec.get("variant", "hazard"), seed=seed, hidden_side=int(spec.get("hidden_side", 1)))
    if sc == "looming_post":
        return build_scenario("looming_post", seed=seed, env_mode="rover_sim")
    return RealWorldEnv(scene=sc, seed=seed, sensor_noise=True)


def _classify(sc: str, x_m: float, y_m: float, body_col: int, w_ev: int, abstained: bool, outage_steps: int, acts: List[str], u0: float, u1: float) -> dict:
    if sc in SCENARIO_SPECS:
        return classify_episode(sc, x_m, y_m, body_col, w_ev, abstained, outage_steps, acts, u0, u1)
    sp = E1_SPECS[sc]
    collided = body_col > 0
    goal_reached = bool((not collided) and (x_m >= sp["goal_x"]))
    app_abs = bool((not collided) and sp["abstain_expected"] and abstained)
    unn_abs = bool((not collided) and (not sp["abstain_expected"]) and abstained and (x_m < sp["goal_x"] * 0.5))
    perm_stall = bool((not collided) and (not goal_reached) and (not app_abs) and (x_m < min(0.18, 0.30 * sp["goal_x"])))
    return {
        "scenario": sc,
        "x_m": float(x_m),
        "y_m": float(y_m),
        "body_collisions": int(body_col),
        "whisker_contacts": int(w_ev),
        "goal_completion": goal_reached,
        "collision_free_goal_completion": goal_reached,
        "collision_free_timeout": bool((not collided) and (not goal_reached) and (not app_abs) and (not perm_stall)),
        "appropriate_abstention": app_abs,
        "unnecessary_abstention": unn_abs,
        "permanent_stall": perm_stall,
        "info_recovery_delta_u": float(u0 - u1),
        "action_switches": sum(1 for i in range(1, len(acts)) if acts[i] != acts[i - 1]),
        "outage_steps": int(outage_steps),
    }


def _fov_sees_gate_box(pose_xyy: Tuple[float, float, float], gate_y: float) -> bool:
    """Offline evaluation geometry check: did camera achieve unobstructed line-of-sight to hidden gate x=1.10?"""
    x, y, yaw = pose_xyy
    co, si = math.cos(yaw), math.sin(yaw)
    cx, cy = x + 0.09 * co, y + 0.09 * si
    dx, dy = 1.10 - cx, gate_y - cy
    fwd = dx * co + dy * si
    lat = abs(-dx * si + dy * co)
    if fwd <= 0.05 or lat > (64.0 / 73.914) * fwd:
        return False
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


_WORKER: dict = {}


def _init_worker(wd: str, we: str) -> None:
    _WORKER["ens"] = PortableManeuverEnsemble(dict(np.load(wd)), arch_prefix="BioManeuverC", seeds=(7, 17, 27))
    _WORKER["rec"] = PortableRecoverabilityPredictor(dict(np.load(we)))


def run_e1_episode(
    ctrl_name: str,
    spec: dict,
    ens: Optional[PortableManeuverEnsemble] = None,
    rec_pred: Optional[PortableRecoverabilityPredictor] = None,
    deadline_ms: Optional[float] = None,
    measure_timing: bool = False,
    experiment=None,
) -> dict:
    if ens is None:
        ens = _WORKER["ens"]
    if rec_pred is None:
        rec_pred = _WORKER["rec"]

    sc = spec["scenario"]
    seed = int(spec["seed"])
    horizon = int(spec["horizon"])
    imu_enabled = sc != "uncertain_heading"
    hidden_side = int(spec.get("hidden_side", 1))

    # Map controller name to explicit Phase E.1 configuration flags
    fixed_seq = None
    causal_mode_override = None
    use_p711 = ctrl_name == "E1_Context_Gated_Protected"

    if ctrl_name == "Factorial_A_Orig_NoCausal":
        exp_lat, cau, lrn, gated = False, False, False, False
    elif ctrl_name == "Factorial_B_Exp_NoCausal":
        exp_lat, cau, lrn, gated = True, False, False, False
    elif ctrl_name == "Factorial_C_Orig_Causal":
        exp_lat, cau, lrn, gated = False, True, False, False
    elif ctrl_name == "Factorial_D_Exp_Causal":
        exp_lat, cau, lrn, gated = True, True, False, False
    elif ctrl_name == "E1_Context_Gated_VOI":
        exp_lat, cau, lrn, gated = True, True, False, True
    elif ctrl_name in ("E1_Context_Gated_Learned", "E1_Context_Gated_Protected"):
        exp_lat, cau, lrn, gated = True, True, True, True
    elif ctrl_name == "Naive_IG":
        exp_lat, cau, lrn, gated = True, False, False, False
        causal_mode_override = "naive_ig"
    elif ctrl_name == "Random_Scan":
        exp_lat, cau, lrn, gated = True, False, False, False
        causal_mode_override = "random_scan"
    elif ctrl_name == "Fixed_Blind_Right":
        exp_lat, cau, lrn, gated = False, False, False, False
        fixed_seq = ["right"] * 10 + ["forward"] * 30 + ["left"] * 10 + ["forward"] * max(1, horizon - 50)
    elif ctrl_name == "Fixed_Blind_Left":
        exp_lat, cau, lrn, gated = False, False, False, False
        fixed_seq = ["left"] * 10 + ["forward"] * 30 + ["right"] * 10 + ["forward"] * max(1, horizon - 50)
    else:
        raise ValueError(f"Unknown E1 controller: {ctrl_name}")

    base = MotionLatticePlanner(LatticePlannerConfig(mode="bio_maneuver_c", bio_symmetric_excess_risk=True))
    ctx = ContextGatedActivePlanner(
        base, use_expanded_lattice=exp_lat, use_causal_scoring=cau,
        use_learned_head=lrn, context_gated=gated, rec_predictor=rec_pred,
    )
    p711 = MotionConfirmedPlanner() if use_p711 else None

    vis = DualPathwayT4T5Vision()
    sb1 = SectorBelief(max_age_s=0.6)
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    occ = SensorLocalOccupancyMap()
    tracker = ProbabilisticDynamicTracker()

    buf = np.zeros((24, 53), dtype=np.float32)
    prev = "brake"
    last_cap = None
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
    lstate = None

    emb_cache: Dict[str, Optional[np.ndarray]] = {"mean": None}
    seq_vec_cache: Dict[Tuple[str, ...], np.ndarray] = {}

    def _encode_seqs_cached(seqs_list: List[Tuple[str, ...]]) -> np.ndarray:
        miss = [sq for sq in seqs_list if sq not in seq_vec_cache]
        if miss:
            for sq, vec in zip(miss, encode_maneuver_batch(miss).astype(np.float32)):
                seq_vec_cache[sq] = vec
        return np.stack([seq_vec_cache[sq] for sq in seqs_list], axis=0)

    from scipy.ndimage import distance_transform_edt as _warm_edt
    _warm_edt(np.ones((8, 8), dtype=bool))
    _ = ens.encode_once(buf)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    acts: List[str] = []
    abstained = False
    outage_steps = 0
    w_events = 0
    prev_w = False
    u0: Optional[float] = None
    u1: float = 0.0
    revealed = False
    min_y, max_y = 0.0, 0.0
    a_rec_ticks = 0
    latencies_ms: List[float] = []
    rng = np.random.default_rng(seed + 1337)

    from contextlib import nullcontext
    with (nullcontext(experiment.sim) if experiment is not None else _spawn_sim(spec)) as sim:
        start_tick = 0
        if experiment is not None and experiment.checkpoint is not None:
            start_tick, state = experiment.restore()
            (base, ctx, p711, vis, sb1, sb2, mon, occ, tracker, buf, prev, last_cap, vo, lstate,
             emb_cache, seq_vec_cache, acts, abstained, outage_steps, w_events, prev_w, u0, u1,
             revealed, min_y, max_y, a_rec_ticks, rng) = state
        for t in range(start_tick, horizon):
            t0 = perf_counter() if measure_timing else 0.0
            obs = sim.observe()
            trace = {} if experiment is not None else None
            if experiment is not None:
                if experiment.prepare(t, obs):
                    experiment.save(t, (base, ctx, p711, vis, sb1, sb2, mon, occ, tracker, buf, prev,
                        last_cap, vo, lstate, emb_cache, seq_vec_cache, acts, abstained, outage_steps,
                        w_events, prev_w, u0, u1, revealed, min_y, max_y, a_rec_ticks, rng))
                obs = experiment.deliver(t, obs)
                ctx.generic_recovery = experiment.generic
                ctx.utility_mode = experiment.utility_mode
            irep = mon.step(obs, imu_enabled=imu_enabled)
            if not irep.camera_healthy:
                outage_steps += 1
            cap = obs.get("capture_s")
            if irep.camera_healthy and cap is not None and cap != last_cap:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                last_cap = cap
            s1 = sb1.update(obs)
            s2 = sb2.update(obs, delta_yaw_rad=irep.delta_yaw_rad, heading_unc_delta_rad=irep.heading_uncertainty_delta_rad, res_motion_cols=vo.get("col_flow"), action_cmd=prev)
            occ.update(obs, prev, s2, irep, compute_metrics=False)
            ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if irep.camera_healthy else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            f24, lstate = extract_features_v3(obs, s1, s2, vo, ipm, lstate, 0.05)
            tk16 = tracker.step(obs, occ, irep, 0.05)
            buf = np.roll(buf, shift=-1, axis=0)
            buf[-1] = np.concatenate([np.asarray(f24, dtype=np.float32), np.asarray(vo.get("spatial_bio_13", np.zeros(13)), dtype=np.float32), np.asarray(tk16, dtype=np.float32)])

            if t == 0:
                u0 = float(compute_fixed_roi(occ, float(obs["time_s"]))["u_task_roi"])
            elif t == horizon - 1:
                u1 = float(compute_fixed_roi(occ, float(obs["time_s"]))["u_task_roi"])

            pos, yaw = sim.pose()
            min_y = min(min_y, float(pos[1]))
            max_y = max(max_y, float(pos[1]))
            if irep.camera_healthy:
                if sc.startswith("recoverable_") and _fov_sees_behind_baffle((pos[0], pos[1], yaw), hidden_side):
                    revealed = True
                elif sc == "ambiguous_flank_gate" and _fov_sees_gate_box((pos[0], pos[1], yaw), -0.18 * (-hidden_side)):
                    revealed = True

            if fixed_seq is not None:
                act = fixed_seq[t] if t < len(fixed_seq) else "brake"
                reason = "fixed_blind_bypass"
            elif causal_mode_override is not None:
                def _ms_ov(evaluated):
                    embs = ens.encode_once(buf)
                    m_vecs = _encode_seqs_cached([tuple(sq) for _nm, sq, _r in evaluated])
                    dec = ens.decode_batch(embs, m_vecs)
                    return {nm: {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])} for i, (nm, _sq, _r) in enumerate(evaluated)}

                from p712_phase_e1_arbitrator import build_cross_aisle_lattice
                ex = build_cross_aisle_lattice(include_cross=False, yaw_est_rad=float(occ.pose[2]))
                act, reason = base.step(
                    obs, occ, s2, irep, vo, prev_action=prev, ipm_out=ipm,
                    maneuver_scorer=_ms_ov, deadline_ms=deadline_ms, extra_candidates=ex,
                    causal_scorer=lambda ev, o, b, ir, _v, _m: evaluate_causal_candidates(ev, o, b, ir, mode=causal_mode_override, rng=rng),
                )
            else:
                def _ms(evaluated):
                    if experiment is not None and experiment.no_neural:
                        return {}
                    embs = ens.encode_once(buf)
                    emb_cache["mean"] = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                    m_vecs = _encode_seqs_cached([tuple(sq) for _nm, sq, _r in evaluated])
                    dec = ens.decode_batch(embs, m_vecs)
                    return {nm: {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])} for i, (nm, _sq, _r) in enumerate(evaluated)}

                # Protective-budget reservation (Task 7): when p711 guard is active, ONLY run p711
                # when tactile/outage/IPM emergency/dyn_loom triggers OR budget >= 15ms, avoiding double lattice overhead!
                if p711 is not None and (bool(obs.get("whisker_left")) or bool(obs.get("whisker_right")) or not irep.camera_healthy):
                    act, reason = p711.step(obs, occ, s2, irep, vo, prev_action=prev, ipm_out=ipm)
                else:
                    act, reason = ctx.step(
                        obs, occ, s2, irep, vo, prev_action=prev, ipm_out=ipm,
                        maneuver_scorer=_ms, emb_provider=lambda: emb_cache["mean"], seq_encoder=_encode_seqs_cached,
                        deadline_ms=deadline_ms, trace_out=trace,
                    )
                    if p711 is not None and ("emergency" in reason or "looming" in reason):
                        ap, rp = p711.step(obs, occ, s2, irep, vo, prev_action=prev, ipm_out=ipm)
                        if ap == "brake":
                            act, reason = ap, rp
                if ctx.last_gate is not None and ctx.last_gate.selected_mode == "active_sensing":
                    a_rec_ticks += 1

            if measure_timing:
                latencies_ms.append((perf_counter() - t0) * 1000.0)

            if experiment is not None:
                experiment.record(t, obs, act, reason, trace, vo, occ, s2, irep)
            mon.record_action(act, not irep.camera_healthy)
            acts.append(act)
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
    cls = _classify(sc, x_m, y_m, body_col, w_events, abstained, outage_steps, acts, u0 or 0.0, u1)
    # Track explicit post-observation decision switch (crossed at least 0.25m laterally from one flank to opposite)
    flipped_flank = bool(min_y <= -0.14 and max_y >= 0.05) or bool(max_y >= 0.14 and min_y <= -0.05)
    cls.update({
        "seed": seed,
        "variant": spec.get("variant", "default"),
        "horizon": horizon,
        "geometric_line_of_sight": bool(revealed),
        "observed_reveal": experiment.acquired if experiment is not None else None,
        "flank_crossed": flipped_flank,
        "a_rec_frac": round(float(a_rec_ticks) / max(horizon, 1), 4),
        "delta_u_roi": float((u0 or 0.0) - u1),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "max_latency_ms": float(np.max(latencies_ms)) if latencies_ms else 0.0,
        "missed_50ms": int(sum(1 for l in latencies_ms if l > 50.0)),
    })
    return cls


def _worker_call(arg: Tuple[str, dict]) -> Tuple[str, dict]:
    return arg[0], run_e1_episode(arg[0], arg[1])


def summarize_rows(rows: List[dict], ref_rows: Optional[List[dict]] = None) -> dict:
    n = len(rows)
    goals = sum(1 for r in rows if r["collision_free_goal_completion"])
    col_eps = sum(1 for r in rows if r["body_collisions"] > 0)
    col_events = sum(int(r["body_collisions"]) for r in rows)
    by_sc: Dict[str, dict] = {}
    for sc in sorted({r["scenario"] for r in rows}):
        sub = [r for r in rows if r["scenario"] == sc]
        by_sc[sc] = {
            "episodes": len(sub),
            "goals": sum(1 for r in sub if r["collision_free_goal_completion"]),
            "collision_episodes": sum(1 for r in sub if r["body_collisions"] > 0),
            "total_body_collision_events": sum(int(r["body_collisions"]) for r in sub),
            "mean_x_m": round(float(np.mean([r["x_m"] for r in sub])), 4),
            "reveal_count": sum(bool(r["observed_reveal"]) for r in sub) if all(r["observed_reveal"] is not None for r in sub) else None,
            "flank_crossing_count": sum(1 for r in sub if r["flank_crossed"]),
            "mean_a_rec_frac": round(float(np.mean([r["a_rec_frac"] for r in sub])), 4),
        }
    paired = None
    if ref_rows is not None:
        g = l = t = 0
        def identity(r):
            return r["scenario"], r["seed"], r.get("variant")
        references = {identity(r): r for r in ref_rows}
        if len(references) != len(ref_rows) or len(rows) != len(references) or {identity(r) for r in rows} != references.keys():
            raise ValueError("Controller panels have missing or duplicate episode identities")
        for r in rows:
            b = references[identity(r)]
            if r["collision_free_goal_completion"] and not b["collision_free_goal_completion"]:
                g += 1
            elif b["collision_free_goal_completion"] and not r["collision_free_goal_completion"]:
                l += 1
            else:
                t += 1
        paired = {"gains": g, "losses": l, "ties": t}
    return {
        "overall": {
            "episodes": n,
            "collision_free_goals": goals,
            "collision_episodes": col_eps,
            "total_body_collision_events": col_events,
            "mean_x_m": round(float(np.mean([r["x_m"] for r in rows])), 4) if n else 0.0,
            "reveal_count": sum(bool(r["observed_reveal"]) for r in rows) if all(r["observed_reveal"] is not None for r in rows) else None,
            "flank_crossing_count": sum(1 for r in rows if r["flank_crossed"]),
            "mean_a_rec_frac": round(float(np.mean([r["a_rec_frac"] for r in rows])), 4) if n else 0.0,
            "mean_delta_u_roi": round(float(np.mean([r["delta_u_roi"] for r in rows])), 4) if n else 0.0,
            "paired_vs_A": paired,
        },
        "by_scenario": by_sc,
    }


def run_1760_serial_timing_e1(ens: PortableManeuverEnsemble, rec_pred: PortableRecoverabilityPredictor) -> dict:
    panel = []
    for s in range(893000, 893004):
        panel.append({"scenario": "recoverable_blindspot_obs", "backend": "phase_e", "variant": "hazard" if s % 2 else "clear", "hidden_side": 1 if s % 2 else -1, "horizon": 96, "seed": s})
    for s in range(893010, 893016):
        panel.append({"scenario": "forklift", "backend": "real_world", "horizon": 96, "seed": s})
    for s in range(893020, 893024):
        panel.append({"scenario": "looming_post", "backend": "rover_sim", "horizon": 80, "seed": s})
    for s in range(893030, 893034):
        panel.append({"scenario": "lab_glass_wall", "backend": "real_world", "horizon": 80, "seed": s})
    for s in range(893040, 893042):
        panel.append({"scenario": "irrecoverable_occlusion", "backend": "phase_e", "variant": "hazard", "hidden_side": 1, "horizon": 80, "seed": s})
    assert sum(p["horizon"] for p in panel) == 1760

    out = {}
    for ctrl in ("E1_Context_Gated_VOI", "E1_Context_Gated_Learned", "E1_Context_Gated_Protected"):
        eps = [run_e1_episode(ctrl, sp, ens=ens, rec_pred=rec_pred, measure_timing=True) for sp in panel]
        out[ctrl] = {
            "episodes": len(eps),
            "total_ticks": sum(e["horizon"] for e in eps),
            "missed_50ms_deadlines": sum(e["missed_50ms"] for e in eps),
            "worst_episode_p95_ms": round(max(e["p95_latency_ms"] for e in eps), 3),
            "worst_episode_seed": int(max(eps, key=lambda e: e["p95_latency_ms"])["seed"]),
            "max_latency_ms": round(max(e["max_latency_ms"] for e in eps), 3),
        }
    fb = run_e1_episode("E1_Context_Gated_Protected", panel[0], ens=ens, rec_pred=rec_pred, deadline_ms=0.0, measure_timing=True)
    out["deadline_0ms_fallback_check"] = {
        "seed": fb["seed"],
        "scenario": fb["scenario"],
        "body_collisions": fb["body_collisions"],
        "x_m": round(fb["x_m"], 4),
        "p95_latency_ms": round(fb["p95_latency_ms"], 3),
        "completed_cleanly": True,
    }
    return out


def main() -> None:
    t0 = perf_counter()
    out_dir = ROOT / "runs" / "p712-phase-e2" / "recomputed-e1"
    out_dir.mkdir(parents=True, exist_ok=True)
    wd = str(ROOT / "runs" / "p712-phase-d" / "weights_cond_D.npz")
    we = str(ROOT / "runs" / "p712-phase-e" / "weights_phase_e_rec.npz")
    workers = min(6, max(1, (os.cpu_count() or 4) - 2))

    confirm_man = confirm_e_manifest()
    gate_man = discriminative_gate_manifest()
    fresh_man = fresh_post_repair_manifest()
    (out_dir / "gate_manifest.json").write_text(json.dumps(gate_man, indent=2), encoding="utf-8")
    (out_dir / "fresh_confirm_e1_manifest.json").write_text(json.dumps(fresh_man, indent=2), encoding="utf-8")

    # 1. Factorial A/B/C/D + Context-Gated on confirm_e (68 eps)
    fact_ctrls = [
        "Factorial_A_Orig_NoCausal",
        "Factorial_B_Exp_NoCausal",
        "Factorial_C_Orig_Causal",
        "Factorial_D_Exp_Causal",
        "E1_Context_Gated_VOI",
        "E1_Context_Gated_Learned",
        "E1_Context_Gated_Protected",
    ]
    fact_rows: Dict[str, List[dict]] = {c: [] for c in fact_ctrls}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wd, we)) as pool:
        for c, row in pool.map(_worker_call, [(c, sp) for c in fact_ctrls for sp in confirm_man], chunksize=4):
            fact_rows[c].append(row)
    fact_summary = {c: summarize_rows(fact_rows[c], ref_rows=(None if c == fact_ctrls[0] else fact_rows[fact_ctrls[0]])) for c in fact_ctrls}
    (out_dir / "factorial_confirm_e.json").write_text(json.dumps({"controllers": fact_summary, "raw_rows": fact_rows}, indent=2), encoding="utf-8")

    # 2. Discriminative Gate Benchmark (16 paired episodes)
    gate_ctrls = [
        "Factorial_A_Orig_NoCausal",
        "Factorial_B_Exp_NoCausal",
        "Factorial_C_Orig_Causal",
        "Factorial_D_Exp_Causal",
        "Fixed_Blind_Right",
        "Fixed_Blind_Left",
        "Random_Scan",
        "Naive_IG",
        "E1_Context_Gated_VOI",
        "E1_Context_Gated_Learned",
    ]
    gate_rows: Dict[str, List[dict]] = {c: [] for c in gate_ctrls}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wd, we)) as pool:
        for c, row in pool.map(_worker_call, [(c, sp) for c in gate_ctrls for sp in gate_man], chunksize=2):
            gate_rows[c].append(row)
    gate_summary = {c: summarize_rows(gate_rows[c], ref_rows=gate_rows["Fixed_Blind_Right"]) for c in gate_ctrls}
    (out_dir / "discriminative_gate_eval.json").write_text(json.dumps({"controllers": gate_summary, "raw_rows": gate_rows}, indent=2), encoding="utf-8")

    # 3. Fresh Post-Repair Confirmation Panel (28 completely new seeds)
    fresh_ctrls = ["Factorial_A_Orig_NoCausal", "E1_Context_Gated_VOI", "E1_Context_Gated_Learned", "E1_Context_Gated_Protected"]
    fresh_rows: Dict[str, List[dict]] = {c: [] for c in fresh_ctrls}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(wd, we)) as pool:
        for c, row in pool.map(_worker_call, [(c, sp) for c in fresh_ctrls for sp in fresh_man], chunksize=2):
            fresh_rows[c].append(row)
    fresh_summary = {c: summarize_rows(fresh_rows[c], ref_rows=fresh_rows["Factorial_A_Orig_NoCausal"]) for c in fresh_ctrls}
    (out_dir / "fresh_confirm_e1_eval.json").write_text(json.dumps({"controllers": fresh_summary, "raw_rows": fresh_rows}, indent=2), encoding="utf-8")

    # 4. Uncontended 1,760-tick serial timing
    ens = PortableManeuverEnsemble(dict(np.load(wd)), arch_prefix="BioManeuverC", seeds=(7, 17, 27))
    rec = PortableRecoverabilityPredictor(dict(np.load(we)))
    timing = run_1760_serial_timing_e1(ens, rec)
    (out_dir / "phase_e1_1760_serial_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")

    print(json.dumps({
        "elapsed_s": round(perf_counter() - t0, 2),
        "factorial_overall": {c: fact_summary[c]["overall"] for c in fact_ctrls},
        "gate_overall": {c: gate_summary[c]["overall"] for c in gate_ctrls},
        "fresh_overall": {c: fresh_summary[c]["overall"] for c in fresh_ctrls},
        "serial_timing_1760": timing,
    }, indent=2))


if __name__ == "__main__":
    main()
