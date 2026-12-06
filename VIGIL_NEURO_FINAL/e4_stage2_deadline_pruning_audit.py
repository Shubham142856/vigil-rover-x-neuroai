"""Stage 2 Absolute Deadline Engineering & Bounded Candidate Pruning Audit.

Evaluates two mechanisms independently:
  1. Candidate Repertoire Coverage vs Coarse Pre-Screening Shortlists (K=12, 16, 24, 32, 48 vs 97):
     Measures recall of exact optimal geometric choice, recall of feasible bypass/detour maneuvers,
     and occupancy batch latency without assuming K=24 is universally sufficient.
  2. Absolute Tick Budget & Chunked Progressive Anytime Evaluation (`deadline_ms = 48.0`):
     Starts wall-clock budget at observation processing (`eng.step`), validates safe reflex
     fallback early, evaluates candidates in bounded chunks (`<= 16` per chunk), and stops cleanly
     before dispatch margin expires. Reports nominal timing, simulated CPU-overload timing,
     misses > 50 ms, fallbacks executed, and closed-loop physical outcomes on 1 worker.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS
from e4_bio_crossing_features import (
    ConvOpticalFlowEstimator,
    MotionHistoryBuffer,
    assemble_state_by_mode,
    extract_prefix_candidate_features,
    extract_shared_base_state,
)
from e4_bio_crossing_worlds import (
    SEALED_SEEDS,
    build_bio_crossing_benchmark_splits,
    build_crossing_env,
)
from e4_clean_rollout_collector import CONT_PREFIX_TICKS
from e4_controlled_cns_cycle import (
    DEFAULT_CACHE_DIR,
    PortablePredictiveMLP,
    _select_diverse_top_k,
    _summarize_rows,
)
from e4_g41_protocol import comparison_candidates
from ground_range_estimator import estimate_ground_contact_clearance
from malecns_batch_learn import MaleCNSRateBackend
from p712_phase_e3_geometry import compute_goal_corridor_roi
from predictive_belief_interface import PredictiveTrackerConfig, SharedPredictiveBeliefEngine
from safety_arbitrator_v2 import ObservationIntegrityMonitor, fuse_biological_visual_threat
from spatial_belief_v2 import FactorizedSpatialBelief


def _fast_kinematic_rank(cand_triples: List[tuple], pose: Tuple[float, float, float], goal_xy: Tuple[float, float]) -> List[tuple]:
    """Sub-0.2ms approximate kinematic endpoint heuristic for progressive candidate ordering (keep hold_brake 1st)."""
    x0, y0, yaw0 = float(pose[0]), float(pose[1]), float(pose[2])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    d0 = math.hypot(gx - x0, gy - y0)

    def _score(item):
        nm, cmds, _sc = item
        if nm == "hold_brake":
            return 1e9  # always check brake first in chunk 0
        # Coarse 3-point approximation for ranking without hitting occupancy grid
        x, y, yaw = x0, y0, yaw0
        v = 0.25 if any(a == "forward" for a in cmds[:6]) else 0.12
        for a in cmds[::4]:
            dt4 = 0.20
            if a == "left":
                yaw += 1.0 * dt4
            elif a == "right":
                yaw -= 1.0 * dt4
            elif a == "forward":
                x += 0.32 * math.cos(yaw) * dt4
                y += 0.32 * math.sin(yaw) * dt4
            elif a == "slow":
                x += 0.12 * math.cos(yaw) * dt4
                y += 0.12 * math.sin(yaw) * dt4
        d_end = math.hypot(gx - x, gy - y)
        return (d0 - d_end) - 0.004 * len(cmds) + (0.05 if "bypass" in nm else 0.0)

    return sorted(cand_triples, key=_score, reverse=True)


def run_pruning_coverage_audit(specs: List[dict]) -> dict:
    """Measure exact coverage loss & latency across K=12, 16, 24, 32, 48 vs full 97-candidate pool."""
    ks = (12, 16, 20, 24, 32, 48)
    stats_by_k = {
        k: {"snapshots": 0, "best_match": 0, "safe_nonbrake_preserved": 0, "best_j_regret": [], "occ_ms": []}
        for k in ks
    }
    full_occ_ms: List[float] = []

    for spec in specs:
        assert int(spec["seed"]) not in SEALED_SEEDS
        eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig("bio_motion_conditioned"))
        sb2 = FactorizedSpatialBelief(max_age_s=0.6)
        mon = ObservationIntegrityMonitor()
        goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
        prev = "brake"
        with build_crossing_env(spec) as sim:
            for t in range(0, min(int(spec["horizon"]), 120), 10):
                obs = sim.observe()
                ir = mon.step(obs, imu_enabled=True)
                bs = sb2.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)
                eng.step(obs, prev, bs, ir, dt=0.05)
                now = float(obs["time_s"])
                roi = compute_goal_corridor_roi(eng.occ_map, goal_xy, now=now)
                gk = roi["gk"]
                cands = list(comparison_candidates("D", gk["yaw_r"], gk["alpha_goal"]))
                ranked = _fast_kinematic_rank(cands, eng.occ_map.pose, goal_xy)

                tf0 = perf_counter()
                ev_full = eng.occ_map.evaluate_batch([(n, c) for n, c, _ in cands], now=now)
                full_occ_ms.append((perf_counter() - tf0) * 1e3)

                gx, gy = goal_xy
                d0 = float(gk["d_goal"])
                full_scores = {}
                full_safe_nb = set()
                for nm, cmds, res in ev_full:
                    if not res["safe"]:
                        continue
                    if nm != "hold_brake":
                        full_safe_nb.add(nm)
                    d_end = math.hypot(gx - float(res["terminal_x_m"]), gy - float(res["terminal_y_m"]))
                    t_goal = math.atan2(gy - float(res["terminal_y_m"]), gx - float(res["terminal_x_m"])) if d_end > 1e-6 else float(res["terminal_yaw_rad"])
                    dyaw = abs(math.atan2(math.sin(t_goal - float(res["terminal_yaw_rad"])), math.cos(t_goal - float(res["terminal_yaw_rad"]))))
                    clear = float(res["min_clearance_m"])
                    u_unk = float(res["unknown_hits"]) / max(float(res["rollout_samples"]), 1.0)
                    n_turn = sum(1 for a in cmds if a in ("left", "right"))
                    jg = 1.55 * (d0 - d_end) - 0.22 * dyaw + 0.42 * min(0.25, clear) - 0.35 * u_unk - (0.008 * len(cmds) + 0.012 * n_turn) - (0.08 if cmds[0] == "brake" else 0.0)
                    full_scores[nm] = jg

                if full_scores:
                    full_best_nm = max(full_scores, key=lambda n: full_scores[n])
                    full_best_j = full_scores[full_best_nm]
                    for k in ks:
                        sub = ranked[:k]
                        tk0 = perf_counter()
                        ev_sub = eng.occ_map.evaluate_batch([(n, c) for n, c, _ in sub], now=now)
                        stats_by_k[k]["occ_ms"].append((perf_counter() - tk0) * 1e3)
                        sub_scores = {nm: full_scores[nm] for nm, _c, r in ev_sub if r["safe"] and nm in full_scores}
                        stats_by_k[k]["snapshots"] += 1
                        if full_best_nm in sub_scores:
                            stats_by_k[k]["best_match"] += 1
                        if (not full_safe_nb) or any(nm in sub_scores for nm in full_safe_nb):
                            stats_by_k[k]["safe_nonbrake_preserved"] += 1
                        best_sub_j = max(sub_scores.values()) if sub_scores else full_best_j
                        stats_by_k[k]["best_j_regret"].append(max(0.0, full_best_j - best_sub_j))

                for _ in range(10):
                    sim.step("slow")
                    prev = "slow"

    summary = {
        "full_97_occ_p50_ms": round(float(np.percentile(full_occ_ms, 50)), 3),
        "full_97_occ_p95_ms": round(float(np.percentile(full_occ_ms, 95)), 3),
        "full_97_occ_max_ms": round(float(np.max(full_occ_ms)), 3),
        "by_k": {},
    }
    for k, d in stats_by_k.items():
        n = max(1, d["snapshots"])
        summary["by_k"][str(k)] = {
            "snapshots": d["snapshots"],
            "best_choice_recall": round(d["best_match"] / n, 4),
            "any_safe_nonbrake_recall": round(d["safe_nonbrake_preserved"] / n, 4),
            "mean_j_regret": round(float(np.mean(d["best_j_regret"])), 5) if d["best_j_regret"] else 0.0,
            "max_j_regret": round(float(np.max(d["best_j_regret"])), 5) if d["best_j_regret"] else 0.0,
            "occ_p50_ms": round(float(np.percentile(d["occ_ms"], 50)), 3) if d["occ_ms"] else 0.0,
            "occ_p95_ms": round(float(np.percentile(d["occ_ms"], 95)), 3) if d["occ_ms"] else 0.0,
            "occ_max_ms": round(float(np.max(d["occ_ms"])), 3) if d["occ_ms"] else 0.0,
        }
    return summary


class ProgressiveDeadlineExecutive:
    """Anytime chunked executive tracking absolute budget from observation entry to dispatch."""

    def __init__(self, arm_name: str, ckpt_path: Optional[Path], deadline_ms: float = 48.0, chunk_size: int = 16):
        self.arm_name = arm_name
        self.deadline_ms = float(deadline_ms)
        self.chunk_size = int(chunk_size)
        if arm_name == "None":
            self.predictor = None
        elif "MLP" in arm_name:
            self.predictor = PortablePredictiveMLP.from_npz(ckpt_path, dir_ablated=False)
        else:
            sub = "mode3_realtime_sub" if "Mode3" in arm_name else "mode2_functional_reduced"
            self.predictor = MaleCNSRateBackend(sub, DEFAULT_CACHE_DIR, weights_npz=ckpt_path, bptt_steps=3, device="cpu")
        self.active_cmds: List[str] = []
        self.fallbacks = 0
        self.chunks_evaluated: List[int] = []

    def _safe_reflex(self, occ_map, now_val: float, goal_xy: Tuple[float, float]) -> Tuple[str, str]:
        reflex = [("hold_brake", ("brake",) * 4), ("fwd_4", ("forward",) * 4), ("slow_4", ("slow",) * 4), ("left_4", ("left",) * 4), ("right_4", ("right",) * 4)]
        ev = occ_map.evaluate_batch(reflex, now=now_val)
        safe = [(n, s, r) for n, s, r in ev if r["safe"]]
        if not safe:
            return "brake", "reflex_brake"
        gx, gy = goal_xy
        best = max(safe, key=lambda it: -math.hypot(gx - float(it[2]["terminal_x_m"]), gy - float(it[2]["terminal_y_m"])) - (0.04 if it[0] == "hold_brake" else 0.0))
        return best[1][0], f"reflex_{best[0]}"

    def step(self, tick_t0: float, obs: dict, eng: SharedPredictiveBeliefEngine, eng_out: dict, bs: dict, ir, hist: MotionHistoryBuffer, ipm: dict, goal_xy: Tuple[float, float]) -> Tuple[str, str]:
        now_val = float(obs["time_s"])
        vo = eng_out["vis_out"]
        if bool(obs.get("whisker_left", False)) or bool(obs.get("whisker_right", False)) or not ir.camera_healthy:
            self.active_cmds = []
            return "brake", "stage0_sensor"
        threat, threat_why, _ = fuse_biological_visual_threat(vo, obs, ir, speed_m_s=float(eng.occ_map.speed), u_dyn_front=float(max(0.0, eng_out["tk16"][5])))
        if threat:
            self.active_cmds = []
            return "brake", f"stage0_{threat_why}"

        # Compute validated reflex fallback BEFORE any expensive candidate search
        fallback_act, fallback_why = self._safe_reflex(eng.occ_map, now_val, goal_xy)

        def _rem() -> float:
            return self.deadline_ms - (perf_counter() - tick_t0) * 1e3

        # Fast-path continue active macro sequence when valid and not urgent
        dyn_urgent = (float(eng_out["tk16"][0]) < 1.15) or (float(vo.get("residual_lplc2", 0.0)) >= 0.08)
        if self.active_cmds and not (bool(eng_out["is_fresh"]) and dyn_urgent):
            if _rem() < 4.0:
                self.fallbacks += 1
                return fallback_act, fallback_why
            chk = eng.occ_map.evaluate_batch([("cont", tuple(self.active_cmds))], now=now_val)[0][2]
            if chk["safe"]:
                return self.active_cmds.pop(0), "hold_macro"

        reserve_dispatch_ms = 6.0 if "Mode2" not in self.arm_name else 15.0
        if _rem() <= reserve_dispatch_ms:
            self.fallbacks += 1
            self.active_cmds = []
            return fallback_act, f"budget_precheck_{fallback_why}"

        roi = compute_goal_corridor_roi(eng.occ_map, goal_xy, now=now_val)
        gk = roi["gk"]
        ranked_cands = _fast_kinematic_rank(list(comparison_candidates("D", gk["yaw_r"], gk["alpha_goal"])), eng.occ_map.pose, goal_xy)

        # Evaluate bounded candidate chunks progressively while budget remains
        safe_entries = []
        chunks_done = 0
        for start in range(0, len(ranked_cands), self.chunk_size):
            if chunks_done > 0 and _rem() <= reserve_dispatch_ms:
                break
            chunk = ranked_cands[start : start + self.chunk_size]
            ev_chunk = eng.occ_map.evaluate_batch([(nm, cmds) for nm, cmds, _ in chunk], now=now_val)
            chunks_done += 1
            for (nm, cmds, sc), (_, _, res) in zip(chunk, ev_chunk):
                if res["safe"]:
                    safe_entries.append((nm, cmds, sc, res))
        self.chunks_evaluated.append(chunks_done)

        if not safe_entries:
            self.active_cmds = []
            return fallback_act, "no_safe_cand"

        d0 = float(gk["d_goal"])
        gx, gy = goal_xy
        scored_base = []
        for nm, cmds, sc, res in safe_entries:
            d_end = math.hypot(gx - float(res["terminal_x_m"]), gy - float(res["terminal_y_m"]))
            t_goal = math.atan2(gy - float(res["terminal_y_m"]), gx - float(res["terminal_x_m"])) if d_end > 1e-6 else float(res["terminal_yaw_rad"])
            dyaw = abs(math.atan2(math.sin(t_goal - float(res["terminal_yaw_rad"])), math.cos(t_goal - float(res["terminal_yaw_rad"]))))
            clear = float(res["min_clearance_m"])
            u_unk = float(res["unknown_hits"]) / max(float(res["rollout_samples"]), 1.0)
            n_turn = sum(1 for a in cmds if a in ("left", "right"))
            j_b = 1.55 * (d0 - d_end) - 0.22 * dyaw + 0.42 * min(0.25, clear) - 0.35 * u_unk - (0.008 * len(cmds) + 0.012 * n_turn) - (0.08 if cmds[0] == "brake" else 0.0)
            scored_base.append((float(j_b), nm, cmds, sc, res))

        top_k = _select_diverse_top_k(scored_base, top_k=10)
        neural_reserve_ms = 12.0 if "Mode2" in self.arm_name else 4.5
        if self.predictor is None or _rem() <= neural_reserve_ms:
            if self.predictor is not None:
                self.fallbacks += 1
            best = max(top_k, key=lambda x: (x[0], x[1]))
            self.active_cmds = list(best[2][1:])
            return best[2][0], f"anytime_geom:{best[1]}"

        pref_eval = eng.occ_map.evaluate_batch([(nm, cmds[:CONT_PREFIX_TICKS]) for _, nm, cmds, _, _ in top_k], now=now_val)
        st4 = eng.batch_predict_spacetime_risk([(nm, cmds, r[2]) for (_, nm, cmds, _, _), r in zip(top_k, pref_eval)], now=now_val, horizon=CONT_PREFIX_TICKS)
        c14 = extract_prefix_candidate_features([(nm, cmds, r[2]) for (_, nm, cmds, _, _), r in zip(top_k, pref_eval)], eng.occ_map, roi)
        c18 = np.concatenate([c14, np.stack([st4[:, 0], st4[:, 1], st4[:, 2], np.minimum(1.0, st4[:, 3] / 2.0)], axis=1)], axis=1).astype(np.float32)
        shared = extract_shared_base_state(obs, eng.occ_map, roi, vo, ipm, ir)
        s155 = assemble_state_by_mode(shared, hist, is_fresh_now=bool(eng_out["is_fresh"]))["Full_T4T5"]
        s171 = np.concatenate([s155, eng_out["tk16"]]).astype(np.float32)
        preds = self.predictor.score_candidates(s171, c18)
        p_r = preds.get("p_risk_cal", preds["p_risk"])
        p_pg = preds["pred_prog"]
        p_ut = preds["pred_util"]
        best_i = max(range(len(top_k)), key=lambda i: top_k[i][0] - 2.40 * float(p_r[i]) + 0.45 * float(p_pg[i]) + 1.25 * float(p_ut[i]))
        best_nm, best_cmds = top_k[best_i][1], top_k[best_i][2]
        self.active_cmds = list(best_cmds[1:])
        return best_cmds[0], f"anytime_pred:{best_nm}"


def run_serial_deadline_audit(specs: List[dict], arm_name: str, ckpt_path: Optional[Path], overload_ms: float = 0.0) -> dict:
    """Evaluate 1-worker serial episode timing starting from observation processing through dispatch."""
    lat_ticks: List[float] = []
    fallbacks = 0
    chunks_all: List[int] = []
    cf_goals = 0
    contacts_tot = 0

    for spec in specs:
        assert int(spec["seed"]) not in SEALED_SEEDS
        eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig("bio_motion_conditioned", horizon_ticks=CONT_PREFIX_TICKS))
        eng.occ_map.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
        sb2 = FactorizedSpatialBelief(max_age_s=0.6)
        mon = ObservationIntegrityMonitor()
        hist = MotionHistoryBuffer()
        conv = ConvOpticalFlowEstimator()
        ctl = ProgressiveDeadlineExecutive(arm_name, ckpt_path, deadline_ms=48.0, chunk_size=16)

        goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
        goal_tol = float(spec["goal_tol_m"])
        prev = "brake"
        lc = None
        c13 = np.zeros(13, dtype=np.float32)
        reached = False
        with build_crossing_env(spec) as sim:
            for t in range(int(spec["horizon"])):
                obs = sim.observe()
                assert ORACLE_KEYS.isdisjoint(obs)
                # Shared absolute budget begins at observation receipt (excludes simulator rendering)
                t0 = perf_counter()
                if overload_ms > 0.0 and (t % 7 == 3):
                    # Synthetic transient CPU contention stall (e.g., 14ms) for overload verification
                    end_spin = t0 + overload_ms * 1e-3
                    while perf_counter() < end_spin:
                        pass
                ir = mon.step(obs, imu_enabled=True)
                cap = obs.get("capture_s")
                fr = bool(ir.camera_healthy and cap is not None and cap != lc)
                if fr:
                    c13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=0.0)
                    lc = cap
                bs = sb2.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)
                eo = eng.step(obs, prev, bs, ir, dt=0.05)
                vo = eo["vis_out"]
                hist.update(cap, bool(ir.camera_healthy), np.asarray(vo["spatial_bio_13"], np.float32) if lc is not None else None, c13 if lc is not None else None, float(ir.imu_gyro_z), float(eng.occ_map.speed))
                ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0) if ir.camera_healthy else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
                act, _why = ctl.step(t0, obs, eng, eo, bs, ir, hist, ipm, goal_xy)
                dt_ms = (perf_counter() - t0) * 1e3
                lat_ticks.append(dt_ms)

                sim.step(act)
                ev = sim.evaluator()
                prev = act
                if math.hypot(goal_xy[0] - float(ev["x_m"]), goal_xy[1] - float(ev["y_m"])) <= goal_tol and int(ev["body_contact_events"]) == 0:
                    reached = True
                    break
            ev_end = sim.evaluator()
        fallbacks += ctl.fallbacks
        chunks_all.extend(ctl.chunks_evaluated)
        cf_goals += int(reached)
        contacts_tot += int(ev_end["body_contact_events"])

    return {
        "arm": arm_name,
        "overload_ms": overload_ms,
        "episodes": len(specs),
        "ticks": len(lat_ticks),
        "p50_ms": round(float(np.percentile(lat_ticks, 50)), 3),
        "p95_ms": round(float(np.percentile(lat_ticks, 95)), 3),
        "p99_ms": round(float(np.percentile(lat_ticks, 99)), 3),
        "max_ms": round(float(np.max(lat_ticks)), 3),
        "missed_50ms": int(sum(1 for x in lat_ticks if x > 50.0)),
        "fallbacks": int(fallbacks),
        "mean_chunks": round(float(np.mean(chunks_all)), 2) if chunks_all else 0.0,
        "cf_goals": int(cf_goals),
        "total_contacts": int(contacts_tot),
    }


def main() -> None:
    splits = build_bio_crossing_benchmark_splits()
    pruning_specs = list(splits["controls"])[:4] + [s for s in splits["val"] if s["layout_family"] == "va_alcove_ped"][:4] + [s for s in splits["val"] if s["layout_family"] == "va_funnel_cross"][:4]
    rt_specs = [s for s in splits["val"] if bool(s.get("dynamic") is not None or not s.get("custom_layout", True))][:12]

    ckpt_root = ROOT / "runs" / "controlled-cns-cycle-v1" / "ckpts"
    ck_mlp = ckpt_root / "Bio_Full_MLP" / "mlp_weights.npz"
    ck_m3 = ckpt_root / "MaleCNS_Mode3" / "malecns_gains.npz"
    ck_m2 = ckpt_root / "MaleCNS_Mode2" / "malecns_gains.npz"

    print("[Stage 2.1] Auditing candidate repertoire pruning vs full 97-path coverage...", flush=True)
    pruning = run_pruning_coverage_audit(pruning_specs)

    print("[Stage 2.2] Running 1-worker progressive deadline audits (nominal + 14ms synthetic overload)...", flush=True)
    rt_results = {
        "nominal_Anytime_Geom": run_serial_deadline_audit(rt_specs, "None", None, overload_ms=0.0),
        "nominal_Bio_Full_MLP": run_serial_deadline_audit(rt_specs, "Bio_Full_MLP", ck_mlp, overload_ms=0.0),
        "nominal_MaleCNS_Mode3": run_serial_deadline_audit(rt_specs, "MaleCNS_Mode3", ck_m3, overload_ms=0.0),
        "nominal_MaleCNS_Mode2": run_serial_deadline_audit(rt_specs, "MaleCNS_Mode2", ck_m2, overload_ms=0.0),
        "overload14ms_Bio_Full_MLP": run_serial_deadline_audit(rt_specs, "Bio_Full_MLP", ck_mlp, overload_ms=14.0),
        "overload14ms_MaleCNS_Mode3": run_serial_deadline_audit(rt_specs, "MaleCNS_Mode3", ck_m3, overload_ms=14.0),
    }

    run_dir = ROOT / "runs" / f"stage2-deadline-audit-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    doc = {"run_dir": run_dir.relative_to(ROOT).as_posix(), "pruning_coverage": pruning, "realtime_1worker": rt_results}
    (run_dir / "summary.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"SAVED: {doc['run_dir']}")
    print("PRUNING COVERAGE:", json.dumps(pruning, indent=2))
    print("REALTIME RESULTS:", json.dumps(rt_results, indent=2))


if __name__ == "__main__":
    main()
