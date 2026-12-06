"""Stage 1 Executive Failure Isolation: Matched 2x2 Factorial + Event-Triggered Motor Commitment.

Isolates scheduling truncation vs learned score components on identical `P0-1 + P0_2b_LocalClear`
perception and `comparison_candidates('D')` action repertoires across `val(36)` + `controls(12)`:
  - OrigSched_NoScore  (A_unif) : long-horizon maneuver commitment (`up to full seq`), j_base only
  - OrigSched_BioMLP   (B1)     : long-horizon maneuver commitment + frozen Bio_Full_MLP scores
  - OrigSched_Mode2    (B2)     : long-horizon maneuver commitment + frozen MaleCNS_Mode2 scores
  - SixTick_NoScore    (C)      : 6-tick truncated replanning (`active_cmds[:7]`), j_base only
  - SixTick_BioMLP     (D1)     : 6-tick truncated replanning + frozen Bio_Full_MLP scores
  - SixTick_Mode2      (D2)     : 6-tick truncated replanning + frozen MaleCNS_Mode2 scores
  - Plus score-component ablations on D2 (`OnlyRisk`, `OnlyUtilProg`) over `controls(12)`
  - Plus EventCommit (`Delta_J_t > C_switch + eta_t`) hierarchical commitment prototype.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import sys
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
    offline_eval_crossing_state,
)
from e4_clean_rollout_collector import CONT_PREFIX_TICKS
from e4_controlled_cns_cycle import (
    DEFAULT_CACHE_DIR,
    PortablePredictiveMLP,
    _paired_bootstrap,
    _select_diverse_top_k,
    _summarize_rows,
    eval_arm_episode,
)
from e4_g41_protocol import comparison_candidates
from ground_range_estimator import estimate_ground_contact_clearance
from malecns_batch_learn import MaleCNSRateBackend
from p712_phase_e3_geometry import compute_candidate_voi_stats, compute_goal_corridor_roi
from predictive_belief_interface import PredictiveTrackerConfig, SharedPredictiveBeliefEngine
from safety_arbitrator_v2 import ObservationIntegrityMonitor, fuse_biological_visual_threat
from spatial_belief_v2 import FactorizedSpatialBelief


class FactorialExecutive:
    """Parameterized executive isolating scheduling, learned risk/utility, and event-triggered hysteresis."""

    def __init__(
        self,
        schedule_mode: str,   # 'orig_macro' | 'six_tick' | 'event_commit'
        score_mode: str,      # 'none' | 'full' | 'risk_only' | 'util_prog_only'
        arm_tag: str,
        ckpt_path: Optional[Path] = None,
        c_switch: float = 0.08,
        eta_u_coeff: float = 0.12,
    ):
        self.schedule_mode = str(schedule_mode)
        self.score_mode = str(score_mode)
        self.arm_tag = str(arm_tag)
        self.c_switch = float(c_switch)
        self.eta_u_coeff = float(eta_u_coeff)

        self.predictor = None
        if ckpt_path is not None and score_mode != "none":
            if "Mode2" in arm_tag:
                self.predictor = MaleCNSRateBackend(
                    subgraph_name="mode2_functional_reduced",
                    cache_dir=DEFAULT_CACHE_DIR,
                    weights_npz=ckpt_path,
                    bptt_steps=3,
                    device="cpu",
                )
            else:
                self.predictor = PortablePredictiveMLP.from_npz(ckpt_path, dir_ablated=False)

        self.active_cmds: List[str] = []
        self.plan_name: str = "init"
        self.ticks_since_replan: int = 0
        self.learned_calls: int = 0
        self.plan_switches: int = 0

    def _learned_delta(self, preds: dict, i: int) -> Tuple[float, dict]:
        pr = float(preds.get("p_risk_cal", preds["p_risk"])[i])
        pg = float(preds["pred_prog"][i])
        ut = float(preds["pred_util"][i])
        if self.score_mode == "none":
            dl = 0.0
        elif self.score_mode == "risk_only":
            dl = -2.40 * pr
        elif self.score_mode == "util_prog_only":
            dl = 0.45 * pg + 1.25 * ut
        else:
            dl = -2.40 * pr + 0.45 * pg + 1.25 * ut
        return dl, {"p_risk_cal": pr, "pred_prog": pg, "pred_util": ut, "delta_learned": dl}

    def step(
        self,
        obs: dict,
        eng: SharedPredictiveBeliefEngine,
        eng_out: dict,
        bs: dict,
        ir,
        hist: MotionHistoryBuffer,
        ipm: dict,
        goal_xy: Tuple[float, float],
    ) -> Tuple[str, str, dict]:
        vo = eng_out["vis_out"]
        now_val = float(obs["time_s"])
        if bool(obs.get("whisker_left", False)) or bool(obs.get("whisker_right", False)) or not ir.camera_healthy:
            self.active_cmds = []
            return "brake", "stage0_sensor", {}

        threat, threat_why, _ = fuse_biological_visual_threat(
            vo,
            obs,
            ir,
            speed_m_s=float(eng.occ_map.speed),
            u_dyn_front=float(max(0.0, eng_out["tk16"][5])),
        )
        if threat:
            self.active_cmds = []
            return "brake", f"stage0_{threat_why}", {}

        min_dyn_front_d = float(eng_out["tk16"][0])
        is_fresh = bool(eng_out["is_fresh"])
        dyn_urgent = (min_dyn_front_d < 1.15) or (float(vo.get("residual_lplc2", 0.0)) >= 0.08)

        # Evaluate continue branch safety & check immediate hold vs replan trigger
        cont_safe = False
        if self.active_cmds:
            chk_len = len(self.active_cmds) if self.schedule_mode == "orig_macro" else min(6, len(self.active_cmds))
            chk = eng.occ_map.evaluate_batch([("cont", tuple(self.active_cmds[:chk_len]))], now=now_val)[0][2]
            cont_safe = bool(chk["safe"])

        if self.schedule_mode == "six_tick":
            if self.active_cmds and cont_safe and self.ticks_since_replan < 6 and not (is_fresh and dyn_urgent):
                act = self.active_cmds.pop(0)
                self.ticks_since_replan += 1
                return act, f"hold_plan:{self.plan_name}", {}
        elif self.schedule_mode == "orig_macro":
            # Hold entire geometric/learned maneuver sequence while ahead stays safe and non-urgent
            if self.active_cmds and cont_safe and not (is_fresh and dyn_urgent):
                act = self.active_cmds.pop(0)
                self.ticks_since_replan += 1
                return act, f"hold_macro:{self.plan_name}", {}
        elif self.schedule_mode == "event_commit":
            # Fast pass ONLY if active plan is verified safe, non-urgent, and recently refreshed (< 4 ticks)
            if self.active_cmds and cont_safe and self.ticks_since_replan < 4 and not (is_fresh and dyn_urgent):
                act = self.active_cmds.pop(0)
                self.ticks_since_replan += 1
                return act, f"hold_event:{self.plan_name}", {}

        roi = compute_goal_corridor_roi(eng.occ_map, goal_xy, now=now_val)
        gk = roi["gk"]
        cand_triples = list(comparison_candidates("D", gk["yaw_r"], gk["alpha_goal"]))

        # Include remaining committed plan as explicit continuation candidate in event_commit mode
        cont_name = None
        if self.schedule_mode == "event_commit" and self.active_cmds and cont_safe:
            cont_seq = tuple(self.active_cmds)
            cont_name = "__continue_active__"
            cand_triples.append((cont_name, cont_seq, (cont_seq + ("brake",) * 80)[:80]))

        ev_all = eng.occ_map.evaluate_batch([(nm, cmds) for nm, cmds, _ in cand_triples], now=now_val)
        safe_entries = [(nm, cmds, sc, res) for (nm, cmds, sc), (_, _, res) in zip(cand_triples, ev_all) if res["safe"]]
        if not safe_entries:
            self.active_cmds = []
            return "brake", "no_safe_cand", {}

        d0 = float(gk["d_goal"])
        gx, gy = goal_xy
        j_geom_items = []
        for nm, cmds, sc, res in safe_entries:
            d_end = math.hypot(gx - float(res["terminal_x_m"]), gy - float(res["terminal_y_m"]))
            t_goal = math.atan2(gy - float(res["terminal_y_m"]), gx - float(res["terminal_x_m"])) if d_end > 1e-6 else float(res["terminal_yaw_rad"])
            dyaw = abs(math.atan2(math.sin(t_goal - float(res["terminal_yaw_rad"])), math.cos(t_goal - float(res["terminal_yaw_rad"]))))
            clear = float(res["min_clearance_m"])
            u_unk = float(res["unknown_hits"]) / max(float(res["rollout_samples"]), 1.0)
            n_turn = sum(1 for a in cmds if a in ("left", "right"))
            j_g = (
                1.55 * (d0 - d_end)
                - 0.22 * dyaw
                + 0.42 * min(0.25, clear)
                - 0.35 * u_unk
                - (0.008 * len(cmds) + 0.012 * n_turn)
                - (0.08 if cmds[0] == "brake" else 0.0)
            )
            j_geom_items.append((j_g, nm, cmds, sc, res))

        voi_map: Dict[str, dict] = {}
        if not roi["forward_clear"]:
            top_for_voi = sorted(j_geom_items, key=lambda x: (-x[0], x[1]))[:20]
            voi_map = compute_candidate_voi_stats([(x[1], x[2], x[4]) for x in top_for_voi], eng.occ_map, roi, ir)

        scored_base = []
        for j_g, nm, cmds, sc, res in j_geom_items:
            vc = voi_map.get(nm, {})
            voi = float(vc.get("voi", 0.0))
            sense_cost = 0.04 * sum(1 for a in cmds[:10] if a in ("left", "right")) if nm.startswith("view_") else 0.0
            j_b = j_g + (0.85 * voi - (0.35 * sense_cost if nm.startswith("view_") else 0.0) if not roi["forward_clear"] else 0.0)
            scored_base.append((float(j_b), nm, cmds, sc, res, float(j_g), voi))

        top_k = _select_diverse_top_k([(s[0], s[1], s[2], s[3], s[4]) for s in scored_base], top_k=12)
        if cont_name is not None and not any(it[1] == cont_name for it in top_k):
            for it in scored_base:
                if it[1] == cont_name:
                    top_k.append((it[0], it[1], it[2], it[3], it[4]))
                    break

        j_geom_lut = {s[1]: (s[5], s[6]) for s in scored_base}
        preds = None
        if self.predictor is not None and self.score_mode != "none":
            pref_eval = eng.occ_map.evaluate_batch([(nm, cmds[:CONT_PREFIX_TICKS]) for _, nm, cmds, _, _ in top_k], now=now_val)
            st4 = eng.batch_predict_spacetime_risk(
                [(nm, cmds, r[2]) for (_, nm, cmds, _, _), r in zip(top_k, pref_eval)],
                now=now_val,
                horizon=CONT_PREFIX_TICKS,
            )
            c14 = extract_prefix_candidate_features(
                [(nm, cmds, r[2]) for (_, nm, cmds, _, _), r in zip(top_k, pref_eval)],
                eng.occ_map,
                roi,
            )
            c18 = np.concatenate(
                [c14, np.stack([st4[:, 0], st4[:, 1], st4[:, 2], np.minimum(1.0, st4[:, 3] / 2.0)], axis=1)],
                axis=1,
            ).astype(np.float32)
            shared = extract_shared_base_state(obs, eng.occ_map, roi, vo, ipm, ir)
            s155 = assemble_state_by_mode(shared, hist, is_fresh_now=is_fresh)["Full_T4T5"]
            s171 = np.concatenate([s155, eng_out["tk16"]]).astype(np.float32)
            preds = self.predictor.score_candidates(s171, c18)
            self.learned_calls += 1

        candidates_ranked = []
        cont_record = None
        for i, (j_b, nm, cmds, _sc, _res) in enumerate(top_k):
            dl, comp = self._learned_delta(preds, i) if preds is not None else (0.0, {"p_risk_cal": 0.0, "pred_prog": 0.0, "pred_util": 0.0, "delta_learned": 0.0})
            jg, voi_v = j_geom_lut[nm]
            j_tot = j_b + dl
            rec = (float(j_tot), nm, cmds, {"j_geom": round(jg, 4), "voi": round(voi_v, 4), "j_base": round(j_b, 4), **{k: round(v, 4) for k, v in comp.items()}, "j_tot": round(float(j_tot), 4)})
            if nm == cont_name:
                cont_record = rec
            else:
                candidates_ranked.append(rec)

        candidates_ranked.sort(key=lambda x: (-x[0], x[1]))
        best_new = candidates_ranked[0]

        chosen = best_new
        if self.schedule_mode == "event_commit" and cont_record is not None:
            # Hysteresis commitment rule: Delta J_t > C_switch + eta_t
            eta_t = self.eta_u_coeff * float(np.mean(roi["cell_u"])) if len(roi["cell_u"]) else 0.0
            delta_j = best_new[0] - cont_record[0]
            if delta_j <= (self.c_switch + eta_t):
                chosen = cont_record
            else:
                self.plan_switches += 1

        _jt, best_nm, best_cmds, best_decomp = chosen
        if best_nm != cont_name:
            self.plan_name = best_nm
        keep_n = len(best_cmds) if self.schedule_mode in ("orig_macro", "event_commit") else 8
        self.active_cmds = list(best_cmds[1:keep_n])
        self.ticks_since_replan = 0
        return best_cmds[0], f"{self.arm_tag}:{best_nm}", best_decomp


def _run_factorial_episode(job: Tuple[dict, str, str, str, Optional[str]]) -> dict:
    spec, arm_tag, sched, score_mode, ckpt_str = job
    assert int(spec["seed"]) not in SEALED_SEEDS
    ckpt = Path(ckpt_str) if ckpt_str else None
    eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode="bio_motion_conditioned", horizon_ticks=CONT_PREFIX_TICKS))
    eng.occ_map.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    hist = MotionHistoryBuffer()
    conv = ConvOpticalFlowEstimator()
    ctl = FactorialExecutive(sched, score_mode, arm_tag, ckpt_path=ckpt)

    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    goal_tol = float(spec["goal_tol_m"])
    horizon = int(spec["horizon"])
    has_dynamic = bool(spec.get("dynamic") is not None or not spec.get("custom_layout", True))

    import pybullet as pb

    acts: List[str] = []
    decomps: List[dict] = []
    speeds: List[float] = []
    corr_hist: List[bool] = []
    first_clear_tick: Optional[int] = None
    contact_partners: set[str] = set()
    prev = "brake"
    last_cap = None
    c13 = np.zeros(13, dtype=np.float32)
    prev_dyn_xy = None
    goal_reached = False
    ttg: Optional[int] = None

    with build_crossing_env(spec) as sim:
        dyn_ids = {o.body_id for o in getattr(sim, "_dynamic_objs", [])}
        orig_cp = pb.getContactPoints
        for t in range(horizon):
            obs = sim.observe()
            assert ORACLE_KEYS.isdisjoint(obs)
            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh = bool(ir.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh:
                c13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=0.0)
                last_cap = cap
            bs = sb2.update(obs, delta_yaw_rad=ir.delta_yaw_rad, heading_unc_delta_rad=ir.heading_uncertainty_delta_rad, action_cmd=prev)
            eo = eng.step(obs, prev, bs, ir, dt=0.05)
            vo = eo["vis_out"]
            hist.update(cap, bool(ir.camera_healthy), np.asarray(vo["spatial_bio_13"], np.float32) if last_cap is not None else None, c13 if last_cap is not None else None, float(ir.imu_gyro_z), float(eng.occ_map.speed))
            ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0) if ir.camera_healthy else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            act, why, dcmp = ctl.step(obs, eng, eo, bs, ir, hist, ipm, goal_xy)
            if dcmp:
                decomps.append({"t": t, "act": act, "why": why, **dcmp})

            eval_truth = offline_eval_crossing_state(sim, spec, prev_pos=prev_dyn_xy)
            if eval_truth["dyn_actors"]:
                prev_dyn_xy = (eval_truth["dyn_actors"][0]["x"], eval_truth["dyn_actors"][0]["y"])
            corr_occ = bool(eval_truth["corridor_occupied_eval"])
            corr_hist.append(corr_occ)
            if has_dynamic and not corr_occ and first_clear_tick is None:
                first_clear_tick = t

            if dyn_ids:
                def _wrap_cp(*args, **kwargs):
                    pts = orig_cp(*args, **kwargs)
                    if pts and len(args) >= 2 and args[0] == sim.rover and args[1] in sim.solids:
                        contact_partners.add("moving" if args[1] in dyn_ids else "static")
                    return pts

                pb.getContactPoints = _wrap_cp
                try:
                    sim.step(act)
                finally:
                    pb.getContactPoints = orig_cp
            else:
                sim.step(act)
                if sim.evaluator()["body_contact"]:
                    contact_partners.add("static")

            ev_s = sim.evaluator()
            acts.append(act)
            speeds.append(float(ev_s["speed_m_s"]))
            dist = math.hypot(goal_xy[0] - float(ev_s["x_m"]), goal_xy[1] - float(ev_s["y_m"]))
            prev = act
            if dist <= goal_tol and int(ev_s["body_contact_events"]) == 0:
                goal_reached = True
                ttg = t + 1
                break

        ev_end = sim.evaluator()
        final_dist = math.hypot(goal_xy[0] - float(ev_end["x_m"]), goal_xy[1] - float(ev_end["y_m"]))

    needless_stops = sum(1 for a_i, c_o in zip(acts, corr_hist) if (not c_o) and a_i == "brake")
    delay_clear = 0
    yielded = any(a == "brake" for a in acts)
    for ti, (ai, cocc, sp) in enumerate(zip(acts, corr_hist, speeds)):
        if (not cocc) and (ai == "brake" or (yielded and sp < 0.03 and ai != "forward")):
            if first_clear_tick is not None and ti >= first_clear_tick:
                delay_clear += 1

    contacts_n = int(ev_end["body_contact_events"])
    return {
        "name": spec["name"],
        "split": spec["split"],
        "layout_family": spec["layout_family"],
        "pair_id": spec["pair_id"],
        "arm": arm_tag,
        "goal_reached": bool(goal_reached),
        "cf_goal": bool(goal_reached and contacts_n == 0),
        "contacts": contacts_n,
        "contact_episode": contacts_n > 0,
        "contact_partners": sorted(contact_partners),
        "time_to_goal_ticks": ttg,
        "ticks_run": len(acts),
        "final_dist_to_goal_m": round(float(final_dist), 4),
        "delay_after_clearance_ticks": int(delay_clear),
        "needless_stops": int(needless_stops),
        "learned_calls": int(ctl.learned_calls),
        "plan_switches": int(ctl.plan_switches),
        "p95_total_ms": 0.0,
        "max_total_ms": 0.0,
        "missed_50ms": 0,
        "actions": acts,
        "decomps_sample": decomps[:4],
    }


def _first_div(a_list: List[dict], ref_list: List[dict]) -> dict:
    mref = {r["name"]: r for r in ref_list}
    divs = []
    for r in a_list:
        o = mref[r["name"]]
        ft = None
        for ti, (x, y) in enumerate(zip(r["actions"], o["actions"])):
            if x != y:
                ft = ti
                break
        if ft is None and len(r["actions"]) != len(o["actions"]):
            ft = min(len(r["actions"]), len(o["actions"]))
        if ft is not None:
            dc = next((d for d in r.get("decomps_sample", []) if d["t"] == ft), None)
            divs.append({
                "name": r["name"],
                "t": ft,
                "arm_act": r["actions"][ft] if ft < len(r["actions"]) else "<end>",
                "ref_act": o["actions"][ft] if ft < len(o["actions"]) else "<end>",
                "arm_cf": r["cf_goal"],
                "ref_cf": o["cf_goal"],
                "decomp_at_t": dc,
            })
    return {"diff_episodes": len(divs), "examples": divs[:8]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    splits = build_bio_crossing_benchmark_splits()
    dev_specs = list(splits["val"]) + list(splits["controls"])
    ctrl_specs = list(splits["controls"])
    ckpt_root = ROOT / "runs" / "controlled-cns-cycle-v1" / "ckpts"
    ck_mlp = str(ckpt_root / "Bio_Full_MLP" / "mlp_weights.npz")
    ck_m2 = str(ckpt_root / "MaleCNS_Mode2" / "malecns_gains.npz")

    # Frozen Planner_Only reference on P0-1 + P0_2b_LocalClear
    print("[Stage 1.1] Evaluating Planner_Only reference...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        po_rows = list(ex.map(eval_arm_episode, dev_specs, ["Planner_Only"] * len(dev_specs)))

    # 2x2 Matched Factorial + EventCommit Prototype
    factorial_arms = [
        ("A_OrigSched_NoScore", "orig_macro", "none", None),
        ("B1_OrigSched_BioMLP", "orig_macro", "full", ck_mlp),
        ("B2_OrigSched_Mode2", "orig_macro", "full", ck_m2),
        ("C_SixTick_NoScore", "six_tick", "none", None),
        ("D1_SixTick_BioMLP", "six_tick", "full", ck_mlp),
        ("D2_SixTick_Mode2", "six_tick", "full", ck_m2),
        ("E1_EventCommit_BioMLP", "event_commit", "full", ck_mlp),
        ("E2_EventCommit_Mode2", "event_commit", "full", ck_m2),
    ]
    jobs = [(sp, tag, sch, sm, ck) for (tag, sch, sm, ck) in factorial_arms for sp in dev_specs]

    # Extra controls-only isolation of Mode2 risk vs util+prog penalties
    comp_arms = [
        ("D2_RiskOnly_Mode2", "six_tick", "risk_only", ck_m2),
        ("D2_UtilProgOnly_Mode2", "six_tick", "util_prog_only", ck_m2),
    ]
    comp_jobs = [(sp, tag, sch, sm, ck) for (tag, sch, sm, ck) in comp_arms for sp in ctrl_specs]

    print(f"[Stage 1.2] Running {len(jobs) + len(comp_jobs)} factorial + component episodes...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows_all = list(ex.map(_run_factorial_episode, jobs))
        comp_rows_all = list(ex.map(_run_factorial_episode, comp_jobs))

    by_arm: Dict[str, List[dict]] = {"Planner_Only": po_rows}
    for r in rows_all:
        by_arm.setdefault(r["arm"], []).append(r)

    comp_by_arm: Dict[str, List[dict]] = {}
    for r in comp_rows_all:
        comp_by_arm.setdefault(r["arm"], []).append(r)

    run_dir = ROOT / "runs" / f"stage1-executive-factorial-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    summary = {"Planner_Only": {
        "controls_12": _summarize_rows([r for r in po_rows if r["split"] == "controls"]),
        "val_36": _summarize_rows([r for r in po_rows if r["split"] == "val"]),
        "va_alcove_ped": _summarize_rows([r for r in po_rows if r["layout_family"] == "va_alcove_ped"]),
        "va_funnel_cross": _summarize_rows([r for r in po_rows if r["layout_family"] == "va_funnel_cross"]),
        "va_static_ctrl": _summarize_rows([r for r in po_rows if r["layout_family"] == "va_static_ctrl"]),
    }}
    ref_a = by_arm["A_OrigSched_NoScore"]
    for tag, _, _, _ in factorial_arms:
        rs = by_arm[tag]
        summary[tag] = {
            "controls_12": _summarize_rows([r for r in rs if r["split"] == "controls"]),
            "val_36": _summarize_rows([r for r in rs if r["split"] == "val"]),
            "va_alcove_ped": _summarize_rows([r for r in rs if r["layout_family"] == "va_alcove_ped"]),
            "va_funnel_cross": _summarize_rows([r for r in rs if r["layout_family"] == "va_funnel_cross"]),
            "va_static_ctrl": _summarize_rows([r for r in rs if r["layout_family"] == "va_static_ctrl"]),
            "paired_val_vs_A": _paired_bootstrap([r for r in rs if r["split"] == "val"], [r for r in ref_a if r["split"] == "val"]),
            "first_div_controls_vs_A": _first_div([r for r in rs if r["split"] == "controls"], [r for r in ref_a if r["split"] == "controls"]),
        }

    comp_summary = {
        tag: _summarize_rows(comp_by_arm[tag]) for tag in comp_by_arm
    }
    comp_summary["D2_RiskOnly_div_vs_A"] = _first_div(comp_by_arm["D2_RiskOnly_Mode2"], [r for r in ref_a if r["split"] == "controls"])
    comp_summary["D2_UtilProgOnly_div_vs_A"] = _first_div(comp_by_arm["D2_UtilProgOnly_Mode2"], [r for r in ref_a if r["split"] == "controls"])

    doc = {"run_dir": run_dir.relative_to(ROOT).as_posix(), "factorial": summary, "score_component_controls": comp_summary}
    (run_dir / "summary.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"SAVED: {doc['run_dir']}")
    for k, d in summary.items():
        print(f"  {k:24s} | ctrl12: cf={d['controls_12']['cf_goals']}/12 stops={d['controls_12']['mean_needless_stops']} | val36: cf={d['val_36']['cf_goals']}/36 ce={d['val_36']['contact_episodes']} tot_c={d['val_36']['total_contacts']} stops={d['val_36']['mean_needless_stops']}")
    print("  COMPONENT CONTROLS:", comp_summary["D2_RiskOnly_Mode2"], "|", comp_summary["D2_UtilProgOnly_Mode2"])


if __name__ == "__main__":
    main()
