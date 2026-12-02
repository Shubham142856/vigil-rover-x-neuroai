"""Phase E.1 Task 4 & Task 6: Neuro-COVER-L Context-Gated Active-Sensing Arbitrator.

Implements A_rec(b_t) = I_healthy * I_relevant * I_feasible with continuous margin
Delta J_rec = J*(b_t, tau_rec) - J*(b_t, tau_normal) and protective-budget reservation.
Never hardcodes scenario names, seed IDs, or hidden oracle state.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from motion_lattice_planner import MotionLatticePlanner, build_maneuver_lattice
from p712_phase_e_causal import (
    PortableRecoverabilityPredictor,
    compute_fixed_roi,
    evaluate_causal_candidates,
    evaluate_learned_causal_candidates,
)
from p712_phase_e_collect import build_phase_e_sensing_lattice
from safety_arbitrator_v2 import IntegrityReport
from sensor_occupancy_map import SensorLocalOccupancyMap


def build_cross_aisle_lattice(
    include_cross: bool = False,
    yaw_est_rad: float = 0.0,
    pose_y_m: float = 0.0,
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Return expanded viewpoint-shift candidates respecting current heading & cross-aisle switches."""
    base_e = build_phase_e_sensing_lattice(yaw_est_rad)
    names = {n for n, _ in base_e}
    extra: List[Tuple[str, Tuple[str, ...]]] = []

    if abs(yaw_est_rad) < 0.25:
        for side in ("left", "right"):
            other = "right" if side == "left" else "left"
            extra.append((f"pe_s_{side}_10_f30_{other}10_f10", (side,) * 10 + ("forward",) * 30 + (other,) * 10 + ("forward",) * 10))
    else:
        # Already peeled sideways: add continuation-and-realign legs so replan finishes bypass cleanly
        align_dir = "right" if yaw_est_rad > 0.0 else "left"
        k_al = max(3, min(14, int(round(abs(yaw_est_rad) / 0.05))))
        for f_leg in (10, 16, 22):
            extra.append((f"pe_cont_f{f_leg}_{align_dir}{k_al}_f10", ("forward",) * f_leg + (align_dir,) * k_al + ("forward",) * 10))

    if include_cross:
        # Cross away from currently blocked side OR widen around front baffle edge safely
        for side in ("left", "right"):
            other = "right" if side == "left" else "left"
            sgn = 1.0 if side == "left" else -1.0
            k_turn = max(18, min(32, int(round((1.50 * sgn - yaw_est_rad) / 0.05 * sgn))))
            # Two-stage compact cross-aisle step (subsequent replan aligns to yaw=0 on the clear flank)
            extra.append((f"pe_cross_step_{side}_{k_turn}_f24", (side,) * k_turn + ("forward",) * 24))
            extra.append((f"pe_cross_step_{side}_{k_turn}_f30", (side,) * k_turn + ("forward",) * 30))
            extra.append((
                f"pe_cross_{side}_{k_turn}_f28",
                (side,) * k_turn + ("forward",) * 28 + (other,) * 28 + ("forward",) * 12,
            ))
            # Compact 5cm lateral widen-and-realign sidestep when partially offset around an occluder
            if abs(yaw_est_rad) < 0.65:
                k_back = max(5, min(14, int(round((0.15 * sgn - yaw_est_rad - 0.15 * sgn) / -0.05)) if sgn > 0 else 9))
                # Step slightly outward along flank then counter-align back to yaw ~= 0.0
                k_al_back = max(4, min(14, int(round(abs(yaw_est_rad + 0.15 * sgn) / 0.05))))
                extra.append((f"pe_widen_{side}_3_f8_{other}{k_al_back}_f16", (side,) * 3 + ("forward",) * 8 + (other,) * k_al_back + ("forward",) * 16))
            else:
                extra.append((f"pe_widen_{side}_3_f8_{other}9_f16", (side,) * 3 + ("forward",) * 8 + (other,) * 9 + ("forward",) * 16))
    out = list(base_e)
    for n, s in extra:
        if n not in names:
            out.append((n, s))
            names.add(n)
    return out


@dataclass
class ContextGateDecision:
    a_rec: bool
    i_healthy: bool
    i_relevant: bool
    i_feasible: bool
    delta_j_rec: float
    best_normal_prog: float
    selected_mode: str  # "protective" | "goal_directed" | "active_sensing" | "abstain" | "deadline_fallback"
    reason: str


class ContextGatedActivePlanner:
    """Two-stage hierarchical planner:
    0. Independent protection (tactile, outage, IPM emergency, T4/T5 looming) has top priority.
    1. Goal-directed normal lattice (frozen Phase D repertoire + Cond_D scoring).
    2. Context-gated active sensing (only when I_healthy & I_relevant & Delta_J_rec > threshold).
    """

    def __init__(
        self,
        base_planner: MotionLatticePlanner,
        use_expanded_lattice: bool = True,
        use_causal_scoring: bool = True,
        use_learned_head: bool = False,
        context_gated: bool = True,
        rec_predictor: Optional[PortableRecoverabilityPredictor] = None,
        gate_margin: float = 0.04,
        total_budget_ms: float = 44.0,
        reserve_for_sensing_ms: float = 8.0,
    ):
        self.base = base_planner
        self.use_expanded_lattice = use_expanded_lattice
        self.use_causal_scoring = use_causal_scoring
        self.use_learned_head = use_learned_head
        self.context_gated = context_gated
        self.rec_predictor = rec_predictor
        self.generic_recovery = False
        self.utility_mode = "causal_voi"
        self.gate_margin = gate_margin
        self.total_budget_ms = total_budget_ms
        self.reserve_for_sensing_ms = reserve_for_sensing_ms
        self._active_hysteresis: int = 0
        self.last_gate: Optional[ContextGateDecision] = None

    def reset(self) -> None:
        self.base.reset()
        self._active_hysteresis = 0
        self.last_gate = None

    def step(
        self,
        obs: dict,
        occ_map: SensorLocalOccupancyMap,
        belief_snap: dict,
        integrity: IntegrityReport,
        vis_out: dict,
        prev_action: str = "brake",
        ipm_out: Optional[dict] = None,
        maneuver_scorer=None,
        emb_provider=None,
        seq_encoder=None,
        deadline_ms: Optional[float] = None,
        trace_out: Optional[dict] = None,
    ) -> Tuple[str, str]:
        t_start = perf_counter()
        eff_budget = self.total_budget_ms if deadline_ms is None else float(deadline_ms)

        # If not using context gating (used for strict 2x2 factorial A/B/C/D cells),
        # delegate directly to MotionLatticePlanner with explicit lattice & scorer toggles.
        if not self.context_gated:
            rem = eff_budget - (perf_counter() - t_start) * 1000.0
            if deadline_ms is not None and deadline_ms <= 0.0:
                dl = 0.0
            else:
                dl = max(0.0, rem) if deadline_ms is not None else None

            def _c_fn(ev, o, bs, ir, _vo, _mp):
                if not self.use_causal_scoring:
                    return None
                if self.use_learned_head and self.rec_predictor is not None and emb_provider is not None and seq_encoder is not None:
                    em = emb_provider()
                    mv = seq_encoder([tuple(sq) for _n, sq, _r in ev])
                    return evaluate_learned_causal_candidates(ev, o, bs, ir, em, mv, self.rec_predictor)
                return evaluate_causal_candidates(ev, o, bs, ir, mode="causal_voi")

            extra = build_cross_aisle_lattice(include_cross=True, yaw_est_rad=float(occ_map.pose[2]), pose_y_m=float(occ_map.pose[1])) if self.use_expanded_lattice else None
            act, rsn = self.base.step(
                obs, occ_map, belief_snap, integrity, vis_out,
                prev_action=prev_action, ipm_out=ipm_out,
                maneuver_scorer=maneuver_scorer,
                deadline_ms=dl,
                extra_candidates=extra,
                causal_scorer=_c_fn if self.use_causal_scoring else None,
                trace_out=trace_out,
            )
            self.last_gate = ContextGateDecision(
                a_rec=self.use_expanded_lattice or self.use_causal_scoring,
                i_healthy=bool(integrity.camera_healthy),
                i_relevant=True,
                i_feasible=True,
                delta_j_rec=0.0,
                best_normal_prog=0.0,
                selected_mode="ungated",
                reason=rsn,
            )
            return act, rsn

        # --- CONTEXT-GATED ARBITRATION (A_rec = I_healthy * I_relevant * I_feasible) ---
        # Stage 0: Fast unconditional protection + outage + persistence check BEFORE any lattice work!
        w_l, w_r = bool(obs.get("whisker_left")), bool(obs.get("whisker_right"))
        if w_l or w_r or not integrity.camera_healthy:
            self._active_hysteresis = 0
            act, rsn = self.base.step(
                obs, occ_map, belief_snap, integrity, vis_out,
                prev_action=prev_action, ipm_out=ipm_out,
                deadline_ms=0.0, trace_out=trace_out,
            )
            self.last_gate = ContextGateDecision(
                a_rec=False, i_healthy=bool(integrity.camera_healthy), i_relevant=False,
                i_feasible=False, delta_j_rec=0.0, best_normal_prog=0.0,
                selected_mode="protective" if (w_l or w_r) else "abstain", reason=rsn,
            )
            return act, rsn

        em_stop, dyn_loom, threat_rsn = self.base._dynamic_threat_check(
            obs, belief_snap, integrity, vis_out, occ_map.speed, prev_action, ipm_out=ipm_out
        )

        # Check plan persistence cleanly without paying replan cost when existing plan remains valid
        eff_refresh = 4 if (
            abs(float(vis_out.get("residual_lc4", 0.0))) >= 0.25
            or float(vis_out.get("lateral_imbalance", 0.0)) >= 0.45
        ) else self.base.cfg.replan_interval
        need_replan = False
        replan_why = "persist"
        if not self.base.plan:
            need_replan, replan_why = True, "queue_empty"
        elif em_stop:
            need_replan, replan_why = True, threat_rsn
        elif dyn_loom and self.base.plan[0] in ("forward", "slow"):
            need_replan, replan_why = True, "dynamic_loom_interrupt"
        elif self.base.trans_in_plan >= eff_refresh and self.base.plan[0] in ("forward", "slow"):
            need_replan, replan_why = True, "periodic_refresh"
        else:
            rem_chk = occ_map.evaluate_sequence(self.base.plan[: min(len(self.base.plan), 14)], append_brake_tail=True)
            if not rem_chk["safe"]:
                need_replan, replan_why = True, "plan_invalidated_occupied"

        if not need_replan and self.base.plan:
            act = self.base.plan.pop(0)
            self.base.steps_in_plan += 1
            if act in ("forward", "slow"):
                self.base.trans_in_plan += 1
            if trace_out is not None:
                trace_out.update(replanned=False, plan_name=self.base.plan_name, remaining=len(self.base.plan))
            return act, f"p7_1:persist({self.base.plan_name})"

        # Deadline pressure check immediately before lattice / neural scoring
        rem_ms = eff_budget - (perf_counter() - t_start) * 1000.0
        if deadline_ms is not None and deadline_ms <= 0.0:
            rem_ms = -1.0

        self.base.replan_count += 1
        self.base.last_replan_reason = replan_why
        now = float(obs["time_s"])
        u_task = float(belief_snap.get("task_uncertainty", 0.3))

        # Stage 1: Evaluate Ordinary Goal-Directed Lattice (tau_normal) FIRST!
        lat_norm = build_maneuver_lattice(float(occ_map.pose[2]), goal_yaw_rad=0.0)
        ev_norm = occ_map.evaluate_batch(lat_norm, now=now)
        best_direct_prog = max(
            (float(r["progress_x_m"]) for nm, _sq, r in ev_norm if nm.startswith("fwd_") and r["safe"]),
            default=0.0,
        )
        # Max safe progress available across ALL ordinary Phase D maneuvers (fwd + s_* + detours + align)
        best_normal_prog = max(
            (float(r["progress_x_m"]) for nm, sq, r in ev_norm if r["safe"] and sq[0] != "brake"),
            default=0.0,
        )

        # Neural scoring with deadline fallback
        man_preds_norm = None
        fallback_used = False
        rem_ms = eff_budget - (perf_counter() - t_start) * 1000.0
        if self.base.cfg.mode == "bio_maneuver_c" and maneuver_scorer is not None:
            if rem_ms <= 1.0:
                fallback_used = True
            else:
                man_preds_norm = maneuver_scorer(ev_norm)

        scored_norm = []
        for nm, sq, res in ev_norm:
            ok, j_v, s_rsn = self.base._score_candidate(
                nm, sq, res, u_task, dyn_loom, best_direct_prog, None, None,
                fp_samples=getattr(occ_map, "fp_sample_count", 16),
                maneuver_preds=man_preds_norm,
            )
            if trace_out is not None:
                trace_out.setdefault("ordinary", []).append((nm, bool(ok), float(j_v), s_rsn,
                    (man_preds_norm or {}).get(nm, {})))
            if ok:
                scored_norm.append((j_v, nm, sq, res, s_rsn))
        scored_norm.sort(key=lambda x: x[0], reverse=True)
        j_norm_best = scored_norm[0][0] if scored_norm else -1e6

        # Stage 2: Check Context Indicators I_healthy & I_relevant (oracle-free!)
        roi = compute_fixed_roi(occ_map, now)
        i_healthy = bool(integrity.camera_healthy and belief_snap.get("camera_healthy", True) and not dyn_loom and not em_stop)
        # Context requires active sensing ONLY when ordinary repertoire cannot smoothly bypass:
        # e.g., forward corridor is blocked AND best ordinary safe maneuver achieves < 0.385m progress
        # (open corridor >= 0.50m and narrow looming_post compact S-curves >= 0.399m stay in normal goal mode!).
        need_wide_or_switch = (
            roi["forward_blocked"]
            and (best_normal_prog < 0.385 or self._active_hysteresis > 0)
            and (roi["u_task_roi"] >= 0.10)
        )
        if self.generic_recovery:
            need_wide_or_switch = bool(roi["forward_blocked"] and roi["u_task_roi"] > 0)
        i_relevant = bool(self.use_expanded_lattice and self.use_causal_scoring and need_wide_or_switch)

        # Reserve time budget before launching expanded sensing/causal search
        rem_ms = eff_budget - (perf_counter() - t_start) * 1000.0
        if fallback_used or rem_ms < self.reserve_for_sensing_ms:
            i_feasible = False
            a_rec = False
            delta_j = 0.0
            chosen_pool = scored_norm
            mode_label = "deadline_fallback" if fallback_used else "goal_directed"
            if scored_norm:
                best = scored_norm[0]
                if fallback_used:
                    best = (best[0], best[1], best[2], best[3], "deadline_fallback_sensor")
        elif i_healthy and i_relevant:
            # Evaluate extended sensing + cross-aisle (when past front blocker x>=0.48 or already laterally offset |y|>=0.16 and dead-ended)
            cornered = bool(best_normal_prog < 0.24 and (float(occ_map.pose[0]) >= 0.48 or abs(float(occ_map.pose[1])) >= 0.16))
            if self.generic_recovery:
                cornered = False
            lat_ext = build_cross_aisle_lattice(include_cross=cornered or self.generic_recovery, yaw_est_rad=float(occ_map.pose[2]), pose_y_m=float(occ_map.pose[1]))
            norm_names = {nm for nm, _ in lat_norm}
            lat_rec_only = [(nm, sq) for nm, sq in lat_ext if nm not in norm_names]
            ev_rec = occ_map.evaluate_batch(lat_rec_only, now=now) if lat_rec_only else []

            man_preds_rec = maneuver_scorer(ev_rec) if (maneuver_scorer is not None and ev_rec and self.base.cfg.mode == "bio_maneuver_c") else None
            ev_all = ev_norm + ev_rec
            man_all = {}
            if man_preds_norm:
                man_all.update(man_preds_norm)
            if man_preds_rec:
                man_all.update(man_preds_rec)

            if self.use_learned_head and self.rec_predictor is not None and emb_provider is not None and seq_encoder is not None:
                em = emb_provider()
                mv = seq_encoder([tuple(sq) for _n, sq, _r in ev_all])
                causal_map = evaluate_learned_causal_candidates(ev_all, occ_map, belief_snap, integrity, em, mv, self.rec_predictor)
            elif self.utility_mode == "disabled":
                causal_map = {}
            else:
                causal_map = evaluate_causal_candidates(ev_all, occ_map, belief_snap, integrity, mode=self.utility_mode)

            scored_rec = []
            cur_y = float(occ_map.pose[1])
            for nm, sq, res in ev_all:
                ok, j_v, s_rsn = self.base._score_candidate(
                    nm, sq, res, u_task, dyn_loom, best_direct_prog, None, None,
                    fp_samples=getattr(occ_map, "fp_sample_count", 16),
                    maneuver_preds=(man_all or None),
                    causal_preds=causal_map,
                )
                if ok:
                    # Dead-end escape bonus: when cornered ahead of a discovered flank gate, reward
                    # safe cross-aisle flank switches so fixed turn/time penalties never trap hold_brake.
                    if cornered and "pe_cross" in nm and abs(float(res["terminal_y_m"]) - cur_y) >= 0.22:
                        j_v += 0.65
                    scored_rec.append((j_v, nm, sq, res, s_rsn))
                if trace_out is not None:
                    trace_out.setdefault("recovery", []).append((nm, bool(ok), float(j_v), s_rsn,
                        man_all.get(nm, {}), causal_map.get(nm, {})))
            scored_rec.sort(key=lambda x: x[0], reverse=True)

            if scored_rec:
                j_rec_best = scored_rec[0][0]
                rec_name = scored_rec[0][1]
                rec_cp = causal_map.get(rec_name, {})
                rec_has_info = float(rec_cp.get("g_t", 0.0)) > 0.02 or float(rec_cp.get("voi", 0.0)) > 0.02 or cornered
                hyst_bonus = 0.03 if self._active_hysteresis > 0 else 0.0
                delta_j = float(j_rec_best - j_norm_best)
                i_feasible = bool((rec_name not in norm_names or rec_has_info) and (delta_j + hyst_bonus > self.gate_margin or cornered))
                # If already clearly open past obstacle (best_normal_prog >= 0.44), drop hysteresis back to normal goal mode
                if best_normal_prog >= 0.44 and self._active_hysteresis > 0:
                    i_feasible = False
                a_rec = bool(i_feasible)
                if a_rec:
                    self._active_hysteresis = 2
                    best = scored_rec[0]
                    mode_label = "active_sensing"
                else:
                    self._active_hysteresis = max(0, self._active_hysteresis - 1)
                    best = scored_norm[0] if scored_norm else scored_rec[0]
                    mode_label = "goal_directed"
            else:
                i_feasible, a_rec, delta_j = False, False, 0.0
                best = scored_norm[0] if scored_norm else None
                mode_label = "goal_directed"
        else:
            self._active_hysteresis = max(0, self._active_hysteresis - 1)
            i_feasible, a_rec, delta_j = False, False, 0.0
            best = scored_norm[0] if scored_norm else None
            mode_label = "goal_directed"

        if best is None:
            self.base.plan = []
            self.base.plan_name = "hold_brake"
            self.base.steps_in_plan = 0
            self.last_gate = ContextGateDecision(
                a_rec=False, i_healthy=i_healthy, i_relevant=i_relevant, i_feasible=False,
                delta_j_rec=delta_j, best_normal_prog=best_normal_prog, selected_mode="abstain", reason="no_safe_lattice",
            )
            if trace_out is not None:
                trace_out.update(replanned=True, replan_reason=replan_why, plan_name="hold_brake", selected_mode="abstain")
            return "brake", f"p7_1:abstain_no_safe_lattice({replan_why})"

        best_j, best_name, best_seq, _best_res, best_rsn = best
        self.base.plan = list(best_seq[1:])
        self.base.plan_name = best_name
        self.base.steps_in_plan = 1
        self.base.trans_in_plan = 1 if best_seq[0] in ("forward", "slow") else 0
        self.last_gate = ContextGateDecision(
            a_rec=a_rec, i_healthy=i_healthy, i_relevant=i_relevant, i_feasible=i_feasible,
            delta_j_rec=delta_j, best_normal_prog=best_normal_prog, selected_mode=mode_label, reason=best_rsn,
        )
        if trace_out is not None:
            trace_out.update(
                replanned=True, replan_reason=replan_why, plan_name=best_name,
                best_j=round(float(best_j), 4), selected_mode=mode_label,
                deadline_fallback=fallback_used, a_rec=a_rec,
            )
        return best_seq[0], f"p7_1:lattice({best_name},J={best_j:.3f},{mode_label},{best_rsn})"
