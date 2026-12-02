"""Common Frozen Planner with Validated Prefix Neural Evaluator for Crossing Control.

Integrates any matched Pure-NumPy crossing predictor (Full_T4T5, Dir_Ablated,
Conv_Motion) into the exact frozen G4.1 Arm D planner over the verified K = 10 tick
(0.50 s) candidate prefix while preserving Stage-0 independent protection, Stage-1
occupancy validation, normal queue execution, and explicit validation hooks
(recording evaluator, reversed candidate rankings, forced prediction failure).
"""
from __future__ import annotations

import math
from time import perf_counter
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from e4_bio_crossing_features import (
    CAND_DIM,
    ConvOpticalFlowEstimator,
    MODES,
    MotionHistoryBuffer,
    PREFIX_DT_S,
    PREFIX_TICKS,
    STATE_DIM,
    assemble_state_by_mode,
    extract_prefix_candidate_features,
    extract_shared_base_state,
)
from e4_bio_crossing_train import PortableBioCrossingPredictor
from e4_g2_planner import InterruptionEvent
from e4_g41_planner import ExperimentalG41Planner, compute_stopping_tail_ticks
from e4_g41_protocol import comparison_candidates
from p712_phase_e3_geometry import (
    GeneralPlannerDecision,
    build_general_lattice,
    compute_candidate_voi_stats,
    compute_goal_corridor_roi,
    goal_kinematics,
)
from safety_arbitrator_v2 import IntegrityReport
from sensor_occupancy_map import SensorLocalOccupancyMap, _wrap

CHECKPOINT_CONTRACT = {
    "base_planner": "ExperimentalG41Planner(arm='D')",
    "state_dim": STATE_DIM,
    "cand_dim": CAND_DIM,
    "prefix_ticks": PREFIX_TICKS,
    "prefix_dt_s": PREFIX_DT_S,
}


class BioCrossingPlanner:
    """Frozen common planner optionally guided on K=10 prefixes by a trained checkpoint."""

    def __init__(
        self,
        predictor: Optional[PortableBioCrossingPredictor] = None,
        mode_name: str = "Planner_Only",
        total_budget_ms: float = 48.0,
        voi_weight: float = 0.85,
        risk_weight: float = 2.40,
        prog_weight: float = 0.45,
        util_weight: float = 1.25,
        reverse_rankings: bool = False,
        force_prediction_failure: bool = False,
        recording_callback: Optional[Callable[[dict], None]] = None,
    ):
        self.base_g41 = ExperimentalG41Planner(arm="D", total_budget_ms=total_budget_ms, voi_weight=voi_weight)
        self.base = self.base_g41.base
        self.predictor = predictor
        self.mode_name = str(mode_name)
        self.total_budget_ms = float(total_budget_ms)
        self.voi_weight = float(voi_weight)
        self.risk_weight = float(risk_weight)
        self.prog_weight = float(prog_weight)
        self.util_weight = float(util_weight)
        self.reverse_rankings = bool(reverse_rankings)
        self.force_prediction_failure = bool(force_prediction_failure)
        self.recording_callback = recording_callback

        self.learned_head_calls: int = 0
        self.learned_prediction_failures: int = 0
        self.last_decision: Optional[GeneralPlannerDecision] = None
        self.interruption_log: List[InterruptionEvent] = []
        self._tick_counter: int = 0

    def reset(self) -> None:
        self.base_g41.reset()
        self.learned_head_calls = 0
        self.learned_prediction_failures = 0
        self.last_decision = None
        self.interruption_log.clear()
        self._tick_counter = 0

    def _score_with_checkpoint(
        self,
        state_vec: np.ndarray,
        evaluated: List[Tuple[str, Tuple[str, ...], dict]],
        exec_by_name: Dict[str, Tuple[str, ...]],
        occ_map: SensorLocalOccupancyMap,
        roi: dict,
        tick: int,
    ) -> Optional[Dict[str, dict]]:
        if self.predictor is None:
            return None
        try:
            if self.force_prediction_failure:
                raise RuntimeError("injected_prediction_failure")
            # Build prefix features aligned to exec_sq[:PREFIX_TICKS]
            c_rows = extract_prefix_candidate_features(
                [(nm, exec_by_name[nm], res) for nm, _sc, res in evaluated],
                occ_map,
                roi,
            )
            z = self.predictor.encode_state(state_vec)
            preds = self.predictor.predict_candidates(z, c_rows)
            if not (np.all(np.isfinite(preds["p_risk"])) and np.all(np.isfinite(preds["pred_util"]))):
                raise ValueError("non_finite_prediction")
            self.learned_head_calls += 1
            out = {}
            for i, (nm, _sc, _res) in enumerate(evaluated):
                out[nm] = {
                    "p_risk": float(preds["p_risk"][i]),
                    "pred_prog": float(preds["pred_prog"][i]),
                    "pred_util": float(preds["pred_util"][i]),
                    "prefix_ticks": min(len(exec_by_name[nm]), PREFIX_TICKS),
                }
            if self.recording_callback is not None:
                self.recording_callback({
                    "tick": tick,
                    "mode": self.mode_name,
                    "state_shape": tuple(state_vec.shape),
                    "cand_shape": tuple(c_rows.shape),
                    "reversed": self.reverse_rankings,
                    "sample_hold_brake": out.get("hold_brake"),
                    "sample_forward_80": out.get("g41_forward_80"),
                })
            return out
        except Exception:
            self.learned_prediction_failures += 1
            return None

    def step(
        self,
        obs: dict,
        occ_map: SensorLocalOccupancyMap,
        belief_snap: dict,
        integrity: IntegrityReport,
        vis_out: dict,
        goal_xy: Tuple[float, float],
        prev_action: str = "brake",
        ipm_out: Optional[dict] = None,
        state_vec: Optional[np.ndarray] = None,
        deadline_ms: Optional[float] = None,
        trace_out: Optional[dict] = None,
        record_candidates: bool = False,
    ) -> Tuple[str, str]:
        """Execute one planning step with preserved Stage-0 safety and prefix-validated neural scoring."""
        t0 = perf_counter()
        cur_tick = self._tick_counter
        self._tick_counter += 1
        eff_budget = self.total_budget_ms if deadline_ms is None else float(deadline_ms)
        now = float(obs["time_s"])

        # Stage 0: Unconditional independent protective gate (NEVER altered or bypassed by learned model)
        w_l, w_r = bool(obs.get("whisker_left")), bool(obs.get("whisker_right"))
        if w_l or w_r or not integrity.camera_healthy:
            trig = "whisker" if (w_l or w_r) else "sensor_outage"
            if self.base.plan:
                self.interruption_log.append(
                    InterruptionEvent(cur_tick, trig, "replaced", self.base.plan_name, self.base.trans_in_plan, len(self.base.plan))
                )
            act, rsn = self.base.step(
                obs, occ_map, belief_snap, integrity, vis_out,
                prev_action=prev_action, ipm_out=ipm_out, deadline_ms=0.0, trace_out=trace_out,
            )
            self.last_decision = GeneralPlannerDecision("protective" if (w_l or w_r) else "abstain", rsn, False, 0.0, 0.0)
            if trace_out is not None:
                trace_out.update(replanned=False, protection_reason=trig, protection_detail=rsn)
            return act, rsn

        em_stop, dyn_loom, threat_rsn = self.base._dynamic_threat_check(
            obs, belief_snap, integrity, vis_out, occ_map.speed, prev_action, ipm_out=ipm_out
        )
        if em_stop:
            if self.base.plan:
                self.interruption_log.append(
                    InterruptionEvent(cur_tick, "protective_em", "replaced", self.base.plan_name, self.base.trans_in_plan, len(self.base.plan))
                )
            self.base.plan = []
            self.base.plan_name = "em_brake"
            self.last_decision = GeneralPlannerDecision("protective", threat_rsn, False, 0.0, 0.0)
            if trace_out is not None:
                trace_out.update(replanned=False, protection_reason="protective_em", protection_detail=threat_rsn)
            return "brake", f"e3:protect({threat_rsn})"

        # Stage 1: Persistence & periodic refresh (matches frozen Arm D timing)
        eff_refresh = 4 if (
            abs(float(vis_out.get("residual_lc4", 0.0))) >= 0.25
            or float(vis_out.get("lateral_imbalance", 0.0)) >= 0.45
        ) else 5

        need_replan = False
        replan_why = "persist"
        if not self.base.plan:
            need_replan, replan_why = True, "queue_empty"
        elif dyn_loom and self.base.plan[0] in ("forward", "slow"):
            need_replan, replan_why = True, "dynamic_loom_interrupt"
        else:
            rem_chk = occ_map.evaluate_sequence(self.base.plan[: min(len(self.base.plan), 14)], append_brake_tail=True)
            if not rem_chk["safe"]:
                need_replan, replan_why = True, "plan_invalidated_occupied"
            elif self.base.trans_in_plan >= eff_refresh and self.base.plan[0] in ("forward", "slow"):
                need_replan, replan_why = True, "periodic_refresh"

        if not need_replan and self.base.plan:
            act = self.base.plan.pop(0)
            self.base.steps_in_plan += 1
            if act in ("forward", "slow"):
                self.base.trans_in_plan += 1
            if trace_out is not None:
                trace_out.update(replanned=False, plan_name=self.base.plan_name, persist_reason=replan_why)
            return act, f"e3:persist({self.base.plan_name})"

        if (eff_budget - (perf_counter() - t0) * 1000.0) <= 2.0 or (deadline_ms is not None and deadline_ms <= 0.0):
            lat_fast = build_general_lattice(float(occ_map.pose[2]), goal_kinematics(occ_map.pose, goal_xy)["alpha_goal"], include_active=False)
            ev_fast = occ_map.evaluate_batch(lat_fast, now=now)
            gk = goal_kinematics(occ_map.pose, goal_xy)
            best_f = None
            for nm, sq, res in ev_fast:
                if not res["safe"]:
                    continue
                if dyn_loom and sq[0] in ("forward", "slow") and res["progress_x_m"] > 0.04:
                    continue
                d_end = math.hypot(gk["gx"] - float(res["terminal_x_m"]), gk["gy"] - float(res["terminal_y_m"]))
                j = (gk["d_goal"] - d_end) - 0.15 * abs(_wrap(float(res["terminal_yaw_rad"]) - gk["theta_goal"]))
                if best_f is None or j > best_f[0]:
                    best_f = (j, nm, sq)
            if best_f is None:
                self.last_decision = GeneralPlannerDecision("abstain", "deadline_abstain", False, 0.0, 0.0)
                return "brake", "e3:deadline_abstain"
            self.base.plan = list(best_f[2][1:])
            self.base.plan_name = best_f[1]
            self.base.steps_in_plan = 1
            self.base.trans_in_plan = 1 if best_f[2][0] in ("forward", "slow") else 0
            self.last_decision = GeneralPlannerDecision("deadline_fallback", "deadline_fallback_sensor", False, 0.0, 0.0)
            return best_f[2][0], f"e3:deadline_fallback({best_f[1]})"

        roi = compute_goal_corridor_roi(occ_map, goal_xy, now=now)
        gk = roi["gk"]
        proto_pairs = list(comparison_candidates("D", gk["yaw_r"], gk["alpha_goal"]))
        exec_by_name: Dict[str, Tuple[str, ...]] = {nm: cmds for nm, cmds, _sc in proto_pairs}
        cands_for_eval = [(nm, sc) for nm, _cmds, sc in proto_pairs]
        evaluated = occ_map.evaluate_batch(cands_for_eval, now=now)

        # Evaluate trained prefix checkpoint BEFORE expensive VOI raycasting, and skip VOI when forward_clear is True
        learned_map = None
        if self.predictor is not None and state_vec is not None and (eff_budget - (perf_counter() - t0) * 1000.0) > 1.0:
            learned_map = self._score_with_checkpoint(state_vec, evaluated, exec_by_name, occ_map, roi, cur_tick)

        voi_map = compute_candidate_voi_stats(evaluated, occ_map, roi, integrity) if (not roi["forward_clear"]) else {}

        scored = []
        fp_samples = max(getattr(occ_map, "fp_sample_count", 16), 1)
        for nm, sc_sq, res in evaluated:
            if not res["safe"]:
                continue
            exec_sq = exec_by_name[nm]
            a0 = exec_sq[0]
            if dyn_loom and a0 in ("forward", "slow") and float(res["progress_x_m"]) > 0.04:
                continue

            tx, ty, tyaw = float(res["terminal_x_m"]), float(res["terminal_y_m"]), float(res["terminal_yaw_rad"])
            d_end = math.hypot(gk["gx"] - tx, gk["gy"] - ty)
            goal_prog = gk["d_goal"] - d_end
            yaw_err = abs(_wrap(tyaw - gk["theta_goal"]))
            clr = min(0.25, float(res["min_clearance_m"]))
            denom = max(float(res.get("rollout_samples", len(sc_sq) * fp_samples)), 1.0)
            unk_frac = float(res["unknown_hits"]) / denom
            n_turns = sum(1 for a in sc_sq if a in ("left", "right"))
            time_cost = 0.008 * len(sc_sq) + 0.012 * n_turns

            j_geom = (
                1.55 * goal_prog
                - 0.22 * yaw_err
                + 0.42 * clr
                - 0.35 * unk_frac
                - time_cost
            )
            if a0 == "brake":
                j_geom -= 0.08

            vc = voi_map.get(nm, {})
            voi = float(vc.get("voi", 0.0))
            sense_cost = 0.018 * n_turns
            is_view = nm.startswith(("view_", "flank_", "ext_"))
            j_base = j_geom + (self.voi_weight * voi - (0.35 * sense_cost if is_view else 0.0) if not roi["forward_clear"] else 0.0)

            j_total = j_base
            if learned_map is not None and nm in learned_map:
                lp = learned_map[nm]
                # Prefix neural delta combines calibrated risk avoidance + safe advance utility
                delta = (
                    -self.risk_weight * lp["p_risk"]
                    + self.prog_weight * lp["pred_prog"]
                    + self.util_weight * lp["pred_util"]
                )
                if self.reverse_rankings:
                    delta = -delta
                j_total = j_base + delta

            scored.append((float(j_total), nm, exec_sq, res, voi, sense_cost, is_view))

        if not scored:
            self.base.plan = []
            self.base.plan_name = "hold_brake"
            self.last_decision = GeneralPlannerDecision("abstain", "no_safe_candidate", False, 0.0, 0.0)
            return "brake", "e3:abstain(no_safe)"

        scored.sort(key=lambda x: x[0], reverse=True)
        best_j, best_nm, best_exec_sq, _best_res, best_voi, best_scost, is_view = scored[0]
        self.base.plan = list(best_exec_sq[1:])
        self.base.plan_name = best_nm
        self.base.steps_in_plan = 1
        self.base.trans_in_plan = 1 if best_exec_sq[0] in ("forward", "slow") else 0
        sel_mode = "active_sensing" if (is_view or best_voi > 0.025) else ("abstain" if best_exec_sq[0] == "brake" else "goal_directed")
        self.last_decision = GeneralPlannerDecision(sel_mode, f"{self.mode_name}:{replan_why}", sel_mode == "active_sensing", best_voi, best_scost)
        if trace_out is not None:
            trace_out.update(
                replanned=True,
                replan_why=replan_why,
                plan_name=best_nm,
                best_j=round(best_j, 4),
                selected_mode=sel_mode,
                top3=[(x[1], round(x[0], 4)) for x in scored[:3]],
            )
        return best_exec_sq[0], f"e3:{self.mode_name}({best_nm},J={best_j:.3f})"
