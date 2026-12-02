"""E.4-G4.1 Experimental Planner built on `e4_g41_protocol.comparison_candidates`.

Preserves exact E.4-G2 Stage-0 protection, Stage-1 queue continuation & 4/5-tick refresh,
rollout/dynamic vetoes, and scoring weights while cleanly separating:
  - `commands` (original maneuver sequence placed onto the execution queue) from
  - `scored` (common 80-tick evaluation sequence under Arms C & D).
"""
from __future__ import annotations

import math
from time import perf_counter
from typing import Callable, Dict, List, Optional, Tuple

from e4_g2_planner import InterruptionEvent
from e4_g41_protocol import Arm, comparison_candidates
from motion_lattice_planner import MotionLatticePlanner
from p712_phase_e3_geometry import (
    GeneralPlannerDecision,
    build_general_lattice,
    compute_candidate_voi_stats,
    compute_goal_corridor_roi,
    goal_kinematics,
)
from safety_arbitrator_v2 import IntegrityReport
from sensor_occupancy_map import SensorLocalOccupancyMap, _wrap


def compute_stopping_tail_ticks(seq: Tuple[str, ...], init_speed: float, max_tail_ticks: int = 12) -> int:
    """Replicate SensorLocalOccupancyMap's physical stopping-tail length for exact logging."""
    if not seq or seq[0] == "brake":
        return 0
    v_tmp = float(init_speed)
    for cmd in seq:
        tgt = 0.35 if cmd == "forward" else (0.12 if cmd == "slow" else 0.0)
        d = tgt - v_tmp
        v_tmp += 0.04 if d > 0.04 else (-0.04 if d < -0.04 else d)
    if v_tmp > 1e-4:
        return min(max_tail_ticks, max(1, int(math.ceil(v_tmp / 0.04))))
    return 0


class ExperimentalG41Planner:
    """Runs one of the four preregistered G4.1 experimental arms (`A`, `B`, `C`, `D`)."""

    def __init__(
        self,
        arm: Arm = "A",
        total_budget_ms: float = 44.0,
        voi_weight: float = 0.85,
        risk_weight: float = 0.50,
        util_weight: float = 0.55,
    ):
        if arm not in ("A", "B", "C", "D"):
            raise ValueError(f"Unknown G4.1 arm: {arm!r}")
        self.arm: Arm = arm
        self.total_budget_ms = float(total_budget_ms)
        self.voi_weight = float(voi_weight)
        self.risk_weight = float(risk_weight)
        self.util_weight = float(util_weight)
        self.base = MotionLatticePlanner()
        self.last_decision: Optional[GeneralPlannerDecision] = None
        self.interruption_log: List[InterruptionEvent] = []
        self._tick_counter: int = 0
        self.learned_head_calls: int = 0

    def reset(self) -> None:
        self.base.reset()
        self.last_decision = None
        self.interruption_log.clear()
        self._tick_counter = 0
        self.learned_head_calls = 0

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
        learned_evaluator: Optional[Callable] = None,
        deadline_ms: Optional[float] = None,
        trace_out: Optional[dict] = None,
        record_candidates: bool = True,
    ) -> Tuple[str, str]:
        t0 = perf_counter()
        cur_tick = self._tick_counter
        self._tick_counter += 1
        eff_budget = self.total_budget_ms if deadline_ms is None else float(deadline_ms)
        now = float(obs["time_s"])

        # Stage 0: Unconditional independent protective gate (identical to E4-G2)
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
            self.last_decision = GeneralPlannerDecision(
                selected_mode="protective" if (w_l or w_r) else "abstain",
                reason=rsn, a_rec=False, voi_best=0.0, sense_cost=0.0,
            )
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
            self.last_decision = GeneralPlannerDecision(
                selected_mode="protective", reason=threat_rsn, a_rec=False, voi_best=0.0, sense_cost=0.0
            )
            if trace_out is not None:
                trace_out.update(replanned=False, protection_reason="protective_em", protection_detail=threat_rsn)
            return "brake", f"e3:protect({threat_rsn})"

        # Stage 1: Evaluate ongoing maneuver persistence, safety validity, & original 4/5-tick refresh
        eff_refresh = 4 if (
            abs(float(vis_out.get("residual_lc4", 0.0))) >= 0.25
            or float(vis_out.get("lateral_imbalance", 0.0)) >= 0.45
        ) else 5

        need_replan = False
        replan_why = "persist"
        if not self.base.plan:
            need_replan, replan_why = True, "queue_empty"
            self.interruption_log.append(InterruptionEvent(cur_tick, "queue_empty", "replaced", self.base.plan_name, self.base.trans_in_plan, 0))
        elif dyn_loom and self.base.plan[0] in ("forward", "slow"):
            need_replan, replan_why = True, "dynamic_loom_interrupt"
            self.interruption_log.append(
                InterruptionEvent(cur_tick, "dynamic_loom_interrupt", "replaced", self.base.plan_name, self.base.trans_in_plan, len(self.base.plan))
            )
        else:
            rem_chk = occ_map.evaluate_sequence(self.base.plan[: min(len(self.base.plan), 14)], append_brake_tail=True)
            if not rem_chk["safe"]:
                need_replan, replan_why = True, "plan_invalidated_occupied"
                self.interruption_log.append(
                    InterruptionEvent(cur_tick, "plan_invalidated_occupied", "replaced", self.base.plan_name, self.base.trans_in_plan, len(self.base.plan))
                )
            elif self.base.trans_in_plan >= eff_refresh and self.base.plan[0] in ("forward", "slow"):
                need_replan, replan_why = True, "periodic_refresh"
                self.interruption_log.append(
                    InterruptionEvent(cur_tick, "periodic_refresh", "replaced", self.base.plan_name, self.base.trans_in_plan, len(self.base.plan))
                )

        if not need_replan and self.base.plan:
            act = self.base.plan.pop(0)
            self.base.steps_in_plan += 1
            if act in ("forward", "slow"):
                self.base.trans_in_plan += 1
            if trace_out is not None:
                trace_out.update(replanned=False, plan_name=self.base.plan_name, persist_reason=replan_why)
            return act, f"e3:persist({self.base.plan_name})"

        # Deadline pressure check (identical pre-raycast contract to frozen E4-G2)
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
                if trace_out is not None:
                    trace_out.update(replanned=True, replan_why="deadline_abstain", plan_name="hold_brake")
                return "brake", "e3:deadline_abstain"
            self.base.plan = list(best_f[2][1:])
            self.base.plan_name = best_f[1]
            self.base.steps_in_plan = 1
            self.base.trans_in_plan = 1 if best_f[2][0] in ("forward", "slow") else 0
            self.last_decision = GeneralPlannerDecision("deadline_fallback", "deadline_fallback_sensor", False, 0.0, 0.0)
            if trace_out is not None:
                trace_out.update(replanned=True, replan_why="deadline_fallback", plan_name=best_f[1])
            return best_f[2][0], f"e3:deadline_fallback({best_f[1]})"

        roi = compute_goal_corridor_roi(occ_map, goal_xy, now=now)
        gk = roi["gk"]
        proto_pairs = list(comparison_candidates(self.arm, gk["yaw_r"], gk["alpha_goal"]))
        exec_by_name: Dict[str, Tuple[str, ...]] = {nm: cmds for nm, cmds, _sc in proto_pairs}
        cands_for_eval = [(nm, sc) for nm, _cmds, sc in proto_pairs]
        evaluated = occ_map.evaluate_batch(cands_for_eval, now=now)
        voi_map = compute_candidate_voi_stats(evaluated, occ_map, roi, integrity)

        scored = []
        cand_rows = [] if record_candidates else None
        fp_samples = max(getattr(occ_map, "fp_sample_count", 16), 1)
        rejected_stats: Dict[str, int] = {"occupied_collision": 0, "dynamic_looming_veto": 0}
        init_spd = float(occ_map.speed)

        for nm, sc_sq, res in evaluated:
            exec_sq = exec_by_name[nm]
            n_turns = sum(1 for a in sc_sq if a in ("left", "right"))
            stop_tail = compute_stopping_tail_ticks(sc_sq, init_spd)
            if not res["safe"]:
                rejected_stats["occupied_collision"] += 1
                if cand_rows is not None:
                    cand_rows.append({
                        "name": nm,
                        "executable_duration": len(exec_sq),
                        "evaluated_duration": len(sc_sq),
                        "stopping_tail_ticks": stop_tail,
                        "veto_reason": "occupied_collision",
                        "progress": None, "yaw_err": None, "clearance": float(res["min_clearance_m"]),
                        "unknown_fraction": None, "duration_cost": None, "turn_cost": None,
                        "information_gain_g": 0.0, "information_gain_voi": 0.0,
                        "inherited_penalties": 0.0, "total": None,
                    })
                continue
            a0 = exec_sq[0]
            if dyn_loom and a0 in ("forward", "slow") and float(res["progress_x_m"]) > 0.04:
                rejected_stats["dynamic_looming_veto"] += 1
                if cand_rows is not None:
                    cand_rows.append({
                        "name": nm,
                        "executable_duration": len(exec_sq),
                        "evaluated_duration": len(sc_sq),
                        "stopping_tail_ticks": stop_tail,
                        "veto_reason": "dynamic_looming_veto",
                        "progress": None, "yaw_err": None, "clearance": float(res["min_clearance_m"]),
                        "unknown_fraction": None, "duration_cost": None, "turn_cost": None,
                        "information_gain_g": 0.0, "information_gain_voi": 0.0,
                        "inherited_penalties": 0.0, "total": None,
                    })
                continue

            tx, ty, tyaw = float(res["terminal_x_m"]), float(res["terminal_y_m"]), float(res["terminal_yaw_rad"])
            d_end = math.hypot(gk["gx"] - tx, gk["gy"] - ty)
            goal_prog = gk["d_goal"] - d_end
            yaw_err = abs(_wrap(tyaw - gk["theta_goal"]))
            clr = min(0.25, float(res["min_clearance_m"]))
            denom = max(float(res.get("rollout_samples", len(sc_sq) * fp_samples)), 1.0)
            unk_frac = float(res["unknown_hits"]) / denom
            duration_cost = 0.008 * len(sc_sq)
            turn_cost = 0.012 * n_turns
            time_cost = duration_cost + turn_cost

            # Preserve exact E4-G2 float expression order for bit-exact Arm A parity
            j_geom = (
                1.55 * goal_prog
                - 0.22 * yaw_err
                + 0.42 * clr
                - 0.35 * unk_frac
                - time_cost
            )
            brake_pen = 0.0
            if a0 == "brake":
                brake_pen = -0.08
                j_geom -= 0.08

            vc = voi_map.get(nm, {})
            g_t = float(vc.get("g_t", 0.0))
            voi = float(vc.get("voi", 0.0))
            sense_cost = 0.018 * n_turns
            is_view = nm.startswith(("view_", "flank_", "ext_"))
            j_total = j_geom
            voi_term = 0.0
            sense_delib_pen = 0.0
            if not roi["forward_clear"]:
                voi_term = self.voi_weight * voi
                sense_delib_pen = -(0.35 * sense_cost) if is_view else 0.0
                j_total += self.voi_weight * voi - (0.35 * sense_cost if is_view else 0.0)

            if cand_rows is not None:
                cand_rows.append({
                    "name": nm,
                    "executable_duration": len(exec_sq),
                    "evaluated_duration": len(sc_sq),
                    "stopping_tail_ticks": stop_tail,
                    "veto_reason": None,
                    "progress": goal_prog,
                    "yaw_err": yaw_err,
                    "clearance": clr,
                    "unknown_fraction": unk_frac,
                    "duration_cost": duration_cost,
                    "turn_cost": turn_cost,
                    "information_gain_g": g_t,
                    "information_gain_voi": voi,
                    "inherited_penalties": brake_pen + sense_delib_pen,
                    "brake_penalty": brake_pen,
                    "sense_delib_penalty": sense_delib_pen,
                    "voi_weight_term": voi_term,
                    "total": float(j_total),
                })
            scored.append((float(j_total), nm, exec_sq, res, voi, sense_cost, is_view))

        if not scored:
            self.base.plan = []
            self.base.plan_name = "hold_brake"
            self.last_decision = GeneralPlannerDecision("abstain", "no_safe_candidate", False, 0.0, 0.0)
            if trace_out is not None:
                trace_out.update(replanned=True, replan_why=replan_why, plan_name="hold_brake", rejected=rejected_stats, candidates=cand_rows)
            return "brake", "e3:abstain(no_safe)"

        scored.sort(key=lambda x: x[0], reverse=True)
        best_j, best_nm, best_exec_sq, _best_res, best_voi, best_scost, is_view = scored[0]
        # Execute ONLY the original maneuver commands (NEVER the 80-tick brake padding!)
        self.base.plan = list(best_exec_sq[1:])
        self.base.plan_name = best_nm
        self.base.steps_in_plan = 1
        self.base.trans_in_plan = 1 if best_exec_sq[0] in ("forward", "slow") else 0
        sel_mode = "active_sensing" if (is_view or best_voi > 0.025) else ("abstain" if best_exec_sq[0] == "brake" else "goal_directed")
        self.last_decision = GeneralPlannerDecision(sel_mode, f"C_explicit_voi:{replan_why}", sel_mode == "active_sensing", best_voi, best_scost)
        if trace_out is not None:
            trace_out.update(
                replanned=True,
                replan_why=replan_why,
                protection_reason=replan_why if replan_why in ("dynamic_loom_interrupt", "plan_invalidated_occupied") else None,
                plan_name=best_nm,
                best_j=round(best_j, 4),
                selected_mode=sel_mode,
                voi=round(best_voi, 4),
                safe_count=len(scored),
                rejected=rejected_stats,
                top3=[(x[1], round(x[0], 4), round(x[4], 4)) for x in scored[:3]],
                candidates=cand_rows,
            )
        return best_exec_sq[0], f"e3:C_explicit_voi({best_nm},J={best_j:.3f})"
