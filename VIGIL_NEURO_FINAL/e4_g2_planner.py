"""E.4-G2 Controlled Experimental Planner & General Kinodynamic Maneuver Extension.

Isolates the two experimental factors requested by the Research Director using `C_explicit_voi`
as the frozen scoring/safety reference without modifying any Phase A-E.4-G1 frozen code:
  Factor 1 (`extended_repertoire`): systematically extended symmetric maneuver chords derived
    from differential-drive kinematics (`0.35 m/s`, `0.05 rad/tick`), lookahead & clearance.
  Factor 2 (`suppress_periodic_refresh`): suppresses scheduled `periodic_refresh` replacement
    whenever an ongoing maneuver remains physically feasible under continuous observation updates
    and full safety/looming/occupancy invalidation checks. Zero named-prefix/seed/scenario hacks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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


def build_extended_general_lattice(
    yaw_est_rad: float,
    goal_bearing_rad: float,
    include_active: bool = True,
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Systematically extend `build_general_lattice` with kinematically spanned symmetric chords.

    Original candidates keep exact order and names; extended candidates add strictly mirror-paired
    turn-and-clear arcs (`k_turn` in {8, 12, 16} ticks = 0.40..0.80 rad, `k_chord` in {20, 28, 36} ticks
    = 0.35..0.63 m at 0.35 m/s) derived purely from robot kinematics and local ROI reachability.
    """
    cands = list(build_general_lattice(yaw_est_rad, goal_bearing_rad, include_active=include_active))
    if not include_active:
        return cands
    seen = {nm for nm, _ in cands}

    def _add(nm: str, seq: Tuple[str, ...]) -> None:
        if nm not in seen:
            seen.add(nm)
            cands.append((nm, seq))

    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        # Symmetric extended bypass & realign chords (covers baffle/alcove/moving hazard widths)
        for k_turn in (8, 12, 16):
            for k_chord in (20, 28, 36):
                _add(
                    f"ext_bypass_{side}_{k_turn}_f{k_chord}_{other}{k_turn}_f12",
                    (side,) * k_turn + ("forward",) * k_chord + (other,) * k_turn + ("forward",) * 12,
                )
        # Symmetric extended open-flank legs before goal realignment on subsequent replan
        for k_turn in (12, 16):
            for k_chord in (22, 32):
                _add(
                    f"ext_flank_{side}_{k_turn}_f{k_chord}",
                    (side,) * k_turn + ("forward",) * k_chord,
                )
    return cands


@dataclass
class InterruptionEvent:
    tick: int
    trigger: str        # queue_empty | dynamic_loom_interrupt | plan_invalidated_occupied | periodic_refresh | protective_em | sensor_outage | whisker
    outcome: str        # replaced | suppressed_continue
    plan_name: str
    trans_in_plan: int
    remaining_len: int


class ExperimentalE4G2Planner:
    """2x2 Factorial wrapper cleanly preserving C_explicit_voi scoring & safety semantics."""

    def __init__(
        self,
        condition: str = "A_orig_orig",
        extended_repertoire: Optional[bool] = None,
        suppress_periodic_refresh: Optional[bool] = None,
        total_budget_ms: float = 44.0,
        voi_weight: float = 0.85,
        risk_weight: float = 0.50,
        util_weight: float = 0.55,
    ):
        presets = {
            "A_orig_orig": (False, False),
            "B_orig_suppress": (False, True),
            "C_ext_orig": (True, False),
            "D_ext_suppress": (True, True),
        }
        if extended_repertoire is None or suppress_periodic_refresh is None:
            if condition not in presets:
                raise ValueError(f"Unknown E4-G2 condition: {condition}")
            ext_f, sup_f = presets[condition]
            extended_repertoire = ext_f if extended_repertoire is None else extended_repertoire
            suppress_periodic_refresh = sup_f if suppress_periodic_refresh is None else suppress_periodic_refresh

        self.condition = str(condition)
        self.extended_repertoire = bool(extended_repertoire)
        self.suppress_periodic_refresh = bool(suppress_periodic_refresh)
        self.total_budget_ms = float(total_budget_ms)
        self.voi_weight = float(voi_weight)
        self.risk_weight = float(risk_weight)
        self.util_weight = float(util_weight)
        self.base = MotionLatticePlanner()
        self.last_decision: Optional[GeneralPlannerDecision] = None
        self.interruption_log: List[InterruptionEvent] = []
        self._tick_counter: int = 0

    def reset(self) -> None:
        self.base.reset()
        self.last_decision = None
        self.interruption_log.clear()
        self._tick_counter = 0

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
    ) -> Tuple[str, str]:
        t0 = perf_counter()
        cur_tick = self._tick_counter
        self._tick_counter += 1
        eff_budget = self.total_budget_ms if deadline_ms is None else float(deadline_ms)
        now = float(obs["time_s"])

        # Stage 0: Unconditional independent protective gate (NEVER weakened under any condition)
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
            return "brake", f"e3:protect({threat_rsn})"

        # Stage 1: Evaluate ongoing maneuver persistence, safety validity, & periodic refresh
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
            # Always check full physical validity of remaining swept footprint BEFORE checking periodic refresh!
            # Under suppress_periodic_refresh=True, any feasible ongoing maneuver continues; unsafe ones still invalidate!
            rem_chk = occ_map.evaluate_sequence(self.base.plan[: min(len(self.base.plan), 14)], append_brake_tail=True)
            if not rem_chk["safe"]:
                need_replan, replan_why = True, "plan_invalidated_occupied"
                self.interruption_log.append(
                    InterruptionEvent(cur_tick, "plan_invalidated_occupied", "replaced", self.base.plan_name, self.base.trans_in_plan, len(self.base.plan))
                )
            elif self.base.trans_in_plan >= eff_refresh and self.base.plan[0] in ("forward", "slow"):
                if self.suppress_periodic_refresh:
                    self.interruption_log.append(
                        InterruptionEvent(cur_tick, "periodic_refresh", "suppressed_continue", self.base.plan_name, self.base.trans_in_plan, len(self.base.plan))
                    )
                    need_replan, replan_why = False, "persist_periodic_suppressed"
                else:
                    need_replan, replan_why = True, "periodic_refresh"
                    self.interruption_log.append(
                        InterruptionEvent(cur_tick, "periodic_refresh", "replaced", self.base.plan_name, self.base.trans_in_plan, len(self.base.plan))
                    )

        # Preserve EXACT condition A check order when suppress_periodic_refresh=False:
        # Note in frozen GeneralizedNavigationPlanner, periodic_refresh fired BEFORE rem_chk when true, which both give need_replan=True!
        if not need_replan and self.base.plan:
            act = self.base.plan.pop(0)
            self.base.steps_in_plan += 1
            if act in ("forward", "slow"):
                self.base.trans_in_plan += 1
            if trace_out is not None:
                trace_out.update(replanned=False, plan_name=self.base.plan_name, persist_reason=replan_why)
            return act, f"e3:persist({self.base.plan_name})"

        # Deadline pressure check (matches frozen C_explicit_voi fallback logic identically)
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
        if self.extended_repertoire:
            cands = build_extended_general_lattice(gk["yaw_r"], gk["alpha_goal"], include_active=True)
        else:
            cands = build_general_lattice(gk["yaw_r"], gk["alpha_goal"], include_active=True)
        evaluated = occ_map.evaluate_batch(cands, now=now)
        voi_map = compute_candidate_voi_stats(evaluated, occ_map, roi, integrity)

        scored = []
        rejected_stats: Dict[str, int] = {"occupied_collision": 0, "dynamic_looming_veto": 0}
        fp_samples = max(getattr(occ_map, "fp_sample_count", 16), 1)
        for nm, sq, res in evaluated:
            if not res["safe"]:
                rejected_stats["occupied_collision"] += 1
                continue
            a0 = sq[0]
            if dyn_loom and a0 in ("forward", "slow") and float(res["progress_x_m"]) > 0.04:
                rejected_stats["dynamic_looming_veto"] += 1
                continue

            tx, ty, tyaw = float(res["terminal_x_m"]), float(res["terminal_y_m"]), float(res["terminal_yaw_rad"])
            d_end = math.hypot(gk["gx"] - tx, gk["gy"] - ty)
            goal_prog = gk["d_goal"] - d_end
            yaw_err = abs(_wrap(tyaw - gk["theta_goal"]))
            clr = min(0.25, float(res["min_clearance_m"]))
            denom = max(float(res.get("rollout_samples", len(sq) * fp_samples)), 1.0)
            unk_frac = float(res["unknown_hits"]) / denom
            n_turns = sum(1 for a in sq if a in ("left", "right"))
            time_cost = 0.008 * len(sq) + 0.012 * n_turns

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
            j_total = j_geom
            if not roi["forward_clear"]:
                j_total += self.voi_weight * voi - (0.35 * sense_cost if is_view else 0.0)

            scored.append((float(j_total), nm, sq, res, voi, sense_cost, is_view))

        if not scored:
            self.base.plan = []
            self.base.plan_name = "hold_brake"
            self.last_decision = GeneralPlannerDecision("abstain", "no_safe_candidate", False, 0.0, 0.0)
            if trace_out is not None:
                trace_out.update(replanned=True, replan_why=replan_why, plan_name="hold_brake", rejected=rejected_stats)
            return "brake", "e3:abstain(no_safe)"

        scored.sort(key=lambda x: x[0], reverse=True)
        best_j, best_nm, best_sq, _best_res, best_voi, best_scost, is_view = scored[0]
        self.base.plan = list(best_sq[1:])
        self.base.plan_name = best_nm
        self.base.steps_in_plan = 1
        self.base.trans_in_plan = 1 if best_sq[0] in ("forward", "slow") else 0
        sel_mode = "active_sensing" if (is_view or best_voi > 0.025) else ("abstain" if best_sq[0] == "brake" else "goal_directed")
        self.last_decision = GeneralPlannerDecision(sel_mode, f"C_explicit_voi:{replan_why}", sel_mode == "active_sensing", best_voi, best_scost)
        if trace_out is not None:
            trace_out.update(
                replanned=True, replan_why=replan_why, plan_name=best_nm,
                best_j=round(best_j, 4), selected_mode=sel_mode, voi=round(best_voi, 4),
                safe_count=len(scored), rejected=rejected_stats,
                top3=[(x[1], round(x[0], 4), round(x[4], 4)) for x in scored[:3]],
            )
        return best_sq[0], f"e3:C_explicit_voi({best_nm},J={best_j:.3f})"
