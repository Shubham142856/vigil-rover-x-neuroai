"""Phase E.3 Task 3: Generalized Heading- & Goal-Relative Navigation Primitives.

Replaces benchmark-specific fixed world coordinates (`pose[0] >= 0.48`, `grid_x <= 1.15`),
hardcoded progress thresholds, and named maneuver bonuses (`"pe_cross" +0.65`) with
strictly rover/heading/goal-relative geometric quantities:
  - Goal-vector transformation `(d_goal, alpha_goal, u_goal)`
  - Goal-aligned occupancy ROI (`compute_goal_corridor_roi`)
  - Symmetric heading-relative normal + viewpoint-shift lattice (`build_general_lattice`)
  - Explicit analytical ray-cast causal VOI & deliberation cost (`Model B` vs `Model C`)
  - Independent protective supervisor gating preserved intact
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from motion_lattice_planner import MotionLatticePlanner
from p712_phase_e_causal import _bin_entropy, _raycast_visible_mask, propagate_viewpoints
from safety_arbitrator_v2 import IntegrityReport
from sensor_occupancy_map import CAM_OFFSET_X_M, SensorLocalOccupancyMap, _wrap


def goal_kinematics(pose: Sequence[float], goal_xy: Tuple[float, float]) -> dict:
    """Compute goal vector, unit direction, and ego bearing in rover odometry frame."""
    x_r, y_r, yaw_r = float(pose[0]), float(pose[1]), float(pose[2])
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    dx, dy = gx - x_r, gy - y_r
    d_goal = math.hypot(dx, dy)
    theta_goal = math.atan2(dy, dx) if d_goal > 1e-6 else yaw_r
    alpha_goal = _wrap(theta_goal - yaw_r)
    return {
        "x_r": x_r,
        "y_r": y_r,
        "yaw_r": yaw_r,
        "gx": gx,
        "gy": gy,
        "d_goal": float(d_goal),
        "theta_goal": float(theta_goal),
        "alpha_goal": float(alpha_goal),
        "u_gx": math.cos(theta_goal),
        "u_gy": math.sin(theta_goal),
    }


def compute_goal_corridor_roi(
    occ_map: SensorLocalOccupancyMap,
    goal_xy: Tuple[float, float],
    now: float,
    y_half_roi: float = 0.44,
    max_lookahead_m: float = 1.35,
) -> dict:
    """Project local occupancy states into the current rover->goal corridor frame.

    Unknown/stale cells always preserve >= 0.50 binary entropy so unseen pockets behind
    arbitrary obstacles never collapse to false-free.
    """
    gk = goal_kinematics(occ_map.pose, goal_xy)
    u_gx, u_gy = gk["u_gx"], gk["u_gy"]
    n_gx, n_gy = -u_gy, u_gx
    x_r, y_r = gk["x_r"], gk["y_r"]

    dx = occ_map.grid_x - x_r
    dy = occ_map.grid_y - y_r
    along_all = dx * u_gx + dy * u_gy
    cross_all = dx * n_gx + dy * n_gy

    states = occ_map.cell_states(now)
    probs = occ_map.occupancy_probs
    a_max = min(max(0.55, gk["d_goal"] + 0.15), max_lookahead_m)

    roi_mask = (along_all >= 0.04) & (along_all <= a_max) & (np.abs(cross_all) <= y_half_roi)
    rx = occ_map.grid_x[roi_mask]
    ry = occ_map.grid_y[roi_mask]
    ralong = along_all[roi_mask]
    rcross = cross_all[roi_mask]
    rst = states[roi_mask]
    rp = probs[roi_mask]

    eff_p = np.where(rst == 0, 0.50, rp)
    cell_u = np.where(rst == 0, 1.35, _bin_entropy(eff_p))
    cell_u = np.where(rst == 1, 0.08 * cell_u, cell_u)

    center_occ = (rst == 2) & (np.abs(rcross) <= 0.16)
    forward_blocked = bool(np.any(center_occ))
    d_blk = float(np.min(ralong[center_occ])) if forward_blocked else float(a_max)

    fwd_strip = np.abs(rcross) <= 0.14
    forward_clear = bool(
        (not forward_blocked)
        and (float(np.mean(rst[fwd_strip] == 1)) >= 0.70 if np.any(fwd_strip) else False)
    )
    heading_unc = float(getattr(occ_map, "heading_unc_rad", 0.03))

    weights = np.zeros_like(cell_u)
    if forward_clear and heading_unc < 0.25:
        weights[:] = 0.0
    elif forward_blocked:
        downstream = ralong >= (d_blk - 0.03)
        weights[downstream] = np.where(np.abs(rcross[downstream]) <= 0.26, 1.0, 0.55)
    else:
        weights = np.where(np.abs(rcross) <= 0.16, 1.0, 0.30 if heading_unc >= 0.25 else 0.05)

    u_roi = float(np.sum(weights * cell_u) / max(float(np.sum(weights)), 1e-6))

    post_blk = (ralong >= (d_blk - 0.02)) if forward_blocked else (ralong >= 0.12)
    l_mask = post_blk & (rcross >= 0.05) & (rcross <= 0.36)
    r_mask = post_blk & (rcross <= -0.05) & (rcross >= -0.36)
    left_unk = float(np.mean((rst == 0)[l_mask])) if np.any(l_mask) else 0.0
    right_unk = float(np.mean((rst == 0)[r_mask])) if np.any(r_mask) else 0.0
    left_occ = bool(np.any((rst == 2) & l_mask))
    right_occ = bool(np.any((rst == 2) & r_mask))

    return {
        "gk": gk,
        "states": states,
        "rx": rx,
        "ry": ry,
        "ralong": ralong,
        "rcross": rcross,
        "rst": rst,
        "cell_u": cell_u,
        "weights": weights,
        "w_norm": max(float(np.sum(weights)), 1e-6),
        "u_task_roi": u_roi,
        "forward_blocked": forward_blocked,
        "forward_clear": forward_clear,
        "d_blk": d_blk,
        "left_unk": left_unk,
        "right_unk": right_unk,
        "left_occ": left_occ,
        "right_occ": right_occ,
        "heading_unc": heading_unc,
        "post_blk_mask": post_blk,
    }


def build_general_lattice(
    yaw_est_rad: float,
    goal_bearing_rad: float,
    include_active: bool = True,
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Construct symmetric heading- & goal-relative maneuver candidates without world hacks.

    Every pair of left/right turning primitives is strictly mirror-symmetric in body coordinates,
    while goal alignment adapts smoothly to any arbitrary target bearing `goal_bearing_rad`.
    """
    cands: List[Tuple[str, Tuple[str, ...]]] = []
    seen = set()

    def _add(nm: str, seq: Tuple[str, ...]) -> None:
        if nm not in seen:
            seen.add(nm)
            cands.append((nm, seq))

    # Direct forward & safe brake
    _add("hold_brake", ("brake",) * 6)
    _add("slow_6", ("slow",) * 6)
    _add("fwd_8", ("forward",) * 8)
    _add("fwd_16", ("forward",) * 16)
    _add("fwd_24", ("forward",) * 24)

    # Smooth turn toward current relative goal direction
    if abs(goal_bearing_rad) > 0.04:
        turn_dir = "left" if goal_bearing_rad > 0.0 else "right"
        k_g = max(2, min(14, int(round(abs(goal_bearing_rad) / 0.05))))
        _add(f"goal_align_{turn_dir}_{k_g}_f12", (turn_dir,) * k_g + ("forward",) * 12)
        _add(f"goal_align_{turn_dir}_{k_g}_f20", (turn_dir,) * k_g + ("forward",) * 20)

    # Symmetric normal curves & compact S-bypasses (short & medium chords to avoid wall stalling)
    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        _add(f"curve_{side}_4_f12", (side,) * 4 + ("forward",) * 12)
        _add(f"curve_{side}_7_f12", (side,) * 7 + ("forward",) * 12)
        _add(f"turn_slow_{side}_8_f8", (side,) * 8 + ("slow",) * 8)
        for k_t, k_f in ((4, 7), (6, 9), (8, 10)):
            _add(
                f"scurve_{side}_{k_t}_f{k_f}_{other}{k_t}_f8",
                (side,) * k_t + ("forward",) * k_f + (other,) * k_t + ("forward",) * 8,
            )

    if include_active:
        # Symmetric active-perception viewpoint shifts & cross-flank recovery legs relative to goal bearing
        for side in ("left", "right"):
            other = "right" if side == "left" else "left"
            for k_out, k_fwd in ((6, 8), (9, 10), (12, 12)):
                _add(
                    f"view_{side}_{k_out}_f{k_fwd}_{other}{k_out}_f6",
                    (side,) * k_out + ("forward",) * k_fwd + (other,) * k_out + ("forward",) * 6,
                )
            # Compact symmetric cross-corridor lateral switches (turn out ~50-70 deg, step laterally, realign toward goal)
            for k_lat, f_lat in ((11, 10), (14, 12), (18, 12)):
                k_back = max(4, min(22, int(round(abs(goal_bearing_rad + (-k_lat if side == "left" else k_lat) * 0.05) / 0.05))))
                _add(
                    f"flank_{side}_{k_lat}_f{f_lat}_{other}{k_lat}_f8",
                    (side,) * k_lat + ("forward",) * f_lat + (other,) * k_lat + ("forward",) * 8,
                )
                _add(f"flank_step_{side}_{k_lat}_f{f_lat}", (side,) * k_lat + ("forward",) * f_lat)
            # Small outward sidestep relative to current orientation when partially flanked
            if abs(goal_bearing_rad) > 0.12:
                k_re = max(3, min(14, int(round(abs(goal_bearing_rad) / 0.05))))
                re_dir = "left" if goal_bearing_rad > 0.0 else "right"
                _add(f"continue_{side}_4_f10_{re_dir}{k_re}_f10", (side,) * 4 + ("forward",) * 10 + (re_dir,) * k_re + ("forward",) * 10)
                _add(f"continue_f10_{re_dir}{k_re}_f12", ("forward",) * 10 + (re_dir,) * k_re + ("forward",) * 12)

    return cands


def compute_candidate_voi_stats(
    evaluated: List[Tuple[str, Sequence[str], dict]],
    occ_map: SensorLocalOccupancyMap,
    roi: dict,
    integrity: IntegrityReport,
) -> Dict[str, dict]:
    """Compute oracle-free analytical ray-cast information gain & VOI over the general goal ROI."""
    cam_ok = bool(integrity.camera_healthy and occ_map.camera_healthy)
    out: Dict[str, dict] = {}
    if not evaluated:
        return out

    safe_mask = np.array([bool(r["safe"]) for _n, _s, r in evaluated], dtype=bool)
    is_unk_roi = (roi["rst"] == 0) & (roi["weights"] > 0.0)
    if (not cam_ok) or (not np.any(is_unk_roi)) or (not np.any(safe_mask)):
        for nm, _sq, res in evaluated:
            out[nm] = {"g_t": 0.0, "voi": 0.0, "g_left": 0.0, "g_right": 0.0, "admissible": bool(res["safe"])}
        return out

    unk_idx = np.flatnonzero(is_unk_roi)[::4]
    roi_xy = np.column_stack((roi["rx"][unk_idx], roi["ry"][unk_idx]))
    w_unk = roi["weights"][unk_idx]
    cu_unk = roi["cell_u"][unk_idx]
    post_unk = roi["post_blk_mask"][unk_idx]
    rcross_unk = roi["rcross"][unk_idx]
    tan_half = math.tan(0.5 * occ_map.cam_hfov_rad)

    safe_idx = np.flatnonzero(safe_mask)
    safe_seqs = [evaluated[i][1] for i in safe_idx]
    x_br, y_br, yaw_br = float(occ_map.pose[0]), float(occ_map.pose[1]), float(occ_map.pose[2])
    brake_cam = np.array([[[x_br + CAM_OFFSET_X_M * math.cos(yaw_br), y_br + CAM_OFFSET_X_M * math.sin(yaw_br), yaw_br]]], dtype=np.float64)
    cand_cams_safe = propagate_viewpoints(occ_map.pose, occ_map.speed, safe_seqs, sample_fracs=(0.45, 0.75, 1.0))

    brake_vis = _raycast_visible_mask(
        brake_cam, roi_xy, roi["states"], occ_map.x_min, occ_map.y_min, occ_map.res_m, occ_map.nx, occ_map.ny, tan_half
    )[0]
    cand_vis = _raycast_visible_mask(
        cand_cams_safe, roi_xy, roi["states"], occ_map.x_min, occ_map.y_min, occ_map.res_m, occ_map.nx, occ_map.ny, tan_half
    )

    eff_gain = 4.0 * w_unk * (0.72 * cu_unk)
    new_reveal = cand_vis & (~brake_vis[None, :])
    g_raw = (new_reveal @ eff_gain) / max(roi["w_norm"] * 0.45, 1e-6)
    g_vals = np.zeros(len(evaluated), dtype=np.float64)
    g_vals[safe_idx] = np.clip(g_raw, 0.0, 1.0)

    l_zone = post_unk & (rcross_unk >= 0.05) & (rcross_unk <= 0.36)
    r_zone = post_unk & (rcross_unk <= -0.05) & (rcross_unk >= -0.36)
    g_left = np.zeros(len(evaluated), dtype=np.float64)
    g_right = np.zeros(len(evaluated), dtype=np.float64)
    g_left[safe_idx] = np.clip(((new_reveal & l_zone[None, :]) @ eff_gain) / max(roi["w_norm"] * 0.20, 1e-6), 0.0, 1.0)
    g_right[safe_idx] = np.clip(((new_reveal & r_zone[None, :]) @ eff_gain) / max(roi["w_norm"] * 0.20, 1e-6), 0.0, 1.0)

    post_unk_frac = max(roi["left_unk"], roi["right_unk"])
    if roi["forward_clear"] and roi["heading_unc"] < 0.25:
        sens = 0.0
    elif roi["forward_blocked"]:
        sens = float(np.clip(0.85 * (0.35 + 0.65 * post_unk_frac), 0.20, 1.0))
    else:
        sens = float(np.clip(roi["u_task_roi"] * 0.85, 0.0, 0.90))

    for i, (nm, _sq, res) in enumerate(evaluated):
        gt = float(g_vals[i]) if res["safe"] else 0.0
        voi = float(gt * sens)
        out[nm] = {
            "g_t": gt,
            "voi": voi,
            "g_left": float(g_left[i]),
            "g_right": float(g_right[i]),
            "admissible": bool(res["safe"]),
        }
    return out


@dataclass
class GeneralPlannerDecision:
    selected_mode: str  # "protective" | "goal_directed" | "active_sensing" | "abstain" | "deadline_fallback"
    reason: str
    a_rec: bool
    voi_best: float
    sense_cost: float


class GeneralizedNavigationPlanner:
    """Unified heading/goal-relative planner supporting Models B (Geometry), C (Causal VOI),
    D (Existing Bio), E (Relational Bio), and F (Conventional / Random-Encoder Controls).
    Preserves independent tactile/outage/IPM/T4-T5 protection unconditionally.
    """

    def __init__(
        self,
        mode: str = "C_explicit_voi",
        total_budget_ms: float = 44.0,
        voi_weight: float = 0.85,
        risk_weight: float = 0.50,
        util_weight: float = 0.55,
    ):
        self.mode = str(mode)
        self.total_budget_ms = float(total_budget_ms)
        self.voi_weight = float(voi_weight)
        self.risk_weight = float(risk_weight)
        self.util_weight = float(util_weight)
        self.base = MotionLatticePlanner()
        self.last_decision: Optional[GeneralPlannerDecision] = None

    def reset(self) -> None:
        self.base.reset()
        self.last_decision = None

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
        eff_budget = self.total_budget_ms if deadline_ms is None else float(deadline_ms)
        now = float(obs["time_s"])

        # Stage 0: Unconditional independent protective gate
        w_l, w_r = bool(obs.get("whisker_left")), bool(obs.get("whisker_right"))
        if w_l or w_r or not integrity.camera_healthy:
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
            self.base.plan = []
            self.base.plan_name = "em_brake"
            self.last_decision = GeneralPlannerDecision(
                selected_mode="protective", reason=threat_rsn, a_rec=False, voi_best=0.0, sense_cost=0.0
            )
            return "brake", f"e3:protect({threat_rsn})"

        # Persistence along safe active queue unless hazard invalidates or periodic refresh triggers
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
                trace_out.update(replanned=False, plan_name=self.base.plan_name)
            return act, f"e3:persist({self.base.plan_name})"

        # Deadline pressure check before evaluating full lattice / learned models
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
        include_active = self.mode != "B_geom_no_info"
        cands = build_general_lattice(gk["yaw_r"], gk["alpha_goal"], include_active=include_active)
        evaluated = occ_map.evaluate_batch(cands, now=now)

        voi_map = compute_candidate_voi_stats(evaluated, occ_map, roi, integrity) if include_active else {}
        learned_map: Dict[str, dict] = {}
        rem_ms = eff_budget - (perf_counter() - t0) * 1000.0
        if learned_evaluator is not None and rem_ms > 2.0 and self.mode not in ("B_geom_no_info", "C_explicit_voi"):
            learned_map = learned_evaluator(evaluated, occ_map, roi, voi_map)

        scored = []
        fp_samples = max(getattr(occ_map, "fp_sample_count", 16), 1)
        for nm, sq, res in evaluated:
            if not res["safe"]:
                continue
            a0 = sq[0]
            if dyn_loom and a0 in ("forward", "slow") and float(res["progress_x_m"]) > 0.04:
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

            # Geometric objective purely in goal-vector coordinates (ZERO world-axis constants!)
            j_geom = (
                1.55 * goal_prog
                - 0.22 * yaw_err
                + 0.42 * clr
                - 0.35 * unk_frac
                - time_cost
            )
            if a0 == "brake":
                j_geom -= 0.08

            # Active sensing utility + explicit deliberation cost
            vc = voi_map.get(nm, {})
            voi = float(vc.get("voi", 0.0))
            sense_cost = 0.018 * sum(1 for a in sq if a in ("left", "right"))
            is_view = nm.startswith(("view_", "flank_"))

            j_total = j_geom
            if self.mode == "C_explicit_voi":
                if not roi["forward_clear"]:
                    j_total += self.voi_weight * voi - (0.35 * sense_cost if is_view else 0.0)
            elif self.mode in ("D_learned_existing", "E_learned_relational", "F_control_conventional", "F_control_random_enc"):
                lp = learned_map.get(nm, {})
                pred_risk = float(lp.get("p_risk", 0.0))
                pred_prog = float(lp.get("pred_prog", goal_prog))
                pred_gain = float(lp.get("pred_gain", voi))
                pred_util = float(lp.get("pred_util", 0.0))
                j_total = (
                    0.95 * j_geom
                    + 0.45 * pred_prog
                    - self.risk_weight * max(0.0, pred_risk - 0.28)
                    + self.util_weight * max(0.0, pred_util)
                )
                if not roi["forward_clear"]:
                    j_total += 0.65 * max(voi, pred_gain) - (0.35 * sense_cost if is_view else 0.0)

            scored.append((float(j_total), nm, sq, res, voi, sense_cost, is_view))

        if not scored:
            self.base.plan = []
            self.base.plan_name = "hold_brake"
            self.last_decision = GeneralPlannerDecision("abstain", "no_safe_candidate", False, 0.0, 0.0)
            return "brake", "e3:abstain(no_safe)"

        scored.sort(key=lambda x: x[0], reverse=True)
        best_j, best_nm, best_sq, _best_res, best_voi, best_scost, is_view = scored[0]
        self.base.plan = list(best_sq[1:])
        self.base.plan_name = best_nm
        self.base.steps_in_plan = 1
        self.base.trans_in_plan = 1 if best_sq[0] in ("forward", "slow") else 0
        sel_mode = "active_sensing" if (is_view or best_voi > 0.025) else ("abstain" if best_sq[0] == "brake" else "goal_directed")
        self.last_decision = GeneralPlannerDecision(sel_mode, f"{self.mode}:{replan_why}", sel_mode == "active_sensing", best_voi, best_scost)
        if trace_out is not None:
            trace_out.update(
                replanned=True, plan_name=best_nm, best_j=round(best_j, 4),
                selected_mode=sel_mode, voi=round(best_voi, 4),
                top3=[(x[1], round(x[0], 4), round(x[4], 4)) for x in scored[:3]],
            )
        return best_sq[0], f"e3:{self.mode}({best_nm},J={best_j:.3f})"
