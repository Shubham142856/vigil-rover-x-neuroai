"""Tasks 4, 5 & 6: Sensor-Only Motion-Lattice Planner with Maneuver Persistence & Bio Scoring.

Uses strictly onboard SensorLocalOccupancyMap, FactorizedSpatialBelief, IntegrityReport,
tactile whiskers, and optional frozen biological network predictions (NO simulator oracle state).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ground_range_estimator import AdaptiveBrakingModel, estimate_ground_contact_clearance
from safety_arbitrator_v2 import (
    ActionFeasibilityChecker,
    ArbitrationConfig,
    IntegrityReport,
    compute_arbitrated_risk,
    uncertainty_weight,
)
from sensor_occupancy_map import SensorLocalOccupancyMap, _wrap


def build_maneuver_lattice(yaw_est_rad: float, goal_yaw_rad: float = 0.0) -> List[Tuple[str, Tuple[str, ...]]]:
    """Generate structured differential-drive action trajectories for closed-loop planning."""
    cands: List[Tuple[str, Tuple[str, ...]]] = []

    # 1. Direct forward / slow primitives (extending >= S-curve horizon so straight beats wiggle in open space)
    cands.append(("fwd_6", ("forward",) * 6))
    cands.append(("fwd_12", ("forward",) * 12))
    cands.append(("fwd_18", ("forward",) * 18))
    cands.append(("fwd_24", ("forward",) * 24))
    cands.append(("fwd_30", ("forward",) * 30))
    cands.append(("slow_6", ("slow",) * 6))
    cands.append(("slow_12", ("slow",) * 12))

    # 2. Goal-heading alignment & forward-first bypass+counterturn trajectories when already angled (Task 6)
    yaw_err = _wrap(goal_yaw_rad - float(yaw_est_rad))
    if abs(yaw_err) > 0.08:
        align_dir = "left" if yaw_err > 0.0 else "right"
        k_align = max(2, min(14, int(round(abs(yaw_err) / 0.05))))
        cands.append((f"align_{align_dir}_{k_align}_fwd10", (align_dir,) * k_align + ("forward",) * 10))
        if k_align >= 5:
            k_half = max(2, k_align // 2)
            cands.append((f"align_{align_dir}_{k_half}_fwd10", (align_dir,) * k_half + ("forward",) * 10))
        for f1 in (6, 10):
            cands.append((f"fwd{f1}_{align_dir}{k_align}_fwd8", ("forward",) * f1 + (align_dir,) * k_align + ("forward",) * 8))
            k_over = min(14, k_align + 4)
            cands.append((f"fwd{f1}_{align_dir}{k_over}_fwd8", ("forward",) * f1 + (align_dir,) * k_over + ("forward",) * 8))

    # 3. Single-turn detours (compact turn + forward)
    for side in ("left", "right"):
        for t1 in (4, 7, 10, 13):
            cands.append((f"detour_{side}_{t1}_fwd12", (side,) * t1 + ("forward",) * 12))
        cands.append((f"cautious_{side}_6_slow8", (side,) * 6 + ("slow",) * 8))

    # 4. S-curve two-barrier chicane maneuvers (out-turn -> bypass -> counter-turn -> goal leg)
    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        for t1 in (5, 8, 11):
            for f1 in (9, 13):
                for t2 in (6, 9):
                    cands.append((
                        f"s_{side}_{t1}_f{f1}_{other}{t2}_f8",
                        (side,) * t1 + ("forward",) * f1 + (other,) * t2 + ("forward",) * 8,
                    ))

    # 5. Delayed-turn approaches when distant barrier allows straight entry before bypass
    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        cands.append((f"app3_{side}_7_f10", ("forward",) * 3 + (side,) * 7 + ("forward",) * 10))
        cands.append((f"app3_{side}_8_f10_{other}8_f6", ("forward",) * 3 + (side,) * 8 + ("forward",) * 10 + (other,) * 8 + ("forward",) * 6))

    # 6. Bounded active observation scans (look left/right without advancing)
    for side in ("left", "right"):
        for t_scan in (3, 5):
            cands.append((f"scan_{side}_{t_scan}", (side,) * t_scan + ("brake",) * 2))

    # 7. Safe stop fallback
    cands.append(("hold_brake", ("brake",) * 4))
    return cands


@dataclass
class LatticePlannerConfig:
    mode: str = "sensor_only"  # "sensor_only" | "bio_raw_veto" | "bio_terminal" | "bounded_obs" | "bio_maneuver_c"
    replan_interval: int = 8
    w_progress_x: float = 1.65
    w_lateral_y: float = 0.35
    w_heading_yaw: float = 0.22
    w_clearance: float = 0.35
    w_unknown_frac: float = 0.16
    w_time_steps: float = 0.005
    w_turns: float = 0.004
    w_info_gain: float = 0.0018
    bio_risk_limit: float = 0.55
    bio_risk_weight: float = 0.70
    bio_prog_weight: float = 0.55
    bio_info_weight: float = 0.40
    # Optional Phase B repair flag (False preserves frozen legacy P7.12 behavior):
    # When True, penalize only symmetric excess protected risk max(0, r4 - 0.50)
    # instead of sub-threshold r_arb disagreement inflation and turn-asymmetric weights.
    bio_symmetric_excess_risk: bool = False
    # Experimental Phase C trajectory-matched maneuver weights (symmetric across actions)
    maneuver_risk_weight: float = 0.45
    maneuver_prog_weight: float = 0.25
    # Optional Phase E causal active sensing hook (defaults keep frozen Phase A-D unchanged)
    causal_weight: float = 0.55


class MotionLatticePlanner:
    """Persistent sensor-only motion-lattice planner with biological scoring options."""

    def __init__(self, cfg: Optional[LatticePlannerConfig] = None):
        self.cfg = cfg if cfg is not None else LatticePlannerConfig()
        self.plan: List[str] = []
        self.plan_name: str = ""
        self.steps_in_plan: int = 0
        self.trans_in_plan: int = 0
        self.last_candidates: List[dict] = []
        self.last_replan_reason: str = "init"
        self.replan_count: int = 0
        self.feas_fallback = ActionFeasibilityChecker()
        self.braking = AdaptiveBrakingModel()
        self._last_ipm_cap_s: Optional[float] = None
        self._last_ipm_out: Optional[dict] = None

    def reset(self) -> None:
        self.plan = []
        self.plan_name = ""
        self.steps_in_plan = 0
        self.trans_in_plan = 0
        self.last_candidates = []
        self.last_replan_reason = "init"
        self.replan_count = 0
        self._last_ipm_cap_s = None
        self._last_ipm_out = None

    def _dynamic_threat_check(
        self,
        obs: dict,
        belief_snap: dict,
        integrity: IntegrityReport,
        vis_out: dict,
        speed_m_s: float,
        prev_action: str = "brake",
        ipm_out: Optional[dict] = None,
    ) -> Tuple[bool, bool, str]:
        """Return (imminent_emergency, dynamic_looming_caution, reason)."""
        mu = float(obs.get("friction_mu", 0.60))
        d_stop = self.braking.stopping_distance_m(speed_m_s, friction_mu=mu)
        dyn_u = belief_snap.get("dynamic_uncertainty") or []
        u_dyn_front = float(max(dyn_u)) if dyn_u else 0.0

        raw_l2 = float(vis_out.get("raw_lplc2", 0.0))
        res_l2 = float(vis_out.get("residual_lplc2", 0.0))
        res_lc4 = float(vis_out.get("residual_lc4", 0.0))
        lat_imb = float(vis_out.get("lateral_imbalance", 0.0))

        # Only treat stationary IPM distance <= braking distance + safety margin as immediate emergency
        if integrity.camera_healthy and obs.get("rgb") is not None:
            if ipm_out is not None:
                ipm = ipm_out
            else:
                cap_s = obs.get("capture_s")
                if cap_s is not None and cap_s == self._last_ipm_cap_s and self._last_ipm_out is not None:
                    ipm = self._last_ipm_out
                else:
                    ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0)
                    self._last_ipm_cap_s = cap_s
                    self._last_ipm_out = ipm
            # Speed-scaled stopping margin (does NOT falsely trigger at v=0 when barrier is 0.25m away)
            em_thresh = d_stop + 0.06 + 0.12 * u_dyn_front
            if ipm["obstacle_detected"] and ipm["ipm_reliable"] and ipm["estimated_clearance_m"] <= em_thresh:
                return True, True, f"ipm_emergency={ipm['estimated_clearance_m']:.2f}m"

        # Compensate for active turns even when IMU gyro is absent (e.g. RoverSim)
        high_rot = (
            abs(integrity.imu_gyro_z) > 0.25
            or abs(integrity.imu_gyro_y) > 0.18
            or (not integrity.imu_available and prev_action in ("left", "right"))
        )
        crossing_dom = lat_imb > 1.8 * max(res_l2, 0.20) and raw_l2 < 0.63
        if high_rot:
            dyn_loom = bool(res_l2 >= 0.45 and res_lc4 >= 0.28)
        else:
            dyn_loom = bool((res_l2 >= 0.45 or raw_l2 >= 0.55) and not crossing_dom)
        return False, dyn_loom, "t4_t5_looming" if dyn_loom else "clear"

    def _score_candidate(
        self,
        name: str,
        seq: Tuple[str, ...],
        eval_res: dict,
        u_task: float,
        dyn_loom: bool,
        best_direct_prog: float,
        m4_preds: Optional[Dict[str, dict]],
        m8_preds: Optional[Dict[str, dict]],
        fp_samples: int = 16,
        maneuver_preds: Optional[Dict[str, dict]] = None,
        causal_preds: Optional[Dict[str, dict]] = None,
    ) -> Tuple[bool, float, str]:
        """Compute acceptability & continuous objective J for a lattice trajectory."""
        cfg = self.cfg
        a0 = seq[0]
        if not eval_res["safe"]:
            return False, -1e6, "occupied_collision"

        # Reject ANY candidate starting with forward/slow forward progress when moving threat looms ahead
        if dyn_loom and a0 in ("forward", "slow") and float(eval_res["progress_x_m"]) > 0.04:
            return False, -1e6, "dynamic_looming_veto"

        x_gain = float(eval_res["progress_x_m"])
        y_end = float(eval_res["terminal_y_m"])
        yaw_end = float(eval_res["terminal_yaw_rad"])
        # Exact normalized fraction in [0, 1] over all simulated rollout footprint samples
        n_fp = max(int(fp_samples), 1)
        denom = max(float(eval_res.get("rollout_samples", len(seq) * n_fp)), 1.0)
        unk_frac = float(eval_res["unknown_hits"]) / denom
        n_turns = sum(1 for a in seq if a in ("left", "right"))

        # Prevent plowing forward at 0.35 m/s blindly through low-clearance unknown zones
        if a0 == "forward" and unk_frac > 0.35 and float(eval_res["min_clearance_m"]) < 0.09 and x_gain > 0.15 and "scan_" not in name:
            unk_frac = max(unk_frac, 0.48)

        geom_j = (
            cfg.w_progress_x * x_gain
            - cfg.w_lateral_y * abs(y_end)
            - cfg.w_heading_yaw * abs(yaw_end)
            + cfg.w_clearance * min(float(eval_res["min_clearance_m"]), 0.12)
            - cfg.w_unknown_frac * unk_frac
            - cfg.w_time_steps * float(len(seq))
            - cfg.w_turns * float(n_turns)
        )
        if "scan_" in name and best_direct_prog >= 0.04:
            geom_j -= 0.20

        # Active observation bonus strictly from NEW unknown cells outside current FOV
        info_w = cfg.w_info_gain * (2.5 if cfg.mode == "bounded_obs" else (1.4 if best_direct_prog < 0.06 else 0.25))
        geom_j += info_w * max(0.25, u_task) * float(eval_res["info_gain_cells"])

        # Add subtle positive bias over brake when real safe forward progress > 0.06m exists
        if x_gain > 0.06:
            geom_j += 0.04

        if cfg.mode == "bio_maneuver_c" and maneuver_preds is not None and name in maneuver_preds:
            # Phase C: Symmetric trajectory-matched maneuver prediction R_theta(b_t, tau, H=2.4s)
            mp = maneuver_preds[name]
            r_man = float(mp["r24"])
            prog_man = float(mp["prog"])
            man_j = geom_j + cfg.maneuver_prog_weight * prog_man - cfg.maneuver_risk_weight * r_man
            if causal_preds is not None and name in causal_preds:
                # Phase E: causal active sensing / VOI adjustment (respecting deadline & feasibility)
                cp = causal_preds[name]
                if not cp.get("admissible", True):
                    return False, -1e6, str(cp.get("reason", "causal_inadmissible"))
                man_j += float(cp.get("j_delta", 0.0))
            return True, float(man_j), "bio_maneuver_ok"

        if causal_preds is not None and name in causal_preds:
            cp = causal_preds[name]
            if not cp.get("admissible", True):
                return False, -1e6, str(cp.get("reason", "causal_inadmissible"))
            geom_j += float(cp.get("j_delta", 0.0))

        if cfg.mode == "sensor_only" or m4_preds is None or m8_preds is None:
            return True, float(geom_j), "sensor_ok"

        r4 = float(m4_preds[a0]["contact_prob"])
        r8 = float(m8_preds[a0]["contact_prob"])
        r_arb = compute_arbitrated_risk(r4, r8, 0.50)
        prog_bio = float(m8_preds[a0].get("progress", 0.0))
        du_hat = float(m8_preds[a0].get("delta_u", m8_preds[a0].get("recover_prob", 0.0) - 0.35))
        du_std = float(m8_preds[a0].get("delta_u_std", 0.0))
        du_cons = du_hat - 0.50 * max(0.0, du_std)
        w_u = uncertainty_weight(u_task)

        if cfg.mode == "bio_raw_veto":
            # Task 5 test 1: what happens when frozen step-level bio risk vetoes a0 directly?
            if a0 != "brake" and r_arb > cfg.bio_risk_limit:
                return False, -1e6, f"bio_risk>{cfg.bio_risk_limit:.2f}({r_arb:.2f})"
            bio_j = geom_j + cfg.bio_prog_weight * prog_bio + cfg.bio_info_weight * w_u * du_cons - cfg.bio_risk_weight * r_arb
            return True, float(bio_j), "bio_raw_ok"

        # Task 5 test 2 / Task 7: terminal & trajectory-validated biological scoring
        # If trajectory passes full multi-step swept clearance + braking tail cleanly on 2D sensor map
        # AND either turns out of a static cone or keeps min_clearance >= 0.04m, do not blindly veto;
        # still penalize risk softly and blend validated progress + conservative info gain.
        if cfg.bio_symmetric_excess_risk:
            # Penalize only above-chance predicted contact risk symmetrically across actions.
            soft_risk_pen = cfg.bio_risk_weight * max(0.0, r4 - 0.50)
        else:
            soft_risk_pen = cfg.bio_risk_weight * r_arb * (0.25 if eval_res["min_clearance_m"] >= 0.04 and a0 in ("left", "right") else 0.70)
        bio_j = geom_j + cfg.bio_prog_weight * prog_bio + cfg.bio_info_weight * w_u * du_cons - soft_risk_pen
        return True, float(bio_j), "bio_term_ok"

    def step(
        self,
        obs: dict,
        occ_map: SensorLocalOccupancyMap,
        belief_snap: dict,
        integrity: IntegrityReport,
        vis_out: dict,
        m4_preds: Optional[Dict[str, dict]] = None,
        m8_preds: Optional[Dict[str, dict]] = None,
        trace_out: Optional[dict] = None,
        prev_action: str = "brake",
        ipm_out: Optional[dict] = None,
        maneuver_scorer=None,
        deadline_ms: Optional[float] = None,
        extra_candidates: Optional[Sequence[Tuple[str, Tuple[str, ...]]]] = None,
        causal_scorer=None,
    ) -> Tuple[str, str]:
        """Select next control primitive with persistence and emergency/replan interrupts."""
        w_left = bool(obs.get("whisker_left"))
        w_right = bool(obs.get("whisker_right"))

        # Tier A: Unconditional tactile emergency protection (outside planner/neural loop)
        if w_left and w_right:
            self.plan = []
            self.last_replan_reason = "tactile_bilateral"
            return "brake", "p5_2:bilateral_tactile_stop"
        if w_left or w_right:
            self.plan = []
            self.last_replan_reason = "tactile_single"
            esc = "right" if w_left else "left"
            alt = "left" if w_left else "right"
            if integrity.camera_healthy:
                esc_chk = occ_map.evaluate_batch([(esc, (esc,) * 2), (alt, (alt,) * 2)])
                for cand_a, _seq, res in esc_chk:
                    if res["safe"]:
                        self.plan = [cand_a] * 3
                        self.plan_name = f"tactile_2d_escape_{cand_a}"
                        self.steps_in_plan = 1
                        self.trans_in_plan = 0
                        return cand_a, f"p7_1:tactile_2d_escape_{cand_a}"
            feas = self.feas_fallback.feasible_actions(("left", "right", "brake"), belief_snap, obs, integrity, occ_map.speed)
            if feas[esc][0]:
                return esc, f"p5_2:tactile_verified_{esc}"
            return "brake", f"p5_2:abstain_tactile_blocked({feas[esc][1]})"

        # Camera outage protection: defer to strict feasibility / probing limits
        if not integrity.camera_healthy:
            self.plan = []
            self.last_replan_reason = f"outage_{integrity.camera_status}"
            feas = self.feas_fallback.feasible_actions(
                ("forward", "slow", "left", "right", "brake"), belief_snap, obs, integrity, occ_map.speed
            )
            # Only move if locally verified clear on recent map & camera recovery probe allowed
            for act in ("slow", "forward", "left", "right"):
                if feas[act][0]:
                    seq_chk = occ_map.evaluate_sequence([act] * 3, append_brake_tail=True)
                    if seq_chk["safe"]:
                        return act, f"p7_1:outage_verified_{act}({integrity.camera_status})"
            return "brake", f"p5_3:abstain_outage({integrity.camera_status})"

        em_stop, dyn_loom, threat_rsn = self._dynamic_threat_check(
            obs, belief_snap, integrity, vis_out, occ_map.speed, prev_action, ipm_out=ipm_out
        )

        # Tighten replan refresh interval when strong dynamic crosser optical flow is detected
        dyn_flow = (
            abs(float(vis_out.get("residual_lc4", 0.0))) >= 0.25
            or float(vis_out.get("lateral_imbalance", 0.0)) >= 0.45
        )
        eff_refresh = min(self.cfg.replan_interval, 3) if dyn_flow else self.cfg.replan_interval

        # Decide whether to persist committed maneuver vs replan
        need_replan = False
        replan_why = ""
        if not self.plan:
            need_replan, replan_why = True, "queue_empty"
        elif em_stop:
            need_replan, replan_why = True, threat_rsn
        elif dyn_loom and self.plan[0] in ("forward", "slow"):
            need_replan, replan_why = True, "dynamic_loom_interrupt"
        elif self.trans_in_plan >= eff_refresh and self.plan[0] in ("forward", "slow"):
            need_replan, replan_why = True, "periodic_refresh"
        else:
            rem_check = occ_map.evaluate_sequence(self.plan[:min(len(self.plan), 14)], append_brake_tail=True)
            if not rem_check["safe"]:
                need_replan, replan_why = True, "plan_invalidated_occupied"

        if not need_replan and self.plan:
            act = self.plan.pop(0)
            self.steps_in_plan += 1
            if act in ("forward", "slow"):
                self.trans_in_plan += 1
            if trace_out is not None:
                trace_out.update(replanned=False, plan_name=self.plan_name, remaining=len(self.plan))
            return act, f"p7_1:persist({self.plan_name})"

        # Replan across structured motion lattice using purely sensor-derived 2D grid
        self.replan_count += 1
        self.last_replan_reason = replan_why
        lattice = list(extra_candidates) if extra_candidates is not None else build_maneuver_lattice(float(occ_map.pose[2]), goal_yaw_rad=0.0)
        now = float(obs["time_s"])
        u_task = float(belief_snap.get("task_uncertainty", 0.3))

        evaluated = occ_map.evaluate_batch(lattice, now=now)
        best_direct_prog = max(
            (float(res["progress_x_m"]) for name, _seq, res in evaluated if name.startswith("fwd_") and res["safe"]),
            default=0.0,
        )

        # Optional deadline-aware batched Phase C maneuver scorer & Phase E causal scorer (only when replanning)
        maneuver_preds = None
        causal_preds = None
        fallback_used = False
        if (self.cfg.mode == "bio_maneuver_c" and maneuver_scorer is not None) or causal_scorer is not None:
            from time import perf_counter
            t_req = perf_counter()
            if deadline_ms is not None and deadline_ms <= 0.0:
                fallback_used = True
            else:
                if self.cfg.mode == "bio_maneuver_c" and maneuver_scorer is not None:
                    maneuver_preds = maneuver_scorer(evaluated)
                if causal_scorer is not None and (deadline_ms is None or (perf_counter() - t_req) * 1000.0 <= deadline_ms):
                    causal_preds = causal_scorer(evaluated, occ_map, belief_snap, integrity, vis_out, maneuver_preds)
                if deadline_ms is not None and (perf_counter() - t_req) * 1000.0 > deadline_ms:
                    maneuver_preds = None
                    causal_preds = None
                    fallback_used = True

        scored: List[Tuple[float, str, Tuple[str, ...], dict, str]] = []
        cand_summaries: List[dict] = []
        for name, seq, res in evaluated:
            ok, j_val, s_rsn = self._score_candidate(
                name, seq, res, u_task, dyn_loom, best_direct_prog, m4_preds, m8_preds,
                fp_samples=getattr(occ_map, "fp_sample_count", 16),
                maneuver_preds=maneuver_preds,
                causal_preds=causal_preds,
            )
            if ok:
                scored.append((j_val, name, seq, res, s_rsn))
            cand_summaries.append({
                "name": name,
                "a0": seq[0],
                "safe": res["safe"],
                "ok": ok,
                "reason": s_rsn,
                "j": round(float(j_val), 4) if ok else None,
                "x_gain": round(float(res["progress_x_m"]), 3),
                "y_end": round(float(res["terminal_y_m"]), 3),
                "min_clear": res["min_clearance_m"],
                "unk_hits": res["unknown_hits"],
                "info_cells": res["info_gain_cells"],
            })

        cand_summaries.sort(key=lambda c: (-1e9 if c["j"] is None else c["j"]), reverse=True)
        self.last_candidates = cand_summaries[:10]

        if not scored:
            self.plan = []
            self.plan_name = "hold_brake"
            self.steps_in_plan = 0
            if trace_out is not None:
                trace_out.update(replanned=True, replan_reason=replan_why, plan_name="hold_brake", top_candidates=self.last_candidates)
            return "brake", f"p7_1:abstain_no_safe_lattice({replan_why})"

        scored.sort(key=lambda item: item[0], reverse=True)
        best_j, best_name, best_seq, best_res, best_rsn = scored[0]
        if fallback_used:
            best_rsn = "deadline_fallback_sensor"
        self.plan = list(best_seq[1:])
        self.plan_name = best_name
        self.steps_in_plan = 1
        self.trans_in_plan = 1 if best_seq[0] in ("forward", "slow") else 0
        if trace_out is not None:
            trace_out.update(
                replanned=True,
                replan_reason=replan_why,
                plan_name=best_name,
                best_j=round(float(best_j), 4),
                deadline_fallback=fallback_used,
                top_candidates=self.last_candidates,
            )
        return best_seq[0], f"p7_1:lattice({best_name},J={best_j:.3f},{best_rsn})"
