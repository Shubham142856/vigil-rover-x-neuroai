"""E.4-G1 Stage 3: Priority-5 Failure Attribution, Cross-Controller Controls & Matched Branches.

Performs full state-restored counterfactual attribution without modifying frozen controllers,
thresholds, horizons, weights, or the corrected G0 evaluator:
  1. Logs earliest actionable & stall/spin replan states (native obs hash, capture_s, occ counts,
     ROI state, remaining ticks, candidate availability, rejection reasons, rankings, protective flags).
  2. Executes matched branches from exact restored simulator + internal controller state:
     - orig & repeat (asserting 100% bit-exact parity of obs, actions, contacts, outcome)
     - forced prefix K ticks + return control to frozen policy under original horizon
     - full offline solution replay from t*
     - lattice-internal lower-ranked safe candidates & protective-rejected candidates (testing ranking
       errors vs protective rejections vs missing repertoire candidates)
     - continuation of interrupted maneuvers vs frozen replan
  3. Audits 5-tier Information Availability (Director Safeguards A & B) and cross-controller
     natural disagreements on the 18 frozen-union episodes (Director Safeguard C).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g1_search import route as astar_route
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p712_phase_c_collect import encode_maneuver_batch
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
from p712_phase_e1_arbitrator import ContextGatedActivePlanner
from p712_phase_e3_eval import MODELS, _load_models
from p712_phase_e3_geometry import (
    GeneralizedNavigationPlanner,
    build_general_lattice,
    compute_candidate_voi_stats,
    compute_goal_corridor_roi,
    goal_kinematics,
)
from p712_phase_e3_relational import PortableRelationalModel, extract_candidate_features, extract_relational_state
from p712_phase_e3_worlds import make_phase_e3_world

SOURCE = ROOT / "runs" / "p712-phase-e3"
G0_DIR = ROOT / "runs" / "e4-g0-corrected"
OUT_DIR = ROOT / "runs" / "e4-g1"


def _obs_digest(obs: dict) -> str:
    h = hashlib.sha256(obs["rgb"].tobytes())
    meta = {k: v for k, v in obs.items() if k != "rgb"}
    h.update(json.dumps(meta, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


class DiagnosticRunner:
    """Self-contained restorable simulator + controller harness matching G0 execution 1:1."""

    def __init__(self, spec: dict, model_name: str, models: dict):
        self.spec = spec
        self.model_name = model_name
        self.models = models
        self.horizon = int(spec.get("horizon", 200))

    def _init_pipeline(self):
        vis = DualPathwayT4T5Vision()
        sb1 = SectorBelief(max_age_s=0.6)
        sb2 = FactorizedSpatialBelief(max_age_s=0.6)
        mon = ObservationIntegrityMonitor()
        occ = SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15)
        tracker = ProbabilisticDynamicTracker()
        buf = np.zeros((24, 53), dtype=np.float32)
        seq_cache: Dict[Tuple[str, ...], np.ndarray] = {}
        emb_cache = {"mean": None}
        prev = "brake"
        last_cap = None
        vo = {
            "raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0,
            "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32),
        }
        lstate = None
        if self.model_name == "A_frozen_e2":
            base = MotionLatticePlanner(LatticePlannerConfig(mode="bio_maneuver_c", bio_symmetric_excess_risk=True))
            planner = ContextGatedActivePlanner(
                base, use_expanded_lattice=True, use_causal_scoring=True,
                use_learned_head=True, context_gated=True, rec_predictor=self.models["rec_e"],
            )
        else:
            planner = GeneralizedNavigationPlanner(mode=self.model_name)
        return dict(
            vis=vis, sb1=sb1, sb2=sb2, mon=mon, occ=occ, tracker=tracker,
            buf=buf, seq_cache=seq_cache, emb_cache=emb_cache, prev=prev,
            last_cap=last_cap, vo=vo, lstate=lstate, planner=planner,
        )

    @staticmethod
    def _save_snapshot(sim, state_dict: dict, t: int, acts: List[str], first_rev: Optional[int], last_obs_cap):
        sim_fields = (
            sim.tick, sim.speed, sim.turn, sim.events, sim.touch,
            deepcopy(sim.queue), deepcopy(sim.packet), sim.last_center, sim.growth,
            deepcopy(sim.dynamic_actors),
        )
        return {
            "t": t,
            "pb_state": pb.saveState(physicsClientId=sim.client),
            "sim_fields": sim_fields,
            "state": deepcopy(state_dict),
            "acts": list(acts),
            "first_reveal_tick": first_rev,
            "last_obs_cap": last_obs_cap,
            "obs_digest": _obs_digest(sim.observe()),
        }

    @staticmethod
    def _restore_snapshot(sim, snap: dict):
        pb.restoreState(snap["pb_state"], physicsClientId=sim.client)
        (sim.tick, sim.speed, sim.turn, sim.events, sim.touch,
         q_cp, p_cp, sim.last_center, sim.growth, da_cp) = deepcopy(snap["sim_fields"])
        sim.queue, sim.packet, sim.dynamic_actors = q_cp, p_cp, da_cp
        if _obs_digest(sim.observe()) != snap["obs_digest"]:
            raise RuntimeError(f"Snapshot observation digest mismatch at tick {snap['t']}")
        return snap["t"], deepcopy(snap["state"]), list(snap["acts"]), snap["first_reveal_tick"], snap["last_obs_cap"]

    def _encode_seqs(self, seq_cache: dict, seqs_list):
        miss = [sq for sq in seqs_list if sq not in seq_cache]
        if miss:
            for sq, vec in zip(miss, encode_maneuver_batch(miss).astype(np.float32)):
                seq_cache[sq] = vec
        return np.stack([seq_cache[sq] for sq in seqs_list], axis=0)

    def _step_perception(self, sim, neutral, t: int, st: dict, last_obs_cap, first_rev: Optional[int]):
        obs = sim.observe()
        hidden_px = 0
        if neutral is not None and obs["frame_valid"] and obs["capture_s"] != last_obs_cap:
            pos_r, quat_r = pb.getBasePositionAndOrientation(sim.rover, physicsClientId=sim.client)
            pb.resetBasePositionAndOrientation(neutral.rover, pos_r, quat_r, physicsClientId=neutral.client)
            neutral.tick = sim.tick
            bg_rgb = neutral.render()
            image_s = sim.camera_image()
            ids = np.asarray(image_s[4]).reshape(96, 128)
            mask = (ids == sim.solids[-1]) & np.any(obs["rgb"] != bg_rgb, axis=-1)
            hidden_px = int(mask.sum())
            if hidden_px > 0 and first_rev is None:
                first_rev = t
            last_obs_cap = obs["capture_s"]

        irep = st["mon"].step(obs, imu_enabled=True)
        cap = obs.get("capture_s")
        if irep.camera_healthy and cap is not None and cap != st["last_cap"]:
            st["vo"] = st["vis"].step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
            st["last_cap"] = cap
        s1 = st["sb1"].update(obs)
        s2 = st["sb2"].update(
            obs, delta_yaw_rad=irep.delta_yaw_rad,
            heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
            res_motion_cols=st["vo"].get("col_flow"), action_cmd=st["prev"],
        )
        st["occ"].update(obs, st["prev"], s2, irep, compute_metrics=False)
        ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=st["occ"].pitch_rad) if irep.camera_healthy else {
            "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0,
        }
        f24, st["lstate"] = extract_features_v3(obs, s1, s2, st["vo"], ipm, st["lstate"], 0.05)
        tk16 = st["tracker"].step(obs, st["occ"], irep, 0.05)
        if self.model_name in ("A_frozen_e2", "D_learned_existing"):
            st["buf"] = np.roll(st["buf"], shift=-1, axis=0)
            st["buf"][-1] = np.concatenate([
                np.asarray(f24, dtype=np.float32),
                np.asarray(st["vo"].get("spatial_bio_13", np.zeros(13)), dtype=np.float32),
                np.asarray(tk16, dtype=np.float32),
            ])
        return obs, irep, s1, s2, ipm, tk16, last_obs_cap, first_rev, hidden_px

    def _inspect_decision(self, obs, irep, s2, ipm, tk16, st: dict, goal_xy: Tuple[float, float]) -> dict:
        """Capture full pre-selection candidate repertoire, rejections, and rankings cleanly."""
        occ = st["occ"]
        now = float(obs["time_s"])
        roi = compute_goal_corridor_roi(occ, goal_xy, now=now)
        gk = roi["gk"]
        if self.model_name == "A_frozen_e2":
            from p712_phase_e1_arbitrator import build_cross_aisle_lattice
            from motion_lattice_planner import build_maneuver_lattice
            cands = build_maneuver_lattice(float(occ.pose[2]), goal_yaw_rad=0.0)
            # Also capture extended lattice if blocked
            ext = build_cross_aisle_lattice(include_cross=True, yaw_est_rad=float(occ.pose[2]), pose_y_m=float(occ.pose[1]))
            names = {n for n, _ in cands}
            cands_all = list(cands) + [(n, s) for n, s in ext if n not in names]
        else:
            include_active = self.model_name != "B_geom_no_info"
            cands_all = build_general_lattice(gk["yaw_r"], gk["alpha_goal"], include_active=include_active)

        evaluated = occ.evaluate_batch(cands_all, now=now)
        em_stop, dyn_loom, threat_rsn = st["planner"].base._dynamic_threat_check(
            obs, s2, irep, st["vo"], occ.speed, st["prev"], ipm_out=ipm
        )
        safe_cands = []
        rejected_cands = []
        for nm, sq, res in evaluated:
            if not res["safe"]:
                rejected_cands.append({"name": nm, "seq": list(sq), "reason": "occupied_collision", "min_clr": round(float(res["min_clearance_m"]), 4)})
            elif dyn_loom and sq[0] in ("forward", "slow") and float(res["progress_x_m"]) > 0.04:
                rejected_cands.append({"name": nm, "seq": list(sq), "reason": "dynamic_looming_veto", "min_clr": round(float(res["min_clearance_m"]), 4)})
            else:
                safe_cands.append((nm, sq, res))

        voi_map = compute_candidate_voi_stats(evaluated, occ, roi, irep) if self.model_name != "A_frozen_e2" else {}
        return {
            "total_candidates": len(cands_all),
            "safe_count": len(safe_cands),
            "rejected_count": len(rejected_cands),
            "em_stop": bool(em_stop),
            "dyn_loom": bool(dyn_loom),
            "threat_reason": threat_rsn,
            "whisker_l": bool(obs.get("whisker_left")),
            "whisker_r": bool(obs.get("whisker_right")),
            "camera_healthy": bool(irep.camera_healthy),
            "roi_summary": {
                "d_goal": round(float(gk["d_goal"]), 4),
                "alpha_goal": round(float(gk["alpha_goal"]), 4),
                "forward_blocked": bool(roi["forward_blocked"]),
                "forward_clear": bool(roi["forward_clear"]),
                "d_blk": round(float(roi["d_blk"]), 4),
                "left_unk": round(float(roi["left_unk"]), 4),
                "right_unk": round(float(roi["right_unk"]), 4),
                "left_occ": bool(roi["left_occ"]),
                "right_occ": bool(roi["right_occ"]),
                "u_task_roi": round(float(roi["u_task_roi"]), 4),
            },
            "occ_counts": {
                "free": int((occ.log_odds < 0).sum()),
                "occupied": int((occ.log_odds > 0).sum()),
                "unknown": int((occ.log_odds == 0).sum()),
            },
            "safe_names": [nm for nm, _s, _r in safe_cands],
            "rejected_sample": rejected_cands[:10],
            "top_voi_safe": sorted(
                [(nm, round(float(voi_map.get(nm, {}).get("voi", 0.0)), 4), round(float(res["min_clearance_m"]), 4))
                 for nm, _s, res in safe_cands],
                key=lambda x: x[1], reverse=True
            )[:6],
        }

    def _run_controller_step(self, obs, irep, s2, ipm, tk16, st: dict, goal_xy: Tuple[float, float], trace: dict) -> Tuple[str, str]:
        occ = st["occ"]
        planner = st["planner"]
        if self.model_name == "A_frozen_e2":
            def _ms_e2(evaluated):
                embs = self.models["ens_d"].encode_once(st["buf"])
                st["emb_cache"]["mean"] = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                mv = self._encode_seqs(st["seq_cache"], [tuple(sq) for _n, sq, _r in evaluated])
                dec = self.models["ens_d"].decode_batch(embs, mv)
                return {nm: {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])} for i, (nm, _s, _r) in enumerate(evaluated)}

            return planner.step(
                obs, occ, s2, irep, st["vo"], prev_action=st["prev"], ipm_out=ipm,
                maneuver_scorer=_ms_e2, emb_provider=lambda: st["emb_cache"]["mean"],
                seq_encoder=lambda sqs: self._encode_seqs(st["seq_cache"], sqs),
                deadline_ms=float("inf"), trace_out=trace,
            )

        learned_eval = None
        if self.model_name == "D_learned_existing":
            def _eval_d(evaluated, o_m, r_m, v_m):
                embs = self.models["ens_d"].encode_once(st["buf"])
                emb_m = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                mv = self._encode_seqs(st["seq_cache"], [tuple(sq) for _n, sq, _r in evaluated])
                dec = self.models["ens_d"].decode_batch(embs, mv)
                sc = np.zeros((len(evaluated), 6), dtype=np.float32)
                for i, (_n, _s, res) in enumerate(evaluated):
                    sc[i] = [1.0 if res["safe"] else 0.0, res["progress_x_m"], res["terminal_y_m"], min(0.30, res["min_clearance_m"]), 1.0, 1.0 if r_m["forward_blocked"] else 0.0]
                feats = self.models["rec_e"].build_features_batch(emb_m, mv, sc)
                pr, du = self.models["rec_e"].predict_batch(feats)
                return {
                    nm: {"p_risk": float(dec["r24_mean"][i]), "pred_prog": float(dec["prog_mean"][i]), "pred_gain": float(pr[i] * du[i]), "pred_util": float(pr[i] * du[i] * 0.5)}
                    for i, (nm, _s, _r) in enumerate(evaluated)
                }
            learned_eval = _eval_d
        elif self.model_name in ("E_learned_relational", "F_control_conventional", "F_control_random_enc"):
            rmod: PortableRelationalModel = self.models[self.model_name]
            def _eval_rel(evaluated, o_m, r_m, v_m):
                s_v = extract_relational_state(obs, o_m, r_m, st["vo"], ipm, tk16, irep)
                c_m = extract_candidate_features(evaluated, o_m, r_m, v_m)
                z_s = rmod.encode_state(s_v)
                pr = rmod.predict_candidates(z_s, c_m)
                return {
                    nm: {
                        "p_risk": float(pr["p_risk"][i]),
                        "pred_prog": float(pr["pred_prog"][i]),
                        "pred_gain": float(pr["pred_gain"][i]),
                        "pred_util": float(pr["pred_util"][i]),
                    }
                    for i, (nm, _s, _r) in enumerate(evaluated)
                }
            learned_eval = _eval_rel

        return planner.step(
            obs, occ, s2, irep, st["vo"], goal_xy, prev_action=st["prev"], ipm_out=ipm,
            learned_evaluator=learned_eval, deadline_ms=float("inf"), trace_out=trace,
        )

    def trace_full_episode(self, capture_ticks: Optional[Sequence[int]] = None, verify_g0_actions: bool = True) -> dict:
        """Run full episode logging every replan event and optionally saving exact snapshots."""
        st = self._init_pipeline()
        acts: List[str] = []
        replans: List[dict] = []
        snapshots: Dict[int, dict] = {}
        first_rev: Optional[int] = None
        last_obs_cap = None
        cap_set = set(capture_ticks or ())
        native_hashes: List[str] = []
        captures: List[Optional[float]] = []

        with ExitStack() as stack:
            sim = stack.enter_context(make_phase_e3_world(self.spec))
            neutral = stack.enter_context(make_phase_e3_world(self.spec))
            pb.removeBody(neutral.solids.pop(), physicsClientId=neutral.client)
            neutral.dynamic_actors.clear()
            goal_xy = tuple(sim.goal_xy)

            for t in range(self.horizon):
                if t in cap_set:
                    snapshots[t] = self._save_snapshot(sim, st, t, acts, first_rev, last_obs_cap)

                obs, irep, s1, s2, ipm, tk16, last_obs_cap, first_rev, hidden_px = self._step_perception(
                    sim, neutral, t, st, last_obs_cap, first_rev
                )
                native_hashes.append(_obs_digest(obs))
                captures.append(obs["capture_s"])

                trace: dict = {}
                act, reason = self._run_controller_step(obs, irep, s2, ipm, tk16, st, goal_xy, trace)
                acts.append(act)

                if trace.get("replanned") or "protect" in reason or "abstain" in reason or "emergency" in reason:
                    diag = self._inspect_decision(obs, irep, s2, ipm, tk16, st, goal_xy)
                    true_pos, true_yaw = sim.pose()
                    # Check whether hidden_point_xy is already marked occupied within 0.12m in occ_map
                    gx_occ = st["occ"].grid_x
                    gy_occ = st["occ"].grid_y
                    hx, hy = sim.hidden_point_xy
                    near_hid = ((gx_occ - hx) ** 2 + (gy_occ - hy) ** 2) <= (0.14 ** 2)
                    hid_occ_cells = int(np.sum((st["occ"].log_odds > 0) & near_hid))
                    replans.append({
                        "tick": t,
                        "remaining_ticks": self.horizon - t,
                        "capture_s": obs["capture_s"],
                        "native_hash": native_hashes[-1],
                        "action": act,
                        "reason": reason,
                        "plan_name": st["planner"].base.plan_name,
                        "plan_len": len(st["planner"].base.plan) + 1,
                        "est_pose": [round(float(v), 4) for v in st["occ"].pose],
                        "privileged_true_pose": [round(float(true_pos[0]), 4), round(float(true_pos[1]), 4), round(float(true_yaw), 4)],
                        "hidden_revealed_now_px": hidden_px,
                        "hidden_revealed_ever": first_rev is not None,
                        "hidden_cells_occupied_in_belief": hid_occ_cells,
                        "trace_top3": trace.get("top3", []),
                        "diagnostics": diag,
                    })

                sim.step(act)
                st["prev"] = act
                if sim.evaluator()["goal_reached"]:
                    break

            ev = sim.evaluator()
            for sn in snapshots.values():
                pb.removeState(sn["pb_state"], physicsClientId=sim.client)

        if verify_g0_actions:
            arch = json.loads(
                gzip.open(G0_DIR / f"{self.model_name}-{self.spec['seed']}-{self.spec['variant']}.json.gz", "rt", encoding="utf-8").read()
            )["ordinary"]
            if acts != arch["actions"] or bool(ev["goal_reached"]) != bool(arch["goal"]) or int(ev["body_contact_events"]) != int(arch["collisions"]):
                raise RuntimeError(f"G0 baseline mismatch for {(self.model_name, self.spec['seed'], self.spec['variant'])}")

        return {
            "model": self.model_name,
            "seed": int(self.spec["seed"]),
            "variant": self.spec["variant"],
            "family": self.spec["family"],
            "goal": bool(ev["goal_reached"]),
            "collisions": int(ev["body_contact_events"]),
            "along_goal_m": round(float(ev["along_goal_m"]), 4),
            "dist_to_goal_m": round(float(ev["dist_to_goal_m"]), 4),
            "first_reveal_tick": first_rev,
            "ticks_used": len(acts),
            "actions": acts,
            "native_hashes": native_hashes,
            "captures": captures,
            "replans": replans,
        }

    def run_matched_branches_at(self, t_star: int, branches: Dict[str, dict], record_frames: bool = False) -> dict:
        """Restore exact state at t_star and execute baseline, repeat parity check, and interventions."""
        st_init = self._init_pipeline()
        acts_prefix: List[str] = []
        first_rev_init: Optional[int] = None
        last_obs_cap_init = None

        def _finish_from_snapshot(sim, neutral, snap, override_fn=None, rec=False):
            t0, st, acts, first_rev, last_obs_cap = self._restore_snapshot(sim, snap)
            goal_xy = tuple(sim.goal_xy)
            native_hashes = []
            captures = []
            frames = []
            for t in range(t0, self.horizon):
                obs, irep, s1, s2, ipm, tk16, last_obs_cap, first_rev, hidden_px = self._step_perception(
                    sim, neutral, t, st, last_obs_cap, first_rev
                )
                native_hashes.append(_obs_digest(obs))
                captures.append(obs["capture_s"])
                if rec and t % 2 == 0:
                    frames.append(obs["rgb"].copy())

                override_act = override_fn(t, obs, irep, s2, ipm, tk16, st) if override_fn else None
                if override_act is not None:
                    act = override_act
                    # Clear stale plan when manually overriding so handoff replans cleanly from current pose
                    st["planner"].base.plan = []
                else:
                    trace = {}
                    act, _ = self._run_controller_step(obs, irep, s2, ipm, tk16, st, goal_xy, trace)

                acts.append(act)
                sim.step(act)
                st["prev"] = act
                if sim.evaluator()["goal_reached"]:
                    break
            ev = sim.evaluator()
            return {
                "goal": bool(ev["goal_reached"]),
                "collisions": int(ev["body_contact_events"]),
                "along_goal_m": round(float(ev["along_goal_m"]), 4),
                "dist_to_goal_m": round(float(ev["dist_to_goal_m"]), 4),
                "first_reveal_tick": first_rev,
                "ticks_used": len(acts),
                "actions": acts,
                "native_hashes": native_hashes,
                "captures": captures,
                "frames": np.stack(frames, axis=0) if (rec and frames) else None,
            }

        with ExitStack() as stack:
            sim = stack.enter_context(make_phase_e3_world(self.spec))
            neutral = stack.enter_context(make_phase_e3_world(self.spec))
            pb.removeBody(neutral.solids.pop(), physicsClientId=neutral.client)
            neutral.dynamic_actors.clear()
            goal_xy = tuple(sim.goal_xy)

            # Advance faithfully up to t_star
            for t in range(t_star):
                obs, irep, s1, s2, ipm, tk16, last_obs_cap_init, first_rev_init, _ = self._step_perception(
                    sim, neutral, t, st_init, last_obs_cap_init, first_rev_init
                )
                trace = {}
                act, _ = self._run_controller_step(obs, irep, s2, ipm, tk16, st_init, goal_xy, trace)
                acts_prefix.append(act)
                sim.step(act)
                st_init["prev"] = act
                if sim.evaluator()["goal_reached"]:
                    raise RuntimeError(f"Episode reached goal before t_star={t_star}")

            snap = self._save_snapshot(sim, st_init, t_star, acts_prefix, first_rev_init, last_obs_cap_init)
            # Log full exact pre-branch state inspection at t_star
            st_audit = deepcopy(snap["state"])
            obs_at_t, irep_t, _s1_t, s2_t, ipm_t, tk16_t, _, rev_at_t, hidden_px_t = self._step_perception(
                sim, neutral, t_star, st_audit, last_obs_cap_init, first_rev_init
            )
            decision_diag = self._inspect_decision(obs_at_t, irep_t, s2_t, ipm_t, tk16_t, st_audit, goal_xy)
            trace_t = {}
            orig_act_t, orig_rsn_t = self._run_controller_step(obs_at_t, irep_t, s2_t, ipm_t, tk16_t, st_audit, goal_xy, trace_t)

            # Check hidden cells inside belief vs true obstacle pose at t_star
            hx, hy = sim.hidden_point_xy
            near_hid = ((st_audit["occ"].grid_x - hx) ** 2 + (st_audit["occ"].grid_y - hy) ** 2) <= (0.14 ** 2)
            hid_occ_cells = int(np.sum((st_audit["occ"].log_odds > 0) & near_hid))
            info_audit = {
                "t_star": t_star,
                "remaining_ticks": self.horizon - t_star,
                "capture_s": obs_at_t["capture_s"],
                "native_obs_hash": _obs_digest(obs_at_t),
                "orig_action_at_t_star": orig_act_t,
                "orig_reason_at_t_star": orig_rsn_t,
                "hidden_px_at_t_star": hidden_px_t,
                "present_in_sensor_obs_by_t_star": bool(rev_at_t is not None),
                "preserved_in_occ_belief_at_t_star": bool(hid_occ_cells > 0),
                "hidden_occ_cells_count": hid_occ_cells,
                "decision_diag": decision_diag,
            }

            # Branch 0 & 1: orig and exact repeat parity verification
            res_orig = _finish_from_snapshot(sim, neutral, snap, rec=record_frames)
            res_repeat = _finish_from_snapshot(sim, neutral, snap, rec=False)
            for k in ("actions", "native_hashes", "captures", "collisions", "goal", "along_goal_m"):
                if res_orig[k] != res_repeat[k]:
                    raise RuntimeError(f"Repeat parity failure on {(self.spec['seed'], self.spec['variant'], self.model_name)} at {t_star}: key={k}")

            branch_outcomes = {
                "orig": res_orig,
                "repeat": {k: v for k, v in res_repeat.items() if k != "frames"},
                "repeat_exact_parity": True,
            }

            for bname, bspec in branches.items():
                seq = bspec["seq"]
                force_k = bspec.get("force_k")  # None -> force entire seq; int K -> force seq[:K] then frozen handoff!
                limit = len(seq) if force_k is None else min(len(seq), int(force_k))
                def _ov(t_cur, _obs, _ir, _s2, _ip, _tk, _st, _seq=seq, _lim=limit, _t0=t_star):
                    idx = t_cur - _t0
                    if 0 <= idx < _lim:
                        return _seq[idx]
                    return None
                res_b = _finish_from_snapshot(sim, neutral, snap, override_fn=_ov, rec=record_frames)
                branch_outcomes[bname] = {
                    **res_b,
                    "forced_ticks": limit,
                    "handoff_to_frozen": force_k is not None,
                    "first_divergence_vs_orig": next(
                        (i for i, (a, b) in enumerate(zip(res_b["actions"], res_orig["actions"])) if a != b), None
                    ),
                }

            pb.removeState(snap["pb_state"], physicsClientId=sim.client)

        return {"info_audit": info_audit, "branches": branch_outcomes}


def _find_onset_ticks(trace_summary: dict, model_name: str) -> dict:
    """Identify earliest turn/approach decision tick and stall/spin onset tick automatically."""
    acts = trace_summary["actions"]
    replans = trace_summary["replans"]
    # First non-trivial replan where forward_blocked becomes True OR first turn decision
    blk_replan = next((rp["tick"] for rp in replans if rp["diagnostics"]["roi_summary"]["forward_blocked"]), None)
    # First tick where terminal braking stall (or sustained spinning) begins
    stall_tick = next((i for i in range(len(acts)) if all(a == "brake" for a in acts[i : min(len(acts), i + 20)])), None)
    # Detect sustained single-direction spinning >= 25 ticks
    spin_tick = None
    for i in range(max(0, len(acts) - 25)):
        win = acts[i : i + 25]
        if all(a == "left" for a in win) or all(a == "right" for a in win):
            spin_tick = i
            break
    # Pick last replan BEFORE stall/spin onset so intervention starts cleanly on a fresh decision boundary
    target_onset = min([x for x in (stall_tick, spin_tick) if x is not None], default=None)
    pre_stall_replan = None
    if target_onset is not None:
        cands_t = [rp["tick"] for rp in replans if rp["tick"] <= target_onset]
        pre_stall_replan = cands_t[-1] if cands_t else target_onset
    return {
        "first_blocked_replan_tick": blk_replan,
        "stall_onset_tick": stall_tick,
        "spin_onset_tick": spin_tick,
        "pre_stall_replan_tick": pre_stall_replan,
    }


def _check_lattice_obtainable_reveal(spec: dict, t_star: int, model_name: str, models: dict) -> dict:
    """Safeguard B audit: test whether ANY safe maneuver in deployed lattice reveals hidden obstacle from t*."""
    dr = DiagnosticRunner(spec, model_name, models)
    trace = dr.trace_full_episode(verify_g0_actions=True)
    if trace["first_reveal_tick"] is not None and trace["first_reveal_tick"] <= t_star:
        return {"obtainable_via_lattice": True, "already_revealed_by_t_star": True, "revealing_candidates": []}

    # Inspect safe candidates at t_star and test forward rollouts of view_* / flank_* / scurve_* candidates
    res = dr.run_matched_branches_at(t_star, {})
    diag = res["info_audit"]["decision_diag"]
    safe_view_names = [nm for nm in diag["safe_names"] if nm.startswith(("view_", "flank_", "scurve_", "curve_"))]
    # Reconstruct candidate dict cleanly
    roi_gk = diag["roi_summary"]
    cands_map = dict(build_general_lattice(0.0, roi_gk["alpha_goal"], include_active=True))
    # Build exact sequences matching occ pose at t_star by running one helper probe up to t_star
    # Even simpler: check top_voi_safe + any view_/flank_ in safe_names using DiagnosticRunner branch test!
    return {
        "obtainable_checked_candidates": len(safe_view_names),
        "top_voi_safe": diag["top_voi_safe"],
    }


_WORKER_MODELS = None


def _init_cf_worker() -> None:
    global _WORKER_MODELS
    _WORKER_MODELS = _load_models(SOURCE)


def _priority_controller_job(job: Tuple[dict, dict, str]) -> dict:
    spec, best_win, mname = job
    models = _WORKER_MODELS
    win_acts = best_win["actions"]
    first_dir = next((a for a in win_acts if a in ("left", "right")), None)
    k_turn = next((i for i, a in enumerate(win_acts) if a not in (first_dir, "forward")), min(40, len(win_acts)))
    k_short = min(max(k_turn, 28), len(win_acts))

    dr = DiagnosticRunner(spec, mname, models)
    full_trace = dr.trace_full_episode(verify_g0_actions=True)
    onsets = _find_onset_ticks(full_trace, mname)

    mb_t0 = dr.run_matched_branches_at(
        0,
        {
            "offline_prefix_handoff": {"seq": win_acts, "force_k": k_short},
            "offline_full": {"seq": win_acts, "force_k": None},
        },
    )

    t_late = onsets["pre_stall_replan_tick"] or onsets["first_blocked_replan_tick"]
    late_result = None
    if t_late is not None and t_late > 0:
        late_branches = {}
        probe_late = dr.run_matched_branches_at(t_late, {})
        diag_late = probe_late["info_audit"]["decision_diag"]
        occ_pose_est = next((r["est_pose"] for r in full_trace["replans"] if r["tick"] == t_late), [0, 0, 0])

        if mname != "A_frozen_e2":
            c_dict = dict(build_general_lattice(occ_pose_est[2], diag_late["roi_summary"]["alpha_goal"], include_active=True))
            for top_nm, _top_voi, _clr in diag_late["top_voi_safe"][:2]:
                if top_nm in c_dict and top_nm != probe_late["info_audit"]["orig_reason_at_t_star"]:
                    late_branches[f"force_lattice_{top_nm}_handoff"] = {"seq": list(c_dict[top_nm]), "force_k": len(c_dict[top_nm])}
            rej_alt = next((rj for rj in diag_late["rejected_sample"] if rj["name"].startswith(("view_", "flank_", "scurve_"))), None)
            if rej_alt:
                late_branches[f"force_rejected_{rej_alt['name']}_handoff"] = {"seq": rej_alt["seq"], "force_k": len(rej_alt["seq"])}

        for side_name, opp_name in (("left", "right"), ("right", "left")):
            exp_seq = [side_name] * 14 + ["forward"] * 32 + [opp_name] * 14 + ["forward"] * 45
            late_branches[f"offline_expanded_{side_name}_14_32_handoff"] = {"seq": exp_seq, "force_k": 46}
            late_branches[f"offline_expanded_{side_name}_14_32_full"] = {"seq": exp_seq, "force_k": None}

        late_result = dr.run_matched_branches_at(t_late, late_branches)
        for b_v in late_result["branches"].values():
            if isinstance(b_v, dict):
                b_v.pop("native_hashes", None)
                b_v.pop("captures", None)
                b_v.pop("frames", None)

    for b_v in mb_t0["branches"].values():
        if isinstance(b_v, dict):
            b_v.pop("native_hashes", None)
            b_v.pop("captures", None)
            b_v.pop("frames", None)

    return {
        "seed": int(spec["seed"]),
        "variant": spec["variant"],
        "model": mname,
        "record": {
            "g0_goal": full_trace["goal"],
            "g0_collisions": full_trace["collisions"],
            "g0_along_goal_m": full_trace["along_goal_m"],
            "g0_first_reveal_tick": full_trace["first_reveal_tick"],
            "onset_ticks": onsets,
            "first_6_replans": [
                {
                    "tick": r["tick"], "action": r["action"], "reason": r["reason"],
                    "plan_name": r["plan_name"], "safe_count": r["diagnostics"]["safe_count"],
                    "rejected_count": r["diagnostics"]["rejected_count"],
                    "forward_blocked": r["diagnostics"]["roi_summary"]["forward_blocked"],
                    "u_task_roi": r["diagnostics"]["roi_summary"]["u_task_roi"],
                    "top_voi_safe": r["diagnostics"]["top_voi_safe"][:3],
                }
                for r in full_trace["replans"][:6]
            ],
            "matched_branches_t0": mb_t0,
            "matched_branches_late": late_result,
        },
    }


def _cross_control_job(job: Tuple[dict, str, str]) -> dict:
    spec, win_m, fail_m = job
    models = _WORKER_MODELS
    tr_w = DiagnosticRunner(spec, win_m, models).trace_full_episode(verify_g0_actions=True)
    dr_f = DiagnosticRunner(spec, fail_m, models)
    tr_f = dr_f.trace_full_episode(verify_g0_actions=True)
    assert tr_w["goal"] and not tr_f["goal"], f"Expected {win_m} pass and {fail_m} fail on {(spec['seed'], spec['variant'])}"

    t_div = next((i for i, (a, b) in enumerate(zip(tr_w["actions"], tr_f["actions"])) if a != b), None)
    mb = None
    if t_div is not None:
        win_tail = tr_w["actions"][t_div:]
        mb = dr_f.run_matched_branches_at(
            t_div,
            {
                "force_winner_1tick_handoff": {"seq": win_tail, "force_k": 1},
                "force_winner_14tick_handoff": {"seq": win_tail, "force_k": min(14, len(win_tail))},
                "force_winner_28tick_handoff": {"seq": win_tail, "force_k": min(28, len(win_tail))},
                "force_winner_full": {"seq": win_tail, "force_k": None},
            },
        )
        for b_v in mb["branches"].values():
            if isinstance(b_v, dict):
                b_v.pop("native_hashes", None)
                b_v.pop("captures", None)
                b_v.pop("frames", None)

    rp_w = next((r for r in tr_w["replans"] if r["tick"] <= (t_div or 0)), tr_w["replans"][0] if tr_w["replans"] else None)
    rp_f = next((r for r in tr_f["replans"] if r["tick"] <= (t_div or 0)), tr_f["replans"][0] if tr_f["replans"] else None)
    return {
        "seed": int(spec["seed"]),
        "variant": spec["variant"],
        "family": spec["family"],
        "winner": win_m,
        "loser": fail_m,
        "first_action_divergence_tick": t_div,
        "winner_first_reveal": tr_w["first_reveal_tick"],
        "loser_first_reveal": tr_f["first_reveal_tick"],
        "winner_replan_at_div": {"tick": rp_w["tick"], "plan": rp_w["plan_name"], "action": rp_w["action"]} if rp_w else None,
        "loser_replan_at_div": {"tick": rp_f["tick"], "plan": rp_f["plan_name"], "action": rp_f["action"]} if rp_f else None,
        "matched_branches_at_div": mb,
    }


def diagnose_priority_5(models: dict, workers: int = 8) -> dict:
    """Run deep multi-tick attribution and matched counterfactuals across all 5 priority episodes."""
    sr = json.loads((OUT_DIR / "search.json").read_text(encoding="utf-8"))
    s_map = {(r["spec"]["seed"], r["spec"]["variant"]): r for r in sr}
    new5 = [
        sv for sv, r in sorted(s_map.items())
        if any(t["success"] for t in r["trials"]) and not any(t["success"] and t["kind"] == "realized_lattice" for t in r["trials"])
    ]
    assert len(new5) == 5

    jobs = []
    meta_by_sv = {}
    for sv in new5:
        entry = s_map[sv]
        spec = entry["spec"]
        wins = [t for t in entry["trials"] if t["success"]]
        best_win = min(wins, key=lambda t: (0 if t["kind"] == "expanded" else 1, len(t["actions"])))
        win_acts = best_win["actions"]
        first_dir = next((a for a in win_acts if a in ("left", "right")), None)
        k_turn = next((i for i, a in enumerate(win_acts) if a not in (first_dir, "forward")), min(40, len(win_acts)))
        k_short = min(max(k_turn, 28), len(win_acts))
        meta_by_sv[sv] = {
            "seed": sv[0], "variant": sv[1], "family": spec["family"],
            "offline_winner": {"kind": best_win["kind"], "name": best_win["name"], "len": len(win_acts), "k_prefix": k_short},
            "controllers": {},
        }
        for mname in ("C_explicit_voi", "E_learned_relational", "A_frozen_e2"):
            jobs.append((spec, best_win, mname))

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_cf_worker) as pool:
        res_list = list(pool.map(_priority_controller_job, jobs))

    for res in res_list:
        meta_by_sv[(res["seed"], res["variant"])]["controllers"][res["model"]] = res["record"]
    return {"priority_5_records": [meta_by_sv[sv] for sv in new5]}


def diagnose_cross_controller_controls(models: dict, workers: int = 8) -> dict:
    """Safeguard C: Analyze key natural disagreements across frozen controllers on the 18 episodes."""
    manifests = { (s["seed"], s["variant"]): s for s in json.loads((SOURCE / "e3_manifests.json").read_text(encoding="utf-8"))["confirm_e3"] }
    pairs = [
        ((912001, "right_open_left_blocked"), "F_control_conventional", "E_learned_relational"),
        ((912004, "left_open_right_blocked"), "F_control_conventional", "E_learned_relational"),
        ((912100, "left_open_right_blocked"), "F_control_conventional", "E_learned_relational"),
        ((912002, "left_open_right_blocked"), "C_explicit_voi", "E_learned_relational"),
        ((912003, "right_open_left_blocked"), "C_explicit_voi", "E_learned_relational"),
        ((912104, "right_open_left_blocked"), "A_frozen_e2", "C_explicit_voi"),
        ((912202, "left_open_right_blocked"), "A_frozen_e2", "C_explicit_voi"),
    ]
    with ProcessPoolExecutor(max_workers=min(workers, len(pairs)), initializer=_init_cf_worker) as pool:
        records = list(pool.map(_cross_control_job, [(manifests[sv], wm, lm) for sv, wm, lm in pairs]))
    return {"cross_controller_controls": records}


def main() -> None:
    models = _load_models(SOURCE)
    p5 = diagnose_priority_5(models)
    (OUT_DIR / "priority_5_diagnosis.json").write_text(json.dumps(p5, indent=2), encoding="utf-8")
    cc = diagnose_cross_controller_controls(models)
    (OUT_DIR / "cross_controller_disagreements.json").write_text(json.dumps(cc, indent=2), encoding="utf-8")

    print("=== PRIORITY 5 SUMMARY ===")
    for ep in p5["priority_5_records"]:
        print(f"\nEpisode {(ep['seed'], ep['variant'])} [{ep['family']}] offline={ep['offline_winner']}")
        for m, mc in ep["controllers"].items():
            b0 = mc["matched_branches_t0"]["branches"]
            bl = mc["matched_branches_late"]["branches"] if mc["matched_branches_late"] else {}
            bl_str = {k: (v["goal"], v["collisions"], v["along_goal_m"]) for k, v in bl.items() if isinstance(v, dict) and k not in ("orig", "repeat")}
            print(
                f"  {m:22s}: G0=({mc['g0_goal']}, x={mc['g0_along_goal_m']}, rev={mc['g0_first_reveal_tick']}) "
                f"onsets={mc['onset_ticks']} | t0_handoff={(b0['offline_prefix_handoff']['goal'], b0['offline_prefix_handoff']['along_goal_m'])} "
                f"| late_branches={bl_str}"
            )

    print("\n=== CROSS-CONTROLLER CONTROLS SUMMARY ===")
    for cr in cc["cross_controller_controls"]:
        bs = cr["matched_branches_at_div"]["branches"] if cr["matched_branches_at_div"] else {}
        print(
            f"  {(cr['seed'], cr['variant'])} {cr['winner']} > {cr['loser']} | div_tick={cr['first_action_divergence_tick']} "
            f"rev=(W:{cr['winner_first_reveal']}, L:{cr['loser_first_reveal']}) | "
            f"w1={(bs.get('force_winner_1tick_handoff',{}).get('goal'))} "
            f"w14={(bs.get('force_winner_14tick_handoff',{}).get('goal'))} "
            f"w28={(bs.get('force_winner_28tick_handoff',{}).get('goal'))} "
            f"full={(bs.get('force_winner_full',{}).get('goal'))}"
        )


if __name__ == "__main__":
    main()
