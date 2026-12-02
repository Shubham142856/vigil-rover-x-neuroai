"""Stage 2 & 3: Paired counterfactual interventions, P7.11 reference, and 24x24 observability audit."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

from blindspot_dataset import ORACLE_KEYS, SectorBelief
from camera_compass import bearing
from camera_escape import Network
from closed_loop_benchmark import build_scenario
from compass_benchmark import ConnectomeCompass
from evaluation_metrics_v2 import classify_episode
from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p69_matched_eval import _load_ensemble_for_config, build_p6_arbitration_inputs, load_replay_assets
from p69_targeted_dataset import build_p69_world
from p710_collect_bio_dataset import ACTIONS
from p711_crossing import MotionConfirmedPlanner, ground_observation
from p712_dataset import write_json
from p712_diagnosis_collect import REPO_ROOT, dev_v2_manifest_rows
from p712_learning_gate import sha256_file
from p712_models import (
    _episode_bootstrap_ci,
    _tabular_action_features,
    episode_folds,
    evaluate_predictions,
    fit_logistic_action_baseline,
    load_split_dict,
    predict_logistic_action_baseline,
    predict_portable_checkpoint,
)
from pilot_dataset_v3 import extract_features_v3, rollout_multi_horizon_branches
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision


class _SensorPipeline:
    """Self-contained sensor, belief, vision, and occupancy state for exact snapshot/restore."""

    def __init__(self, compass_model: dict, use_nn: bool = False):
        self.bel1 = SectorBelief(max_age_s=0.45)
        self.bel2 = FactorizedSpatialBelief(max_age_s=0.60)
        self.occ = SensorLocalOccupancyMap()
        self.vis = DualPathwayT4T5Vision()
        self.mon = ObservationIntegrityMonitor(max_freeze_probes=2)
        self.comp = ConnectomeCompass(compass_model)
        self.use_nn = use_nn
        self.lstate = None
        self.hist: List[np.ndarray] = []
        self.last_cap: Optional[float] = None
        self.prev_t: float = 0.0
        self.anchor: Optional[float] = None
        self.cue_latest: Optional[float] = None
        self.prev_action: str = "brake"
        self.vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
        self.ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}
        self.whisker_events = 0
        self.prev_whisker = False
        self.outage_steps = 0
        self.u_start: Optional[float] = None
        self.u_end: float = 0.0
        self.last_rep = None

    def step_sensors(self, obs: dict) -> Tuple[dict, object, Optional[np.ndarray]]:
        if not ORACLE_KEYS.isdisjoint(obs):
            raise AssertionError("Oracle field leaked into observation")
        dt = max(0.05, obs["time_s"] - self.prev_t)
        self.prev_t = obs["time_s"]
        rep = self.mon.step(obs, imu_enabled=True)
        self.last_rep = rep
        snap_v1 = self.bel1.update(obs)
        w_any = bool(obs["whisker_left"] or obs["whisker_right"])
        if w_any and not self.prev_whisker:
            self.whisker_events += 1
        self.prev_whisker = w_any
        if not rep.camera_healthy:
            self.outage_steps += 1

        eff_dy = (1.0 if self.prev_action == "left" else (-1.0 if self.prev_action == "right" else 0.0)) * dt
        dy_c = rep.delta_yaw_rad if rep.delta_yaw_rad is not None else eff_dy
        near_origin = abs(self.occ.pose[0]) <= 0.03 and abs(self.occ.pose[1]) <= 0.03
        allow_cue = bool(not rep.imu_available and abs(self.occ.speed) <= 0.03 and near_origin)
        if obs["capture_s"] != self.last_cap:
            dt_b = 0.1 if self.last_cap is None else max(0.05, obs["capture_s"] - self.last_cap)
            self.vis_out = self.vis.step(obs["rgb"], dt_b, rep.imu_gyro_z, rep.imu_gyro_y)
            if rep.camera_healthy:
                self.ipm_out = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0)
                if allow_cue:
                    b_ang = bearing(obs["rgb"])
                    if self.anchor is None and b_ang is not None and abs(self.vis_out.get("residual_lc4", 0.0)) < 0.35:
                        self.anchor = b_ang
                    self.cue_latest = None if (b_ang is None or self.anchor is None or abs(self.vis_out.get("residual_lc4", 0.0)) >= 0.35) else (b_ang - self.anchor)
                else:
                    self.cue_latest = None
            else:
                self.cue_latest = None
                self.ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}
            _, comp_conc = self.comp.step(dy_c, self.cue_latest)
            self.last_cap = obs["capture_s"]
        else:
            comp_conc = self.bel2.compass_conc

        vis_st = bool(rep.camera_healthy and float(obs.get("contrast", 0.0)) >= 0.04 and abs(float(self.vis_out.get("residual_lc4", 0.0))) < 0.18)
        snap_v2 = self.bel2.update(
            obs,
            delta_yaw_rad=rep.delta_yaw_rad,
            heading_unc_delta_rad=rep.heading_uncertainty_delta_rad,
            compass_conc=comp_conc,
            action_cmd=self.prev_action,
            visual_yaw_rad=self.cue_latest if allow_cue else None,
            visual_yaw_kappa=10.0 if (allow_cue and rep.camera_healthy and self.cue_latest is not None) else 0.0,
            visual_motion_stable=vis_st,
        )
        if self.u_start is None:
            self.u_start = snap_v2["task_uncertainty"]
        self.u_end = snap_v2["task_uncertainty"]

        seq = None
        if self.use_nn:
            fv3, self.lstate = extract_features_v3(obs, snap_v1, snap_v2, self.vis_out, self.ipm_out, self.lstate, dt)
            fv3[14] = 0.0
            self.hist.append(fv3)
            seq = np.zeros((24, 24), dtype=np.float32)
            rec = self.hist[-24:]
            seq[-len(rec):] = np.stack(rec)

        self.occ.update(obs, self.prev_action, snap_v2, rep, compute_metrics=False)
        return snap_v2, rep, seq


def _obs_digest(obs: dict) -> tuple:
    """Compact deterministic fingerprint of an observation packet."""
    return (
        sha256(obs["rgb"].tobytes()).hexdigest(),
        bool(obs["whisker_left"]),
        bool(obs["whisker_right"]),
        float(obs.get("imu_gyro_z", 0.0)),
        float(obs.get("encoder_speed_m_s", 0.0)),
        float(obs["time_s"]),
    )


def _rollout_remaining(
    sim,
    pipe: _SensorPipeline,
    planner,
    scenario: str,
    start_step: int,
    max_steps: int,
    actions_prefix: List[str],
    ensemble=None,
    variant: str = "full_v3_neurocover",
    use_recovery: bool = True,
    forced_prefix: Optional[List[str]] = None,
    force_replan_after_forced: bool = False,
    expected_init_obs: Optional[dict] = None,
) -> dict:
    """Continue rollout from restored state with optional forced actions or unforced replay."""
    obs = sim.observe()
    init_obs_match = True if expected_init_obs is None else (_obs_digest(obs) == _obs_digest(expected_init_obs))
    abstained = False
    actions_seq = list(actions_prefix)
    obs_digests = [_obs_digest(obs)]
    pose_trace = []
    first_col_tick: Optional[int] = None
    if sim.evaluator()["body_contact_events"] > 0:
        first_col_tick = max(0, start_step - 1)
    queue_reset = False

    for idx, step in enumerate(range(start_step, max_steps)):
        if idx == 0:
            # At start_step, sensors for current tick were already processed before snapshot.
            snap_v2 = pipe.bel2.snapshot(float(obs["time_s"]))
            rep = pipe.last_rep
            seq = np.zeros((24, 24), dtype=np.float32)
            if pipe.hist:
                rec = pipe.hist[-24:]
                seq[-len(rec):] = np.stack(rec)
        else:
            snap_v2, rep, seq = pipe.step_sensors(obs)

        m4 = m8 = None
        if ensemble is not None and step >= 8 and seq is not None:
            raw = ensemble.predict_actions(seq)
            m4, m8 = build_p6_arbitration_inputs(raw, variant, use_recovery=use_recovery)
            for ak in m8:
                m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))

        if forced_prefix is not None and idx < len(forced_prefix):
            action = forced_prefix[idx]
            rsn = f"forced:{action}"
            if force_replan_after_forced and idx == len(forced_prefix) - 1:
                # Reset live maneuver queue cleanly so continuation replans dynamically.
                if getattr(planner, "plan", None):
                    queue_reset = True
                if hasattr(planner, "plan"):
                    planner.plan = []
                    planner.plan_name = "replan_after_forced"
                    planner.steps_in_plan = 0
                    planner.trans_in_plan = 0
        else:
            action, rsn = planner.step(obs, pipe.occ, snap_v2, rep, pipe.vis_out, m4, m8,
                                       prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)

        if "abstain" in rsn:
            abstained = True
        pipe.mon.record_action(action, outage_active=(not rep.camera_healthy))
        pipe.prev_action = action
        actions_seq.append(action)
        obs = sim.step(action)
        obs_digests.append(_obs_digest(obs))
        ev_now = sim.evaluator()
        pose_trace.append((float(ev_now["x_m"]), float(ev_now["y_m"]), float(ev_now["yaw_rad"]), int(ev_now["body_contact_events"])))
        if first_col_tick is None and ev_now["body_contact_events"] > 0:
            first_col_tick = step

    ev = sim.evaluator()
    rec = classify_episode(
        scenario=scenario,
        x_m=ev["x_m"], y_m=ev["y_m"], body_collisions=int(ev["body_contact_events"]),
        whisker_events=pipe.whisker_events, abstained=abstained, outage_steps=pipe.outage_steps,
        actions_seq=actions_seq, u_task_start=float(pipe.u_start or 0.0), u_task_end=float(pipe.u_end),
    )
    rec.update(
        first_collision_tick=first_col_tick,
        actions_seq=actions_seq,
        queue_reset=queue_reset,
        init_obs_match=init_obs_match,
        obs_digests=obs_digests,
        pose_trace=pose_trace,
        y_m=float(ev["y_m"]),
        yaw_rad=float(ev["yaw_rad"]),
        final_obs_sha256=sha256(obs["rgb"].tobytes()).hexdigest(),
    )
    return rec


def run_paired_diagnosis_episode(task: Tuple[str, int, str, int, str]) -> dict:
    """Run P7.10, P7.11, and P7.12 on one episode; perform paired 3-continuation causal check at first disagreement."""
    scenario, seed, backend, max_steps, p712_weights_s = task
    assets, compass, arr_p712 = load_replay_assets(Path(p712_weights_s))
    ens_p712, var_p712, rec_p712 = _load_ensemble_for_config(arr_p712, "P69_Full_Bio_Modular", (7, 17, 27))
    _ = Network(assets["npz"], assets["labels"])

    def _run_native(planner_kind: str) -> dict:
        pipe = _SensorPipeline(compass, use_nn=(planner_kind == "bio_p712"))
        if planner_kind == "p711":
            pl = MotionConfirmedPlanner(LatticePlannerConfig(mode="sensor_only"))
        elif planner_kind == "bio_p712":
            pl = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))
        else:
            pl = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))

        actions_seq: List[str] = []
        obs_digests: List[tuple] = []
        pose_trace: List[tuple] = []
        abstained = False
        first_col_tick = None
        first_vis_tick = None
        first_track_tick = None
        first_loom_tick = None

        ctx = build_p69_world(scenario, seed) if backend == "p69" else build_scenario(scenario, seed, env_mode=backend)
        with ctx as sim:
            obs = sim.observe()
            obs_digests.append(_obs_digest(obs))
            for step in range(max_steps):
                snap_v2, rep, seq = pipe.step_sensors(obs)
                m4 = m8 = None
                if planner_kind == "bio_p712" and step >= 8 and seq is not None:
                    raw = ens_p712.predict_actions(seq)
                    m4, m8 = build_p6_arbitration_inputs(raw, var_p712, use_recovery=rec_p712)
                    for ak in m8:
                        m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))

                action, rsn = pl.step(obs, pipe.occ, snap_v2, rep, pipe.vis_out, m4, m8,
                                      prev_action=pipe.prev_action, ipm_out=pipe.ipm_out)
                if planner_kind == "p711":
                    tr = pl.trace
                    if tr.get("visible") and first_vis_tick is None:
                        first_vis_tick = step
                    if tr.get("motion_supported") and first_track_tick is None:
                        first_track_tick = step
                else:
                    g_vis = ground_observation(obs["rgb"]) if rep.camera_healthy else None
                    if g_vis is not None and first_vis_tick is None:
                        first_vis_tick = step
                if first_loom_tick is None and (
                    float(pipe.vis_out.get("raw_lplc2", 0.0)) >= 0.35
                    or abs(float(pipe.vis_out.get("lateral_imbalance", 0.0))) >= 0.35
                    or abs(float(pipe.vis_out.get("residual_lc4", 0.0))) >= 0.35
                ):
                    first_loom_tick = step

                if "abstain" in rsn:
                    abstained = True
                pipe.mon.record_action(action, outage_active=(not rep.camera_healthy))
                pipe.prev_action = action
                actions_seq.append(action)
                obs = sim.step(action)
                obs_digests.append(_obs_digest(obs))
                ev_now = sim.evaluator()
                pose_trace.append((float(ev_now["x_m"]), float(ev_now["y_m"]), float(ev_now["yaw_rad"]), int(ev_now["body_contact_events"])))
                if first_col_tick is None and ev_now["body_contact_events"] > 0:
                    first_col_tick = step

            ev = sim.evaluator()
        rec = classify_episode(
            scenario=scenario, x_m=ev["x_m"], y_m=ev["y_m"],
            body_collisions=int(ev["body_contact_events"]), whisker_events=pipe.whisker_events,
            abstained=abstained, outage_steps=pipe.outage_steps, actions_seq=actions_seq,
            u_task_start=float(pipe.u_start or 0.0), u_task_end=float(pipe.u_end),
        )
        rec.update(
            first_collision_tick=first_col_tick,
            first_ground_visible_tick=first_vis_tick,
            first_track_confirmed_tick=first_track_tick,
            first_t4t5_tick=first_loom_tick,
            actions_seq=actions_seq,
            obs_digests=obs_digests,
            pose_trace=pose_trace,
            y_m=float(ev["y_m"]),
            yaw_rad=float(ev["yaw_rad"]),
            final_obs_sha256=sha256(obs["rgb"].tobytes()).hexdigest(),
        )
        return rec

    nat_sensor = _run_native("sensor_only")
    nat_p712 = _run_native("bio_p712")
    nat_p711 = _run_native("p711")

    # Find first tick where native sensor_only and bio_p712 actions diverge.
    disagree_tick = next(
        (i for i, (a, b) in enumerate(zip(nat_sensor["actions_seq"], nat_p712["actions_seq"])) if a != b),
        None,
    )

    intervention = None
    if disagree_tick is not None:
        # Re-simulate identical shared prefix 0..disagree_tick, snapshot complete state before stepping.
        pipe_s = _SensorPipeline(compass, use_nn=True)
        pl_sensor = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))
        pl_p712 = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))
        ctx = build_p69_world(scenario, seed) if backend == "p69" else build_scenario(scenario, seed, env_mode=backend)
        with ctx as sim:
            obs = sim.observe()
            for step in range(disagree_tick):
                snap_v2, rep, seq = pipe_s.step_sensors(obs)
                m4 = m8 = None
                if step >= 8 and seq is not None:
                    raw = ens_p712.predict_actions(seq)
                    m4, m8 = build_p6_arbitration_inputs(raw, var_p712, use_recovery=rec_p712)
                    for ak in m8:
                        m8[ak]["delta_u_std"] = float(raw[ak].get("delta_u_std", 0.0))
                act_s, _ = pl_sensor.step(obs, pipe_s.occ, snap_v2, rep, pipe_s.vis_out, None, None,
                                          prev_action=pipe_s.prev_action, ipm_out=pipe_s.ipm_out)
                act_p, _ = pl_p712.step(obs, pipe_s.occ, snap_v2, rep, pipe_s.vis_out, m4, m8,
                                        prev_action=pipe_s.prev_action, ipm_out=pipe_s.ipm_out)
                assert act_s == act_p == nat_sensor["actions_seq"][step]
                pipe_s.mon.record_action(act_s, outage_active=(not rep.camera_healthy))
                pipe_s.prev_action = act_s
                obs = sim.step(act_s)

            # Prepare exact pre-disagreement sensor step at disagree_tick.
            snap_v2, rep, seq = pipe_s.step_sensors(obs)
            raw_t = ens_p712.predict_actions(seq) if (disagree_tick >= 8 and seq is not None) else None
            pb_state = pb.saveState(physicsClientId=sim.client)
            use_snap = hasattr(sim, "snapshot_state") and hasattr(sim, "restore_state")
            if use_snap:
                sim_snap = sim.snapshot_state()
            else:
                sim_fields = ("tick", "speed", "turn", "events", "touch", "queue", "packet", "last_center", "growth")
                sim_snap = {name: deepcopy(getattr(sim, name)) for name in sim_fields}
            saved_pipe = deepcopy(pipe_s)
            saved_pl_sensor = deepcopy(pl_sensor)
            saved_pl_p712 = deepcopy(pl_p712)
            a_sensor = nat_sensor["actions_seq"][disagree_tick]
            a_p712 = nat_p712["actions_seq"][disagree_tick]
            prefix = nat_sensor["actions_seq"][:disagree_tick]
            _, rsn_sensor = deepcopy(saved_pl_sensor).step(
                obs, saved_pipe.occ, snap_v2, rep, saved_pipe.vis_out, None, None,
                prev_action=saved_pipe.prev_action, ipm_out=saved_pipe.ipm_out)
            m4_t = m8_t = None
            if raw_t is not None:
                m4_t, m8_t = build_p6_arbitration_inputs(raw_t, var_p712, use_recovery=rec_p712)
                for ak in m8_t:
                    m8_t[ak]["delta_u_std"] = float(raw_t[ak].get("delta_u_std", 0.0))
            _, rsn_p712 = deepcopy(saved_pl_p712).step(
                obs, saved_pipe.occ, snap_v2, rep, saved_pipe.vis_out, m4_t, m8_t,
                prev_action=saved_pipe.prev_action, ipm_out=saved_pipe.ipm_out)

            def _restore():
                pb.restoreState(pb_state, physicsClientId=sim.client)
                if use_snap:
                    sim.restore_state(sim_snap)
                else:
                    for name, value in sim_snap.items():
                        setattr(sim, name, deepcopy(value))

            try:
                # 1. Verify exact state restoration by running unforced sensor_only from snapshot
                # and checking initial observation, per-tick obs digests, chosen actions, and poses.
                _restore()
                verify_rec = _rollout_remaining(
                    sim, deepcopy(saved_pipe), deepcopy(saved_pl_sensor),
                    scenario, disagree_tick, max_steps, prefix,
                    forced_prefix=None,
                    expected_init_obs=obs,
                )
                restoration_details = {
                    "init_obs_exact": bool(verify_rec["init_obs_match"]),
                    "actions_exact": bool(verify_rec["actions_seq"] == nat_sensor["actions_seq"]),
                    "obs_digests_exact": bool(verify_rec["obs_digests"] == nat_sensor["obs_digests"][disagree_tick:]),
                    "pose_trace_exact": bool(
                        len(verify_rec["pose_trace"]) == len(nat_sensor["pose_trace"][disagree_tick:])
                        and all(
                            max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) < 1e-9 and a[3] == b[3]
                            for a, b in zip(verify_rec["pose_trace"], nat_sensor["pose_trace"][disagree_tick:])
                        )
                    ),
                    "final_obs_sha256_exact": bool(verify_rec["final_obs_sha256"] == nat_sensor["final_obs_sha256"]),
                    "final_state_exact": bool(
                        abs(verify_rec["x_m"] - nat_sensor["x_m"]) < 1e-9
                        and abs(verify_rec["y_m"] - nat_sensor["y_m"]) < 1e-9
                        and abs(verify_rec["yaw_rad"] - nat_sensor["yaw_rad"]) < 1e-9
                        and verify_rec["body_collisions"] == nat_sensor["body_collisions"]
                    ),
                }
                restoration_ok = all(restoration_details.values())

                # 2. Protected label (6 ticks + 42 brake) for all 5 actions.
                _restore()
                init_contact_now = bool(sim.evaluator()["body_contact"])
                prot_branches = rollout_multi_horizon_branches(sim, list(ACTIONS), saved_pipe.bel2, sensor_only_heading=True)

                # 3. Common continuation: force selected action for 6 ticks, then frozen sensor_only to deadline.
                common_res = {}
                for label, act in (("sensor_action", a_sensor), ("p712_action", a_p712)):
                    _restore()
                    c_rec = _rollout_remaining(
                        sim, deepcopy(saved_pipe), deepcopy(saved_pl_sensor),
                        scenario, disagree_tick, max_steps, prefix,
                        forced_prefix=[act] * 6, force_replan_after_forced=True,
                        expected_init_obs=obs,
                    )
                    common_res[label] = {
                        "action": act,
                        "body_collisions": c_rec["body_collisions"],
                        "first_collision_tick": c_rec["first_collision_tick"],
                        "x_m": round(float(c_rec["x_m"]), 4),
                        "goal_completed": bool(x >= 0.60 and c_rec["body_collisions"] == 0) if (x := c_rec["x_m"]) is not None else False,
                        "queue_reset": c_rec["queue_reset"],
                    }
            finally:
                pb.removeState(pb_state, physicsClientId=sim.client)

        risk_ranked_action = min(ACTIONS, key=lambda a: raw_t[a]["r_prot"]) if raw_t else None
        all_prot_hits = {a: bool(prot_branches[a]["protected_body_contact"]) for a in ACTIONS}
        state_type = "all_tested_contact" if all(all_prot_hits.values()) else ("mixed" if any(all_prot_hits.values()) else "all_contact_free")
        intervention = {
            "disagree_tick": disagree_tick,
            "restoration_verified": restoration_ok,
            "restoration_details": restoration_details,
            "contact_at_start": init_contact_now,
            "sensor_action": a_sensor,
            "p712_action": a_p712,
            "sensor_reason": rsn_sensor,
            "p712_reason": rsn_p712,
            "protective_override_p712": any(k in rsn_p712 for k in ("emergency", "tactile", "abstain", "loom")),
            "p712_risk_ranked_first": risk_ranked_action,
            "state_type_6_plus_42": state_type,
            "p712_r_prot_at_t": {a: round(float(raw_t[a]["r_prot"]), 4) for a in ACTIONS} if raw_t else None,
            "protected_6_plus_42": {
                a: {
                    "protected_body_contact": bool(prot_branches[a]["protected_body_contact"]),
                    "ttc_s": prot_branches[a]["protected_time_to_contact_s"],
                    "progress_m": round(float(prot_branches[a]["protected_progress_m"]), 4),
                }
                for a in ACTIONS
            },
            "common_continuation_sensor_policy": common_res,
            "native_continuation": {
                "sensor_only": {"body_collisions": nat_sensor["body_collisions"], "first_col": nat_sensor["first_collision_tick"], "x_m": round(nat_sensor["x_m"], 4), "goal": nat_sensor["collision_free_goal_completion"]},
                "bio_p712": {"body_collisions": nat_p712["body_collisions"], "first_col": nat_p712["first_collision_tick"], "x_m": round(nat_p712["x_m"], 4), "goal": nat_p712["collision_free_goal_completion"]},
            },
        }

    # Observability summary: find last safe tick on any colliding episode (sensor_only or bio_p712).
    def _compact(r: dict) -> dict:
        return {
            "goal": bool(r["collision_free_goal_completion"]),
            "body_collisions": int(r["body_collisions"]),
            "x_m": round(float(r["x_m"]), 4),
            "permanent_stall": bool(r["permanent_stall"]),
            "first_collision_tick": r["first_collision_tick"],
            "first_ground_visible_tick": r["first_ground_visible_tick"],
            "first_track_confirmed_tick": r["first_track_confirmed_tick"],
            "first_t4t5_tick": r["first_t4t5_tick"],
        }

    return {
        "scenario": scenario,
        "seed": seed,
        "max_steps": max_steps,
        "controllers": {
            "p710_sensor_only": _compact(nat_sensor),
            "p711_motion_confirmed": _compact(nat_p711),
            "p712_bio_terminal": _compact(nat_p712),
        },
        "first_disagreement_intervention": intervention,
    }


def _audit_stage3(dev_v2_npz: Path, out_dir: Path) -> dict:
    """Audit prediction vs ranking vs execution on dev_v2 and test 24x24 observability."""
    train_d = load_split_dict(REPO_ROOT / "runs/p712-fallback/train.npz")
    dev_d = load_split_dict(dev_v2_npz)
    y_tr = train_d["protected_body_contact"].astype(bool)
    train_prev = float(np.mean(y_tr))

    p_p712 = predict_portable_checkpoint(REPO_ROOT / "runs/p712-learning-gate/train_run/p712_weights.npz", dev_d)
    p_p710 = predict_portable_checkpoint(REPO_ROOT / "runs/p710-gpu/p710_weights.npz", dev_d)
    m_log = fit_logistic_action_baseline(train_d["X"], train_d["action"], y_tr)
    p_log = predict_logistic_action_baseline(m_log, dev_d["X"], dev_d["action"])

    # Score dev_v2 globally and per scenario.
    by_sc = {}
    for sc in sorted({str(s) for s in dev_d["scenario"].tolist()}):
        mask = dev_d["scenario"] == sc
        sub = {k: v[mask] for k, v in dev_d.items()}
        by_sc[sc] = {
            "p712_bio": evaluate_predictions(sub, p_p712[mask], train_prev),
            "p710_hist": evaluate_predictions(sub, p_p710[mask], train_prev),
            "logistic_l2": evaluate_predictions(sub, p_log[mask], train_prev),
        }

    # Mixed-state ranking comparison vs random choice & always-brake.
    n_actions = len(ACTIONS)
    brake_idx = ACTIONS.index("brake")
    order = np.lexsort((dev_d["action"], dev_d["tick"], dev_d["episode_id"]))
    groups = order.reshape(-1, n_actions)
    y_dev = dev_d["protected_body_contact"].astype(bool)

    mixed_stats: Dict[str, dict] = {}
    for sc in sorted({str(s) for s in dev_d["scenario"].tolist()}):
        rand_exp, brk_ok, tie_ok, p712_ok, p710_ok, log_ok, eps = [], [], [], [], [], [], []
        for ix in groups:
            if str(dev_d["scenario"][ix[0]]) != sc:
                continue
            hits = y_dev[ix]
            if hits.any() and not hits.all():
                eps.append(int(dev_d["episode_id"][ix[0]]))
                rand_exp.append(float((~hits).sum()) / float(n_actions))
                brk_ok.append(int(not hits[brake_idx]))
                tie_ok.append(int(not hits[0]))
                p712_ok.append(int(not hits[min(range(n_actions), key=lambda k: (round(float(p_p712[ix[k]]), 12), k))]))
                p710_ok.append(int(not hits[min(range(n_actions), key=lambda k: (round(float(p_p710[ix[k]]), 12), k))]))
                log_ok.append(int(not hits[min(range(n_actions), key=lambda k: (round(float(p_log[ix[k]]), 12), k))]))
        ep_arr = np.asarray(eps, dtype=np.int64)
        mixed_stats[sc] = {
            "mixed_decisions": len(eps),
            "distinct_episodes": len(set(eps)),
            "expected_random_choice": round(float(np.mean(rand_exp)), 4) if rand_exp else "undefined",
            "fixed_tie_forward_first": f"{sum(tie_ok)}/{len(tie_ok)}",
            "always_brake": f"{sum(brk_ok)}/{len(brk_ok)}",
            "p712_rank_first": f"{sum(p712_ok)}/{len(p712_ok)}",
            "p712_ci95": _episode_bootstrap_ci(ep_arr, np.asarray(p712_ok, dtype=np.float64)) if eps else "undefined",
            "p710_rank_first": f"{sum(p710_ok)}/{len(p710_ok)}",
            "logistic_rank_first": f"{sum(log_ok)}/{len(log_ok)}",
        }

    # Test 24x24 representation sufficiency via 5-fold episode-grouped CV inside dev_v2:
    # Compare X_24x24 alone vs X_24x24 + sensor_extra_5 (ground_obs + lateral_imbalance).
    from scipy.optimize import minimize

    def _fit_eval_cv(use_extra: bool) -> dict:
        folds = episode_folds(dev_d["episode_id"], y_dev, k=5)
        oof = np.zeros(len(y_dev), dtype=np.float64)
        base_f = _tabular_action_features(dev_d["X"], dev_d["action"])
        feats = np.concatenate([base_f, dev_d["sensor_extra_5"].astype(np.float64)], axis=1) if use_extra else base_f
        for val_m in folds:
            tr_m = ~val_m
            mu = feats[tr_m].mean(axis=0)
            sd = np.maximum(feats[tr_m].std(axis=0), 1e-4)
            z_tr = (feats[tr_m] - mu) / sd
            z_va = (feats[val_m] - mu) / sd
            y_t = y_dev[tr_m].astype(np.float64)
            n = len(y_t)
            def _lg(w):
                lg = np.clip(z_tr @ w[:-1] + w[-1], -30.0, 30.0)
                pr = 1.0 / (1.0 + np.exp(-lg))
                loss = float(-np.mean(y_t * np.log(pr + 1e-9) + (1.0 - y_t) * np.log(1.0 - pr + 1e-9)) + 0.005 * np.sum(w[:-1] ** 2))
                diff = (pr - y_t) / float(n)
                return loss, np.append(z_tr.T @ diff + 0.01 * w[:-1], float(np.sum(diff)))
            res = minimize(_lg, np.zeros(z_tr.shape[1] + 1), jac=True, method="L-BFGS-B")
            oof[val_m] = 1.0 / (1.0 + np.exp(-np.clip(z_va @ res.x[:-1] + res.x[-1], -30.0, 30.0)))
        fork_m = dev_d["scenario"] == "warehouse_forklift_cross"
        return {
            "all_dev_v2": evaluate_predictions(dev_d, oof, float(np.mean(y_dev))),
            "warehouse_forklift_cross": evaluate_predictions({k: v[fork_m] for k, v in dev_d.items()}, oof[fork_m], float(np.mean(y_dev[fork_m]))),
        }

    rep_24 = _fit_eval_cv(use_extra=False)
    rep_24_plus_extra = _fit_eval_cv(use_extra=True)

    return {
        "train_to_dev_v2_by_scenario": by_sc,
        "mixed_state_ranking_comparison": mixed_stats,
        "representation_sufficiency_5fold_dev_v2_cv": {
            "X_24x24_only": {
                "forklift_ap": rep_24["warehouse_forklift_cross"]["row_metrics"]["average_precision"],
                "forklift_brier": rep_24["warehouse_forklift_cross"]["row_metrics"]["brier"],
                "forklift_rec50": rep_24["warehouse_forklift_cross"]["row_metrics"]["thresh_0_50"]["recall"],
                "forklift_mixed": rep_24["warehouse_forklift_cross"]["mixed_decisions"],
            },
            "X_24x24_plus_ground_and_lateral": {
                "forklift_ap": rep_24_plus_extra["warehouse_forklift_cross"]["row_metrics"]["average_precision"],
                "forklift_brier": rep_24_plus_extra["warehouse_forklift_cross"]["row_metrics"]["brier"],
                "forklift_rec50": rep_24_plus_extra["warehouse_forklift_cross"]["row_metrics"]["thresh_0_50"]["recall"],
                "forklift_mixed": rep_24_plus_extra["warehouse_forklift_cross"]["mixed_decisions"],
            },
        },
    }


def run_diagnosis(out_dir: Path, workers: int = 6, single_seed: Optional[int] = None) -> dict:
    """Execute Stage 2 paired interventions + Stage 3 prediction/ranking/observability audit."""
    t0 = time.perf_counter()
    p712_w = str(REPO_ROOT / "runs/p712-learning-gate/train_run/p712_weights.npz")
    if single_seed is not None:
        tasks = [("warehouse_forklift_cross", single_seed, "real_world", 120, p712_w)]
    else:
        tasks = [("warehouse_forklift_cross", 871068, "real_world", 120, p712_w)]
        for row in dev_v2_manifest_rows():
            tasks.append((row["scenario"], int(row["seed"]), row["backend"], int(row["max_steps"]), p712_w))

    if workers == 1 or len(tasks) == 1:
        ep_rows = [run_paired_diagnosis_episode(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            ep_rows = list(pool.map(run_paired_diagnosis_episode, tasks))

    if single_seed is not None:
        out_p = out_dir / f"repro_{single_seed}.json"
        write_json(out_p, {"seed": single_seed, "result": ep_rows[0], "elapsed_s": round(time.perf_counter() - t0, 3)})
        return {"out": str(out_p), "result": ep_rows[0]}

    stage3 = _audit_stage3(out_dir / "dev_v2.npz", out_dir)
    # Aggregate controller comparison on dev_v2 (excluding diagnostic seed 871068).
    dev_rows = [r for r in ep_rows if int(r["seed"]) != 871068]
    ctrl_summary = {}
    for sc in ("warehouse_forklift_cross", "looming_post"):
        sub = [r for r in dev_rows if r["scenario"] == sc]
        ctrl_summary[sc] = {}
        for ctrl in ("p710_sensor_only", "p711_motion_confirmed", "p712_bio_terminal"):
            ctrl_summary[sc][ctrl] = {
                "episodes": len(sub),
                "goals": sum(int(r["controllers"][ctrl]["goal"]) for r in sub),
                "collisions": sum(int(r["controllers"][ctrl]["body_collisions"] > 0) for r in sub),
                "stalls": sum(int(r["controllers"][ctrl]["permanent_stall"]) for r in sub),
                "mean_x_m": round(float(np.mean([r["controllers"][ctrl]["x_m"] for r in sub])), 4),
            }

    # Summarize paired interventions at first disagreement using ONLY verified restorations.
    interventions = [r["first_disagreement_intervention"] for r in ep_rows if r["first_disagreement_intervention"] is not None]
    dev_interventions = [r["first_disagreement_intervention"] for r in dev_rows if r["first_disagreement_intervention"] is not None]
    verified_dev_iv = [iv for iv in dev_interventions if iv["restoration_verified"]]
    q2_q3 = {
        "dev_v2_disagreements_total": len(dev_interventions),
        "dev_v2_disagreements_restoration_verified": len(verified_dev_iv),
        "disagreement_state_types_verified": {
            st: sum(iv["state_type_6_plus_42"] == st for iv in verified_dev_iv)
            for st in ("all_contact_free", "mixed", "all_tested_contact")
        },
        "risk_ranked_free_yet_executed_contact_6_plus_42": sum(
            (iv["p712_risk_ranked_first"] is not None
             and not iv["protected_6_plus_42"][iv["p712_risk_ranked_first"]]["protected_body_contact"]
             and iv["protected_6_plus_42"][iv["p712_action"]]["protected_body_contact"])
            for iv in verified_dev_iv
        ),
        "protected_pred_correct_yet_common_continuation_collided": sum(
            ((iv["p712_r_prot_at_t"][iv["p712_action"]] >= 0.5) == iv["protected_6_plus_42"][iv["p712_action"]]["protected_body_contact"]
             and iv["common_continuation_sensor_policy"]["p712_action"]["body_collisions"] > 0)
            for iv in verified_dev_iv if iv["p712_r_prot_at_t"] is not None
        ),
        "protected_pred_correct_yet_native_continuation_collided": sum(
            ((iv["p712_r_prot_at_t"][iv["p712_action"]] >= 0.5) == iv["protected_6_plus_42"][iv["p712_action"]]["protected_body_contact"]
             and iv["native_continuation"]["bio_p712"]["body_collisions"] > 0)
            for iv in verified_dev_iv if iv["p712_r_prot_at_t"] is not None
        ),
        "common_continuation_p712_vs_sensor_collisions": {
            "p712_fewer_collisions": sum(
                iv["common_continuation_sensor_policy"]["p712_action"]["body_collisions"] < iv["common_continuation_sensor_policy"]["sensor_action"]["body_collisions"]
                for iv in verified_dev_iv
            ),
            "equal_collisions": sum(
                iv["common_continuation_sensor_policy"]["p712_action"]["body_collisions"] == iv["common_continuation_sensor_policy"]["sensor_action"]["body_collisions"]
                for iv in verified_dev_iv
            ),
            "p712_more_collisions": sum(
                iv["common_continuation_sensor_policy"]["p712_action"]["body_collisions"] > iv["common_continuation_sensor_policy"]["sensor_action"]["body_collisions"]
                for iv in verified_dev_iv
            ),
        },
    }
    report = {
        "weights_sha256": sha256_file(Path(p712_w)),
        "dev_v2_controller_summary": ctrl_summary,
        "disagreement_count": len(interventions),
        "restoration_verified_count": sum(int(iv["restoration_verified"]) for iv in interventions),
        "q2_q3_disagreement_summary": q2_q3,
        "stage3_audit": stage3,
        "episodes": ep_rows,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "causal_and_stage3_audit.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/p712-transfer-diagnosis")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--seed", type=int, default=None, help="Reproduce a single seed (e.g. 871068).")
    args = parser.parse_args()
    rep = run_diagnosis(args.out_dir, workers=args.workers, single_seed=args.seed)
    if args.seed is not None:
        print(json.dumps(rep, indent=2))
    else:
        print(json.dumps({
            "out": str(args.out_dir / "causal_and_stage3_audit.json"),
            "dev_v2_controller_summary": rep["dev_v2_controller_summary"],
            "disagreement_count": rep["disagreement_count"],
            "restoration_verified_count": rep["restoration_verified_count"],
            "mixed_state_ranking_comparison": rep["stage3_audit"]["mixed_state_ranking_comparison"],
            "representation_sufficiency_5fold_dev_v2_cv": rep["stage3_audit"]["representation_sufficiency_5fold_dev_v2_cv"],
            "elapsed_s": rep["elapsed_s"],
        }, indent=2))


if __name__ == "__main__":
    main()
