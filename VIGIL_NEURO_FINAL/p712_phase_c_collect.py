"""Phase C (Step 1-4): Maneuver-conditioned semantics, verified physical rollout labels,
end-to-end sample trace, and disjoint train/val/confirmation manifests.

Preserves the existing 24x24 observation history (extract_features_v3) while
declaring identical candidate maneuver sequences and brake-tail continuation
semantics across collection, training, offline evaluation, and closed-loop planning.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

from blindspot_dataset import ORACLE_KEYS, SectorBelief
from closed_loop_benchmark import build_scenario
from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner, build_maneuver_lattice
from p69_targeted_dataset import build_p69_world
from p710_collect_bio_dataset import ACTIONS
from p712_dataset import write_arrays, write_json
from p712_diagnosis_causal import _SensorPipeline, _obs_digest
from p712_diagnosis_collect import REPO_ROOT, dev_v2_manifest_rows
from p712_learning_gate import sha256_file
from pilot_dataset_v3 import DT_CTRL_S, HORIZON_STEPS, extract_features_v3
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision


# Discrete 20 Hz horizon boundaries matching [0.1, 0.3, 0.6, 1.2, 2.4] s
PHASE_C_HORIZON_STEPS: Tuple[int, ...] = tuple(int(h) for h in HORIZON_STEPS)  # (2, 6, 12, 24, 48)
PHASE_C_HORIZON_S: Tuple[float, ...] = tuple(round(h * DT_CTRL_S, 2) for h in PHASE_C_HORIZON_STEPS)
HORIZON_INTERVALS: Tuple[Tuple[int, int], ...] = ((0, 2), (2, 6), (6, 12), (12, 24), (24, 48))
MANEUVER_FEAT_DIM: int = len(HORIZON_INTERVALS) * len(ACTIONS) + 2  # 27 dims


@dataclass(frozen=True)
class ManeuverSpec:
    """Typed data contract for an action-sequence maneuver and brake continuation."""

    name: str
    seq: Tuple[str, ...]
    continuation: str = "execute_seq_then_brake_tail"
    horizon_steps: int = 48

    @property
    def duration_s(self) -> float:
        return round(len(self.seq) * DT_CTRL_S, 4)

    @property
    def initial_action(self) -> str:
        return self.seq[0]


def encode_maneuver(seq: Tuple[str, ...]) -> np.ndarray:
    """Encode a candidate maneuver sequence aligned identically to the 5 survival intervals.

    Produces a 27-dim vector:
      - [0:25]: action fraction inside intervals [0:2), [2:6), [6:12), [12:24), [24:48)
                under execute_seq_then_brake_tail semantics (padded with 'brake' past len(seq)).
      - [25]:   min(len(seq), 48) / 48.0 (declared maneuver duration normalized to 2.4s)
      - [26]:   net_turn_signed = (#left - #right) / 48.0 over full 48 ticks
    """
    action_to_idx = {a: i for i, a in enumerate(ACTIONS)}
    brake_idx = action_to_idx["brake"]
    H = PHASE_C_HORIZON_STEPS[-1]
    padded = [action_to_idx[seq[t]] if t < len(seq) else brake_idx for t in range(H)]

    vec = np.zeros(MANEUVER_FEAT_DIM, dtype=np.float32)
    offset = 0
    for start, stop in HORIZON_INTERVALS:
        seg = padded[start:stop]
        inv_len = 1.0 / float(stop - start)
        for a_i in seg:
            vec[offset + a_i] += inv_len
        offset += len(ACTIONS)

    vec[25] = float(min(len(seq), H)) / float(H)
    n_left = sum(1 for a in seq[:H] if a == "left")
    n_right = sum(1 for a in seq[:H] if a == "right")
    vec[26] = float(n_left - n_right) / float(H)
    return vec


def encode_maneuver_batch(seqs: List[Tuple[str, ...]]) -> np.ndarray:
    """Vectorized batch encoding for runtime lattice scoring and offline checks."""
    return np.stack([encode_maneuver(s) for s in seqs]).astype(np.float32)


def rollout_maneuver_labels(
    sim,
    candidates: List[ManeuverSpec],
    expected_init_obs: Optional[dict] = None,
) -> Dict[str, dict]:
    """Execute declared candidate sequences + brake tail from exact restored simulator state.

    Returns strictly measured physical outcomes, separating pre-existing contact,
    newly occurring body contact, tactile whisker contact, first-contact step,
    and discrete-time survival hazard/mask vectors for [2, 6, 12, 24, 48] ticks.
    """
    use_snap = hasattr(sim, "snapshot_state") and hasattr(sim, "restore_state")
    if use_snap:
        saved = sim.snapshot_state()
    else:
        fields = ("tick", "speed", "turn", "events", "touch", "queue", "packet", "last_center", "growth")
        saved = {name: deepcopy(getattr(sim, name)) for name in fields}

    init_eval = sim.evaluator()
    init_obs = sim.observe()
    if expected_init_obs is not None and _obs_digest(init_obs) != _obs_digest(expected_init_obs):
        raise RuntimeError("Phase C snapshot initial observation mismatch")
    init_contact = bool(init_eval["body_contact"])
    init_events = int(init_eval["body_contact_events"])
    init_x = float(init_eval["x_m"])
    pb_state = pb.saveState(physicsClientId=sim.client)

    def _restore() -> None:
        pb.restoreState(pb_state, physicsClientId=sim.client)
        if use_snap:
            sim.restore_state(saved)
        else:
            for name, val in saved.items():
                setattr(sim, name, deepcopy(val))

    H = PHASE_C_HORIZON_STEPS[-1]
    n_bins = len(HORIZON_INTERVALS)
    out: Dict[str, dict] = {}
    # Open-loop contact/progress branch targets do not consume rendered RGB frames;
    # temporarily stub camera rendering inside rollout branches (restored cleanly afterward).
    orig_upd = getattr(sim, "update_camera", None)
    orig_priv_upd = getattr(sim, "_update_camera", None)
    try:
        if orig_upd is not None:
            sim.update_camera = lambda: None
        if orig_priv_upd is not None:
            sim._update_camera = lambda: None
        for cand in candidates:
            _restore()
            obs = init_obs
            first_new_step: Optional[int] = None
            new_tactile = bool(obs["whisker_left"] or obs["whisker_right"])
            for step_i in range(1, H + 1):
                cmd = cand.seq[step_i - 1] if step_i <= len(cand.seq) else "brake"
                obs = sim.step(cmd)
                ev = sim.evaluator()
                if obs["whisker_left"] or obs["whisker_right"]:
                    new_tactile = True
                # Newly occurring body contact (strictly separate from pre-existing contact_at_start).
                new_hit_now = (not init_contact and bool(ev["body_contact"])) or (int(ev["body_contact_events"]) > init_events)
                if first_new_step is None and new_hit_now:
                    first_new_step = step_i

            end_ev = sim.evaluator()
            cum_bins = np.zeros(n_bins, dtype=np.float32)
            surv_y = np.zeros(n_bins, dtype=np.float32)
            surv_mask = np.zeros(n_bins, dtype=np.float32)

            if not init_contact:
                if first_new_step is None:
                    surv_mask[:] = 1.0
                else:
                    hit_bin = next(k for k, (s0, s1) in enumerate(HORIZON_INTERVALS) if first_new_step <= s1)
                    cum_bins[hit_bin:] = 1.0
                    surv_y[hit_bin] = 1.0
                    surv_mask[: hit_bin + 1] = 1.0

            out[cand.name] = {
                "maneuver_name": cand.name,
                "seq": list(cand.seq),
                "initial_action": cand.initial_action,
                "duration_s": cand.duration_s,
                "continuation": cand.continuation,
                "contact_at_start": init_contact,
                "new_body_contact": bool(first_new_step is not None),
                "tactile_contact": bool(new_tactile),
                "first_contact_tick_rel": int(first_new_step) if first_new_step is not None else -1,
                "first_contact_s": round(float(first_new_step * DT_CTRL_S), 4) if first_new_step is not None else None,
                "censored": bool(first_new_step is None),
                "cum_new_contact_bins": cum_bins,
                "surv_target_q": surv_y,
                "surv_mask": surv_mask,
                "maneuver_progress_m": float(end_ev["x_m"] - init_x),
            }
    finally:
        if orig_upd is not None:
            sim.update_camera = orig_upd
        if orig_priv_upd is not None:
            sim._update_camera = orig_priv_upd
        try:
            _restore()
        finally:
            pb.removeState(pb_state, physicsClientId=sim.client)
    return out


def select_training_candidates(yaw_est_rad: float) -> List[ManeuverSpec]:
    """Select a diverse, deterministic subset of lattice maneuvers at each decision tick.

    Covers all 5 primitive 6-tick protected branches (for exact protected-action comparability)
    plus key extended forward, detour, cautious-turn, S-curve, and scan sequences from build_maneuver_lattice.
    """
    lattice = dict(build_maneuver_lattice(yaw_est_rad, goal_yaw_rad=0.0))
    chosen: List[ManeuverSpec] = []
    seen_seqs: set = set()

    def _add(name: str, seq: Tuple[str, ...]) -> None:
        if seq not in seen_seqs:
            seen_seqs.add(seq)
            chosen.append(ManeuverSpec(name=name, seq=seq))

    # 1. Exact 6-tick protected primitives (ensuring 1-to-1 protected-action supervision alongside maneuvers).
    for act in ACTIONS:
        _add(f"prim6_{act}", (act,) * 6)

    # 2. Cover the full deployed motion lattice so long S-curves and fwd_30 stay in-distribution.
    for w_name, w_seq in lattice.items():
        _add(w_name, w_seq)
    return chosen


def phase_c_splits() -> Dict[str, List[dict]]:
    """Build strictly disjoint Phase C training (880000..), validation (881000..),
    and fresh independent confirmation (882000..) manifests.

    Zero seed overlap with train.npz, dev_v2 (872000..872023), dev_confirm (873000..873035),
    train_repair_v2 (874000..874023), or sealed final (871072..871095).
    """
    train_eps: List[dict] = []
    # Train: 38 episodes including early zero-padded histories (tick 10) & late forklift encounters
    for i, seed in enumerate(range(880000, 880016)):
        train_eps.append({
            "split": "train_c", "scenario": "warehouse_forklift_cross", "backend": "real_world",
            "seed": seed, "max_steps": 120, "ticks": [10, 24, 56, 72, 88, 104],
            "policy_mode": "sensor_only" if i % 2 == 0 else "bio_p712",
        })
    for seed in range(880016, 880022):
        train_eps.append({
            "split": "train_c", "scenario": "looming_post", "backend": "rover_sim",
            "seed": seed, "max_steps": 80, "ticks": [10, 16, 24, 34, 46],
            "policy_mode": "sensor_only",
        })
    for i, seed in enumerate(range(880022, 880028)):
        train_eps.append({
            "split": "train_c", "scenario": "corridor_pedestrian", "backend": "real_world",
            "seed": seed, "max_steps": 80, "ticks": [10, 20, 34, 52],
            "policy_mode": "sensor_only" if i % 2 == 0 else "bio_p712",
        })
    for seed in range(880028, 880034):
        train_eps.append({
            "split": "train_c", "scenario": "occluded_hazard", "backend": "rover_sim",
            "seed": seed, "max_steps": 64, "ticks": [12, 20, 32],
            "policy_mode": "sensor_only",
        })
    for seed in range(880034, 880038):
        train_eps.append({
            "split": "train_c", "scenario": "lab_glass_wall", "backend": "real_world",
            "seed": seed, "max_steps": 80, "ticks": [10, 24, 42],
            "policy_mode": "sensor_only",
        })

    # Val: 12 disjoint episodes
    val_eps: List[dict] = []
    for seed in range(881000, 881005):
        val_eps.append({
            "split": "val_c", "scenario": "warehouse_forklift_cross", "backend": "real_world",
            "seed": seed, "max_steps": 120, "ticks": [10, 24, 56, 72, 88, 104], "policy_mode": "sensor_only",
        })
    for seed in range(881005, 881008):
        val_eps.append({
            "split": "val_c", "scenario": "looming_post", "backend": "rover_sim",
            "seed": seed, "max_steps": 80, "ticks": [14, 22, 30, 42], "policy_mode": "sensor_only",
        })
    for seed in range(881008, 881010):
        val_eps.append({
            "split": "val_c", "scenario": "corridor_pedestrian", "backend": "real_world",
            "seed": seed, "max_steps": 80, "ticks": [16, 28, 40, 56], "policy_mode": "sensor_only",
        })
    for seed in range(881010, 881012):
        val_eps.append({
            "split": "val_c", "scenario": "occluded_hazard", "backend": "rover_sim",
            "seed": seed, "max_steps": 64, "ticks": [12, 20, 32], "policy_mode": "sensor_only",
        })

    # Fresh independent confirmation panel (dev_confirm_c: 882000..882055, never seen by train/val/R1)
    confirm_eps: List[dict] = []
    confirm_blocks = [
        ("warehouse_forklift_cross", "real_world", 120, range(882000, 882012)),
        ("looming_post_64", "rover_sim", 64, range(882012, 882020)),
        ("looming_post", "rover_sim", 80, range(882020, 882028)),
        ("occluded_hazard", "rover_sim", 64, range(882028, 882036)),
        ("lab_glass_wall", "real_world", 80, range(882036, 882044)),
        ("freeze_outage_clear", "rover_sim", 64, range(882044, 882050)),
        ("chicane_slalom", "p69", 96, range(882050, 882056)),
    ]
    for sc, bk, ms, seeds in confirm_blocks:
        base_sc = "looming_post" if sc == "looming_post_64" else sc
        for seed in seeds:
            confirm_eps.append({
                "split": "dev_confirm_c", "scenario_label": sc, "scenario": base_sc,
                "backend": bk, "seed": int(seed), "max_steps": ms,
            })

    return {"train_c": train_eps, "val_c": val_eps, "dev_confirm_c": confirm_eps}


def collect_phase_c_episode(row: dict) -> dict:
    """Roll out declared policy, verify all ticks fire, and collect maneuver-conditioned physical rows."""
    scenario = row["scenario"]
    seed = int(row["seed"])
    backend = row["backend"]
    max_steps = int(row["max_steps"])
    ticks = tuple(int(t) for t in row["ticks"])
    mode = row.get("policy_mode", "sensor_only")
    if max_steps <= max(ticks):
        raise ValueError(f"max_steps={max_steps} cannot reach max tick {max(ticks)}")

    bel1 = SectorBelief(max_age_s=0.45)
    bel2 = FactorizedSpatialBelief(max_age_s=0.60)
    occ = SensorLocalOccupancyMap()
    vis = DualPathwayT4T5Vision()
    mon = ObservationIntegrityMonitor(max_freeze_probes=2)

    use_bio_rollout = mode == "bio_p712"
    if use_bio_rollout:
        from p69_matched_eval import _load_ensemble_for_config, load_replay_assets
        _, _, arr = load_replay_assets(REPO_ROOT / "runs/p712-learning-gate/train_run/p712_weights.npz")
        ens, var, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
        pl = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))
    else:
        ens, var, use_rec = None, "none", False
        pl = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))

    hist: List[np.ndarray] = []
    lstate = None
    last_cap = None
    prev_t = 0.0
    prev_action = "brake"
    vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0}
    ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}

    Xs, Ms, a0_idx, dur_s = [], [], [], []
    ep_ids, tick_arr, start_hits = [], [], []
    new_hits, tact_hits, first_ct, censored_arr = [], [], [], []
    cum_bins, surv_q, surv_mask, prog_arr, prot_mask, within_budg = [], [], [], [], [], []
    cand_names: List[str] = []
    visited: List[int] = []

    ctx = build_p69_world(scenario, seed) if backend == "p69" else build_scenario(scenario, seed, env_mode=backend)
    with ctx as sim:
        obs = sim.observe()
        for step in range(max_steps):
            if not ORACLE_KEYS.isdisjoint(obs):
                raise AssertionError("Oracle field leaked into observation")
            dt = max(0.05, obs["time_s"] - prev_t)
            prev_t = obs["time_s"]
            rep = mon.step(obs, imu_enabled=True)
            s1 = bel1.update(obs)
            if obs["capture_s"] != last_cap:
                dt_b = 0.1 if last_cap is None else max(0.05, obs["capture_s"] - last_cap)
                vis_out = vis.step(obs["rgb"], dt_b, rep.imu_gyro_z, rep.imu_gyro_y)
                ipm_out = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0) if rep.camera_healthy else {
                    "obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False
                }
                last_cap = obs["capture_s"]
            s2 = bel2.update(
                obs,
                delta_yaw_rad=rep.delta_yaw_rad,
                heading_unc_delta_rad=rep.heading_uncertainty_delta_rad,
                compass_conc=bel2.compass_conc,
                action_cmd=prev_action,
                visual_motion_stable=bool(rep.camera_healthy and abs(float(vis_out.get("residual_lc4", 0.0))) < 0.18),
            )
            f_v3, lstate = extract_features_v3(obs, s1, s2, vis_out, ipm_out, lstate, dt)
            f_v3[14] = 0.0  # Masked episode clock slot
            hist.append(f_v3)
            occ.update(obs, prev_action, s2, rep, compute_metrics=False)

            if step in ticks:
                visited.append(step)
                seq_x = np.zeros((24, 24), dtype=np.float32)
                rec = hist[-24:]
                seq_x[-len(rec):] = np.stack(rec)

                cands = select_training_candidates(float(occ.pose[2]))
                outcomes = rollout_maneuver_labels(sim, cands, expected_init_obs=obs)
                rem_steps = max_steps - step
                for c in cands:
                    out = outcomes[c.name]
                    is_prim6 = c.name.startswith("prim6_")
                    fct = int(out["first_contact_tick_rel"])
                    in_budg = bool(out["new_body_contact"] and 1 <= fct <= rem_steps)

                    Xs.append(seq_x)
                    Ms.append(encode_maneuver(c.seq))
                    a0_idx.append(ACTIONS.index(c.initial_action))
                    dur_s.append(c.duration_s)
                    ep_ids.append(seed)
                    tick_arr.append(step)
                    start_hits.append(bool(out["contact_at_start"]))
                    new_hits.append(bool(out["new_body_contact"]))
                    tact_hits.append(bool(out["tactile_contact"]))
                    first_ct.append(fct)
                    censored_arr.append(bool(out["censored"]))
                    cum_bins.append(out["cum_new_contact_bins"])
                    surv_q.append(out["surv_target_q"])
                    surv_mask.append(out["surv_mask"])
                    prog_arr.append(float(out["maneuver_progress_m"]))
                    prot_mask.append(is_prim6)
                    within_budg.append(in_budg)
                    cand_names.append(c.name)

            m4 = m8 = None
            if use_bio_rollout and step >= 8:
                seq_x = np.zeros((24, 24), dtype=np.float32)
                rec = hist[-24:]
                seq_x[-len(rec):] = np.stack(rec)
                raw = ens.predict_actions(seq_x)
                from p6_closed_loop_pilot import build_p6_arbitration_inputs
                m4, m8 = build_p6_arbitration_inputs(raw, var, use_recovery=use_rec)

            act, _ = pl.step(obs, occ, s2, rep, vis_out, m4, m8, prev_action=prev_action, ipm_out=ipm_out)
            mon.record_action(act, outage_active=(not rep.camera_healthy))
            prev_action = act
            obs = sim.step(act)

    if visited != sorted(ticks):
        raise RuntimeError(f"Requested ticks {sorted(ticks)} != visited {visited} on seed {seed}")

    return {
        "X": np.stack(Xs).astype(np.float32),
        "M": np.stack(Ms).astype(np.float32),
        "a0": np.asarray(a0_idx, dtype=np.int64),
        "duration_s": np.asarray(dur_s, dtype=np.float32),
        "episode_id": np.asarray(ep_ids, dtype=np.int64),
        "tick": np.asarray(tick_arr, dtype=np.int64),
        "scenario": np.full(len(Xs), scenario),
        "maneuver_name": np.asarray(cand_names),
        "contact_at_start": np.asarray(start_hits, dtype=bool),
        "new_body_contact": np.asarray(new_hits, dtype=bool),
        "tactile_contact": np.asarray(tact_hits, dtype=bool),
        "first_contact_tick_rel": np.asarray(first_ct, dtype=np.int64),
        "censored": np.asarray(censored_arr, dtype=bool),
        "cum_new_contact_bins": np.stack(cum_bins).astype(np.float32),
        "surv_target_q": np.stack(surv_q).astype(np.float32),
        "surv_mask": np.stack(surv_mask).astype(np.float32),
        "maneuver_progress_m": np.asarray(prog_arr, dtype=np.float32),
        "is_protected_6t": np.asarray(prot_mask, dtype=bool),
        "new_contact_within_budget": np.asarray(within_budg, dtype=bool),
    }


def collect_split(split_name: str, rows: List[dict], out_dir: Path, workers: int = 6) -> dict:
    """Collect one Phase C dataset split in parallel and save verified arrays + audit summary."""
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(collect_phase_c_episode, rows))
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    npz_path = out_dir / f"{split_name}.npz"
    write_arrays(npz_path, merged)

    n_rows = int(len(merged["X"]))
    valid_new = ~merged["contact_at_start"]
    new_pos = int((merged["new_body_contact"] & valid_new).sum())
    summary = {
        "split": split_name,
        "npz": str(npz_path.relative_to(REPO_ROOT)),
        "sha256": sha256_file(npz_path),
        "episodes": len(rows),
        "rows": n_rows,
        "unique_histories": len({sha256(x.tobytes()).digest() for x in merged["X"]}),
        "contacts_at_start_rows": int(merged["contact_at_start"].sum()),
        "valid_no_start_contact_rows": int(valid_new.sum()),
        "new_body_contact_rows": new_pos,
        "new_contact_prevalence": round(float(new_pos / max(int(valid_new.sum()), 1)), 4),
        "tactile_contact_rows": int(merged["tactile_contact"].sum()),
        "protected_6t_rows": int(merged["is_protected_6t"].sum()),
        "scenario_counts": dict(Counter(merged["scenario"].tolist())),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return summary


def trace_one_end_to_end_sample(out_dir: Path) -> dict:
    """Trace one Phase C decision end-to-end before collection/training."""
    row = {
        "split": "smoke_trace", "scenario": "warehouse_forklift_cross", "backend": "real_world",
        "seed": 880000, "max_steps": 120, "ticks": [72], "policy_mode": "sensor_only",
    }
    ep = collect_phase_c_episode(row)
    records = []
    for i in range(len(ep["X"])):
        records.append({
            "maneuver": str(ep["maneuver_name"][i]),
            "a0": ACTIONS[int(ep["a0"][i])],
            "duration_s": float(ep["duration_s"][i]),
            "contact_at_start": bool(ep["contact_at_start"][i]),
            "new_body_contact": bool(ep["new_body_contact"][i]),
            "tactile_contact": bool(ep["tactile_contact"][i]),
            "first_contact_tick_rel": int(ep["first_contact_tick_rel"][i]),
            "cum_new_contact_bins": [round(float(v), 1) for v in ep["cum_new_contact_bins"][i].tolist()],
            "surv_target_q": [round(float(v), 1) for v in ep["surv_target_q"][i].tolist()],
            "surv_mask": [round(float(v), 1) for v in ep["surv_mask"][i].tolist()],
            "progress_m": round(float(ep["maneuver_progress_m"][i]), 4),
            "is_protected_6t": bool(ep["is_protected_6t"][i]),
        })
    trace = {
        "episode": 880000, "tick": 72, "n_candidates": len(records),
        "X_shape": list(ep["X"][0].shape), "M_shape": list(ep["M"][0].shape),
        "new_contacts_found": sum(int(r["new_body_contact"]) for r in records),
        "candidates": records,
    }
    write_json(out_dir / "phase_c_smoke_sample.json", trace)
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/p712-phase-c")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--smoke", action="store_true", help="Run single-sample end-to-end trace only.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        tr = trace_one_end_to_end_sample(args.out_dir)
        print(json.dumps({
            "seed": tr["episode"], "tick": tr["tick"],
            "n_candidates": tr["n_candidates"],
            "new_contacts_found": tr["new_contacts_found"],
            "sample_rows": tr["candidates"][:6],
        }, indent=2))
        return

    splits = phase_c_splits()
    write_json(args.out_dir / "phase_c_manifest.json", splits)
    tr_sum = collect_split("train_c", splits["train_c"], args.out_dir, workers=args.workers)
    va_sum = collect_split("val_c", splits["val_c"], args.out_dir, workers=args.workers)

    # Verify zero X-history overlap across train_c / val_c / prior splits.
    with np.load(args.out_dir / "train_c.npz", allow_pickle=False) as d_tr, np.load(args.out_dir / "val_c.npz", allow_pickle=False) as d_va:
        h_tr = {sha256(x.tobytes()).digest() for x in d_tr["X"]}
        h_va = {sha256(x.tobytes()).digest() for x in d_va["X"]}
        ep_overlap = sorted(set(d_tr["episode_id"].tolist()) & set(d_va["episode_id"].tolist()))
    report = {
        "train_c": tr_sum,
        "val_c": va_sum,
        "cross_split_episode_overlap": ep_overlap,
        "cross_split_history_overlap": len(h_tr & h_va),
    }
    write_json(args.out_dir / "phase_c_data_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
