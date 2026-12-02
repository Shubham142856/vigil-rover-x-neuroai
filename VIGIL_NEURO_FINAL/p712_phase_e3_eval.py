"""Phase E.3 Tasks 4, 5, 6 & 7: Independent Evaluation, Seeking-vs-Use Counterfactuals,
Family/Pair CIs, Serial Timing, and Live Synchronized Visual Replays.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from evaluation_metrics_v2 import clopper_pearson_ci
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
from p712_phase_d_eval import PortableManeuverEnsemble
from p712_phase_e1_arbitrator import ContextGatedActivePlanner
from p712_phase_e2 import FIELDS as E2_FIELDS, obs_digest
from p712_phase_e3_geometry import GeneralizedNavigationPlanner, compute_goal_corridor_roi
from p712_phase_e3_relational import PortableRelationalModel, extract_candidate_features, extract_relational_state
from p712_phase_e3_worlds import FAMILIES, VARIANTS, build_e3_manifests, make_phase_e3_world
from p712_phase_e_causal import PortableRecoverabilityPredictor

MODELS = (
    "A_frozen_e2",
    "B_geom_no_info",
    "C_explicit_voi",
    "D_learned_existing",
    "E_learned_relational",
    "F_control_conventional",
    "F_control_random_enc",
    "Blind_Fixed_Right",
)


def _pair_cluster_ci(rows: List[dict], key: str = "goal") -> Tuple[float, float, float]:
    """Pair-level cluster mean and exact binomial / bootstrap 95% CI."""
    by_pair: Dict[str, List[float]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(1.0 if r[key] else 0.0)
    pair_means = np.array([float(np.mean(v)) for v in by_pair.values()], dtype=np.float64)
    n_p = len(pair_means)
    if n_p == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(pair_means))
    rng = np.random.default_rng(71209)
    boots = np.mean(pair_means[rng.integers(0, n_p, size=(2000, n_p))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(mean, 4), round(float(lo), 4), round(float(hi), 4)


def _paired_comparison(rows: List[dict], ref_rows: List[dict]) -> dict:
    ref_map = {(r["seed"], r["variant"], r["family"]): r for r in ref_rows}
    w = l = t = 0
    for r in rows:
        b = ref_map[(r["seed"], r["variant"], r["family"])]
        if r["goal"] and not b["goal"]:
            w += 1
        elif b["goal"] and not r["goal"]:
            l += 1
        else:
            t += 1
    return {"wins": w, "losses": l, "ties": t, "net": w - l}


def _load_models(out_dir: Path) -> dict:
    wd = np.load(ROOT / "runs" / "p712-phase-d" / "weights_cond_D.npz")
    we = np.load(ROOT / "runs" / "p712-phase-e" / "weights_phase_e_rec.npz")
    return {
        "ens_d": PortableManeuverEnsemble(wd, arch_prefix="BioManeuverC", seeds=(7, 17, 27)),
        "rec_e": PortableRecoverabilityPredictor(we),
        "E_learned_relational": PortableRelationalModel(np.load(out_dir / "weights_e3_relational.npz"), mode="E_learned_relational"),
        "F_control_conventional": PortableRelationalModel(np.load(out_dir / "weights_e3_conv.npz"), mode="F_control_conventional"),
        "F_control_random_enc": PortableRelationalModel(np.load(out_dir / "weights_e3_rand_enc.npz"), mode="F_control_random_enc"),
    }


class CameraIntervention:
    """State of an explicit visual manipulation; ordinary sensor delivery bypasses it."""
    def __init__(self, arm):
        self.arm = arm
        self.capture = None
        self.image = None
        self.center = self.growth = 0.0

    def capture_image(self, obs, mask, background, first_reveal):
        image = obs["rgb"].copy()
        if mask.any() and (first_reveal or self.arm == "sustained_withheld"):
            if self.arm in ("withheld", "sustained_withheld"):
                image[mask] = background[mask]
            elif self.arm == "sham":
                yy, xx = np.nonzero(mask)
                for shift in range(image.shape[1]):
                    dest = (xx + 56 + shift) % image.shape[1]
                    if not mask[yy, dest].any():
                        break
                else:
                    raise ValueError("No disjoint sham region")
                delta = image[mask].astype(int) - background[mask].astype(int)
                image[yy, dest] = np.clip(image[yy, dest].astype(int) + delta, 0, 255)
        ctr = image[:, 44:84].astype(float)
        center = float(np.mean(ctr[:, :, 0] > 1.7 * np.maximum(1.0, ctr[:, :, 1])))
        self.growth, self.center = center - self.center, center
        self.capture, self.image = obs["capture_s"], image

    def deliver(self, obs):
        if not obs["frame_valid"] or self.image is None or obs["capture_s"] != self.capture:
            return obs
        return dict(obs, rgb=self.image.copy(), brightness=float(self.image.mean()/255),
                    contrast=float(self.image.std()/255), obstacle_center=self.center, looming_center=self.growth)


def _run_episode(
    model_name: str,
    spec: dict,
    models: dict,
    deadline_ms: Optional[float] = None,
    record_replay: bool = False,
    cf_arm: Optional[str] = None,
    map_probe=None,
) -> dict:
    """Execute one Phase E.3 episode (or counterfactual replay from first-reveal state)."""
    horizon = int(spec.get("horizon", 200))
    seed = int(spec["seed"])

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
    vo = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32)}
    lstate = None

    if model_name == "A_frozen_e2":
        base = MotionLatticePlanner(LatticePlannerConfig(mode="bio_maneuver_c", bio_symmetric_excess_risk=True))
        planner_obj = ContextGatedActivePlanner(
            base, use_expanded_lattice=True, use_causal_scoring=True,
            use_learned_head=True, context_gated=True, rec_predictor=models["rec_e"],
        )
    elif model_name == "Blind_Fixed_Right":
        planner_obj = None
    else:
        planner_obj = GeneralizedNavigationPlanner(mode=model_name)

    def _encode_seqs(seqs_list):
        miss = [sq for sq in seqs_list if sq not in seq_cache]
        if miss:
            for sq, vec in zip(miss, encode_maneuver_batch(miss).astype(np.float32)):
                seq_cache[sq] = vec
        return np.stack([seq_cache[sq] for sq in seqs_list], axis=0)

    # Warm up compiled SciPy/NumPy paths before timing loop
    _ = models["ens_d"].encode_once(buf)
    occ.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    blind_seq = ["right"] * 10 + ["forward"] * 28 + ["left"] * 10 + ["forward"] * 152

    latencies: List[float] = []
    acts: List[str] = []
    abstain_ticks = 0
    view_shift_ticks = 0
    unnecessary_sensing_ticks = 0
    revealed = False
    first_reveal_tick: Optional[int] = None
    u0: Optional[float] = None
    u1: float = 0.0
    stall_ticks = 0
    replay_frames: List[np.ndarray] = []
    replay_trace: List[dict] = []

    with ExitStack() as stack:
        sim = stack.enter_context(make_phase_e3_world(spec))
        neutral = None
        if cf_arm is not None or spec.get("track_reveal", True):
            neutral = stack.enter_context(make_phase_e3_world(spec))
            # Remove hidden last obstacle + clear its dynamic actor from neutral ground-truth reference
            hidden_body = neutral.solids.pop()
            pb.removeBody(hidden_body, physicsClientId=neutral.client)
            neutral.dynamic_actors.clear()

        goal_xy = tuple(sim.goal_xy)
        last_obs_cap = None
        edit = CameraIntervention(cf_arm) if cf_arm in ("withheld", "sustained_withheld", "sham") else None

        for t in range(horizon):
            t0 = perf_counter()
            obs = sim.observe()

            # Check true visual visibility of hidden obstacle against obstacle-removed reference.
            # Once revealed on a non-counterfactual run, skip redundant background renders for speed!
            hidden_px = 0
            need_neutral = (neutral is not None) and (cf_arm is not None or not revealed)
            if need_neutral and obs["frame_valid"] and obs["capture_s"] != last_obs_cap:
                pos_r, quat_r = pb.getBasePositionAndOrientation(sim.rover, physicsClientId=sim.client)
                pb.resetBasePositionAndOrientation(neutral.rover, pos_r, quat_r, physicsClientId=neutral.client)
                # Mirror noise seed timing for identical background subtraction
                neutral.tick = sim.tick
                bg_rgb = neutral.render()
                image_s = sim.camera_image()
                ids = np.asarray(image_s[4]).reshape(96, 128)
                mask = (ids == sim.solids[-1]) & np.any(obs["rgb"] != bg_rgb, axis=-1)
                hidden_px = int(mask.sum())
                if hidden_px > 0 and first_reveal_tick is None:
                    first_reveal_tick = t

                last_obs_cap = obs["capture_s"]
                if edit is not None:
                    edit.capture_image(obs, mask, bg_rgb, t == first_reveal_tick)

            if edit is not None:
                obs = edit.deliver(obs)
            if first_reveal_tick is not None and cf_arm not in ("withheld", "sustained_withheld", "sham"):
                revealed = True
            elif first_reveal_tick is not None and cf_arm in ("withheld", "sham") and hidden_px > 0 and (cf_arm == "sham" or t > first_reveal_tick + 1):
                revealed = True

            irep = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            if irep.camera_healthy and cap is not None and cap != last_cap:
                vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                last_cap = cap
            s1 = sb1.update(obs)
            s2 = sb2.update(
                obs, delta_yaw_rad=irep.delta_yaw_rad,
                heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                res_motion_cols=vo.get("col_flow"), action_cmd=prev,
            )
            occ.update(obs, prev, s2, irep, compute_metrics=False)
            if map_probe is not None:
                occ = map_probe(t, occ, acts, sim.pose())
            ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if irep.camera_healthy else {
                "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0,
            }
            f24, lstate = extract_features_v3(obs, s1, s2, vo, ipm, lstate, 0.05)
            tk16 = tracker.step(obs, occ, irep, 0.05)

            roi_now = compute_goal_corridor_roi(occ, goal_xy, now=float(obs["time_s"]))
            if t == 0:
                u0 = float(roi_now["u_task_roi"])
            u1 = float(roi_now["u_task_roi"])

            if model_name in ("A_frozen_e2", "D_learned_existing"):
                buf = np.roll(buf, shift=-1, axis=0)
                buf[-1] = np.concatenate([
                    np.asarray(f24, dtype=np.float32),
                    np.asarray(vo.get("spatial_bio_13", np.zeros(13)), dtype=np.float32),
                    np.asarray(tk16, dtype=np.float32),
                ])

            trace = {} if record_replay else None
            if model_name == "Blind_Fixed_Right":
                act = blind_seq[t] if t < len(blind_seq) else "brake"
                reason = "blind_right"
            elif model_name == "A_frozen_e2":
                def _ms_e2(evaluated):
                    embs = models["ens_d"].encode_once(buf)
                    emb_cache["mean"] = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                    mv = _encode_seqs([tuple(sq) for _n, sq, _r in evaluated])
                    dec = models["ens_d"].decode_batch(embs, mv)
                    return {nm: {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])} for i, (nm, _s, _r) in enumerate(evaluated)}

                act, reason = planner_obj.step(
                    obs, occ, s2, irep, vo, prev_action=prev, ipm_out=ipm,
                    maneuver_scorer=_ms_e2, emb_provider=lambda: emb_cache["mean"], seq_encoder=_encode_seqs,
                    deadline_ms=deadline_ms, trace_out=trace,
                )
            else:
                learned_eval = None
                if model_name == "D_learned_existing":
                    def _eval_d(evaluated, o_m, r_m, v_m):
                        embs = models["ens_d"].encode_once(buf)
                        emb_m = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                        mv = _encode_seqs([tuple(sq) for _n, sq, _r in evaluated])
                        dec = models["ens_d"].decode_batch(embs, mv)
                        sc = np.zeros((len(evaluated), 6), dtype=np.float32)
                        for i, (_n, _s, res) in enumerate(evaluated):
                            sc[i] = [1.0 if res["safe"] else 0.0, res["progress_x_m"], res["terminal_y_m"], min(0.30, res["min_clearance_m"]), 1.0, 1.0 if r_m["forward_blocked"] else 0.0]
                        feats = models["rec_e"].build_features_batch(emb_m, mv, sc)
                        pr, du = models["rec_e"].predict_batch(feats)
                        return {
                            nm: {"p_risk": float(dec["r24_mean"][i]), "pred_prog": float(dec["prog_mean"][i]), "pred_gain": float(pr[i] * du[i]), "pred_util": float(pr[i] * du[i] * 0.5)}
                            for i, (nm, _s, _r) in enumerate(evaluated)
                        }
                    learned_eval = _eval_d
                elif model_name in ("E_learned_relational", "F_control_conventional", "F_control_random_enc"):
                    rmod: PortableRelationalModel = models[model_name]
                    def _eval_rel(evaluated, o_m, r_m, v_m):
                        s_v = extract_relational_state(obs, o_m, r_m, vo, ipm, tk16, irep)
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

                act, reason = planner_obj.step(
                    obs, occ, s2, irep, vo, goal_xy, prev_action=prev, ipm_out=ipm,
                    learned_evaluator=learned_eval, deadline_ms=deadline_ms, trace_out=trace,
                )

            latencies.append((perf_counter() - t0) * 1000.0)
            acts.append(act)
            if "abstain" in reason or act == "brake":
                abstain_ticks += 1
            if planner_obj is not None:
                if model_name == "A_frozen_e2" and planner_obj.last_gate and planner_obj.last_gate.selected_mode == "active_sensing":
                    view_shift_ticks += 1
                    if roi_now["forward_clear"]:
                        unnecessary_sensing_ticks += 1
                elif model_name != "A_frozen_e2" and planner_obj.last_decision and planner_obj.last_decision.selected_mode == "active_sensing":
                    view_shift_ticks += 1
                    if roi_now["forward_clear"]:
                        unnecessary_sensing_ticks += 1

            ev_step = sim.step(act)
            if sim.speed < 0.03:
                stall_ticks += 1
            prev = act

            if record_replay and t % 2 == 0:
                replay_frames.append(obs["rgb"].copy())
                replay_trace.append({
                    "tick": t, "action": act, "reason": reason,
                    "pose": [round(float(v), 4) for v in occ.pose],
                    "u_roi": round(float(u1), 4),
                    "bio13": [round(float(x), 4) for x in vo["spatial_bio_13"]],
                    "plan": planner_obj.base.plan_name if planner_obj is not None else "blind",
                })

            if sim.evaluator()["goal_reached"]:
                break

        ev = sim.evaluator()

    out = {
        "model": model_name,
        "family": spec["family"],
        "pair_id": spec["pair_id"],
        "variant": spec["variant"],
        "seed": seed,
        "cf_arm": cf_arm or "normal",
        "goal": bool(ev["goal_reached"]),
        "collisions": int(ev["body_contact_events"]),
        "along_goal_m": round(float(ev["along_goal_m"]), 4),
        "dist_to_goal_m": round(float(ev["dist_to_goal_m"]), 4),
        "ticks_used": len(acts),
        "observed_reveal": bool(revealed),
        "first_reveal_tick": first_reveal_tick,
        "delta_u_roi": round(float((u0 or 0.0) - u1), 4),
        "view_shift_frac": round(view_shift_ticks / max(len(acts), 1), 4),
        "unnecessary_sensing_frac": round(unnecessary_sensing_ticks / max(len(acts), 1), 4),
        "abstain_frac": round(abstain_ticks / max(len(acts), 1), 4),
        "stall_frac": round(stall_ticks / max(len(acts), 1), 4),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
        "mean_ms": round(float(np.mean(latencies)), 3) if latencies else 0.0,
        "max_ms": round(float(np.max(latencies)), 3) if latencies else 0.0,
        "missed_50ms": int(sum(1 for x in latencies if x > 50.0)),
        "actions": acts,
    }
    if record_replay:
        out["replay_frames"] = np.stack(replay_frames, axis=0) if replay_frames else np.zeros((0, 96, 128, 3), dtype=np.uint8)
        out["replay_trace"] = replay_trace
    return out


_EVAL_MODELS = None
def _init_eval_worker(out_dir_str: str):
    global _EVAL_MODELS
    _EVAL_MODELS = _load_models(Path(out_dir_str))


def _eval_job(job: Tuple[str, dict, Optional[float]]) -> dict:
    model_name, spec, dl = job
    return _run_episode(model_name, spec, _EVAL_MODELS, deadline_ms=dl)


def run_seeking_vs_use_counterfactuals(models: dict, specs: Sequence[dict]) -> dict:
    """Task 5: Separate Deliberate Seeking (C/E vs B) from Visual Evidence Use (actual vs withheld vs sham)."""
    arms = ("actual", "withheld", "sustained_withheld", "sham")
    # Run 6 stratified confirm_e3 episodes (2 per family, alternating left/right open)
    by_fam = {}
    for sp in specs:
        by_fam.setdefault(sp["family"], []).append(sp)
    sample = []
    for fam in FAMILIES:
        sample.extend(by_fam[fam][:2])

    rows = []
    for sp in sample:
        base_acts = None
        for arm in arms:
            r = _run_episode("E_learned_relational", sp, models, deadline_ms=float("inf"), cf_arm=arm)
            acts = r.pop("actions")
            if arm == "actual":
                base_acts = acts
                first_diff = None
            else:
                first_diff = next((i for i, (a, b) in enumerate(zip(acts, base_acts)) if a != b), None)
            r["first_changed_tick_vs_actual"] = first_diff
            rows.append(r)

    summary_by_arm = {}
    for arm in arms:
        sub = [r for r in rows if r["cf_arm"] == arm]
        summary_by_arm[arm] = {
            "episodes": len(sub),
            "goals": sum(1 for r in sub if r["goal"]),
            "collisions": sum(r["collisions"] for r in sub),
            "revealed": sum(1 for r in sub if r["observed_reveal"]),
            "action_diverged_vs_actual": sum(1 for r in sub if r["first_changed_tick_vs_actual"] is not None),
        }
    return {"sample_size": len(sample), "summary_by_arm": summary_by_arm, "rows": rows}


def run_serial_timing_and_fallback(models: dict, specs: Sequence[dict]) -> dict:
    """Task 6 Timing: >= 1,760 uncontended serial ticks + deadline=0.0ms fallback check."""
    sample = list(specs)
    serial_rows_e: List[dict] = []
    tot_ticks = 0
    idx = 0
    while tot_ticks < 1760:
        r = _run_episode("E_learned_relational", sample[idx % len(sample)], models)
        r.pop("actions", None)
        serial_rows_e.append(r)
        tot_ticks += int(r["ticks_used"])
        idx += 1
    fb_rows = [_run_episode("E_learned_relational", sp, models, deadline_ms=0.0) for sp in sample[:6]]
    return {
        "serial_episodes": len(serial_rows_e),
        "total_serial_ticks": tot_ticks,
        "model_e_worst_p95_ms": max(r["p95_ms"] for r in serial_rows_e),
        "model_e_max_ms": max(r["max_ms"] for r in serial_rows_e),
        "model_e_missed_50ms": sum(r["missed_50ms"] for r in serial_rows_e),
        "deadline_0ms_collisions": sum(r["collisions"] for r in fb_rows),
        "deadline_0ms_goals": sum(1 for r in fb_rows if r["goal"]),
    }


def save_visual_replays(models: dict, specs: Sequence[dict], out_dir: Path) -> List[dict]:
    """Task 7: Save synchronized live PyBullet visual RGB + beliefs + bio activity + actions."""
    rep_dir = out_dir / "replays"
    rep_dir.mkdir(parents=True, exist_ok=True)
    # Save representative success vs failure counterfactual pairs across all 3 families
    picks = []
    for fam in ("variable_baffle_gate", "alcove_junction", "moving_occluded_hazard"):
        sp = next(s for s in specs if s["family"] == fam)
        picks.append(sp)
    manifest = []
    for sp in picks:
        for arm in ("actual", "sustained_withheld"):
            res = _run_episode("E_learned_relational", sp, models, deadline_ms=float("inf"), record_replay=True, cf_arm=arm)
            frames = res.pop("replay_frames")
            trace = res.pop("replay_trace")
            res.pop("actions", None)
            tag = f"{sp['family']}_{sp['seed']}_{arm}"
            np.savez_compressed(rep_dir / f"{tag}_frames.npz", rgb=frames)
            (rep_dir / f"{tag}_trace.json").write_text(json.dumps({"summary": res, "trace": trace}, indent=2), encoding="utf-8")
            manifest.append({"tag": tag, "family": sp["family"], "goal": res["goal"], "collisions": res["collisions"], "frames": int(len(frames))})
    return manifest


def main() -> None:
    t0 = perf_counter()
    out_dir = ROOT / "runs" / "p712-phase-e3"
    manifests = build_e3_manifests()
    confirm_specs = manifests["confirm_e3"]

    # Verify zero seed leakage across splits & sealed final (871072..871095)
    tr_s = {s["seed"] for s in manifests["train_e3"]}
    va_s = {s["seed"] for s in manifests["val_e3"]}
    co_s = {s["seed"] for s in confirm_specs}
    fin_s = set(range(871072, 871096))
    assert tr_s.isdisjoint(co_s) and va_s.isdisjoint(co_s) and tr_s.isdisjoint(va_s) and co_s.isdisjoint(fin_s)

    raw_by_model: Dict[str, List[dict]] = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_eval_worker, initargs=(str(out_dir),)) as pool:
        for m in MODELS:
            jobs = [(m, sp, float("inf")) for sp in confirm_specs]
            rows = list(pool.map(_eval_job, jobs))
            for r in rows:
                r.pop("actions", None)
            raw_by_model[m] = rows

    models = _load_models(out_dir)
    ref_b = raw_by_model["B_geom_no_info"]
    ref_c = raw_by_model["C_explicit_voi"]
    ref_d = raw_by_model["D_learned_existing"]

    leaderboard = {}
    for m, rows in raw_by_model.items():
        n = len(rows)
        goals = sum(1 for r in rows if r["goal"])
        cols = sum(r["collisions"] for r in rows)
        mean_p, ci_lo, ci_hi = _pair_cluster_ci(rows, "goal")
        by_fam = {}
        for fam in FAMILIES:
            sub = [r for r in rows if r["family"] == fam]
            by_fam[fam] = {
                "goals": sum(1 for r in sub if r["goal"]),
                "episodes": len(sub),
                "collisions": sum(r["collisions"] for r in sub),
                "revealed": sum(1 for r in sub if r["observed_reveal"]),
            }
        leaderboard[m] = {
            "episodes": n,
            "goals": goals,
            "goal_rate": round(goals / n, 4),
            "pair_cluster_ci95": [ci_lo, ci_hi],
            "collisions": cols,
            "revealed": sum(1 for r in rows if r["observed_reveal"]),
            "mean_view_shift_frac": round(float(np.mean([r["view_shift_frac"] for r in rows])), 4),
            "mean_unnecessary_sensing": round(float(np.mean([r["unnecessary_sensing_frac"] for r in rows])), 4),
            "mean_abstain_frac": round(float(np.mean([r["abstain_frac"] for r in rows])), 4),
            "mean_stall_frac": round(float(np.mean([r["stall_frac"] for r in rows])), 4),
            "mean_delta_u_roi": round(float(np.mean([r["delta_u_roi"] for r in rows])), 4),
            "p95_ms": round(float(np.max([r["p95_ms"] for r in rows])), 3),
            "vs_B_geom": _paired_comparison(rows, ref_b),
            "vs_C_explicit_voi": _paired_comparison(rows, ref_c),
            "vs_D_existing_bio": _paired_comparison(rows, ref_d),
            "by_family": by_fam,
        }

    seeking_vs_use = run_seeking_vs_use_counterfactuals(models, confirm_specs)
    timing = run_serial_timing_and_fallback(models, confirm_specs)
    replays = save_visual_replays(models, confirm_specs, out_dir)

    report_json = {
        "elapsed_s": round(perf_counter() - t0, 2),
        "confirm_episodes": len(confirm_specs),
        "leaderboard": leaderboard,
        "seeking_vs_use": seeking_vs_use,
        "timing_and_fallback": timing,
        "visual_replays": replays,
        "raw_rows": raw_by_model,
    }
    (out_dir / "confirm_e3_eval.json").write_text(json.dumps(report_json, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in leaderboard.items()}, indent=2))
    print("Seeking vs Use:", json.dumps(seeking_vs_use["summary_by_arm"], indent=2))
    print("Timing:", json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
