"""Gate 4 Clean Non-Sealed Rollout Experience Collector (P0-1 + P0_2b_LocalClear + Predictive Belief).

Reuses frozen scenario generation (`e4_bio_crossing_worlds`), T4/T5 & LK optical motion
(`e4_bio_crossing_features`), `ExperimentalP02OccupancyMap(P0_2b_LocalClear)`, and Phase D
`ProbabilisticDynamicTracker` via `SharedPredictiveBeliefEngine` without altering any frozen
baseline files or touching sealed seeds (871072..871095).

Produces matched 171-dim state & 18-dim space-time candidate features across four parallel
observation representations on identical PyBullet snapshots:
  - `Full_T4T5`            : 155 bio motion + 16 bio-conditioned Kalman tracker dims
  - `Dir_Ablated`          : directional visual channels & track vx/vy masked out (control)
  - `Conv_Motion`          : 155 Lucas-Kanade + 16 conventional Kalman tracker dims
  - Exact space-time R(a)  : 4-dim Eq. 5 trajectory intersection features (`bio` & `conv`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS
from e4_bio_crossing_features import (
    CAND_DIM,
    ConvOpticalFlowEstimator,
    MotionHistoryBuffer,
    STATE_DIM,
    apply_mode_state_mask,
    assemble_state_by_mode,
    extract_prefix_candidate_features,
    extract_shared_base_state,
)
from e4_bio_crossing_planner import BioCrossingPlanner
from e4_bio_crossing_worlds import (
    SEALED_SEEDS,
    build_bio_crossing_benchmark_splits,
    build_crossing_env,
    offline_eval_crossing_state,
)
from e4_experiment_p02_occupancy import P02_ARMS, _detect_flat_cam_pitch
from e4_g41_protocol import comparison_candidates
from ground_range_estimator import estimate_ground_contact_clearance
from p712_phase_d_belief import DYN_TRACK_DIM
from p712_phase_e3_geometry import compute_goal_corridor_roi
from predictive_belief_interface import PRED_CAND_DIM, PRED_STATE_DIM, PredictiveTrackerConfig, SharedPredictiveBeliefEngine
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from spatial_belief_v2 import FactorizedSpatialBelief


CONT_PREFIX_TICKS = 15   # 0.75 s candidate execution prefix
CONT_RESUME_TICKS = 15   # + 0.75 s forward resume = 1.50 s counterfactual outcome probe

CLEAN_CAND_NAMES = (
    "hold_brake",
    "g41_slow_20",
    "g41_forward_20",
    "g41_forward_80",
    "turn_left_4",
    "turn_right_4",
    "ext_bypass_left_8_f36_right8_f12",
    "ext_bypass_right_8_f36_left8_f12",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_predictive_dir_ablation(s_171: np.ndarray) -> np.ndarray:
    """Apply matched directional ablation to [N, 171]: zero visual direction + track signed velocity."""
    out = np.array(s_171, dtype=np.float32, copy=True)
    out[:, :STATE_DIM] = apply_mode_state_mask(out[:, :STATE_DIM], "Dir_Ablated")
    # Also mask signed (rel_vx, rel_vy) components [idx 3,4 and 10,11 inside tk16] so track direction does not leak T4/T5 ablation
    tk = out[:, STATE_DIM:]
    tk[:, 3] = 0.0
    tk[:, 4] = 0.0
    tk[:, 10] = 0.0
    tk[:, 11] = 0.0
    out[:, STATE_DIM:] = tk
    return out


def mirror_predictive_features(s_171: np.ndarray, c_18: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact left<->right mirror reflection for [N, 171] states & [N, 18] candidate matrices."""
    from malecns_interface import mirror_crossing_batch

    return mirror_crossing_batch(s_171, c_18)


def _rollout_counterfactual(
    sim,
    goal_xy: Tuple[float, float],
    exec_seq: Tuple[str, ...],
    prefix_ticks: int = CONT_PREFIX_TICKS,
    resume_ticks: int = CONT_RESUME_TICKS,
) -> Tuple[float, float, float]:
    """Execute verified [0..prefix_ticks] prefix + [forward]*resume_ticks in restored PyBullet state."""
    ev0 = sim.evaluator()
    base_contacts = int(ev0["body_contact_events"])
    d0 = math.hypot(goal_xy[0] - float(ev0["x_m"]), goal_xy[1] - float(ev0["y_m"]))

    pref = tuple(exec_seq[:prefix_ticks])
    if len(pref) < prefix_ticks:
        pad_act = "brake" if (pref and pref[0] == "brake") else "brake"
        pref = pref + (pad_act,) * (prefix_ticks - len(pref))
    probe = pref + ("forward",) * resume_ticks

    collided = False
    for act in probe:
        sim.step(act)
        ev_now = sim.evaluator()
        if int(ev_now["body_contact_events"]) > base_contacts:
            collided = True
            break

    ev_end = sim.evaluator()
    d_end = math.hypot(goal_xy[0] - float(ev_end["x_m"]), goal_xy[1] - float(ev_end["y_m"]))
    prog = float(d0 - d_end)
    risk = 1.0 if collided else 0.0
    brake_frac = float(sum(1 for a in pref if a == "brake")) / max(len(pref), 1)
    util = (-1.10 if collided else prog - 0.04 * brake_frac)
    return risk, prog, float(util)


def _select_candidates(yaw_rad: float, alpha_goal: float) -> List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]:
    wanted = set(CLEAN_CAND_NAMES)
    return [(nm, cmds, sc) for nm, cmds, sc in comparison_candidates("D", yaw_rad, alpha_goal) if nm in wanted]


def _collect_one_episode(args: Tuple[dict, int]) -> dict:
    spec, ep_idx = args
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError(f"Sealed seed {spec['seed']} forbidden during dataset collection")

    # Shared clean perception substrate: P0-1 + P0_2b_LocalClear across matched bio & conv engines
    eng_bio = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode="bio_motion_conditioned", horizon_ticks=CONT_PREFIX_TICKS))
    eng_conv = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode="conventional_kalman", horizon_ticks=CONT_PREFIX_TICKS))
    eng_bio.occ_map.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    eng_conv.occ_map.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

    conv_flow = ConvOpticalFlowEstimator()
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    hist = MotionHistoryBuffer()
    base_planner = BioCrossingPlanner(predictor=None, mode_name="Planner_Only", total_budget_ms=48.0)

    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    horizon = int(spec["horizon"])
    periodic_ticks = {10, 22, 36, 52, 70, 90, 112, 134}

    s_bio_rows: List[np.ndarray] = []
    s_abl_rows: List[np.ndarray] = []
    s_conv_rows: List[np.ndarray] = []
    c_bio_rows: List[np.ndarray] = []
    c_conv_rows: List[np.ndarray] = []
    y_rows: List[np.ndarray] = []
    meta_rows: List[dict] = []

    prev = "brake"
    last_cap = None
    conv_13 = np.zeros(13, dtype=np.float32)
    collected_ticks = 0
    last_sampled_tick = -99

    with build_crossing_env(spec) as sim:
        for t in range(min(horizon, 150)):
            obs = sim.observe()
            if not ORACLE_KEYS.isdisjoint(obs):
                raise AssertionError("Oracle leak in rollout obs")

            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh = bool(ir.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh:
                conv_13 = conv_flow.step(obs["rgb"], dt=0.10, gyro_z_rad_s=ir.imu_gyro_z, gyro_y_rad_s=0.0)
                last_cap = cap

            bs = sb2.update(
                obs,
                delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                action_cmd=prev,
            )
            out_bio = eng_bio.step(obs, prev, bs, ir, dt=0.05)
            out_conv = eng_conv.step(obs, prev, bs, ir, dt=0.05)

            vo = out_bio["vis_out"]
            hist.update(
                cap_s=cap,
                camera_healthy=bool(ir.camera_healthy),
                bio_13=np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None,
                conv_13=conv_13 if last_cap is not None else None,
                gyro_z=float(ir.imu_gyro_z),
                speed=float(eng_bio.occ_map.speed),
            )
            # P0-1 stabilized optical pitch = 0.0 for IPM
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0)
                if ir.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            ev_now = sim.evaluator()
            if int(ev_now["body_contact_events"]) > 0:
                break

            now_val = float(obs["time_s"])
            roi = compute_goal_corridor_roi(eng_bio.occ_map, goal_xy, now=now_val)
            gk = roi["gk"]
            cand_triples = _select_candidates(gk["yaw_r"], gk["alpha_goal"])
            eval_bio = eng_bio.occ_map.evaluate_batch([(nm, cmds[:CONT_PREFIX_TICKS]) for nm, cmds, _ in cand_triples], now=now_val)
            st4_bio = eng_bio.batch_predict_spacetime_risk(
                [(nm, cmds, r[2]) for (nm, cmds, _), r in zip(cand_triples, eval_bio)], now=now_val, horizon=CONT_PREFIX_TICKS
            )
            # Detect decision-critical crossing window when active dynamic track is within 1.1m or visual loom active
            dyn_crit = bool(np.min(st4_bio[:, 3]) < 1.10 or float(vo.get("residual_lplc2", 0.0)) >= 0.08)
            should_sample = (t in periodic_ticks) or (dyn_crit and (t - last_sampled_tick) >= 10)
            if should_sample and collected_ticks < 10:
                collected_ticks += 1
                last_sampled_tick = t

                c14_bio = extract_prefix_candidate_features(
                    [(nm, cmds, r[2]) for (nm, cmds, _), r in zip(cand_triples, eval_bio)],
                    eng_bio.occ_map,
                    roi,
                )
                c18_bio = np.concatenate([c14_bio, np.stack([st4_bio[:, 0], st4_bio[:, 1], st4_bio[:, 2], np.minimum(1.0, st4_bio[:, 3] / 2.0)], axis=1)], axis=1).astype(np.float32)

                eval_conv = eng_conv.occ_map.evaluate_batch([(nm, cmds[:CONT_PREFIX_TICKS]) for nm, cmds, _ in cand_triples], now=now_val)
                st4_conv = eng_conv.batch_predict_spacetime_risk(
                    [(nm, cmds, r[2]) for (nm, cmds, _), r in zip(cand_triples, eval_conv)], now=now_val, horizon=CONT_PREFIX_TICKS
                )
                c14_conv = extract_prefix_candidate_features(
                    [(nm, cmds, r[2]) for (nm, cmds, _), r in zip(cand_triples, eval_conv)],
                    eng_conv.occ_map,
                    roi,
                )
                c18_conv = np.concatenate([c14_conv, np.stack([st4_conv[:, 0], st4_conv[:, 1], st4_conv[:, 2], np.minimum(1.0, st4_conv[:, 3] / 2.0)], axis=1)], axis=1).astype(np.float32)

                shared = extract_shared_base_state(obs, eng_bio.occ_map, roi, vo, ipm, ir)
                s155 = assemble_state_by_mode(shared, hist, is_fresh_now=is_fresh)
                s171_bio = np.concatenate([s155["Full_T4T5"], out_bio["tk16"]]).astype(np.float32)
                s171_abl = apply_predictive_dir_ablation(s171_bio[None, :])[0]
                s171_conv = np.concatenate([s155["Conv_Motion"], out_conv["tk16"]]).astype(np.float32)

                snap = sim.snapshot_state()
                sid = pb.saveState(physicsClientId=sim.client)
                eval_truth = offline_eval_crossing_state(sim, spec)

                for idx, (nm, exec_sq, _sc) in enumerate(cand_triples):
                    pb.restoreState(stateId=sid, physicsClientId=sim.client)
                    sim.restore_state(snap)
                    rk, pg, ut = _rollout_counterfactual(sim, goal_xy, exec_sq)
                    s_bio_rows.append(s171_bio)
                    s_abl_rows.append(s171_abl)
                    s_conv_rows.append(s171_conv)
                    c_bio_rows.append(c18_bio[idx])
                    c_conv_rows.append(c18_conv[idx])
                    y_rows.append(np.array([rk, pg, ut], dtype=np.float32))
                    meta_rows.append({
                        "ep_idx": ep_idx,
                        "name": spec["name"],
                        "seed": int(spec["seed"]),
                        "layout_family": spec["layout_family"],
                        "pair_id": spec["pair_id"],
                        "regime": spec["regime"],
                        "tick": t,
                        "cand": nm,
                        "decision_critical": dyn_crit,
                        "corridor_occupied_eval": bool(eval_truth["corridor_occupied_eval"]),
                    })

                pb.restoreState(stateId=sid, physicsClientId=sim.client)
                sim.restore_state(snap)
                pb.removeState(sid, physicsClientId=sim.client)

            act, _ = base_planner.step(obs, eng_bio.occ_map, bs, ir, vo, goal_xy, prev_action=prev, ipm_out=ipm, deadline_ms=float("inf"))
            sim.step(act)
            prev = act
            if math.hypot(goal_xy[0] - float(sim.evaluator()["x_m"]), goal_xy[1] - float(sim.evaluator()["y_m"])) <= float(spec["goal_tol_m"]):
                break

    n = len(y_rows)
    if n == 0:
        return {
            "s_bio": np.zeros((0, PRED_STATE_DIM), dtype=np.float32),
            "s_abl": np.zeros((0, PRED_STATE_DIM), dtype=np.float32),
            "s_conv": np.zeros((0, PRED_STATE_DIM), dtype=np.float32),
            "c_bio": np.zeros((0, PRED_CAND_DIM), dtype=np.float32),
            "c_conv": np.zeros((0, PRED_CAND_DIM), dtype=np.float32),
            "y": np.zeros((0, 3), dtype=np.float32),
            "meta": [],
        }
    return {
        "s_bio": np.stack(s_bio_rows, axis=0),
        "s_abl": np.stack(s_abl_rows, axis=0),
        "s_conv": np.stack(s_conv_rows, axis=0),
        "c_bio": np.stack(c_bio_rows, axis=0),
        "c_conv": np.stack(c_conv_rows, axis=0),
        "y": np.stack(y_rows, axis=0),
        "meta": meta_rows,
    }


def collect_clean_dataset(out_dir: Optional[Path] = None, workers: int = 6, finalize_existing: bool = False) -> dict:
    """Collect verified clean non-sealed train & val predictive datasets."""
    if out_dir is None:
        out = (ROOT / "runs" / ("p02-clean-dataset-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))).resolve()
    else:
        p = Path(out_dir)
        out = (p if p.is_absolute() else (ROOT / p)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    splits = build_bio_crossing_benchmark_splits()

    tr_seeds = {int(s["seed"]) for s in splits["train"]}
    va_seeds = {int(s["seed"]) for s in splits["val"]}
    te_seeds = {int(s["seed"]) for s in splits["test"]}
    assert tr_seeds.isdisjoint(SEALED_SEEDS) and va_seeds.isdisjoint(SEALED_SEEDS)
    assert tr_seeds.isdisjoint(va_seeds) and tr_seeds.isdisjoint(te_seeds) and va_seeds.isdisjoint(te_seeds)

    def _run_split(specs: List[dict]) -> dict:
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
            chunks = list(ex.map(_collect_one_episode, [(s, i) for i, s in enumerate(specs)]))
        meta: List[dict] = []
        for ch in chunks:
            meta.extend(ch["meta"])
        return {
            "s_bio": np.concatenate([ch["s_bio"] for ch in chunks], axis=0),
            "s_abl": np.concatenate([ch["s_abl"] for ch in chunks], axis=0),
            "s_conv": np.concatenate([ch["s_conv"] for ch in chunks], axis=0),
            "c_bio": np.concatenate([ch["c_bio"] for ch in chunks], axis=0),
            "c_conv": np.concatenate([ch["c_conv"] for ch in chunks], axis=0),
            "y": np.concatenate([ch["y"] for ch in chunks], axis=0),
            "meta": meta,
        }

    npz_path = out / "bio_crossing_clean_dataset.npz"
    meta_path = out / "meta.json"
    if finalize_existing and npz_path.exists() and meta_path.exists():
        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as ds:
            tr = {
                "s_bio": ds["train_S_Full_T4T5"],
                "s_abl": ds["train_S_Dir_Ablated"],
                "s_conv": ds["train_S_Conv_Motion"],
                "c_bio": ds["train_C"],
                "c_conv": ds["train_C_conv"],
                "y": ds["train_Y"],
                "meta": meta_doc["train_meta"],
            }
            va = {
                "s_bio": ds["val_S_Full_T4T5"],
                "s_abl": ds["val_S_Dir_Ablated"],
                "s_conv": ds["val_S_Conv_Motion"],
                "c_bio": ds["val_C"],
                "c_conv": ds["val_C_conv"],
                "y": ds["val_Y"],
                "meta": meta_doc["val_meta"],
            }
    else:
        tr = _run_split(splits["train"])
        va = _run_split(splits["val"])
        np.savez_compressed(
            npz_path,
            train_S_Full_T4T5=tr["s_bio"],
            train_S_Dir_Ablated=tr["s_abl"],
            train_S_Conv_Motion=tr["s_conv"],
            train_C=tr["c_bio"],
            train_C_conv=tr["c_conv"],
            train_Y=tr["y"],
            val_S_Full_T4T5=va["s_bio"],
            val_S_Dir_Ablated=va["s_abl"],
            val_S_Conv_Motion=va["s_conv"],
            val_C=va["c_bio"],
            val_C_conv=va["c_conv"],
            val_Y=va["y"],
        )
        meta_path.write_text(json.dumps({"train_meta": tr["meta"], "val_meta": va["meta"]}, indent=2), encoding="utf-8")

    # Compute Gate 4 diagnostic separability checks (brake vs forward risk on dynamic ticks)
    tr_cands = np.array([m["cand"] for m in tr["meta"]])
    tr_dc = np.array([bool(m["decision_critical"]) for m in tr["meta"]])
    brake_r = float(np.mean(tr["y"][(tr_cands == "hold_brake") & tr_dc, 0])) if np.any((tr_cands == "hold_brake") & tr_dc) else None
    fwd_r = float(np.mean(tr["y"][(tr_cands == "g41_forward_80") & tr_dc, 0])) if np.any((tr_cands == "g41_forward_80") & tr_dc) else None

    summary = {
        "run_dir": out.relative_to(ROOT).as_posix(),
        "dataset_npz": npz_path.relative_to(ROOT).as_posix(),
        "state_dim": int(tr["s_bio"].shape[1]),
        "cand_dim": int(tr["c_bio"].shape[1]),
        "prefix_ticks": CONT_PREFIX_TICKS,
        "resume_ticks": CONT_RESUME_TICKS,
        "perception_substrate": "P0_1_flat_cam + P0_2b_LocalClear + PhaseD_ProbabilisticDynamicTracker",
        "train_rows": int(len(tr["y"])),
        "val_rows": int(len(va["y"])),
        "train_risk_rate": round(float(np.mean(tr["y"][:, 0])), 4),
        "val_risk_rate": round(float(np.mean(va["y"][:, 0])), 4),
        "train_decision_critical_frac": round(float(np.mean(tr_dc)), 4),
        "train_dyn_crit_hold_brake_risk": None if brake_r is None else round(brake_r, 4),
        "train_dyn_crit_forward80_risk": None if fwd_r is None else round(fwd_r, 4),
        "train_families": sorted({m["layout_family"] for m in tr["meta"]}),
        "val_families": sorted({m["layout_family"] for m in va["meta"]}),
        "sealed_seeds_excluded": True,
        "splits_disjoint": True,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "SHA256.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): _sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args()
    collect_clean_dataset(out_dir=args.out_dir, workers=args.workers, finalize_existing=args.finalize_existing)


if __name__ == "__main__":
    main()
