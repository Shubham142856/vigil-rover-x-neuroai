"""Stage 0 Reproducibility & First-Divergence Diagnostic Audit.

Pinpoints the exact root cause of rare cross-run outcome sensitivity observed on:
  - Bio_Dir_Ablated_MLP :: va_alcove_ped__depart_clear__amber__mL (1 vs 2 contacts)
  - Bio_Dir_Ablated_MLP :: va_alcove_ped__approach_conflict__slate_blue__mL (43 vs 61 calls)
  - Conventional_MLP    :: va_alcove_ped__approach_conflict__slate_blue__mR (59 vs 62 calls)

Logs checkpoint hashes, per-tick observation/occupancy/neural/candidate/action traces,
and isolates: (a) worker-history / PyBullet multi-episode reuse vs fresh subprocess,
(b) PYTHONHASHSEED variation, and (c) BLAS/OpenMP thread variation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_bio_crossing_features import (
    ConvOpticalFlowEstimator,
    MotionHistoryBuffer,
    assemble_state_by_mode,
    extract_prefix_candidate_features,
    extract_shared_base_state,
)
from e4_bio_crossing_worlds import SEALED_SEEDS, build_bio_crossing_benchmark_splits, build_crossing_env
from e4_clean_rollout_collector import CONT_PREFIX_TICKS
from e4_controlled_cns_cycle import PortablePredictiveMLP, PredictiveCrossingExecutive, eval_arm_episode
from e4_g41_protocol import comparison_candidates
from ground_range_estimator import estimate_ground_contact_clearance
from p712_phase_e3_geometry import compute_goal_corridor_roi
from predictive_belief_interface import PredictiveTrackerConfig, SharedPredictiveBeliefEngine
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from spatial_belief_v2 import FactorizedSpatialBelief


def _arr_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def trace_episode_detailed(spec: dict, arm_name: str, ckpt_path: Path) -> dict:
    """Execute one episode with full tick-by-tick hashes across every subsystem boundary."""
    assert int(spec["seed"]) not in SEALED_SEEDS
    cfg_mode = "conventional_kalman" if arm_name == "Conventional_MLP" else "bio_motion_conditioned"
    eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode=cfg_mode, horizon_ticks=CONT_PREFIX_TICKS))
    eng.occ_map.evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    hist = MotionHistoryBuffer()
    conv_flow = ConvOpticalFlowEstimator()
    exec_ctl = PredictiveCrossingExecutive(arm_name=arm_name, ckpt_path=ckpt_path)

    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    horizon = int(spec["horizon"])
    prev = "brake"
    last_cap = None
    conv_13 = np.zeros(13, dtype=np.float32)

    ticks: List[dict] = []
    with build_crossing_env(spec) as sim:
        client_id = int(sim.client)
        for t in range(horizon):
            obs = sim.observe()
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
            eng_out = eng.step(obs, prev, bs, ir, dt=0.05)
            vo = eng_out["vis_out"]
            hist.update(
                cap_s=cap,
                camera_healthy=bool(ir.camera_healthy),
                bio_13=np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None,
                conv_13=conv_13 if last_cap is not None else None,
                gyro_z=float(ir.imu_gyro_z),
                speed=float(eng.occ_map.speed),
            )
            ipm = (
                estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0)
                if ir.camera_healthy
                else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
            )
            act, why, _ = exec_ctl.step(
                obs=obs,
                eng=eng,
                eng_out=eng_out,
                bs=bs,
                ir=ir,
                hist=hist,
                ipm=ipm,
                goal_xy=goal_xy,
                deadline_ms=float("inf"),
            )
            sim.step(act)
            ev = sim.evaluator()
            ticks.append({
                "t": t,
                "rgb_sha": _arr_hash(obs["rgb"]),
                "cap_s": None if cap is None else round(float(cap), 5),
                "wL": bool(obs["whisker_left"]),
                "wR": bool(obs["whisker_right"]),
                "imu_z": round(float(ir.imu_gyro_z), 7),
                "enc": round(float(obs["encoder_speed_m_s"]), 7),
                "occ_sha": _arr_hash(eng.occ_map.occupancy_probs),
                "tk16_sha": _arr_hash(eng_out["tk16"]),
                "act": act,
                "why": why,
                "x_m": round(float(ev["x_m"]), 7),
                "y_m": round(float(ev["y_m"]), 7),
                "yaw": round(float(ev["yaw_rad"]), 7),
                "contacts": int(ev["body_contact_events"]),
            })
            prev = act
            dist = float(np.hypot(goal_xy[0] - float(ev["x_m"]), goal_xy[1] - float(ev["y_m"])))
            if dist <= float(spec["goal_tol_m"]) and int(ev["body_contact_events"]) == 0:
                break
    return {
        "client_id": client_id,
        "contacts": int(ev["body_contact_events"]),
        "learned_calls": int(exec_ctl.learned_calls),
        "ticks": ticks,
    }


def _find_first_div(t_a: List[dict], t_b: List[dict]) -> Optional[dict]:
    for a, b in zip(t_a, t_b):
        diffs = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
        if diffs:
            return {"t": a["t"], "diffs": diffs}
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-subtrace", default=None)
    parser.add_argument("--preceding-arm", default=None)
    parser.add_argument("--preceding-n", type=int, default=0)
    parser.add_argument("--verify-others", action="store_true")
    parser.add_argument("--single-ep", nargs=2, default=None)
    args = parser.parse_args()

    splits = build_bio_crossing_benchmark_splits()
    ckpt_root = ROOT / "runs" / "controlled-cns-cycle-v1" / "ckpts"

    if args.single_ep is not None:
        arm_n, ep_n = args.single_ep
        sp_list = list(splits["val"]) + list(splits["test"])
        sp_m = [s for s in sp_list if s["name"] == ep_n][0]
        ck_m = ckpt_root / arm_n / "mlp_weights.npz"
        r_m = eval_arm_episode(sp_m, arm_n, ck_m)
        print(json.dumps({"c": r_m["contacts"], "lc": r_m["learned_calls"], "acts": r_m["actions"]}))
        return

    if args.verify_others:
        others = [
            ("Conventional_MLP", "va_alcove_ped__approach_conflict__slate_blue__mR"),
            ("Conventional_MLP", "va_alcove_ped__depart_flank__slate_blue__mL"),
            ("Bio_Dir_Ablated_MLP", "va_alcove_ped__approach_conflict__slate_blue__mL"),
            ("Bio_Full_MLP", "te_chicane_ped_cross__approach_conflict__charcoal__mL"),
            ("Bio_Dir_Ablated_MLP", "te_blind_bay_cross__depart_flank__gray__mL"),
        ]
        res_list = []
        for arm_n, ep_n in others:
            pair_out = []
            for hs in ("1", "42"):
                env = os.environ.copy()
                env["PYTHONHASHSEED"] = hs
                p = subprocess.run(
                    [sys.executable, __file__, "--single-ep", arm_n, ep_n],
                    env=env,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                pair_out.append(json.loads(p.stdout.strip().splitlines()[-1]))
            res_list.append({
                "arm": arm_n,
                "episode": ep_n,
                "exact_same_actions_contacts": pair_out[0] == pair_out[1],
                "s1": {"contacts": pair_out[0]["c"], "learned_calls": pair_out[0]["lc"]},
                "s42": {"contacts": pair_out[1]["c"], "learned_calls": pair_out[1]["lc"]},
            })
        print(json.dumps(res_list, indent=2))
        return

    target_name = "va_alcove_ped__depart_clear__amber__mL"
    spec = [s for s in splits["val"] if s["name"] == target_name][0]
    ck_dir = ckpt_root / "Bio_Dir_Ablated_MLP" / "mlp_weights.npz"

    if args.worker_subtrace is not None:
        # Optional warmup preceding episodes to reproduce worker reuse sequences
        warm_arm = args.preceding_arm
        if warm_arm and args.preceding_n > 0:
            warm_ck = None if warm_arm == "Planner_Only" else (ckpt_root / warm_arm / ("mlp_weights.npz" if "MLP" in warm_arm else "malecns_gains.npz"))
            for ws in splits["val"][: args.preceding_n]:
                eval_arm_episode(ws, warm_arm, ckpt_path=warm_ck)
        tr = trace_episode_detailed(spec, "Bio_Dir_Ablated_MLP", ck_dir)
        Path(args.worker_subtrace).write_text(json.dumps(tr), encoding="utf-8")
        print(json.dumps({"contacts": tr["contacts"], "learned_calls": tr["learned_calls"], "client_id": tr["client_id"]}))
        return

    out_dir = ROOT / "runs" / f"stage0-determinism-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Probe 1: Isolated fresh subprocess across varied PYTHONHASHSEED & BLAS threads
    probe_configs = [
        ("fresh_seed1_blasDefault", "1", None, None, 0),
        ("fresh_seed42_blasDefault", "42", None, None, 0),
        ("fresh_seed999_blas1", "999", "1", None, 0),
        ("after_PlannerOnly16_seed1", "1", "1", "Planner_Only", 16),
        ("after_BioFull18_seed1", "1", "1", "Bio_Full_MLP", 18),
        ("after_Conv18_seed1", "1", "1", "Conventional_MLP", 18),
        ("after_BioDir12_seed1", "1", "1", "Bio_Dir_Ablated_MLP", 12),
    ]

    traces: Dict[str, dict] = {}
    summary_rows: List[dict] = []
    for tag, hseed, blas_n, warm_arm, warm_n in probe_configs:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = hseed
        if blas_n is not None:
            env["OMP_NUM_THREADS"] = blas_n
            env["OPENBLAS_NUM_THREADS"] = blas_n
            env["MKL_NUM_THREADS"] = blas_n
        sub_json = out_dir / f"{tag}.json"
        cmd = [
            sys.executable,
            __file__,
            "--worker-subtrace",
            str(sub_json),
            "--preceding-n",
            str(warm_n),
        ]
        if warm_arm:
            cmd.extend(["--preceding-arm", warm_arm])
        subprocess.run(cmd, env=env, cwd=str(ROOT), check=True)
        tr = json.loads(sub_json.read_text(encoding="utf-8"))
        traces[tag] = tr
        summary_rows.append({
            "tag": tag,
            "contacts": tr["contacts"],
            "learned_calls": tr["learned_calls"],
            "client_id": tr["client_id"],
            "n_ticks": len(tr["ticks"]),
        })

    base_tag = probe_configs[0][0]
    first_divs = {}
    for tag, tr in traces.items():
        if tag == base_tag:
            continue
        fd = _find_first_div(traces[base_tag]["ticks"], tr["ticks"])
        first_divs[tag] = fd

    report = {
        "target_episode": target_name,
        "ckpt_sha256": hashlib.sha256(ck_dir.read_bytes()).hexdigest(),
        "runs": summary_rows,
        "first_divergences_vs_base": first_divs,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
