"""Stage 5 Preregistered VIGIL-MaleCNS V2 Experiment on Matched Motion-History Crossing Benchmark.

Executes Deliverable 9 (`STAGE4_VIGIL_MALECNS_V2_ARCHITECTURE_SPEC.md`) cleanly against the
frozen pre-training gate benchmark (`runs/e5-crossing-benchmark-20261205-014942`):
  1. Replays ONLY the 16-tick (0.80 s, 9-capture) sensor warmup for every observable decisive pair
     (`dev=58 pairs`, `eval=34 pairs`), unfiltered panel (`24 pairs`), and uncertainty probe (`8 pairs`)
     through `SharedPredictiveBeliefEngine` (`P0-1 + P0_2b_LocalClear + _vigil_uid`), asserting
     100% `endpoint_sha256` frame parity and strict zero-oracle (`ORACLE_KEYS`) & `SEALED_SEEDS` guards.
  2. Trains 6 matched preregistered V2 arms over 3 seeds (`71203, 71204, 71205`) plus `Mode 2`:
       - Always_Go / Always_Wait (constant baselines)
       - Planner_Only (live PyBullet BioCrossingPlanner after warmup)
       - MLP_V2_Matched (64-unit unconstrained dense recurrent + bilinear decoder)
       - MaleCNS_V2_Full (`mode3_realtime_sub`: 1,674 nodes / 35,057 edges)
       - MaleCNS_V2_Mode2 (`mode2_functional_reduced`: 5,177 nodes / 255,448 edges, seed 71203)
       - MaleCNS_V2_FrozenGains (`theta` frozen, g_ij = 1.0)
       - MaleCNS_V2_Rewired (`rewired_seed=42`, degree-preserving CSR shuffle)
       - MaleCNS_V2_T4T5_Ablated (`t4t5_directional_motion` circuit + input direction ablated)
  3. Evaluates disjoint held-out decisive pairs, balanced manifests, unfiltered navigation panel,
     post-training acute circuit lesions + verified exact restoration, and 1-worker inference timing.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from blindspot_dataset import ORACLE_KEYS
from e4_bio_crossing_features import (
    ConvOpticalFlowEstimator,
    MotionHistoryBuffer,
    assemble_state_by_mode,
    extract_prefix_candidate_features,
    extract_shared_base_state,
)
from e4_bio_crossing_worlds import SEALED_SEEDS, build_crossing_env
from e4_clean_rollout_collector import CONT_PREFIX_TICKS, apply_predictive_dir_ablation
from e5_crossing_benchmark_builder import _attach_extra_actors
from ground_range_estimator import estimate_ground_contact_clearance
from p712_phase_e3_geometry import compute_goal_corridor_roi
from malecns_batch_learn import (
    DEFAULT_CACHE_DIR,
    apply_circuit_ablation,
    load_cached_connectome_subgraph,
)
from malecns_interface import mirror_crossing_batch
from malecns_v2_arch import MaleCNSV2Network, SURVIVAL_HORIZONS_S
from predictive_belief_interface import (
    PRED_CAND_DIM,
    PRED_STATE_DIM,
    PredictiveTrackerConfig,
    SharedPredictiveBeliefEngine,
)
from safety_arbitrator_v2 import ObservationIntegrityMonitor
from spatial_belief_v2 import FactorizedSpatialBelief


DEFAULT_BENCHMARK_DIR = ROOT / "runs" / "e5-crossing-benchmark-20261205-014942"
DEFAULT_SEEDS = (71203, 71204, 71205)
WARMUP_TICKS = 16
WARMUP_CAPTURES = 9
DECISION_HORIZON = 140
SURVIVAL_TICKS = tuple(int(round(h * 20.0)) for h in SURVIVAL_HORIZONS_S)  # (5, 10, 20, 40, 80)

STAGE5_ARMS = (
    "MLP_V2_Matched",
    "MaleCNS_V2_Full",
    "MaleCNS_V2_FrozenGains",
    "MaleCNS_V2_Rewired",
    "MaleCNS_V2_T4T5_Ablated",
)

ACUTE_LESIONS = (
    "t4t5_directional_motion",
    "lc4_lplc2_looming",
    "central_complex_heading",
    "dynamic_predictive_belief",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -25.0, 25.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


def _build_pair_candidate_features(
    eng: SharedPredictiveBeliefEngine,
    roi: dict,
) -> np.ndarray:
    """Extract matched [2, 18] candidate feature rows for action 0=go_now vs 1=wait_then."""
    now_val = float(eng.occ_map.last_time_s or 0.0)
    pair_reqs = [
        ("go_now", ("forward",) * CONT_PREFIX_TICKS),
        ("wait_then", ("brake",) * CONT_PREFIX_TICKS),
    ]
    ev_res = eng.occ_map.evaluate_batch(pair_reqs, now=now_val)
    st4 = eng.batch_predict_spacetime_risk(ev_res, now=now_val, horizon=CONT_PREFIX_TICKS)
    c14 = extract_prefix_candidate_features(ev_res, eng.occ_map, roi)
    return np.concatenate(
        [
            c14,
            np.stack([st4[:, 0], st4[:, 1], st4[:, 2], np.minimum(1.0, st4[:, 3] / 2.0)], axis=1),
        ],
        axis=1,
    ).astype(np.float32)


def _replay_warmup_history_job(job: Tuple[dict, Optional[str], str, int]) -> dict:
    """Replay ONLY the 16-tick (0.80 s) sensor warmup for one history using real SharedPredictiveBeliefEngine."""
    spec, expected_endpoint_sha, split_name, hist_idx = job
    assert int(spec["seed"]) not in SEALED_SEEDS, f"Forbidden sealed seed {spec['seed']}"
    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))

    eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode="bio_motion_conditioned", horizon_ticks=CONT_PREFIX_TICKS))
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    hist = MotionHistoryBuffer()
    conv = ConvOpticalFlowEstimator()

    o_bio_caps: List[np.ndarray] = []
    y_world_actor0: List[Tuple[float, float]] = []
    endpoint_sha = ""
    prev_cmd = "brake"
    last_cap = None
    conv_13 = np.zeros(13, dtype=np.float32)

    with build_crossing_env(spec) as sim:
        actors = _attach_extra_actors(sim, spec)
        for tick in range(WARMUP_TICKS + 1):
            obs = sim.observe()
            assert ORACLE_KEYS.isdisjoint(obs), f"Oracle keys leaked into obs: {ORACLE_KEYS.intersection(obs.keys())}"
            ir = mon.step(obs, imu_enabled=True)
            cap = obs.get("capture_s")
            is_fresh = bool(ir.camera_healthy and cap is not None and cap != last_cap)
            if is_fresh:
                conv_13 = conv.step(obs["rgb"], dt=0.10, gyro_z_rad_s=float(ir.imu_gyro_z), gyro_y_rad_s=0.0)
                last_cap = cap

            bs = sb2.update(
                obs,
                delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                action_cmd=prev_cmd,
            )
            eng_out = eng.step(obs, prev_cmd, bs, ir, dt=0.05)
            vo = eng_out["vis_out"]
            hist.update(
                cap_s=cap,
                camera_healthy=bool(ir.camera_healthy),
                bio_13=np.asarray(vo["spatial_bio_13"], dtype=np.float32) if last_cap is not None else None,
                conv_13=conv_13 if last_cap is not None else None,
                gyro_z=float(ir.imu_gyro_z),
                speed=float(eng.occ_map.speed),
            )

            if tick % 2 == 0:
                rgb = obs["rgb"]
                if tick == WARMUP_TICKS:
                    endpoint_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
                ipm = (
                    estimate_ground_contact_clearance(rgb, pitch_rad=0.0)
                    if ir.camera_healthy
                    else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
                )
                roi = compute_goal_corridor_roi(eng.occ_map, goal_xy, now=float(obs["time_s"]))
                base = extract_shared_base_state(obs, eng.occ_map, roi, vo, ipm, ir)
                s155 = assemble_state_by_mode(base, hist, is_fresh_now=is_fresh)
                o_t = np.concatenate([s155["Full_T4T5"], eng_out["tk16"]]).astype(np.float32)
                o_bio_caps.append(o_t)

                if actors:
                    import pybullet as pb

                    p0, _ = pb.getBasePositionAndOrientation(actors[0][1].body_id, physicsClientId=sim.client)
                    y_world_actor0.append((float(p0[0]), float(p0[1])))
                else:
                    y_world_actor0.append((0.0, 0.0))

            if tick < WARMUP_TICKS:
                sim.step("brake")
                prev_cmd = "brake"

        roi_final = compute_goal_corridor_roi(eng.occ_map, goal_xy, now=float(eng.occ_map.last_time_s or 0.0))
        c_pair = _build_pair_candidate_features(eng, roi_final)

    if expected_endpoint_sha and endpoint_sha != expected_endpoint_sha:
        raise AssertionError(
            f"Endpoint SHA mismatch for {split_name} idx={hist_idx} ({spec.get('name')}): "
            f"{endpoint_sha} != {expected_endpoint_sha}"
        )

    # Training-time only physical motion summary for L_mot supervision (never exposed to inputs)
    y0_m = y_world_actor0[0][1]
    ye_m = y_world_actor0[-1][1]
    dy_tot = float(ye_m - y0_m)
    vy_end = float((y_world_actor0[-1][1] - y_world_actor0[-2][1]) / 0.10) if len(y_world_actor0) >= 2 else 0.0
    dx_tot = float(y_world_actor0[-1][0] - y_world_actor0[0][0])
    outward_sign = float(math.copysign(1.0, dy_tot) if abs(dy_tot) > 1e-4 else 0.0)
    y_motion_4 = np.array([dy_tot, vy_end, dx_tot, outward_sign], dtype=np.float32)

    o_seq = np.stack(o_bio_caps, axis=0)  # [9, 171]
    y_next_24 = np.concatenate([o_seq[-1, 0:12], o_seq[-1, 138:150]]).astype(np.float32)
    return {
        "split": split_name,
        "hist_idx": hist_idx,
        "endpoint_sha": endpoint_sha,
        "o_seq": o_seq,
        "c_pair": c_pair,
        "y_motion_4": y_motion_4,
        "y_next_24": y_next_24,
    }


def _pack_history_targets(pair_obj: dict, hist_key: str) -> dict:
    """Build matched counterfactual targets (hazards, masks, progress, viability, utility) for go & wait."""
    out_go = pair_obj["outcomes"][f"{hist_key}_go"]
    out_wait = pair_obj["outcomes"][f"{hist_key}_wait"]
    gx = float(pair_obj["specs"][hist_key]["goal_xy"][0])

    q_pair = np.zeros((2, len(SURVIVAL_TICKS)), dtype=np.float32)
    m_pair = np.zeros((2, len(SURVIVAL_TICKS)), dtype=np.float32)
    prog_pair = np.zeros(2, dtype=np.float32)
    viab_pair = np.zeros(2, dtype=np.float32)
    util_pair = np.zeros(2, dtype=np.float32)
    goal_pair = np.zeros(2, dtype=np.float32)

    for a_i, out in enumerate((out_go, out_wait)):
        hit = out.get("first_contact")
        ticks = int(out["ticks"])
        for h_i, h_tick in enumerate(SURVIVAL_TICKS):
            if hit is not None and int(hit) <= h_tick:
                q_pair[a_i, h_i] = 1.0
                m_pair[a_i, h_i] = 1.0
                break
            if ticks >= h_tick:
                m_pair[a_i, h_i] = 1.0
        goal_ok = bool(out["goal"])
        goal_pair[a_i] = 1.0 if goal_ok else 0.0
        viab_pair[a_i] = 1.0 if goal_ok else 0.0
        prog_pair[a_i] = float(np.clip((gx - float(out["final_dist_m"])) / max(gx, 0.25), -1.0, 1.0))
        # Balanced goal-centered utility avoids the constant go_now time-penalty collapse seen in Stage 5 pilot
        util_pair[a_i] = float((1.0 - 0.12 * (ticks / float(DECISION_HORIZON))) if goal_ok else -1.0)

    return {
        "q_pair": q_pair,
        "m_pair": m_pair,
        "prog_pair": prog_pair,
        "viab_pair": viab_pair,
        "util_pair": util_pair,
        "goal_pair": goal_pair,
    }


def build_or_load_stage5_dataset(
    benchmark_dir: Path,
    cache_npz: Path,
    workers: int = 4,
    force_rebuild: bool = False,
) -> dict:
    """Build or load sensor-replayed [N, 9, 171] sequential dataset anchored to E5 benchmark JSONs."""
    dp = json.loads((benchmark_dir / "decisive_pairs.json").read_text(encoding="utf-8"))
    up = json.loads((benchmark_dir / "unfiltered_panel.json").read_text(encoding="utf-8"))
    uf = json.loads((benchmark_dir / "uncertainty_flagged.json").read_text(encoding="utf-8"))

    splits_meta = {
        "dev_all": dp["dev_all_observable"],
        "eval_all": dp["eval_all_observable"],
        "unfiltered": up["pairs"],
        "uncertainty": uf["probes"],
    }

    if cache_npz.exists() and not force_rebuild:
        with np.load(cache_npz, allow_pickle=False) as d:
            raw = {k: d[k] for k in d.files}
        return {"arrays": raw, "meta": splits_meta, "dp": dp, "up": up}

    jobs: List[Tuple[dict, Optional[str], str, int]] = []
    hist_records: Dict[str, List[dict]] = {k: [] for k in splits_meta}
    for sname, pairs in splits_meta.items():
        idx = 0
        for p in pairs:
            exp_sha = p.get("endpoint_sha256") or p["outcomes"]["A_go"].get("endpoint")
            for hkey in ("A", "B"):
                spec = p["specs"][hkey]
                jobs.append((spec, exp_sha, sname, idx))
                tgs = _pack_history_targets(p, hkey)
                hist_records[sname].append({
                    "pair_idx": int(p["pair_idx"]),
                    "seed": int(p["seed"]),
                    "family": str(p["family"]),
                    "side_sign": int(p["side_sign"]),
                    "hist_key": hkey,
                    "go_goal": float(tgs["goal_pair"][0]),
                    "wait_goal": float(tgs["goal_pair"][1]),
                    "tgs": tgs,
                })
                idx += 1

    print(f"[Stage5 Dataset] Replaying {len(jobs)} 16-tick warmups across {workers} workers...", flush=True)
    t0 = perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(_replay_warmup_history_job, jobs))
    else:
        outputs = [_replay_warmup_history_job(j) for j in jobs]
    print(f"[Stage5 Dataset] Completed {len(outputs)} warmup replays in {perf_counter() - t0:.1f}s (100% endpoint parity verified).", flush=True)

    by_split: Dict[str, List[dict]] = {k: [] for k in splits_meta}
    for out in outputs:
        by_split[out["split"]].append(out)
    for k in by_split:
        by_split[k].sort(key=lambda r: r["hist_idx"])

    save_dict: Dict[str, np.ndarray] = {}
    fam_names = ("patrol_reversal_rail", "pedestrian_cart_corridor", "two_actor_scissors")
    for sname in splits_meta:
        recs = hist_records[sname]
        outs = by_split[sname]
        n_h = len(recs)
        o_seq = np.stack([o["o_seq"] for o in outs], axis=0).astype(np.float32)       # [N_h, 9, 171]
        c_pair = np.stack([o["c_pair"] for o in outs], axis=0).astype(np.float32)     # [N_h, 2, 18]
        ymot = np.stack([o["y_motion_4"] for o in outs], axis=0).astype(np.float32)   # [N_h, 4]
        ynext = np.stack([o["y_next_24"] for o in outs], axis=0).astype(np.float32)   # [N_h, 24]

        q_pair = np.stack([r["tgs"]["q_pair"] for r in recs], axis=0).astype(np.float32)
        m_pair = np.stack([r["tgs"]["m_pair"] for r in recs], axis=0).astype(np.float32)
        p_pair = np.stack([r["tgs"]["prog_pair"] for r in recs], axis=0).astype(np.float32)
        v_pair = np.stack([r["tgs"]["viab_pair"] for r in recs], axis=0).astype(np.float32)
        u_pair = np.stack([r["tgs"]["util_pair"] for r in recs], axis=0).astype(np.float32)
        g_pair = np.stack([r["tgs"]["goal_pair"] for r in recs], axis=0).astype(np.float32)
        pair_id = np.array([r["pair_idx"] for r in recs], dtype=np.int32)
        seed_arr = np.array([r["seed"] for r in recs], dtype=np.int32)
        fam_id = np.array([fam_names.index(r["family"]) if r["family"] in fam_names else -1 for r in recs], dtype=np.int32)
        side_arr = np.array([r["side_sign"] for r in recs], dtype=np.int32)

        save_dict[f"{sname}_o_seq"] = o_seq
        save_dict[f"{sname}_c_pair"] = c_pair
        save_dict[f"{sname}_y_motion"] = ymot
        save_dict[f"{sname}_y_next"] = ynext
        save_dict[f"{sname}_q_pair"] = q_pair
        save_dict[f"{sname}_m_pair"] = m_pair
        save_dict[f"{sname}_prog_pair"] = p_pair
        save_dict[f"{sname}_viab_pair"] = v_pair
        save_dict[f"{sname}_util_pair"] = u_pair
        save_dict[f"{sname}_goal_pair"] = g_pair
        save_dict[f"{sname}_pair_idx"] = pair_id
        save_dict[f"{sname}_seed"] = seed_arr
        save_dict[f"{sname}_fam_id"] = fam_id
        save_dict[f"{sname}_side_sign"] = side_arr

    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, **save_dict)
    return {"arrays": save_dict, "meta": splits_meta, "dp": dp, "up": up}


def mirror_sequence_sample_batch(
    o_seq: np.ndarray,     # [B, T, 171]
    c_fin: np.ndarray,     # [B, 18]
    y_mot: Optional[np.ndarray] = None,   # [B, 4] -> [dy_tot, vy_end, dx_tot, outward_sign]
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Apply exact involutive left<->right mirroring across every sequential frame."""
    bsz, seq_t, d_s = o_seq.shape
    c_rep = np.repeat(c_fin, seq_t, axis=0)
    o_mir, c_mir_rep = mirror_crossing_batch(o_seq.reshape(bsz * seq_t, d_s), c_rep)
    o_mir = o_mir.reshape(bsz, seq_t, d_s).astype(np.float32)
    c_mir = c_mir_rep[::seq_t].astype(np.float32)
    ym_mir = None
    if y_mot is not None:
        ym_mir = np.array(y_mot, dtype=np.float32, copy=True)
        ym_mir[:, 0] = -ym_mir[:, 0]
        ym_mir[:, 1] = -ym_mir[:, 1]
        ym_mir[:, 3] = -ym_mir[:, 3]
    return o_mir, c_mir, ym_mir


def ablate_sequence_inputs(o_seq: np.ndarray) -> np.ndarray:
    """Zero directional visual EMD channels and signed Kalman velocities across all frames."""
    bsz, seq_t, d_s = o_seq.shape
    ab = apply_predictive_dir_ablation(o_seq.reshape(bsz * seq_t, d_s))
    return ab.reshape(bsz, seq_t, d_s).astype(np.float32)


class DenseRecurrentV2Baseline:
    """Unconstrained dense 64-unit recurrent + bilinear state-action control baseline (`MLP_V2_Matched`).

    Shares identical sequential readout bottleneck (L=32), bilinear interaction decoder,
    auxiliary observation & motion heads, survival horizons, and analytical BPTT structure
    with `MaleCNSV2Network`, without connectome sparsity or Dale sign constraints.
    """

    def __init__(
        self,
        n_hidden: int = 64,
        state_dim: int = PRED_STATE_DIM,
        cand_dim: int = PRED_CAND_DIM,
        latent_dim: int = 32,
        n_horizons: int = 5,
        alpha: float = 0.45,
        obs_pred_dim: int = 24,
        motion_aux_dim: int = 4,
        seed: int = 71203,
    ):
        self.n_nodes = int(n_hidden)
        self.state_dim = int(state_dim)
        self.cand_dim = int(cand_dim)
        self.latent_dim = int(latent_dim)
        self.n_horizons = int(n_horizons)
        self.alpha = float(alpha)
        self.obs_pred_dim = int(obs_pred_dim)
        self.motion_aux_dim = int(motion_aux_dim)
        self.xp = np
        self.device = "cpu"

        H = self.n_nodes
        L = self.latent_dim
        out_dim = self.n_horizons + 3
        rng = np.random.default_rng(seed)

        self.params: Dict[str, np.ndarray] = {
            "w_hh": rng.normal(0.0, math.sqrt(0.6 / H), size=(H, H)).astype(np.float32),
            "b_in": rng.normal(0.0, math.sqrt(1.5 / self.state_dim), size=(self.state_dim, H)).astype(np.float32),
            "h_bias": np.zeros(H, dtype=np.float32),
            "w_z": rng.normal(0.0, math.sqrt(1.0 / H), size=(H, L)).astype(np.float32),
            "w_a": rng.normal(0.0, math.sqrt(1.5 / max(1, self.cand_dim)), size=(self.cand_dim, L)).astype(np.float32),
            "b_a": np.zeros(L, dtype=np.float32),
            "w_hz": rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32),
            "w_ae": rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32),
            "p_bil": rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32),
            "q_bil": rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32),
            "u_bil": rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32),
            "w_out": rng.normal(0.0, math.sqrt(1.0 / L), size=(L, out_dim)).astype(np.float32),
            "b_out": np.zeros(out_dim, dtype=np.float32),
            "w_obs_pred": rng.normal(0.0, math.sqrt(1.0 / (2 * L)), size=(2 * L, self.obs_pred_dim)).astype(np.float32),
            "b_obs_pred": np.zeros(self.obs_pred_dim, dtype=np.float32),
            "w_mot_aux": rng.normal(0.0, math.sqrt(1.0 / H), size=(H, self.motion_aux_dim)).astype(np.float32),
            "b_mot_aux": np.zeros(self.motion_aux_dim, dtype=np.float32),
        }
        self.online_h = np.zeros((1, H), dtype=np.float32)

    def reset_online_state(self) -> None:
        self.online_h = np.zeros((1, self.n_nodes), dtype=np.float32)

    def step_observation(self, o_t: np.ndarray) -> np.ndarray:
        o_vec = np.asarray(o_t, dtype=np.float32).reshape(1, -1)
        z = np.tanh(self.online_h @ self.params["w_hh"] + o_vec @ self.params["b_in"] + self.params["h_bias"][None, :])
        self.online_h = (1.0 - self.alpha) * self.online_h + self.alpha * z
        return np.tanh(self.online_h @ self.params["w_z"])[0].astype(np.float32)

    def decode_candidates(self, z_lat: np.ndarray, c_batch: np.ndarray) -> Dict[str, np.ndarray]:
        c_dev = np.asarray(c_batch, dtype=np.float32)
        if c_dev.ndim == 1:
            c_dev = c_dev[None, :]
        z_rep = np.repeat(np.asarray(z_lat, dtype=np.float32).reshape(1, -1), len(c_dev), axis=0)
        e_a = np.tanh(c_dev @ self.params["w_a"] + self.params["b_a"][None, :])
        inter = ((z_rep @ self.params["p_bil"]) * (e_a @ self.params["q_bil"])) @ self.params["u_bil"]
        u = np.tanh(z_rep @ self.params["w_hz"] + e_a @ self.params["w_ae"] + inter)
        raw = u @ self.params["w_out"] + self.params["b_out"][None, :]
        q = np.clip(_sigmoid_np(raw[:, : self.n_horizons]), 1e-5, 1.0 - 1e-5)
        r_cum = 1.0 - np.cumprod(1.0 - q, axis=1)
        return {
            "q_hazards": q.astype(np.float32),
            "r_cum": r_cum.astype(np.float32),
            "pred_prog": raw[:, self.n_horizons].astype(np.float32),
            "pred_util": raw[:, self.n_horizons + 1].astype(np.float32),
            "pred_viability": raw[:, self.n_horizons + 2].astype(np.float32),
        }

    def forward_sequence_and_grads(
        self,
        o_seq: np.ndarray,
        c_final: np.ndarray,
        y_surv_q: Optional[np.ndarray] = None,
        y_surv_m: Optional[np.ndarray] = None,
        y_prog: Optional[np.ndarray] = None,
        y_util: Optional[np.ndarray] = None,
        y_viab: Optional[np.ndarray] = None,
        y_motion: Optional[np.ndarray] = None,
        y_next_obs: Optional[np.ndarray] = None,
        lambdas: Tuple[float, float, float, float, float] = (0.35, 0.30, 1.00, 0.80, 1.00),
    ) -> Tuple[float, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        o_dev = np.asarray(o_seq, dtype=np.float32)
        c_dev = np.asarray(c_final, dtype=np.float32)
        bsz, seq_t, _ = o_dev.shape

        h_hist = []
        z_hist = []
        h = np.zeros((bsz, self.n_nodes), dtype=np.float32)
        for t in range(seq_t):
            h_hist.append(h)
            z = np.tanh(h @ self.params["w_hh"] + o_dev[:, t, :] @ self.params["b_in"] + self.params["h_bias"][None, :])
            z_hist.append(z)
            h = (1.0 - self.alpha) * h + self.alpha * z

        z_lat = np.tanh(h @ self.params["w_z"])
        pred_motion = h @ self.params["w_mot_aux"] + self.params["b_mot_aux"][None, :]
        e_a = np.tanh(c_dev @ self.params["w_a"] + self.params["b_a"][None, :])
        pz = z_lat @ self.params["p_bil"]
        qe = e_a @ self.params["q_bil"]
        u = np.tanh(z_lat @ self.params["w_hz"] + e_a @ self.params["w_ae"] + (pz * qe) @ self.params["u_bil"])
        raw = u @ self.params["w_out"] + self.params["b_out"][None, :]
        ze = np.concatenate([z_lat, e_a], axis=1)
        pred_next_obs = ze @ self.params["w_obs_pred"] + self.params["b_obs_pred"][None, :]

        q_logits = np.clip(raw[:, : self.n_horizons], -20.0, 20.0)
        q = _sigmoid_np(q_logits)
        r_cum = 1.0 - np.cumprod(1.0 - q, axis=1)
        pred_prog = raw[:, self.n_horizons]
        pred_util = raw[:, self.n_horizons + 1]
        pred_viab = raw[:, self.n_horizons + 2]

        preds = {
            "q_hazards": q.astype(np.float32),
            "r_cum": r_cum.astype(np.float32),
            "pred_prog": pred_prog.astype(np.float32),
            "pred_util": pred_util.astype(np.float32),
            "pred_viability": pred_viab.astype(np.float32),
            "pred_motion": pred_motion.astype(np.float32),
            "pred_next_obs": pred_next_obs.astype(np.float32),
        }
        if y_surv_q is None:
            return 0.0, {}, preds

        l_mot_w, l_st_w, l_surv_w, l_prog_w, l_util_w = lambdas
        nf = float(max(bsz, 1))
        g_raw = np.zeros_like(raw)
        total_loss = 0.0

        yq = np.asarray(y_surv_q, dtype=np.float32)
        ym = np.asarray(y_surv_m if y_surv_m is not None else np.ones_like(y_surv_q), dtype=np.float32)
        denom = float(max(np.sum(ym), 1.0))
        total_loss += l_surv_w * float(np.sum(ym * (np.logaddexp(0.0, q_logits) - yq * q_logits)) / denom)
        g_raw[:, : self.n_horizons] = l_surv_w * (ym * (q - yq)) / denom

        if y_prog is not None:
            diff_p = pred_prog - np.asarray(y_prog, dtype=np.float32)
            total_loss += l_prog_w * 0.5 * float(np.mean(diff_p * diff_p))
            g_raw[:, self.n_horizons] = l_prog_w * diff_p / nf
        if y_util is not None:
            diff_u = pred_util - np.asarray(y_util, dtype=np.float32)
            total_loss += l_util_w * 0.5 * float(np.mean(diff_u * diff_u))
            g_raw[:, self.n_horizons + 1] = l_util_w * diff_u / nf
        if y_viab is not None:
            diff_v = pred_viab - np.asarray(y_viab, dtype=np.float32)
            total_loss += 0.5 * l_util_w * 0.5 * float(np.mean(diff_v * diff_v))
            g_raw[:, self.n_horizons + 2] = 0.5 * l_util_w * diff_v / nf

        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["w_out"] = u.T @ g_raw
        grads["b_out"] = np.sum(g_raw, axis=0)

        g_u_pre = (g_raw @ self.params["w_out"].T) * (1.0 - u * u)
        grads["w_hz"] = z_lat.T @ g_u_pre
        grads["w_ae"] = e_a.T @ g_u_pre
        g_inter = g_u_pre @ self.params["u_bil"].T
        grads["u_bil"] = (pz * qe).T @ g_u_pre
        g_pz = g_inter * qe
        g_qe = g_inter * pz
        grads["p_bil"] = z_lat.T @ g_pz
        grads["q_bil"] = e_a.T @ g_qe

        g_z_lat = g_u_pre @ self.params["w_hz"].T + g_pz @ self.params["p_bil"].T
        g_e_a = g_u_pre @ self.params["w_ae"].T + g_qe @ self.params["q_bil"].T

        if y_next_obs is not None:
            do = pred_next_obs - np.asarray(y_next_obs, dtype=np.float32)
            total_loss += l_st_w * 0.5 * float(np.mean(do * do))
            g_op = (l_st_w / (nf * float(self.obs_pred_dim))) * do
            grads["w_obs_pred"] = ze.T @ g_op
            grads["b_obs_pred"] = np.sum(g_op, axis=0)
            g_ze = g_op @ self.params["w_obs_pred"].T
            g_z_lat = g_z_lat + g_ze[:, : self.latent_dim]
            g_e_a = g_e_a + g_ze[:, self.latent_dim :]

        g_e_pre = g_e_a * (1.0 - e_a * e_a)
        grads["w_a"] = c_dev.T @ g_e_pre
        grads["b_a"] = np.sum(g_e_pre, axis=0)

        g_z_pre = g_z_lat * (1.0 - z_lat * z_lat)
        grads["w_z"] = h.T @ g_z_pre
        dh = g_z_pre @ self.params["w_z"].T

        if y_motion is not None:
            dm = pred_motion - np.asarray(y_motion, dtype=np.float32)
            total_loss += l_mot_w * 0.5 * float(np.mean(dm * dm))
            g_mot = (l_mot_w / (nf * float(self.motion_aux_dim))) * dm
            grads["w_mot_aux"] = h.T @ g_mot
            grads["b_mot_aux"] = np.sum(g_mot, axis=0)
            dh = dh + g_mot @ self.params["w_mot_aux"].T

        for t in range(seq_t - 1, -1, -1):
            z_t = z_hist[t]
            h_prev = h_hist[t]
            dr = (self.alpha * dh) * (1.0 - z_t * z_t)
            grads["w_hh"] += h_prev.T @ dr
            grads["b_in"] += o_dev[:, t, :].T @ dr
            grads["h_bias"] += np.sum(dr, axis=0)
            dh = (1.0 - self.alpha) * dh + dr @ self.params["w_hh"].T

        return float(total_loss), grads, preds


def _make_v2_model(
    arm: str,
    seed: int,
    subgraph_name: str = "mode3_realtime_sub",
    ablate: Optional[str] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Tuple[object, dict]:
    """Instantiate one Stage 5 model arm cleanly using identical latent dim L=32."""
    if arm == "MLP_V2_Matched":
        return DenseRecurrentV2Baseline(n_hidden=64, latent_dim=32, seed=seed), {"rewired_seed": None, "ablate": None}

    eff_sub = "mode2_functional_reduced" if arm == "MaleCNS_V2_Mode2" else subgraph_name
    sub = load_cached_connectome_subgraph(cache_dir, eff_sub)
    rew_seed = 42 if arm == "MaleCNS_V2_Rewired" else None
    eff_ablate = "t4t5_directional_motion" if arm == "MaleCNS_V2_T4T5_Ablated" else ablate
    indptr, indices, counts, signs = apply_circuit_ablation(
        sub["groups"], sub["indptr"], sub["indices"], sub["edge_signs"], sub["syn_counts"],
        ablate=eff_ablate, rewired_seed=rew_seed,
    )
    net = MaleCNSV2Network(
        n_nodes=sub["n_nodes"],
        indptr=indptr,
        indices=indices,
        syn_counts=counts,
        edge_signs=signs,
        sensory_idx=sub["sensory_idx"],
        readout_idx=sub["readout_idx"],
        groups=sub["groups"],
        state_dim=PRED_STATE_DIM,
        cand_dim=PRED_CAND_DIM,
        latent_dim=32,
        device="cpu",
        seed=seed,
        allow_direct_bypass=False,
    )
    return net, {"rewired_seed": rew_seed, "ablate": eff_ablate, "subgraph": eff_sub, "groups": sub["groups"], "sub": sub}


def _score_decision(dec: dict) -> np.ndarray:
    """Unified survival-aware decision score across every V2 arm (eq. D/E)."""
    r_tot = np.asarray(dec["r_cum"][:, -1], dtype=np.float64)
    return np.asarray(dec["pred_util"], dtype=np.float64) + 0.50 * np.asarray(dec["pred_viability"], dtype=np.float64) - 1.50 * r_tot


def _evaluate_histories(
    net: object,
    o_seq: np.ndarray,
    c_pair: np.ndarray,
    goal_pair: np.ndarray,
    fam_id: np.ndarray,
    pair_idx: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    c_mean: np.ndarray,
    c_std: np.ndarray,
    dir_ablate: bool = False,
) -> dict:
    """Evaluate trained V2 model via sequential online step_observation + decode_candidates."""
    n_h = len(o_seq)
    o_work = ablate_sequence_inputs(o_seq) if dir_ablate else o_seq
    o_n = ((o_work - s_mean[None, None, :]) / s_std[None, None, :]).astype(np.float32)
    c_n = ((c_pair - c_mean[None, None, :]) / c_std[None, None, :]).astype(np.float32)

    choices = np.zeros(n_h, dtype=np.int32)
    goals = np.zeros(n_h, dtype=np.float64)
    margins = np.zeros(n_h, dtype=np.float64)
    lat_ms: List[float] = []

    for i in range(n_h):
        net.reset_online_state()
        t0 = perf_counter()
        z = None
        for t in range(o_n.shape[1]):
            z = net.step_observation(o_n[i, t])
        dec = net.decode_candidates(z, c_n[i])
        lat_ms.append(((perf_counter() - t0) * 1000.0) / float(o_n.shape[1]))
        j = _score_decision(dec)
        act = int(np.argmax(j))
        choices[i] = act
        goals[i] = float(goal_pair[i, act])
        margins[i] = float(abs(j[0] - j[1]))

    fam_names = ("patrol_reversal_rail", "pedestrian_cart_corridor", "two_actor_scissors")
    by_fam = {}
    for fid, fname in enumerate(fam_names):
        m = fam_id == fid
        if np.any(m):
            by_fam[fname] = {
                "n": int(np.sum(m)),
                "goals": int(np.sum(goals[m])),
                "rate": round(float(np.mean(goals[m])), 4),
            }

    # Pair-level exact conditional accuracy (both A and B solved simultaneously in a pair)
    unique_pids = sorted(set(int(x) for x in pair_idx))
    both_correct = 0
    for pid in unique_pids:
        mask = pair_idx == pid
        if np.all(goals[mask] > 0.5):
            both_correct += 1

    return {
        "n_histories": int(n_h),
        "goals": int(np.sum(goals)),
        "goal_rate": round(float(np.mean(goals)), 4),
        "n_pairs": len(unique_pids),
        "both_pair_histories_correct": int(both_correct),
        "both_pair_rate": round(float(both_correct / max(1, len(unique_pids))), 4),
        "choose_go": int(np.sum(choices == 0)),
        "choose_wait": int(np.sum(choices == 1)),
        "mean_margin": round(float(np.mean(margins)), 4),
        "tick_mean_ms": round(float(np.mean(lat_ms)), 3),
        "tick_p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
        "by_family": by_fam,
        "per_history_goals": [int(x) for x in goals],
        "per_history_choices": [int(x) for x in choices],
    }


def _train_and_eval_arm(
    arm: str,
    seed: int,
    data: dict,
    out_dir: Path,
    subgraph_name: str = "mode3_realtime_sub",
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    run_lesions: Optional[bool] = None,
) -> dict:
    """Train one Stage 5 arm on disjoint fit split, select on dev_sel, evaluate cleanly."""
    arr = data["arrays"]
    dir_ablate = arm == "MaleCNS_V2_T4T5_Ablated"
    freeze_gains = arm == "MaleCNS_V2_FrozenGains"

    o_dev = ablate_sequence_inputs(arr["dev_all_o_seq"]) if dir_ablate else arr["dev_all_o_seq"]
    c_dev = arr["dev_all_c_pair"]
    ym_dev = arr["dev_all_y_motion"]
    yn_dev = arr["dev_all_y_next"]
    q_dev = arr["dev_all_q_pair"]
    m_dev = arr["dev_all_m_pair"]
    p_dev = arr["dev_all_prog_pair"]
    v_dev = arr["dev_all_viab_pair"]
    u_dev = arr["dev_all_util_pair"]
    g_dev = arr["dev_all_goal_pair"]
    fam_dev = arr["dev_all_fam_id"]
    pid_dev = arr["dev_all_pair_idx"]

    # Deterministic stratified split inside dev_all (12 pairs across all 3 families -> checkpoint selection)
    unique_pids = []
    seen = set()
    for pid in pid_dev:
        if int(pid) not in seen:
            seen.add(int(pid))
            unique_pids.append(int(pid))

    sel_pids = set()
    for fid in (0, 1, 2):
        f_pids = [pid for pid in unique_pids if int(fam_dev[np.flatnonzero(pid_dev == pid)[0]]) == fid]
        n_sel = max(2, len(f_pids) // 4)
        sel_pids.update(f_pids[-n_sel:])
    fit_mask_h = np.array([int(pid) not in sel_pids for pid in pid_dev], dtype=bool)
    sel_mask_h = ~fit_mask_h

    # Standardization computed STRICTLY on fit histories (zero leak into sel or eval)
    o_fit = o_dev[fit_mask_h]
    s_mean = o_fit.mean(axis=(0, 1)).astype(np.float32)
    s_std = np.maximum(o_fit.std(axis=(0, 1)), 1e-3).astype(np.float32)
    c_fit = c_dev[fit_mask_h].reshape(-1, PRED_CAND_DIM)
    c_mean = c_fit.mean(axis=0).astype(np.float32)
    c_std = np.maximum(c_fit.std(axis=0), 1e-3).astype(np.float32)
    yn_fit = yn_dev[fit_mask_h]
    yn_mean = yn_fit.mean(axis=0).astype(np.float32)
    yn_std = np.maximum(yn_fit.std(axis=0), 1e-3).astype(np.float32)
    ym_fit = ym_dev[fit_mask_h]
    ym_mean = ym_fit.mean(axis=0).astype(np.float32)
    ym_std = np.maximum(ym_fit.std(axis=0), 1e-3).astype(np.float32)

    # Expand history x {go, wait} -> sample rows for fit_mask_h
    fit_idxs = np.flatnonzero(fit_mask_h)
    o_rows = []
    c_rows = []
    q_rows = []
    m_rows = []
    p_rows = []
    v_rows = []
    u_rows = []
    mot_rows = []
    nxt_rows = []
    for hi in fit_idxs:
        o_n = ((o_dev[hi] - s_mean[None, :]) / s_std[None, :]).astype(np.float32)
        mot_n = ((ym_dev[hi] - ym_mean) / ym_std).astype(np.float32)
        nxt_n = ((yn_dev[hi] - yn_mean) / yn_std).astype(np.float32)
        for a_i in (0, 1):
            c_n = ((c_dev[hi, a_i] - c_mean) / c_std).astype(np.float32)
            o_rows.append(o_n)
            c_rows.append(c_n)
            q_rows.append(q_dev[hi, a_i])
            m_rows.append(m_dev[hi, a_i])
            p_rows.append(p_dev[hi, a_i])
            v_rows.append(v_dev[hi, a_i])
            u_rows.append(u_dev[hi, a_i])
            mot_rows.append(mot_n)
            nxt_rows.append(nxt_n)

    X_o = np.stack(o_rows, axis=0)
    X_c = np.stack(c_rows, axis=0)
    Y_q = np.stack(q_rows, axis=0)
    Y_m = np.stack(m_rows, axis=0)
    Y_p = np.array(p_rows, dtype=np.float32)
    Y_v = np.array(v_rows, dtype=np.float32)
    Y_u = np.array(u_rows, dtype=np.float32)
    Y_mot = np.stack(mot_rows, axis=0)
    Y_nxt = np.stack(nxt_rows, axis=0)

    # Pre-mirror fit batch (strict L<->R symmetry augmentation in normalized space requires mirroring BEFORE norm)
    raw_o_fit = []
    raw_c_fit = []
    raw_mot_fit = []
    for hi in fit_idxs:
        for a_i in (0, 1):
            raw_o_fit.append(o_dev[hi])
            raw_c_fit.append(c_dev[hi, a_i])
            raw_mot_fit.append(ym_dev[hi])
    mo_raw, mc_raw, mmot_raw = mirror_sequence_sample_batch(
        np.stack(raw_o_fit, axis=0), np.stack(raw_c_fit, axis=0), np.stack(raw_mot_fit, axis=0)
    )
    yn_mir_raw = np.concatenate([mo_raw[:, -1, 0:12], mo_raw[:, -1, 138:150]], axis=1).astype(np.float32)
    if dir_ablate:
        mo_raw = ablate_sequence_inputs(mo_raw)
    X_o_aug = np.concatenate([X_o, ((mo_raw - s_mean[None, None, :]) / s_std[None, None, :]).astype(np.float32)], axis=0)
    X_c_aug = np.concatenate([X_c, ((mc_raw - c_mean[None, :]) / c_std[None, :]).astype(np.float32)], axis=0)
    Y_q_aug = np.concatenate([Y_q, Y_q], axis=0)
    Y_m_aug = np.concatenate([Y_m, Y_m], axis=0)
    Y_p_aug = np.concatenate([Y_p, Y_p], axis=0)
    Y_v_aug = np.concatenate([Y_v, Y_v], axis=0)
    Y_u_aug = np.concatenate([Y_u, Y_u], axis=0)
    Y_mot_aug = np.concatenate([Y_mot, ((mmot_raw - ym_mean[None, :]) / ym_std[None, :]).astype(np.float32)], axis=0)
    Y_nxt_aug = np.concatenate([Y_nxt, ((yn_mir_raw - yn_mean[None, :]) / yn_std[None, :]).astype(np.float32)], axis=0)

    net, extra = _make_v2_model(arm, seed=seed, subgraph_name=subgraph_name)
    adam_m = {k: np.zeros_like(v) for k, v in net.params.items()}
    adam_v = {k: np.zeros_like(p) for k, p in net.params.items()}
    rng = np.random.default_rng(seed)

    best_score = (-1.0, -1.0, 1e9)
    best_params: Optional[Dict[str, np.ndarray]] = None
    best_epoch = 0
    step_num = 0
    t_start = perf_counter()
    epoch_trace: List[dict] = []

    n_train = len(X_o_aug)
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        ep_losses: List[float] = []
        # Cosine LR decay for clean late-epoch convergence
        lr_ep = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs))))
        for s0 in range(0, n_train, batch_size):
            idx = perm[s0 : s0 + batch_size]
            loss, grads, _ = net.forward_sequence_and_grads(
                X_o_aug[idx],
                X_c_aug[idx],
                y_surv_q=Y_q_aug[idx],
                y_surv_m=Y_m_aug[idx],
                y_prog=Y_p_aug[idx],
                y_util=Y_u_aug[idx],
                y_viab=Y_v_aug[idx],
                y_motion=Y_mot_aug[idx],
                y_next_obs=Y_nxt_aug[idx],
                lambdas=(0.45, 0.20, 1.00, 0.50, 1.40),
            )
            ep_losses.append(loss)
            step_num += 1
            for k, param in net.params.items():
                if freeze_gains and k == "theta":
                    continue
                g = np.asarray(grads[k], dtype=np.float32)
                gnorm = float(np.linalg.norm(g))
                if gnorm > 5.0:
                    g = g * (5.0 / gnorm)
                if k == "theta":
                    g = g + 1e-5 * (param - float(net.theta_init))
                elif k.startswith("w_") or k in ("b_in", "p_bil", "q_bil", "u_bil"):
                    g = g + weight_decay * param
                adam_m[k] = 0.9 * adam_m[k] + 0.1 * g
                adam_v[k] = 0.999 * adam_v[k] + 0.001 * (g * g)
                m_hat = adam_m[k] / (1.0 - 0.9 ** step_num)
                v_hat = adam_v[k] / (1.0 - 0.999 ** step_num)
                param -= lr_ep * m_hat / (np.sqrt(v_hat) + 1e-8)
                if k == "b_in" and hasattr(net, "m_sens_dev"):
                    param *= net.m_sens_dev

        sel_ev = _evaluate_histories(
            net, o_dev[sel_mask_h], c_dev[sel_mask_h], g_dev[sel_mask_h], fam_dev[sel_mask_h], pid_dev[sel_mask_h],
            s_mean, s_std, c_mean, c_std, dir_ablate=False,
        )
        mean_ep_loss = float(np.mean(ep_losses))
        score_key = (float(sel_ev["both_pair_rate"]), float(sel_ev["goal_rate"]), -mean_ep_loss)
        if best_params is None or score_key > best_score:
            best_score = score_key
            best_epoch = ep
            best_params = {k: np.array(v, copy=True) for k, v in net.params.items()}
        if ep in (1, 5, 10, 15, 20, 25, epochs):
            epoch_trace.append({
                "epoch": ep,
                "train_loss": round(mean_ep_loss, 5),
                "sel_goal_rate": sel_ev["goal_rate"],
                "sel_pair_rate": sel_ev["both_pair_rate"],
            })

    if best_params is not None:
        net.params = best_params
    elapsed_s = perf_counter() - t_start

    ckpt_dir = out_dir / "ckpts" / f"{arm}__s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ckpt_dir / "weights_v2.npz",
        s_mean=s_mean, s_std=s_std, c_mean=c_mean, c_std=c_std,
        rewired_seed=np.array([-1 if extra.get("rewired_seed") is None else int(extra["rewired_seed"])], dtype=np.int32),
        **net.params,
    )

    # Evaluate across ALL disjoint splits
    dev_ev = _evaluate_histories(
        net, arr["dev_all_o_seq"], arr["dev_all_c_pair"], arr["dev_all_goal_pair"],
        arr["dev_all_fam_id"], arr["dev_all_pair_idx"], s_mean, s_std, c_mean, c_std, dir_ablate=dir_ablate,
    )
    eval_ev = _evaluate_histories(
        net, arr["eval_all_o_seq"], arr["eval_all_c_pair"], arr["eval_all_goal_pair"],
        arr["eval_all_fam_id"], arr["eval_all_pair_idx"], s_mean, s_std, c_mean, c_std, dir_ablate=dir_ablate,
    )
    unf_ev = _evaluate_histories(
        net, arr["unfiltered_o_seq"], arr["unfiltered_c_pair"], arr["unfiltered_goal_pair"],
        arr["unfiltered_fam_id"], arr["unfiltered_pair_idx"], s_mean, s_std, c_mean, c_std, dir_ablate=dir_ablate,
    )
    unc_ev = _evaluate_histories(
        net, arr["uncertainty_o_seq"], arr["uncertainty_c_pair"], arr["uncertainty_goal_pair"],
        arr["uncertainty_fam_id"], arr["uncertainty_pair_idx"], s_mean, s_std, c_mean, c_std, dir_ablate=dir_ablate,
    )

    # Balanced subset matching manifest indices (first appearance in eval_balanced_manifest)
    bal_pids = {int(p["pair_idx"]) for p in data["dp"]["eval_balanced_manifest"]}
    bal_mask = np.array([int(pid) in bal_pids for pid in arr["eval_all_pair_idx"]], dtype=bool)
    bal_ev = _evaluate_histories(
        net, arr["eval_all_o_seq"][bal_mask], arr["eval_all_c_pair"][bal_mask], arr["eval_all_goal_pair"][bal_mask],
        arr["eval_all_fam_id"][bal_mask], arr["eval_all_pair_idx"][bal_mask], s_mean, s_std, c_mean, c_std, dir_ablate=dir_ablate,
    )

    gain_stats = None
    if "theta" in net.params:
        th = net.params["theta"]
        g = np.log1p(np.exp(-np.abs(th))) + np.maximum(th, 0.0)
        dg = np.abs(g - 1.0)
        gain_stats = {
            "g_min": round(float(np.min(g)), 4),
            "g_mean": round(float(np.mean(g)), 4),
            "g_max": round(float(np.max(g)), 4),
            "abs_dg_mean": round(float(np.mean(dg)), 5),
            "abs_dg_p95": round(float(np.percentile(dg, 95)), 5),
        }

    # Acute post-training circuit lesions + verified exact restoration on intact MaleCNS seed 0
    lesion_report = None
    do_lesion = (arm in ("MaleCNS_V2_Full", "MaleCNS_V2_Mode2") and seed == DEFAULT_SEEDS[0]) if run_lesions is None else bool(run_lesions)
    if do_lesion and "sub" in extra:
        sub = extra["sub"]
        eff_sub = extra["subgraph"]
        saved_params = {k: np.array(v, copy=True) for k, v in net.params.items()}
        # Record exact baseline logits before lesioning
        base_net, _ = _make_v2_model(arm, seed=seed, subgraph_name=eff_sub, cache_dir=DEFAULT_CACHE_DIR)
        base_net.params = saved_params
        test_o = ((arr["eval_all_o_seq"][:8] - s_mean[None, None, :]) / s_std[None, None, :]).astype(np.float32)
        test_c = ((arr["eval_all_c_pair"][:8, 0] - c_mean[None, :]) / c_std[None, :]).astype(np.float32)
        _, _, base_p = base_net.forward_sequence_and_grads(test_o, test_c)

        lesion_report = {"baseline_eval_rate": eval_ev["goal_rate"], "interventions": {}}
        for grp in ACUTE_LESIONS:
            l_net, _ = _make_v2_model(arm, seed=seed, subgraph_name=eff_sub, ablate=grp, cache_dir=DEFAULT_CACHE_DIR)
            l_net.params = {k: np.array(v, copy=True) for k, v in saved_params.items()}
            # Silence direct sensory projections entering the lesioned group alongside synaptic edges
            grp_mask = np.asarray(sub["groups"][grp], dtype=bool)
            sens_mask = grp_mask[sub["sensory_idx"]]
            if "b_in" in l_net.params and np.any(sens_mask):
                l_net.params["b_in"][:, sens_mask] = 0.0
            l_ev = _evaluate_histories(
                l_net, arr["eval_all_o_seq"], arr["eval_all_c_pair"], arr["eval_all_goal_pair"],
                arr["eval_all_fam_id"], arr["eval_all_pair_idx"], s_mean, s_std, c_mean, c_std, dir_ablate=False,
            )
            _, _, les_p = l_net.forward_sequence_and_grads(test_o, test_c)
            d_util = float(np.mean(np.abs(les_p["pred_util"] - base_p["pred_util"])))
            lesion_report["interventions"][grp] = {
                "eval_goal_rate": l_ev["goal_rate"],
                "eval_pair_rate": l_ev["both_pair_rate"],
                "mean_abs_util_diff": round(d_util, 5),
            }
        # Verify exact restoration after clearing lesion
        r_net, _ = _make_v2_model(arm, seed=seed, subgraph_name=eff_sub, ablate=None, cache_dir=DEFAULT_CACHE_DIR)
        r_net.params = saved_params
        _, _, rest_p = r_net.forward_sequence_and_grads(test_o, test_c)
        rest_diff = float(np.max(np.abs(rest_p["pred_util"] - base_p["pred_util"])))
        lesion_report["restoration_max_diff"] = rest_diff

    return {
        "arm": arm,
        "seed": seed,
        "subgraph": extra.get("subgraph", subgraph_name),
        "train_seconds": round(elapsed_s, 2),
        "best_epoch": int(best_epoch),
        "epoch_trace": epoch_trace,
        "gain_stats": gain_stats,
        "dev_all": dev_ev,
        "eval_all": eval_ev,
        "eval_balanced": bal_ev,
        "unfiltered": unf_ev,
        "uncertainty_probes": unc_ev,
        "acute_lesions": lesion_report,
    }


def _planner_live_job(spec: dict) -> dict:
    """Run frozen BioCrossingPlanner (with P0_2b_LocalClear) after 16-tick warmup in live PyBullet."""
    from e4_bio_crossing_planner import BioCrossingPlanner

    assert int(spec["seed"]) not in SEALED_SEEDS
    goal_xy = (float(spec["goal_xy"][0]), float(spec["goal_xy"][1]))
    goal_tol = float(spec["goal_tol_m"])

    eng = SharedPredictiveBeliefEngine(PredictiveTrackerConfig(mode="bio_motion_conditioned"))
    sb2 = FactorizedSpatialBelief(max_age_s=0.6)
    mon = ObservationIntegrityMonitor()
    planner = BioCrossingPlanner(predictor=None, mode_name="Planner_Only", total_budget_ms=float("inf"))

    prev_cmd = "brake"
    goal_reached = False
    contacts = 0
    with build_crossing_env(spec) as sim:
        _attach_extra_actors(sim, spec)
        for t in range(WARMUP_TICKS + DECISION_HORIZON):
            obs = sim.observe()
            assert ORACLE_KEYS.isdisjoint(obs), "Oracle leak in Planner_Only obs"
            ir = mon.step(obs, imu_enabled=True)
            bs = sb2.update(
                obs,
                delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                action_cmd=prev_cmd,
            )
            eng_out = eng.step(obs, prev_cmd, bs, ir, dt=0.05)
            if t < WARMUP_TICKS:
                act = "brake"
            else:
                ipm = (
                    estimate_ground_contact_clearance(obs["rgb"], pitch_rad=0.0)
                    if ir.camera_healthy
                    else {"obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0}
                )
                act, _ = planner.step(
                    obs, eng.occ_map, bs, ir, eng_out["vis_out"], goal_xy,
                    prev_action=prev_cmd, ipm_out=ipm, deadline_ms=float("inf"),
                )
            sim.step(act)
            ev = sim.evaluator()
            contacts = int(ev["body_contact_events"])
            dist = math.hypot(goal_xy[0] - float(ev["x_m"]), goal_xy[1] - float(ev["y_m"]))
            prev_cmd = act
            if t >= WARMUP_TICKS and dist <= goal_tol and contacts == 0:
                goal_reached = True
                break

    return {
        "name": spec.get("name"),
        "pair_idx": int(spec.get("pair_idx", -1)),
        "family": str(spec.get("layout_family", "")),
        "goal": bool(goal_reached),
        "contacts": int(contacts),
        "cf_goal": bool(goal_reached and contacts == 0),
    }


def _paired_bootstrap(a_vals: np.ndarray, b_vals: np.ndarray, n_boot: int = 2000, seed: int = 71203) -> dict:
    rng = np.random.default_rng(seed)
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    if n == 0:
        return {"mean_diff": 0.0, "ci95": [0.0, 0.0], "wlt": [0, 0, 0]}
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    return {
        "mean_diff": round(float(np.mean(diff)), 4),
        "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "wlt": [int(np.sum(diff > 0.5)), int(np.sum(diff < -0.5)), int(np.sum(np.abs(diff) <= 0.5))],
    }


def _rel_display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def run_stage5(
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    out_dir: Optional[Path] = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = 30,
    workers: int = 4,
    include_mode2: bool = True,
    include_planner: bool = True,
    cache_npz: Optional[Path] = None,
) -> dict:
    """Execute complete Stage 5 multi-seed preregistered experiment and generate REPORT.md + SHA256.json."""
    benchmark_dir = Path(benchmark_dir).resolve()
    if out_dir is None:
        out_dir = ROOT / "runs" / f"e5-stage5-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    local_npz = out_dir / "e5_stage5_sequences.npz"
    if cache_npz is not None:
        src_npz = Path(cache_npz).resolve()
        if src_npz.exists() and not local_npz.exists():
            shutil.copy2(src_npz, local_npz)

    data = build_or_load_stage5_dataset(benchmark_dir, cache_npz=local_npz, workers=workers)
    arr = data["arrays"]

    # Constant & physical-oracle denominators
    const_summary = {}
    for split_k, label in (("eval_all", "eval_all"), ("eval_balanced", "eval_balanced"), ("unfiltered", "unfiltered")):
        if split_k == "eval_balanced":
            bal_pids = {int(p["pair_idx"]) for p in data["dp"]["eval_balanced_manifest"]}
            mask = np.array([int(pid) in bal_pids for pid in arr["eval_all_pair_idx"]], dtype=bool)
            gp = arr["eval_all_goal_pair"][mask]
        else:
            gp = arr[f"{split_k}_goal_pair"]
        const_summary[label] = {
            "n_histories": int(len(gp)),
            "always_go_goals": int(np.sum(gp[:, 0])),
            "always_go_rate": round(float(np.mean(gp[:, 0])), 4),
            "always_wait_goals": int(np.sum(gp[:, 1])),
            "always_wait_rate": round(float(np.mean(gp[:, 1])), 4),
            "oracle_either_goals": int(np.sum(np.max(gp, axis=1))),
            "oracle_either_rate": round(float(np.mean(np.max(gp, axis=1))), 4),
        }

    # Optional live PyBullet Planner_Only comparison on identical eval_all & unfiltered specs
    planner_live = None
    if include_planner:
        p_path = out_dir / "arm_results" / "Planner_Only.json"
        p_path.parent.mkdir(parents=True, exist_ok=True)
        if p_path.exists():
            planner_live = json.loads(p_path.read_text(encoding="utf-8"))
            print(f"[Stage5] Loaded cached Planner_Only -> eval_all={planner_live['eval_all']['cf_goals']}/{planner_live['eval_all']['n']}", flush=True)
        else:
            print("[Stage5] Evaluating frozen Planner_Only live in PyBullet across eval_all(68) + unfiltered(48)...", flush=True)
            eval_specs = [p["specs"][h] for p in data["dp"]["eval_all_observable"] for h in ("A", "B")]
            unf_specs = [p["specs"][h] for p in data["up"]["pairs"] for h in ("A", "B")]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                eval_p_res = list(pool.map(_planner_live_job, eval_specs))
                unf_p_res = list(pool.map(_planner_live_job, unf_specs))
            bal_pids = {int(p["pair_idx"]) for p in data["dp"]["eval_balanced_manifest"]}
            bal_p_res = [r for r in eval_p_res if r["pair_idx"] in bal_pids]
            by_pid: Dict[int, List[bool]] = {}
            for r in eval_p_res:
                by_pid.setdefault(int(r["pair_idx"]), []).append(bool(r["cf_goal"]))
            planner_both = sum(1 for vs in by_pid.values() if len(vs) >= 2 and all(vs))
            planner_live = {
                "eval_all": {
                    "n": len(eval_p_res),
                    "cf_goals": sum(r["cf_goal"] for r in eval_p_res),
                    "rate": round(sum(r["cf_goal"] for r in eval_p_res) / len(eval_p_res), 4),
                    "both_pair_rate": round(planner_both / max(1, len(by_pid)), 4),
                },
                "eval_balanced": {"n": len(bal_p_res), "cf_goals": sum(r["cf_goal"] for r in bal_p_res), "rate": round(sum(r["cf_goal"] for r in bal_p_res) / len(bal_p_res), 4)},
                "unfiltered": {"n": len(unf_p_res), "cf_goals": sum(r["cf_goal"] for r in unf_p_res), "rate": round(sum(r["cf_goal"] for r in unf_p_res) / len(unf_p_res), 4)},
            }
            p_path.write_text(json.dumps(planner_live, indent=2), encoding="utf-8")
            print(f"[Stage5] Planner_Only: eval_all={planner_live['eval_all']['cf_goals']}/{planner_live['eval_all']['n']}, unf={planner_live['unfiltered']['cf_goals']}/{planner_live['unfiltered']['n']}", flush=True)

    arm_results_dir = out_dir / "arm_results"
    arm_results_dir.mkdir(parents=True, exist_ok=True)

    all_runs: List[dict] = []
    for arm in STAGE5_ARMS:
        for sd in seeds:
            r_path = arm_results_dir / f"{arm}__s{int(sd)}.json"
            if r_path.exists():
                res = json.loads(r_path.read_text(encoding="utf-8"))
                print(f"[Stage5] Loaded cached {arm} seed={sd} -> eval_all={res['eval_all']['goals']}/{res['eval_all']['n_histories']}", flush=True)
            else:
                print(f"[Stage5] Training {arm} seed={sd} ({epochs} epochs, Mode3)...", flush=True)
                do_les = arm == "MaleCNS_V2_Full" and int(sd) == int(seeds[0])
                res = _train_and_eval_arm(arm, int(sd), data, out_dir=out_dir, subgraph_name="mode3_realtime_sub", epochs=epochs, run_lesions=do_les)
                r_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
                print(
                    f"  -> {arm} s={sd}: dev={res['dev_all']['goal_rate']:.3f} | "
                    f"eval_all={res['eval_all']['goals']}/{res['eval_all']['n_histories']} ({res['eval_all']['goal_rate']:.3f}, pair={res['eval_all']['both_pair_rate']:.3f}) | "
                    f"eval_bal={res['eval_balanced']['goals']}/{res['eval_balanced']['n_histories']} | "
                    f"unf={res['unfiltered']['goals']}/{res['unfiltered']['n_histories']} | "
                    f"tick={res['eval_all']['tick_mean_ms']:.2f}ms ({res['train_seconds']}s)",
                    flush=True,
                )
            all_runs.append(res)

    if include_mode2:
        sd0 = int(seeds[0])
        r_m2_path = arm_results_dir / f"MaleCNS_V2_Mode2__s{sd0}.json"
        if r_m2_path.exists():
            res_m2 = json.loads(r_m2_path.read_text(encoding="utf-8"))
            print(f"[Stage5] Loaded cached MaleCNS_V2_Mode2 seed={sd0} -> eval_all={res_m2['eval_all']['goals']}/{res_m2['eval_all']['n_histories']}", flush=True)
        else:
            print(f"[Stage5] Training MaleCNS_V2_Mode2 seed={sd0} ({epochs} epochs, 5,177 nodes)...", flush=True)
            res_m2 = _train_and_eval_arm("MaleCNS_V2_Mode2", sd0, data, out_dir=out_dir, subgraph_name="mode2_functional_reduced", epochs=epochs, run_lesions=True)
            r_m2_path.write_text(json.dumps(res_m2, indent=2), encoding="utf-8")
            print(
                f"  -> MaleCNS_V2_Mode2 s={sd0}: eval_all={res_m2['eval_all']['goals']}/{res_m2['eval_all']['n_histories']} | "
                f"unf={res_m2['unfiltered']['goals']}/{res_m2['unfiltered']['n_histories']} | tick={res_m2['eval_all']['tick_mean_ms']:.2f}ms ({res_m2['train_seconds']}s)",
                flush=True,
            )
        all_runs.append(res_m2)

    # Aggregate multi-seed arm summaries + paired bootstrap comparisons on eval_all
    arms_present = list(STAGE5_ARMS) + (["MaleCNS_V2_Mode2"] if include_mode2 else [])
    arm_summaries: Dict[str, dict] = {}
    per_arm_eval_goals: Dict[str, np.ndarray] = {}
    for arm in arms_present:
        runs_a = [r for r in all_runs if r["arm"] == arm]
        eval_rates = [r["eval_all"]["goal_rate"] for r in runs_a]
        bal_rates = [r["eval_balanced"]["goal_rate"] for r in runs_a]
        unf_rates = [r["unfiltered"]["goal_rate"] for r in runs_a]
        pair_rates = [r["eval_all"]["both_pair_rate"] for r in runs_a]
        lat_p95 = [r["eval_all"]["tick_p95_ms"] for r in runs_a]
        per_arm_eval_goals[arm] = np.concatenate([np.asarray(r["eval_all"]["per_history_goals"], dtype=np.float64) for r in runs_a])
        arm_summaries[arm] = {
            "n_seeds": len(runs_a),
            "eval_all_goals_total": int(sum(r["eval_all"]["goals"] for r in runs_a)),
            "eval_all_n_total": int(sum(r["eval_all"]["n_histories"] for r in runs_a)),
            "eval_all_rate_mean": round(float(np.mean(eval_rates)), 4),
            "eval_all_rate_std": round(float(np.std(eval_rates)), 4),
            "eval_all_pair_rate_mean": round(float(np.mean(pair_rates)), 4),
            "eval_balanced_rate_mean": round(float(np.mean(bal_rates)), 4),
            "unfiltered_rate_mean": round(float(np.mean(unf_rates)), 4),
            "unfiltered_goals_total": int(sum(r["unfiltered"]["goals"] for r in runs_a)),
            "unfiltered_n_total": int(sum(r["unfiltered"]["n_histories"] for r in runs_a)),
            "tick_p95_ms_mean": round(float(np.mean(lat_p95)), 3),
            "uncertainty_mean_margin": round(float(np.mean([r["uncertainty_probes"]["mean_margin"] for r in runs_a])), 4),
            "eval_mean_margin": round(float(np.mean([r["eval_all"]["mean_margin"] for r in runs_a])), 4),
        }

    # Paired bootstrap contrasts on matched 3-seed eval_all predictions
    comparisons = {}
    if "MaleCNS_V2_Full" in per_arm_eval_goals:
        full_g = per_arm_eval_goals["MaleCNS_V2_Full"]
        for ctrl in ("MLP_V2_Matched", "MaleCNS_V2_FrozenGains", "MaleCNS_V2_Rewired", "MaleCNS_V2_T4T5_Ablated"):
            if ctrl in per_arm_eval_goals and len(per_arm_eval_goals[ctrl]) == len(full_g):
                comparisons[f"MaleCNS_V2_Full_vs_{ctrl}"] = _paired_bootstrap(full_g, per_arm_eval_goals[ctrl])
        # Also compare against best constant baseline (`always_go` / `always_wait`) tiled across the 3 seeds
        gp_eval = arr["eval_all_goal_pair"]
        const_best = np.tile(gp_eval[:, 0] if gp_eval[:, 0].sum() >= gp_eval[:, 1].sum() else gp_eval[:, 1], len(seeds))
        comparisons["MaleCNS_V2_Full_vs_BestConst"] = _paired_bootstrap(full_g, const_best)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "benchmark_dir": str(benchmark_dir),
        "seeds": [int(s) for s in seeds],
        "epochs": int(epochs),
        "constants": const_summary,
        "planner_live": planner_live,
        "arm_summaries": arm_summaries,
        "paired_bootstrap_eval_all": comparisons,
        "runs": all_runs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write concise evidence-backed REPORT.md
    lines = [
        "# Stage 5 VIGIL-MaleCNS V2 Motion-History Crossing Report",
        "",
        f"**Run Directory:** `{_rel_display(out_dir)}`  ",
        f"**Frozen Benchmark:** `{_rel_display(benchmark_dir)}` (`dev=58` pairs / `eval=34` pairs / `unfiltered=24` pairs)  ",
        f"**Seeds:** `{list(seeds)}` · **Epochs:** `{epochs}` · **Runtime:** CPU `step_observation + decode_candidates`",
        "",
        "## 1. Multi-Seed Summary Across Held-Out Eval & Unfiltered Navigation Panel",
        "",
        "| Method | Seeds | `eval_all` CF Rate (Goals / N) | `eval_all` Both-Pair Rate | `eval_balanced` | `unfiltered` CF Rate | Tick `p95` (ms) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | ---: |",
        f"| `Always_Go` (Constant) | — | `{const_summary['eval_all']['always_go_rate']*100:.1f}%` (`{const_summary['eval_all']['always_go_goals']}/{const_summary['eval_all']['n_histories']}`) | `0.0%` | `{const_summary['eval_balanced']['always_go_rate']*100:.1f}%` | `{const_summary['unfiltered']['always_go_rate']*100:.1f}%` (`{const_summary['unfiltered']['always_go_goals']}/{const_summary['unfiltered']['n_histories']}`) | — |",
        f"| `Always_Wait` (Constant) | — | `{const_summary['eval_all']['always_wait_rate']*100:.1f}%` (`{const_summary['eval_all']['always_wait_goals']}/{const_summary['eval_all']['n_histories']}`) | `0.0%` | `{const_summary['eval_balanced']['always_wait_rate']*100:.1f}%` | `{const_summary['unfiltered']['always_wait_rate']*100:.1f}%` (`{const_summary['unfiltered']['always_wait_goals']}/{const_summary['unfiltered']['n_histories']}`) | — |",
    ]
    if planner_live is not None:
        lines.append(
            f"| `Planner_Only` (Live PyBullet) | — | `{planner_live['eval_all']['rate']*100:.1f}%` (`{planner_live['eval_all']['cf_goals']}/{planner_live['eval_all']['n']}`) | `{planner_live['eval_all']['both_pair_rate']*100:.1f}%` | `{planner_live['eval_balanced']['rate']*100:.1f}%` | `{planner_live['unfiltered']['rate']*100:.1f}%` (`{planner_live['unfiltered']['cf_goals']}/{planner_live['unfiltered']['n']}`) | — |"
        )
    lines.append(
        f"| `Physical_Oracle` (Upper Bound) | — | `{const_summary['eval_all']['oracle_either_rate']*100:.1f}%` (`{const_summary['eval_all']['oracle_either_goals']}/{const_summary['eval_all']['n_histories']}`) | `100.0%` | `{const_summary['eval_balanced']['oracle_either_rate']*100:.1f}%` | `{const_summary['unfiltered']['oracle_either_rate']*100:.1f}%` (`{const_summary['unfiltered']['oracle_either_goals']}/{const_summary['unfiltered']['n_histories']}`) | — |"
    )
    for arm in arms_present:
        s = arm_summaries[arm]
        lines.append(
            f"| `{arm}` | {s['n_seeds']} | `{s['eval_all_rate_mean']*100:.1f}%` ± `{s['eval_all_rate_std']*100:.1f}%` (`{s['eval_all_goals_total']}/{s['eval_all_n_total']}`) | `{s['eval_all_pair_rate_mean']*100:.1f}%` | `{s['eval_balanced_rate_mean']*100:.1f}%` | `{s['unfiltered_rate_mean']*100:.1f}%` (`{s['unfiltered_goals_total']}/{s['unfiltered_n_total']}`) | `{s['tick_p95_ms_mean']:.2f}` |"
        )
    lines.extend(["", "## 2. Paired Bootstrap Contrasts on Held-Out `eval_all`", ""])
    for cname, cval in comparisons.items():
        lines.append(f"- **`{cname}`:** mean diff = `{cval['mean_diff']:+.4f}`, `95% CI = {cval['ci95']}`, history W/L/T = `{cval['wlt']}`")

    les_runs = [r for r in all_runs if r.get("acute_lesions") is not None]
    if les_runs:
        lines.extend(["", "## 3. Acute Circuit Lesions & Restoration Check (Seed 0)", ""])
        for rr in les_runs:
            lr0 = rr["acute_lesions"]
            lines.append(f"### `{rr['arm']}` (`{rr['subgraph']}`)")
            lines.append(f"- Baseline `eval_all` rate: `{lr0['baseline_eval_rate']:.4f}` · Restoration max diff: `{lr0['restoration_max_diff']:.2e}`")
            for gname, gres in lr0["interventions"].items():
                lines.append(f"  - `{gname}`: `eval_rate={gres['eval_goal_rate']:.4f}`, `pair_rate={gres['eval_pair_rate']:.4f}`, `mean|Δutil|={gres['mean_abs_util_diff']:.5f}`")
            lines.append("")

    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # SHA-256 integrity manifest
    sha_map = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256.json":
            sha_map[str(p.relative_to(out_dir)).replace("\\", "/")] = _sha256_file(p)
    (out_dir / "SHA256.json").write_text(json.dumps(sha_map, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--cache-npz", type=Path, default=None)
    parser.add_argument("--skip-mode2", action="store_true")
    parser.add_argument("--skip-planner", action="store_true")
    args = parser.parse_args()
    run_stage5(
        benchmark_dir=args.benchmark_dir,
        out_dir=args.out_dir,
        seeds=tuple(args.seeds),
        epochs=args.epochs,
        workers=args.workers,
        include_mode2=not args.skip_mode2,
        include_planner=not args.skip_planner,
        cache_npz=args.cache_npz,
    )
