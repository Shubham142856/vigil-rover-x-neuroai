"""Phase D (Task 2 & Task 3): Compact Spatial Biological Motion & Sensor-Derived
Probabilistic Dynamic Obstacle Belief Tracker + Matched Feature Augmentation.

Computes strictly onboard sensor-derived spatial T4/T5 motion channels (13 dims)
and Kalman-style constant-velocity dynamic tracks [x, y, vx, vy] + uncertainty
covariance & staleness age (16 dims) once per observation tick. Zero oracle fields.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from blindspot_dataset import ORACLE_KEYS, SectorBelief
from closed_loop_benchmark import build_scenario
from ground_range_estimator import estimate_ground_contact_clearance
from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p69_matched_eval import _load_ensemble_for_config, load_replay_assets
from p710_audit_observability import detect_column_ground_points
from p712_dataset import write_arrays, write_json
from p712_diagnosis_collect import REPO_ROOT
from p712_learning_gate import sha256_file
from p712_phase_c_collect import phase_c_splits
from pilot_dataset_v3 import extract_features_v3
from safety_arbitrator_v2 import IntegrityReport, ObservationIntegrityMonitor
from sensor_occupancy_map import SensorLocalOccupancyMap
from spatial_belief_v2 import FactorizedSpatialBelief
from t4_t5_vision import DualPathwayT4T5Vision


SPATIAL_BIO_DIM = 13
DYN_TRACK_DIM = 16


@dataclass
class DynamicTrack:
    """Constant-velocity 2D track z = [x, y, vx, vy] with diagonal uncertainty."""

    x: float
    y: float
    vx: float
    vy: float
    var_pos: float = 0.015
    var_vel: float = 0.64
    age_s: float = 0.0
    hits: int = 1
    last_cap_s: float = -1.0


class ProbabilisticDynamicTracker:
    """Sensor-derived multi-object constant-velocity Kalman-style tracker.

    Uses appearance-independent + chromatic ground-projected detections from
    detect_column_ground_points in estimated odometric world frame. Caches updates
    by camera capture timestamp and grows position/velocity uncertainty when
    observations are absent, stale, or occluded.
    """

    def __init__(self, max_tracks: int = 4, assoc_gate_m: float = 0.36, max_age_s: float = 1.2):
        self.max_tracks = max_tracks
        self.assoc_gate_m = assoc_gate_m
        self.max_age_s = max_age_s
        self.tracks: List[DynamicTrack] = []
        self._last_capture_s: Optional[float] = None
        self._cached_clusters: List[Tuple[float, float]] = []

    def reset(self) -> None:
        self.tracks.clear()
        self._last_capture_s = None
        self._cached_clusters = []

    @staticmethod
    def _cluster_ground_detections(pts: Dict[str, np.ndarray], max_range_m: float = 2.6) -> List[Tuple[float, float]]:
        """Cluster detected ground columns into compact discrete obstacle centroids."""
        hit_cols = pts["hit_cols"]
        if len(hit_cols) == 0:
            return []
        depth = pts["hit_depth_m"]
        mask = (depth > 0.05) & (depth <= max_range_m)
        if not np.any(mask):
            return []
        cols = hit_cols[mask]
        xy = pts["points_xy"][mask]
        wx = xy[:, 0]
        wy = xy[:, 1]

        clusters: List[Tuple[float, float]] = []
        grp_x = [float(wx[0])]
        grp_y = [float(wy[0])]
        prev_u = int(cols[0])
        for k in range(1, len(cols)):
            u = int(cols[k])
            dist = math.hypot(float(wx[k]) - float(np.mean(grp_x)), float(wy[k]) - float(np.mean(grp_y)))
            if (u - prev_u) <= 4 and dist <= 0.28:
                grp_x.append(float(wx[k]))
                grp_y.append(float(wy[k]))
            else:
                clusters.append((float(np.mean(grp_x)), float(np.mean(grp_y))))
                grp_x = [float(wx[k])]
                grp_y = [float(wy[k])]
            prev_u = u
        clusters.append((float(np.mean(grp_x)), float(np.mean(grp_y))))
        return clusters[:6]

    def step(
        self,
        obs: dict,
        occ_map: SensorLocalOccupancyMap,
        integrity: IntegrityReport,
        dt: float,
    ) -> np.ndarray:
        """Predict all tracks by dt, associate fresh camera detections, and return 16-dim feature vector."""
        if not ORACLE_KEYS.isdisjoint(obs):
            raise AssertionError("Oracle key leaked into ProbabilisticDynamicTracker")

        dt = max(1e-3, float(dt))
        # 1. Propagate kinematics & grow uncertainty covariance cleanly over dt.
        q_pos = 0.004
        q_acc = 0.16
        kept: List[DynamicTrack] = []
        for tr in self.tracks:
            tr.x += tr.vx * dt
            tr.y += tr.vy * dt
            tr.var_pos = min(4.0, tr.var_pos + (dt ** 2) * tr.var_vel + q_pos * dt)
            tr.var_vel = min(4.0, tr.var_vel + q_acc * dt)
            tr.age_s += dt
            if tr.age_s <= self.max_age_s:
                kept.append(tr)
        self.tracks = kept

        # 2. Associate detections ONLY on healthy camera frames with new capture timestamps.
        cap_s = obs.get("capture_s")
        if integrity.camera_healthy and cap_s is not None and cap_s != self._last_capture_s:
            self._last_capture_s = cap_s
            pts = detect_column_ground_points(obs, tuple(float(v) for v in occ_map.pose), occ_map.pitch_rad)
            dets = self._cluster_ground_detections(pts)
            self._cached_clusters = dets

            used_tr = set()
            r_meas = 0.008  # sensor ground-projection measurement variance (~9 cm std)
            for zx, zy in dets:
                best_i = -1
                best_d = self.assoc_gate_m
                for i, tr in enumerate(self.tracks):
                    if i in used_tr:
                        continue
                    d = math.hypot(zx - tr.x, zy - tr.y)
                    gate = min(0.55, self.assoc_gate_m + 0.35 * math.sqrt(tr.var_pos))
                    if d <= min(self.assoc_gate_m + 0.15, gate) and d < best_d:
                        best_d = d
                        best_i = i
                if best_i >= 0:
                    used_tr.add(best_i)
                    tr = self.tracks[best_i]
                    dt_u = max(0.05, float(cap_s) - tr.last_cap_s) if tr.last_cap_s >= 0.0 else 0.10
                    # Scalar Kalman position gain + damped velocity update
                    k_p = tr.var_pos / (tr.var_pos + r_meas)
                    inn_x = zx - tr.x
                    inn_y = zy - tr.y
                    tr.x += k_p * inn_x
                    tr.y += k_p * inn_y
                    k_v = min(0.65, tr.var_vel / (tr.var_vel + (r_meas / (dt_u ** 2)) + 0.25))
                    tr.vx = float(np.clip(tr.vx + k_v * (inn_x / dt_u), -1.8, 1.8))
                    tr.vy = float(np.clip(tr.vy + k_v * (inn_y / dt_u), -1.8, 1.8))
                    tr.var_pos = max(0.002, (1.0 - k_p) * tr.var_pos)
                    tr.var_vel = max(0.02, (1.0 - 0.5 * k_v) * tr.var_vel)
                    tr.age_s = 0.0
                    tr.hits += 1
                    tr.last_cap_s = float(cap_s)
                elif len(self.tracks) < self.max_tracks:
                    self.tracks.append(
                        DynamicTrack(x=zx, y=zy, vx=0.0, vy=0.0, var_pos=0.02, var_vel=0.80, age_s=0.0, hits=1, last_cap_s=float(cap_s))
                    )

        # 3. Express top-2 nearest/confirmed tracks in rover's sensor-derived local frame.
        rx, ry, ryaw = float(occ_map.pose[0]), float(occ_map.pose[1]), float(occ_map.pose[2])
        c, s = math.cos(ryaw), math.sin(ryaw)

        def _sort_key(tr: DynamicTrack):
            dx, dy = tr.x - rx, tr.y - ry
            return (0 if tr.hits >= 2 else 1, math.hypot(dx, dy) + 0.4 * tr.age_s)

        ordered = sorted(self.tracks, key=_sort_key)[:2]
        out = np.zeros(DYN_TRACK_DIM, dtype=np.float32)
        for k, tr in enumerate(ordered):
            dx, dy = tr.x - rx, tr.y - ry
            rel_x = c * dx + s * dy
            rel_y = -s * dx + c * dy
            rel_vx = c * tr.vx + s * tr.vy
            rel_vy = -s * tr.vx + c * tr.vy
            base = k * 7
            out[base + 0] = min(1.0, tr.hits / 4.0)
            out[base + 1] = float(np.clip(rel_x, -1.5, 3.0))
            out[base + 2] = float(np.clip(rel_y, -2.0, 2.0))
            out[base + 3] = float(np.clip(rel_vx, -1.8, 1.8))
            out[base + 4] = float(np.clip(rel_vy, -1.8, 1.8))
            out[base + 5] = float(math.sqrt(tr.var_pos))
            out[base + 6] = float(tr.age_s)

        # Preserve unknown vs observed-free occupancy distinction in forward cone [0.15..0.95 m]
        dx_g = occ_map.grid_x - rx
        dy_g = occ_map.grid_y - ry
        loc_x = c * dx_g + s * dy_g
        loc_y = -s * dx_g + c * dy_g
        cone = (loc_x >= 0.15) & (loc_x <= 0.95) & (np.abs(loc_y) <= 0.30)
        if np.any(cone):
            unk_front = float(np.mean(np.abs(occ_map.log_odds[cone]) < 0.35))
        else:
            unk_front = 1.0
        out[14] = unk_front
        out[15] = 1.0 if integrity.camera_healthy else 0.0
        return out


def dev_confirm_d_manifest() -> List[dict]:
    """Brand-new independent Phase D confirmation panel (seeds 883000..883061).

    Completely disjoint from train_c, val_c, dev_v2, dev_confirm, dev_confirm_c,
    and sealed final (871072..871095). Includes crossing traffic, degraded lighting,
    outages, looming 64t & 80t, occluded blind spots, and static chicanes.
    """
    blocks = [
        ("warehouse_forklift_cross", "real_world", 120, range(883000, 883012)),
        ("corridor_pedestrian", "real_world", 96, range(883012, 883020)),
        ("looming_post_64", "rover_sim", 64, range(883020, 883028)),
        ("looming_post", "rover_sim", 80, range(883028, 883036)),
        ("night_mode", "real_world", 96, range(883036, 883044)),
        ("occluded_hazard", "rover_sim", 64, range(883044, 883050)),
        ("lab_glass_wall", "real_world", 80, range(883050, 883056)),
        ("freeze_outage_clear", "rover_sim", 64, range(883056, 883060)),
        ("chicane_slalom", "p69", 96, range(883060, 883064)),
    ]
    rows = []
    for sc, bk, ms, seeds in blocks:
        base_sc = "looming_post" if sc == "looming_post_64" else sc
        for sd in seeds:
            rows.append({
                "split": "dev_confirm_d", "scenario_label": sc, "scenario": base_sc,
                "backend": bk, "seed": int(sd), "max_steps": int(ms),
            })
    return rows


def _extract_episode_phase_d_features(row: dict) -> dict:
    """Replay one train_c/val_c episode deterministically to collect 29 extra Phase D dims."""
    sc = row["scenario"]
    seed = int(row["seed"])
    bk = row["backend"]
    ms = int(row["max_steps"])
    ticks = tuple(int(t) for t in row["ticks"])
    mode = row.get("policy_mode", "sensor_only")

    bel1 = SectorBelief(max_age_s=0.45)
    bel2 = FactorizedSpatialBelief(max_age_s=0.60)
    occ = SensorLocalOccupancyMap()
    vis = DualPathwayT4T5Vision()
    mon = ObservationIntegrityMonitor(max_freeze_probes=2)
    trk = ProbabilisticDynamicTracker()

    if mode == "bio_p712":
        _, _, arr = load_replay_assets(REPO_ROOT / "runs/p712-learning-gate/train_run/p712_weights.npz")
        ens, var, use_rec = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
        pl = MotionLatticePlanner(LatticePlannerConfig(mode="bio_terminal"))
    else:
        ens, var, use_rec = None, "none", False
        pl = MotionLatticePlanner(LatticePlannerConfig(mode="sensor_only"))

    hist24, hist_sp, hist_tk = [], [], []
    lstate = None
    last_cap = None
    prev_t = 0.0
    prev_action = "brake"
    vis_out = {"raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0, "lateral_imbalance": 0.0, "spatial_bio_13": (0.0,) * SPATIAL_BIO_DIM}
    ipm_out = {"obstacle_detected": False, "estimated_clearance_m": 4.0, "ipm_reliable": False}

    out_by_tick: Dict[int, dict] = {}
    ctx = build_scenario(sc, seed, env_mode=bk)
    with ctx as sim:
        obs = sim.observe()
        for step in range(ms):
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
            f24, lstate = extract_features_v3(obs, s1, s2, vis_out, ipm_out, lstate, dt)
            f24[14] = 0.0
            occ.update(obs, prev_action, s2, rep, compute_metrics=False)
            sp13 = np.asarray(vis_out.get("spatial_bio_13", (0.0,) * SPATIAL_BIO_DIM), dtype=np.float32)
            tk16 = trk.step(obs, occ, rep, dt)

            hist24.append(f24)
            hist_sp.append(sp13)
            hist_tk.append(tk16)

            if step in ticks:
                seq24 = np.zeros((24, 24), dtype=np.float32)
                seq_sp = np.zeros((24, SPATIAL_BIO_DIM), dtype=np.float32)
                seq_tk = np.zeros((24, DYN_TRACK_DIM), dtype=np.float32)
                n_rec = min(24, len(hist24))
                seq24[-n_rec:] = np.stack(hist24[-n_rec:])
                seq_sp[-n_rec:] = np.stack(hist_sp[-n_rec:])
                seq_tk[-n_rec:] = np.stack(hist_tk[-n_rec:])
                out_by_tick[step] = {"X24": seq24, "sp13": seq_sp, "tk16": seq_tk}

            m4 = m8 = None
            if mode == "bio_p712" and step >= 8:
                seq24 = np.zeros((24, 24), dtype=np.float32)
                n_rec = min(24, len(hist24))
                seq24[-n_rec:] = np.stack(hist24[-n_rec:])
                raw = ens.predict_actions(seq24)
                from p6_closed_loop_pilot import build_p6_arbitration_inputs
                m4, m8 = build_p6_arbitration_inputs(raw, var, use_recovery=use_rec)

            act, _ = pl.step(obs, occ, s2, rep, vis_out, m4, m8, prev_action=prev_action, ipm_out=ipm_out)
            mon.record_action(act, outage_active=(not rep.camera_healthy))
            prev_action = act
            obs = sim.step(act)

    return {"seed": seed, "ticks": out_by_tick}


def augment_split(split_name: str, manifest_rows: List[dict], src_npz: Path, out_npz: Path, workers: int = 6) -> dict:
    """Attach exact matched Phase D feature matrices (B=37, C=40, D=53) to existing Phase C arrays."""
    t0 = time.perf_counter()
    with np.load(src_npz, allow_pickle=False) as d:
        src = {k: d[k] for k in d.files}

    with ProcessPoolExecutor(max_workers=workers) as pool:
        ep_outputs = {int(res["seed"]): res["ticks"] for res in pool.map(_extract_episode_phase_d_features, manifest_rows)}

    n_rows = len(src["X"])
    sp_arr = np.zeros((n_rows, 24, SPATIAL_BIO_DIM), dtype=np.float32)
    tk_arr = np.zeros((n_rows, 24, DYN_TRACK_DIM), dtype=np.float32)
    for i in range(n_rows):
        seed = int(src["episode_id"][i])
        tick = int(src["tick"][i])
        rec = ep_outputs[seed][tick]
        if not np.allclose(src["X"][i], rec["X24"], atol=1e-5):
            raise AssertionError(f"X_24x24 mismatch on split={split_name} seed={seed} tick={tick}")
        sp_arr[i] = rec["sp13"]
        tk_arr[i] = rec["tk16"]

    merged = dict(src)
    merged["X_sp13"] = sp_arr
    merged["X_tk16"] = tk_arr
    write_arrays(out_npz, merged)
    return {
        "split": split_name,
        "npz": str(out_npz.relative_to(REPO_ROOT)),
        "sha256": sha256_file(out_npz),
        "rows": n_rows,
        "x24_parity_verified": True,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-c-dir", type=Path, default=REPO_ROOT / "runs/p712-phase-c")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/p712-phase-d")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    splits = phase_c_splits()
    write_json(args.out_dir / "dev_confirm_d_manifest.json", dev_confirm_d_manifest())
    tr_rep = augment_split("train_d", splits["train_c"], args.phase_c_dir / "train_c.npz", args.out_dir / "train_d.npz", workers=args.workers)
    va_rep = augment_split("val_d", splits["val_c"], args.phase_c_dir / "val_c.npz", args.out_dir / "val_d.npz", workers=args.workers)
    rep = {"train_d": tr_rep, "val_d": va_rep}
    write_json(args.out_dir / "phase_d_feature_audit.json", rep)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
