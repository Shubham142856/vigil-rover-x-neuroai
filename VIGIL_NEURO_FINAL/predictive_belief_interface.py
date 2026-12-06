"""Gate 3 Shared Physical + Biological Predictive Belief Interface (Eqs. 1-6).

Consolidates existing verified VIGIL assets WITHOUT duplicating core algorithms:
  - Camera contract: stabilized-horizon camera pitch = 0.0 (P0-1)
  - Occupancy map: ExperimentalP02OccupancyMap with P0_2b_LocalClear (no global n_clip >= 35 freeze)
  - Ego-motion-compensated biological vision: DualPathwayT4T5Vision (Eq. 3)
  - Heading & world-sector uncertainty: FactorizedSpatialBelief
  - Constant-velocity predictive dynamic tracker: ProbabilisticDynamicTracker (Eq. 4)

Adds ONLY the missing connective tissue:
  1. Matched tracker conditioning modes (`conventional_kalman` vs `bio_motion_conditioned`)
     operating under identical zero-oracle sensor observations and camera-true extrinsics.
  2. Explicit Eq. 2 spatial belief channels [p_s, p_d, u, a] over the 2D local grid.
  3. Action-conditioned space-time collision risk R(a) (Eq. 5) intersecting predicted
     candidate footprint poses q_{t+k}^a with future propagated track distributions O_{t+k}.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np

from blindspot_dataset import ORACLE_KEYS
from e4_bio_crossing_features import CAND_DIM, PREFIX_TICKS, STATE_DIM
from e4_experiment_p02_occupancy import ExperimentalP02OccupancyMap, P02_ARMS, _detect_flat_cam_pitch
from p712_phase_d_belief import DYN_TRACK_DIM, DynamicTrack, ProbabilisticDynamicTracker
from t4_t5_vision import DEFAULT_CX, DEFAULT_FX, DualPathwayT4T5Vision

PRED_STATE_DIM = STATE_DIM + DYN_TRACK_DIM   # 155 + 16 = 171 (zero oracle)
PRED_CAND_DIM = CAND_DIM + 4                 # 14 + 4 space-time dynamic risk features = 18


@dataclass(frozen=True)
class PredictiveTrackerConfig:
    """Configuration for matched conventional vs biologically conditioned predictive belief."""

    mode: str = "bio_motion_conditioned"  # "conventional_kalman" | "bio_motion_conditioned"
    stabilized_horizon: bool = True
    actor_radius_m: float = 0.14
    rover_radius_m: float = 0.125
    horizon_ticks: int = 20               # 1.00 s @ 20 Hz control period
    dt_s: float = 0.05
    q_acc_m2_s3: float = 0.16             # Matches p712_phase_d_belief.py line 127


class SharedPredictiveBeliefEngine:
    """Unifies P0-1+LocalClear mapping, Phase D Kalman tracking, T4/T5 motion, and Eq. 5 R(a)."""

    def __init__(self, cfg: PredictiveTrackerConfig = PredictiveTrackerConfig()):
        if cfg.mode not in ("conventional_kalman", "bio_motion_conditioned"):
            raise ValueError(f"Unknown tracker mode: {cfg.mode!r}")
        self.cfg = cfg
        local_clear_cfg = next(c for c in P02_ARMS if c.name == "P0_2b_LocalClear")
        self.occ_map = ExperimentalP02OccupancyMap(
            x_min=-0.45,
            x_max=2.05,
            y_min=-1.15,
            y_max=1.15,
            res_m=0.03,
            p02_cfg=local_clear_cfg,
        )
        self.tracker = ProbabilisticDynamicTracker(max_tracks=4, assoc_gate_m=0.36, max_age_s=1.2)
        self.vis = DualPathwayT4T5Vision()
        self._last_cap_s: Optional[float] = None
        self.last_vis_out: dict = {
            "raw_lplc2": 0.0,
            "residual_lplc2": 0.0,
            "residual_lc4": 0.0,
            "lateral_imbalance": 0.0,
            "spatial_bio_13": np.zeros(13, dtype=np.float32),
        }
        self.track_dyn_weights: List[float] = []
        self._track_anchors: Dict[int, Tuple[float, float]] = {}
        self._next_track_uid: int = 0
        self.last_step_ms: Dict[str, float] = {}

    def reset(self) -> None:
        local_clear_cfg = self.occ_map.p02_cfg
        self.occ_map = ExperimentalP02OccupancyMap(
            x_min=-0.45,
            x_max=2.05,
            y_min=-1.15,
            y_max=1.15,
            res_m=0.03,
            p02_cfg=local_clear_cfg,
        )
        self.tracker.reset()
        self.vis.reset()
        self._last_cap_s = None
        self.last_vis_out = {
            "raw_lplc2": 0.0,
            "residual_lplc2": 0.0,
            "residual_lc4": 0.0,
            "lateral_imbalance": 0.0,
            "spatial_bio_13": np.zeros(13, dtype=np.float32),
        }
        self.track_dyn_weights = []
        self._track_anchors = {}
        self._next_track_uid = 0
        self.last_step_ms = {}

    @staticmethod
    def _track_camera_sector(rel_x: float, rel_y: float) -> Optional[int]:
        """Map local track (rel_x, rel_y) into DualPathwayT4T5Vision sector 0=L, 1=C, 2=R."""
        if rel_x <= 0.05:
            return None
        u = DEFAULT_CX - DEFAULT_FX * (rel_y / rel_x)
        if u < 0.0 or u >= 127.0:
            return None
        if u < 42.0:
            return 0  # Left
        if u < 84.0:
            return 1  # Center
        return 2      # Right

    def _condition_tracks(self, vis_out: dict) -> Tuple[List[DynamicTrack], List[float]]:
        """Condition dynamic track probability and velocity on Kalman kinematics or biological T4/T5 motion."""
        rx, ry, ryaw = float(self.occ_map.pose[0]), float(self.occ_map.pose[1]), float(self.occ_map.pose[2])
        c, s = math.cos(ryaw), math.sin(ryaw)
        sp13 = np.asarray(vis_out.get("spatial_bio_13", np.zeros(13)), dtype=np.float64)
        res_h = sp13[0:3]
        res_e = sp13[3:6]
        lplc2 = float(vis_out.get("residual_lplc2", 0.0))

        # Assign monotonic deterministic track UIDs so freed DynamicTrack heap addresses (id(tr))
        # can never collide across allocations, workers, or PYTHONHASHSEED values.
        live_ids = set()
        for tr in self.tracker.tracks:
            tid = getattr(tr, "_vigil_uid", None)
            if tid is None:
                self._next_track_uid += 1
                tid = self._next_track_uid
                setattr(tr, "_vigil_uid", tid)
            live_ids.add(tid)
            if tid not in self._track_anchors:
                self._track_anchors[tid] = (float(tr.x), float(tr.y))
        for old_tid in list(self._track_anchors.keys()):
            if old_tid not in live_ids:
                del self._track_anchors[old_tid]

        conditioned: List[DynamicTrack] = []
        weights: List[float] = []
        for tr in self.tracker.tracks:
            speed = math.hypot(tr.vx, tr.vy)
            tid = int(getattr(tr, "_vigil_uid"))
            ax0, ay0 = self._track_anchors.get(tid, (float(tr.x), float(tr.y)))
            net_disp = math.hypot(float(tr.x) - ax0, float(tr.y) - ay0)
            dx, dy = tr.x - rx, tr.y - ry
            rel_x = c * dx + s * dy
            rel_y = -s * dx + c * dy
            tr_copy = DynamicTrack(
                x=tr.x,
                y=tr.y,
                vx=tr.vx,
                vy=tr.vy,
                var_pos=tr.var_pos,
                var_vel=tr.var_vel,
                age_s=tr.age_s,
                hits=tr.hits,
                last_cap_s=tr.last_cap_s,
            )

            if self.cfg.mode == "conventional_kalman":
                # Pure Phase D Kalman motion confirmation requiring real sustained displacement (ignores stationary walls)
                if tr.hits >= 3 and net_disp >= 0.12 and speed >= 0.25:
                    w = min(0.95, 0.45 + 0.12 * min(tr.hits, 4))
                else:
                    w = 0.05
            else:
                sec = self._track_camera_sector(rel_x, rel_y)
                sec_e = float(res_e[sec]) if sec is not None else float(np.mean(res_e))
                sec_h = float(res_h[sec]) if sec is not None else 0.0
                # Calibrated against static-corridor noise floor (va_static_ctrl p90: res_e=1.60, |res_h|=1.19)
                bio_motion_present = (sec_e >= 2.2) or (abs(sec_h) >= 1.6) or (lplc2 >= 0.30)
                if tr.hits >= 2 and net_disp >= 0.08 and speed >= 0.20:
                    w = min(0.98, 0.50 + 0.12 * min(tr.hits, 4) + (0.18 if bio_motion_present else 0.0))
                elif bio_motion_present and (net_disp >= 0.05 or speed >= 0.22):
                    w = min(0.85, 0.40 + 0.10 * min(tr.hits, 4))
                else:
                    # Damp static-wall centroid jitter so stationary corners never sweep falsely across empty corridors
                    tr_copy.vx *= 0.20
                    tr_copy.vy *= 0.20
                    w = 0.05

            w *= math.exp(-tr.age_s / 0.8)
            conditioned.append(tr_copy)
            weights.append(float(np.clip(w, 0.0, 1.0)))

        return conditioned, weights

    def step(
        self,
        obs: dict,
        prev_action: str,
        belief_snap: dict,
        integrity,
        dt: float = 0.05,
    ) -> dict:
        """Advance perception, occupancy, dynamic tracker, and biological conditioning under zero oracle."""
        if not ORACLE_KEYS.isdisjoint(obs):
            bad = sorted(ORACLE_KEYS.intersection(obs.keys()))
            raise AssertionError(f"Oracle keys forbidden at SharedPredictiveBeliefEngine: {bad}")

        t0 = perf_counter()
        cap_s = obs.get("capture_s")
        is_fresh = bool(getattr(integrity, "camera_healthy", False) and cap_s is not None and cap_s != self._last_cap_s)
        if is_fresh:
            gy_eff = 0.0 if self.cfg.stabilized_horizon else float(getattr(integrity, "imu_gyro_y", 0.0))
            self.last_vis_out = self.vis.step(
                obs["rgb"],
                dt=0.10,
                gyro_z_rad_s=float(getattr(integrity, "imu_gyro_z", 0.0)),
                gyro_y_rad_s=gy_eff,
            )
            self._last_cap_s = cap_s
        t_vis = (perf_counter() - t0) * 1000.0

        t1 = perf_counter()
        self.occ_map.update(obs, prev_action, belief_snap, integrity, compute_metrics=False)
        t_occ = (perf_counter() - t1) * 1000.0

        # Ensure Phase D ProbabilisticDynamicTracker receives camera-true pitch=0.0 on stabilized renders
        t2 = perf_counter()
        if self.cfg.stabilized_horizon:
            with patch("p712_phase_d_belief.detect_column_ground_points", _detect_flat_cam_pitch):
                tk16 = self.tracker.step(obs, self.occ_map, integrity, dt)
        else:
            tk16 = self.tracker.step(obs, self.occ_map, integrity, dt)

        cond_tracks, cond_weights = self._condition_tracks(self.last_vis_out)
        self.track_dyn_weights = cond_weights
        t_trk = (perf_counter() - t2) * 1000.0

        self.last_step_ms = {
            "vision_ms": round(t_vis, 3),
            "occ_ms": round(t_occ, 3),
            "tracker_ms": round(t_trk, 3),
            "total_ms": round(t_vis + t_occ + t_trk, 3),
        }
        return {
            "is_fresh": is_fresh,
            "vis_out": self.last_vis_out,
            "tk16": tk16,
            "tracks": cond_tracks,
            "dyn_weights": cond_weights,
            "timing_ms": dict(self.last_step_ms),
        }

    def belief_channels(self, now: Optional[float] = None) -> Dict[str, np.ndarray]:
        """Return Eq. 2 spatial memory channels [p_s, p_d, u, a] over the local 2D grid."""
        if now is None:
            now = 0.0 if self.occ_map.last_time_s is None else self.occ_map.last_time_s
        p_s = self.occ_map.occupancy_probs
        st = self.occ_map.cell_states(now)
        p_clip = np.clip(p_s, 1e-6, 1.0 - 1e-6)
        u = np.where(st == 0, 1.0, -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip)))
        a = np.where(np.isfinite(self.occ_map.last_obs_s), np.maximum(0.0, now - self.occ_map.last_obs_s), np.inf)

        # Render current dynamic track Gaussian posterior probability p_d(c)
        p_d = np.zeros_like(p_s, dtype=np.float32)
        cond_tracks, cond_weights = self._condition_tracks(self.last_vis_out)
        for tr, w in zip(cond_tracks, cond_weights):
            if w <= 0.05:
                continue
            r2 = (self.occ_map.grid_x - tr.x) ** 2 + (self.occ_map.grid_y - tr.y) ** 2
            sig2 = max(0.02, tr.var_pos + self.cfg.actor_radius_m ** 2)
            p_tr = float(w) * np.exp(-0.5 * r2 / sig2).astype(np.float32)
            p_d = 1.0 - (1.0 - p_d) * (1.0 - p_tr)

        return {"p_s": p_s, "p_d": p_d, "u": u, "a": a}

    def rollout_trajectory_xy(self, actions: Sequence[str], horizon: Optional[int] = None) -> np.ndarray:
        """Roll out differential-drive center pose (x, y) over K ticks matching sensor_occupancy_map."""
        h = int(self.cfg.horizon_ticks if horizon is None else horizon)
        seq = list(actions[:h])
        if len(seq) < h:
            seq.extend(["brake"] * (h - len(seq)))
        x = float(self.occ_map.pose[0])
        y = float(self.occ_map.pose[1])
        yaw = float(self.occ_map.pose[2])
        spd = float(self.occ_map.speed)
        pts = np.empty((h, 2), dtype=np.float64)
        for k, cmd in enumerate(seq):
            tgt = 0.35 if cmd == "forward" else (0.12 if cmd == "slow" else 0.0)
            sgn = 1.0 if cmd == "left" else (-1.0 if cmd == "right" else 0.0)
            next_spd = spd + max(-0.04, min(0.04, tgt - spd))
            travel = 0.025 * (spd + next_spd)
            mid_yaw = yaw + 0.025 * sgn
            x += travel * math.cos(mid_yaw)
            y += travel * math.sin(mid_yaw)
            yaw = ((yaw + 0.05 * sgn + math.pi) % (2.0 * math.pi)) - math.pi
            spd = next_spd
            pts[k, 0] = x
            pts[k, 1] = y
        return pts

    def predict_spacetime_risk(
        self,
        actions: Sequence[str],
        now: Optional[float] = None,
        horizon: Optional[int] = None,
    ) -> Dict[str, float]:
        """Compute Eq. 5 action-conditioned space-time risk R(a) combining static map + future O_{t+k}."""
        if now is None:
            now = 0.0 if self.occ_map.last_time_s is None else self.occ_map.last_time_s
        h = int(self.cfg.horizon_ticks if horizon is None else horizon)
        seq = tuple(actions[:h])
        static_res = self.occ_map.evaluate_batch([("cand", seq)], now=now)[0][2]
        r_static = min(1.0, float(static_res["occupied_hits"]) / 6.0)

        traj_xy = self.rollout_trajectory_xy(seq, horizon=h)
        cond_tracks, cond_weights = self._condition_tracks(self.last_vis_out)
        taus = (np.arange(1, h + 1, dtype=np.float64)) * self.cfg.dt_s
        combined_rad = self.cfg.rover_radius_m + self.cfg.actor_radius_m

        surv_prob = 1.0
        min_dyn_dist = 4.0
        max_track_speed = 0.0
        for tr, w in zip(cond_tracks, cond_weights):
            max_track_speed = max(max_track_speed, math.hypot(tr.vx, tr.vy))
            # Project trajectories ONLY for confirmed dynamic tracks (w >= 0.30); stationary walls use static EDT/occupancy
            if w < 0.30:
                continue
            tx = tr.x + tr.vx * taus
            ty = tr.y + tr.vy * taus
            dists = np.hypot(traj_xy[:, 0] - tx, traj_xy[:, 1] - ty)
            min_dyn_dist = min(min_dyn_dist, float(np.min(dists)))
            # Bounded forward position uncertainty tube <= 0.24 m avoids artificial 1 m static bubbles
            var_k = tr.var_pos + (taus ** 2) * min(tr.var_vel, 0.25)
            sig_k = np.minimum(0.24, np.sqrt(np.maximum(1e-4, var_k)))
            excess = np.maximum(0.0, dists - combined_rad)
            step_hit_p = float(w) * np.exp(-0.5 * (excess / sig_k) ** 2)
            peak_p = float(np.max(step_hit_p))
            surv_prob *= max(0.0, 1.0 - min(0.99, peak_p))

        r_dyn = float(np.clip(1.0 - surv_prob, 0.0, 1.0))
        r_comb = float(min(1.0, max(r_static, r_dyn) + 0.25 * min(r_static, r_dyn)))
        return {
            "r_static": round(r_static, 5),
            "r_dyn_spacetime": round(r_dyn, 5),
            "r_combined": round(r_comb, 5),
            "min_dyn_dist_m": round(float(min_dyn_dist), 4),
            "max_track_speed_m_s": round(float(max_track_speed), 4),
        }

    def batch_predict_spacetime_risk(
        self,
        evaluated: Sequence[Tuple[str, Sequence[str], dict]],
        now: Optional[float] = None,
        horizon: Optional[int] = None,
    ) -> np.ndarray:
        """Vectorized Eq. 5 space-time risk matrix [N_cands, 4] reusing already-evaluated static results.

        Columns per candidate: [r_static, r_dyn_spacetime, r_combined, min_dyn_dist_m].
        """
        n_c = len(evaluated)
        out = np.zeros((n_c, 4), dtype=np.float32)
        if n_c == 0:
            return out
        out[:, 3] = 4.0

        h = int(self.cfg.horizon_ticks if horizon is None else horizon)
        cond_tracks, cond_weights = self._condition_tracks(self.last_vis_out)
        active = [(tr, w) for tr, w in zip(cond_tracks, cond_weights) if w >= 0.30]
        taus = np.arange(1, h + 1, dtype=np.float64) * self.cfg.dt_s
        combined_rad = self.cfg.rover_radius_m + self.cfg.actor_radius_m

        # Roll out all candidate XY trajectories in one batched pass
        trajs = np.stack([self.rollout_trajectory_xy(cmds, horizon=h) for _nm, cmds, _res in evaluated], axis=0)  # [N, H, 2]
        r_stat = np.array([min(1.0, float(res.get("occupied_hits", 0)) / 6.0) for _nm, _cmds, res in evaluated], dtype=np.float64)
        out[:, 0] = r_stat.astype(np.float32)

        if not active:
            out[:, 2] = r_stat.astype(np.float32)
            return out

        surv = np.ones(n_c, dtype=np.float64)
        min_d = np.full(n_c, 4.0, dtype=np.float64)
        for tr, w in active:
            tx = tr.x + tr.vx * taus  # [H]
            ty = tr.y + tr.vy * taus
            dists = np.hypot(trajs[:, :, 0] - tx[None, :], trajs[:, :, 1] - ty[None, :])  # [N, H]
            min_d = np.minimum(min_d, np.min(dists, axis=1))
            var_k = tr.var_pos + (taus ** 2) * min(tr.var_vel, 0.25)
            sig_k = np.minimum(0.24, np.sqrt(np.maximum(1e-4, var_k)))[None, :]
            excess = np.maximum(0.0, dists - combined_rad)
            peak_p = np.max(float(w) * np.exp(-0.5 * (excess / sig_k) ** 2), axis=1)
            surv *= np.maximum(0.0, 1.0 - np.minimum(0.99, peak_p))

        r_dyn = np.clip(1.0 - surv, 0.0, 1.0)
        r_comb = np.minimum(1.0, np.maximum(r_stat, r_dyn) + 0.25 * np.minimum(r_stat, r_dyn))
        out[:, 1] = r_dyn.astype(np.float32)
        out[:, 2] = r_comb.astype(np.float32)
        out[:, 3] = min_d.astype(np.float32)
        return out
