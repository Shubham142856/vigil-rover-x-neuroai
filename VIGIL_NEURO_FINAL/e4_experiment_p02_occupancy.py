"""Experiment P0-2: Isolated Factorial Audit of Occupancy Write Provenance & Static/Dynamic Split.

Builds directly on P0-1's camera-true flat pitch contract without modifying any frozen
baseline files, checkpoints, or sealed seeds. Isolates three physical mechanisms in a
structured ablation:
  - Factor A (dedup_hits): Per-capture hit deduplication (max weight per unique cell per
    frame, symmetric with `_mark_rays_free_batch`, eliminating `np.add.at` pileups up to +19.8).
  - Factor B (local_angular_clear): Remove the global `n_clip < 35` cutout while keeping the
    column-local +-3px exclusion mask around every detected hit or clipped column.
  - Factor D (split_static_dynamic): Eq. 7 belief factorization [p_s, p_d, u, a] routing
    obstacles entering previously verified empty floor into a fast-decaying dynamic channel
    (`p_d`, tau=0.65s, max_age=0.90s) while keeping static structures in persistent `p_s`
    (tau=5.0s, max_age=8.0s).

Evaluates across 16 funnel veto replays (+ physical_rollout safety check), 16 static P7.10
chicanes (80t), and 32 BIO-1 crossing validation episodes + 12 static controls.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e4_bio_crossing_eval as ev
from e4_bio_crossing_worlds import SEALED_SEEDS
from e4_crossing_capture_pose_replay import CKPT_PATH
from e4_crossing_clearance_replay import SCORED, SOURCE, physical_rollout
from e4_g41_evidence import archive_source
from ground_range_estimator import CAM_OFFSET_X_M
from p700_threat_loop_trial import chicane_layout
from p710_audit_observability import detect_column_ground_points as _ORIG_DETECT
import p710_matched_eval as pm
import sensor_occupancy_map as som
from t4_t5_vision import DEFAULT_CX, DEFAULT_FX


CLR_RUN = ev.ROOT / "runs" / "clearance-replay-20261203-180753-817063"
P710_WEIGHTS = ev.ROOT / "runs" / "p700-threat-loop" / "gpu" / "p700_weights.npz"


@dataclass(frozen=True)
class P02Config:
    """Explicit isolated ablation switches for Experiment P0-2."""

    name: str
    use_p01_pitch: bool = True
    dedup_hits: bool = False
    local_angular_clear: bool = False
    split_static_dynamic: bool = False
    # True Bayes Eq. 7 channel split preserving negative free priors & out-of-FOV safety:
    bayes_split: bool = False
    per_frame_hit_cap: Optional[float] = None
    dyn_decay_tau_s: float = 0.65
    dyn_max_age_s: float = 0.90
    dyn_max_log_odds: float = 2.2
    free_floor_confirm_lo: float = -0.90
    dyn_free_clear_mult: float = 1.5


P02_ARMS: Tuple[P02Config, ...] = (
    P02Config(name="P0_1", use_p01_pitch=True, dedup_hits=False, local_angular_clear=False, split_static_dynamic=False),
    P02Config(name="P0_2a_Dedup", use_p01_pitch=True, dedup_hits=True, local_angular_clear=False, split_static_dynamic=False),
    P02Config(name="P0_2b_LocalClear", use_p01_pitch=True, dedup_hits=False, local_angular_clear=True, split_static_dynamic=False),
    P02Config(name="P0_2ab_Sym", use_p01_pitch=True, dedup_hits=True, local_angular_clear=True, split_static_dynamic=False),
    P02Config(name="P0_2abd_Split", use_p01_pitch=True, dedup_hits=True, local_angular_clear=True, split_static_dynamic=True),
    P02Config(
        name="P0_2_Cap35",
        use_p01_pitch=True,
        dedup_hits=True,
        local_angular_clear=True,
        split_static_dynamic=False,
        per_frame_hit_cap=3.5,
    ),
    P02Config(
        name="P0_2_BayesSplit",
        use_p01_pitch=True,
        dedup_hits=True,
        local_angular_clear=True,
        split_static_dynamic=False,
        bayes_split=True,
        per_frame_hit_cap=3.5,
        dyn_max_log_odds=3.0,
        free_floor_confirm_lo=-0.90,
        dyn_free_clear_mult=2.2,
    ),
)


def _detect_flat_cam_pitch(
    obs: dict,
    pose_xyy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    pitch_rad: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Pass camera-true flat pitch=0.0 matching PyBullet stabilized computeViewMatrix extrinsics."""
    del pitch_rad
    return _ORIG_DETECT(obs, pose_xyy=pose_xyy, pitch_rad=0.0)


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -8.0, 8.0)))


class ExperimentalP02OccupancyMap(som.SensorLocalOccupancyMap):
    """Non-invasive experimental subclass implementing P0-2 factors A, B, and D."""

    def __init__(self, *args, p02_cfg: P02Config = P02_ARMS[0], **kwargs):
        super().__init__(*args, **kwargs)
        self.p02_cfg = p02_cfg
        # Separate Eq. 7 static/dynamic channels & verified-empty floor prior when split_static_dynamic=True
        self.static_log_odds = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.static_last_obs_s = np.full((self.nx, self.ny), -np.inf, dtype=np.float32)
        self.dyn_log_odds = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.dyn_last_obs_s = np.full((self.nx, self.ny), -np.inf, dtype=np.float32)
        self.known_free_floor = np.zeros((self.nx, self.ny), dtype=bool)
        self.dynamic_flagged = np.zeros((self.nx, self.ny), dtype=bool)
        # Diagnostics for experimental provenance auditing
        self.frame_hit_writes_raw = 0
        self.frame_hit_writes_dedup = 0
        self.frame_global_cutouts_avoided = 0

    def _sync_combined_view(self) -> None:
        """Keep legacy `log_odds` and `last_obs_s` synchronized with split Eq. 7 channels."""
        if not self.p02_cfg.split_static_dynamic:
            return
        self.log_odds = np.where(
            self.dyn_log_odds >= 0.405,
            np.maximum(self.static_log_odds, self.dyn_log_odds),
            self.static_log_odds,
        ).astype(np.float32)
        self.last_obs_s = np.maximum(self.static_last_obs_s, self.dyn_last_obs_s).astype(np.float32)

    def belief_channels(self, now: float) -> Dict[str, np.ndarray]:
        """Expose Eq. 7 [p_s, p_d, u, a] channels explicitly for analysis."""
        p_comb = self.occupancy_probs
        u_ent = -(
            np.clip(p_comb, 1e-6, 1.0 - 1e-6) * np.log2(np.clip(p_comb, 1e-6, 1.0 - 1e-6))
            + (1.0 - np.clip(p_comb, 1e-6, 1.0 - 1e-6)) * np.log2(1.0 - np.clip(p_comb, 1e-6, 1.0 - 1e-6))
        )
        ages = np.where(np.isfinite(self.last_obs_s), np.maximum(0.0, now - self.last_obs_s), np.inf)
        if self.p02_cfg.bayes_split:
            p_s = np.where(~self.dynamic_flagged, p_comb, 0.5 * p_comb)
            p_d = np.where(self.dynamic_flagged, p_comb, 0.0)
            return {"p_s": p_s, "p_d": p_d, "u": u_ent, "a": ages}
        if not self.p02_cfg.split_static_dynamic:
            return {"p_s": p_comb, "p_d": np.zeros_like(p_comb), "u": u_ent, "a": ages}
        return {
            "p_s": _sigmoid_arr(self.static_log_odds),
            "p_d": _sigmoid_arr(self.dyn_log_odds),
            "u": u_ent,
            "a": ages,
        }

    def cell_states(self, now: float) -> np.ndarray:
        """Return 0=unknown/stale, 1=observed_free, 2=occupied respecting split static/dynamic TTLs."""
        if not self.p02_cfg.split_static_dynamic:
            return super().cell_states(now)
        p_s = _sigmoid_arr(self.static_log_odds)
        age_s = np.where(np.isfinite(self.static_last_obs_s), np.maximum(0.0, now - self.static_last_obs_s), np.inf)
        p_d = _sigmoid_arr(self.dyn_log_odds)
        age_d = np.where(np.isfinite(self.dyn_last_obs_s), np.maximum(0.0, now - self.dyn_last_obs_s), np.inf)

        out = np.zeros((self.nx, self.ny), dtype=np.uint8)
        fresh_free = (age_s <= self.max_age_s) & (p_s < 0.35)
        occ_s = (age_s <= max(self.max_age_s, 8.0)) & (p_s >= 0.60)
        occ_d = (age_d <= self.p02_cfg.dyn_max_age_s) & (p_d >= 0.60)
        out[fresh_free] = 1
        out[occ_s | occ_d] = 2
        return out

    def _mark_rays_free_batch(
        self,
        x0: float,
        y0: float,
        x1s: np.ndarray,
        y1s: np.ndarray,
        now: float,
        log_delta: float = -0.60,
    ) -> None:
        if self.p02_cfg.bayes_split:
            if len(x1s) == 0:
                return
            dists = np.hypot(x1s - x0, y1s - y0)
            max_steps = max(2, int(math.ceil(float(np.max(dists)) / (0.65 * self.res_m))))
            ts = np.linspace(0.0, 1.0, max_steps, endpoint=False)[None, :]
            rx = x0 + (x1s - x0)[:, None] * ts
            ry = y0 + (y1s - y0)[:, None] * ts
            ix = np.floor((rx.ravel() - self.x_min) / self.res_m).astype(np.int32)
            iy = np.floor((ry.ravel() - self.y_min) / self.res_m).astype(np.int32)
            ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            if np.any(ok):
                flat = np.unique(ix[ok] * self.ny + iy[ok])
                ux, uy = flat // self.ny, flat % self.ny
                # Apply accelerated clearing ONLY to corridor cells already observed dynamically occupied
                eff_d = np.where(self.dynamic_flagged[ux, uy], self.p02_cfg.dyn_free_clear_mult * log_delta, log_delta)
                self.log_odds[ux, uy] = np.maximum(-4.0, self.log_odds[ux, uy] + eff_d)
                self.last_obs_s[ux, uy] = now
                self.known_free_floor[ux, uy] |= (self.log_odds[ux, uy] <= self.p02_cfg.free_floor_confirm_lo)
                self.dynamic_flagged[ux, uy] &= (self.log_odds[ux, uy] >= 0.0)
            return
        if not self.p02_cfg.split_static_dynamic:
            super()._mark_rays_free_batch(x0, y0, x1s, y1s, now, log_delta=log_delta)
            return
        if len(x1s) == 0:
            return
        dists = np.hypot(x1s - x0, y1s - y0)
        max_steps = max(2, int(math.ceil(float(np.max(dists)) / (0.65 * self.res_m))))
        ts = np.linspace(0.0, 1.0, max_steps, endpoint=False)[None, :]
        rx = x0 + (x1s - x0)[:, None] * ts
        ry = y0 + (y1s - y0)[:, None] * ts
        ix = np.floor((rx.ravel() - self.x_min) / self.res_m).astype(np.int32)
        iy = np.floor((ry.ravel() - self.y_min) / self.res_m).astype(np.int32)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        if np.any(ok):
            flat = np.unique(ix[ok] * self.ny + iy[ok])
            ux, uy = flat // self.ny, flat % self.ny
            self.static_log_odds[ux, uy] = np.maximum(-4.0, self.static_log_odds[ux, uy] + log_delta)
            self.static_last_obs_s[ux, uy] = now
            self.known_free_floor[ux, uy] |= (self.static_log_odds[ux, uy] <= self.p02_cfg.free_floor_confirm_lo)
            # Clear transient dynamic occupancy faster on confirmed unobstructed rays
            self.dyn_log_odds[ux, uy] = np.maximum(
                0.0, self.dyn_log_odds[ux, uy] + self.p02_cfg.dyn_free_clear_mult * log_delta
            )
            self.dyn_last_obs_s[ux, uy] = now
            self._sync_combined_view()

    def update(
        self,
        obs: dict,
        prev_action: str,
        belief_snap: dict,
        integrity,
        compute_metrics: bool = True,
    ) -> dict:
        """Execute baseline-equivalent pose/decay/tactile/camera update with isolated P0-2 factors."""
        now = float(obs["time_s"])
        dt = 0.05 if self.last_time_s is None else max(0.0, now - self.last_time_s)
        self.last_time_s = now

        spd_cmd = {"forward": 0.35, "slow": 0.12}.get(prev_action, 0.0)
        yaw_cmd = {"left": 1.0, "right": -1.0}.get(prev_action, 0.0)
        if self.was_touching:
            spd_cmd = yaw_cmd = 0.0
        w_left = bool(obs.get("whisker_left"))
        w_right = bool(obs.get("whisker_right"))
        self.was_touching = bool(w_left or w_right)

        old_speed = self.speed
        measured = obs.get("encoder_speed_m_s")
        if measured is not None and np.isfinite(measured):
            self.speed = float(measured)
        else:
            self.speed = float(old_speed + np.clip(spd_cmd - old_speed, -0.8 * dt, 0.8 * dt))

        old_yaw = float(self.pose[2])
        snap_yaw = belief_snap.get("yaw_est_rad")
        if snap_yaw is not None and np.isfinite(snap_yaw):
            new_yaw = float(som._wrap(float(snap_yaw)))
        else:
            gz = getattr(integrity, "imu_gyro_z", None)
            dyaw = float(gz) * dt if (getattr(integrity, "imu_available", False) and gz is not None) else yaw_cmd * dt
            new_yaw = float(som._wrap(old_yaw + dyaw))
        mid_yaw = old_yaw + 0.5 * som._wrap(new_yaw - old_yaw)
        step_dist = 0.5 * (old_speed + self.speed) * dt
        self.pose[0] += step_dist * math.cos(mid_yaw)
        self.pose[1] += step_dist * math.sin(mid_yaw)
        self.pose[2] = new_yaw
        self.heading_unc_rad = float(belief_snap.get("heading_uncertainty_rad", 0.03))

        if getattr(integrity, "imu_available", False):
            gy = float(getattr(integrity, "imu_gyro_y", 0.0))
            self.pitch_rad = float(np.clip(0.90 * self.pitch_rad + gy * dt, -0.18, 0.18))
        else:
            self.pitch_rad *= math.exp(-dt / 0.5)

        if dt > 0.0:
            decay_s = float(math.exp(-dt / self.decay_tau_s))
            if self.p02_cfg.split_static_dynamic:
                self.static_log_odds *= decay_s
                self.dyn_log_odds *= float(math.exp(-dt / self.p02_cfg.dyn_decay_tau_s))
                self._sync_combined_view()
            else:
                self.log_odds *= decay_s

        # Tactile bumper hits remain strictly conservative across all configurations
        cy, sy = math.cos(new_yaw), math.sin(new_yaw)
        for is_hit, lat_off in ((w_left, +0.07), (w_right, -0.07)):
            if is_hit:
                for rx_off in (0.125, 0.165):
                    wx = self.pose[0] + rx_off * cy - lat_off * sy
                    wy = self.pose[1] + rx_off * sy + lat_off * cy
                    ix, iy, ok = self._to_idx(np.array([wx]), np.array([wy]))
                    if ok[0]:
                        if self.p02_cfg.split_static_dynamic:
                            self.static_log_odds[ix[0], iy[0]] = min(5.0, self.static_log_odds[ix[0], iy[0]] + 3.0)
                            self.static_last_obs_s[ix[0], iy[0]] = now
                            self._sync_combined_view()
                        else:
                            self.log_odds[ix[0], iy[0]] = min(5.0, self.log_odds[ix[0], iy[0]] + 3.0)
                            self.last_obs_s[ix[0], iy[0]] = now

        cam_ok = bool(
            getattr(integrity, "camera_healthy", False)
            and obs.get("capture_s") is not None
            and abs(float(obs.get("capture_s")) - now) <= 0.055
            and obs.get("capture_s") != self.last_capture_s
            and abs(float(getattr(integrity, "imu_gyro_y", 0.0))) <= 0.25
        )
        self.camera_healthy = bool(getattr(integrity, "camera_healthy", False))
        if not cam_ok:
            return self.representation_metrics(now) if compute_metrics else {}

        self.last_capture_s = float(obs["capture_s"])
        det_pitch = 0.0 if self.p02_cfg.use_p01_pitch else self.pitch_rad
        det = _ORIG_DETECT(obs, pose_xyy=(self.pose[0], self.pose[1], new_yaw), pitch_rad=det_pitch)

        cam_x = self.pose[0] + CAM_OFFSET_X_M * cy
        cam_y = self.pose[1] + CAM_OFFSET_X_M * sy

        free_cols = det["free_cols"]
        hit_cols = det["hit_cols"]
        clipped_cols = det.get("clipped_cols")
        n_clip = 0 if clipped_cols is None else len(clipped_cols)

        # Factor B: keep local +-3px protection around hit & clipped columns, remove global n_clip >= 35 freeze
        allow_free = (len(free_cols) > 0) and (self.p02_cfg.local_angular_clear or n_clip < 35)
        if len(free_cols) > 0 and n_clip >= 35 and self.p02_cfg.local_angular_clear:
            self.frame_global_cutouts_avoided += 1
        if allow_free:
            blocked_cols = np.zeros(128, dtype=bool)
            for c_arr in (hit_cols, clipped_cols):
                if c_arr is not None and len(c_arr):
                    for col_idx in c_arr:
                        blocked_cols[max(0, int(col_idx) - 3) : min(128, int(col_idx) + 4)] = True
            fc_safe = [u for u in free_cols[::3] if not blocked_cols[int(u)]]
            if fc_safe:
                fc = np.asarray(fc_safe, dtype=np.float64)
                angs = new_yaw - np.arctan((fc - DEFAULT_CX) / DEFAULT_FX)
                self._mark_rays_free_batch(cam_x, cam_y, cam_x + 1.05 * np.cos(angs), cam_y + 1.05 * np.sin(angs), now, log_delta=-0.50)

        # 2. Obstacle-hit rays + Factor A per-capture hit deduplication
        pts = det["points_xy"]
        depths = det["hit_depth_m"]
        if len(pts):
            dx = pts[:, 0] - cam_x
            dy = pts[:, 1] - cam_y
            dist = np.hypot(dx, dy)
            ok_d = dist > 0.06
            if np.any(ok_d):
                ux = dx[ok_d] / dist[ok_d]
                uy = dy[ok_d] / dist[ok_d]
                free_end = np.maximum(0.0, dist[ok_d] - 0.10)
                has_free = free_end > 0.03
                if np.any(has_free):
                    self._mark_rays_free_batch(
                        cam_x,
                        cam_y,
                        cam_x + free_end[has_free] * ux[has_free],
                        cam_y + free_end[has_free] * uy[has_free],
                        now,
                        log_delta=-0.45,
                    )
                pts_ok = pts[ok_d]
                d_ok = depths[ok_d]
                w_hit = np.where(d_ok <= 0.90, 1.8, 1.1).astype(np.float32)

                all_ix: List[np.ndarray] = []
                all_iy: List[np.ndarray] = []
                all_wh: List[np.ndarray] = []
                for step_d in (0.0, 0.025):
                    hx = pts_ok[:, 0] + step_d * ux
                    hy = pts_ok[:, 1] + step_d * uy
                    ix, iy, ok_h = self._to_idx(hx, hy)
                    if np.any(ok_h):
                        all_ix.append(ix[ok_h])
                        all_iy.append(iy[ok_h])
                        all_wh.append(w_hit[ok_h])

                if all_ix:
                    cat_ix = np.concatenate(all_ix)
                    cat_iy = np.concatenate(all_iy)
                    cat_wh = np.concatenate(all_wh)
                    self.frame_hit_writes_raw += int(len(cat_ix))

                    if self.p02_cfg.dedup_hits:
                        # Deduplicate hit log-odds per cell per capture: either single max(wh) or bounded sum <= cap
                        flat_h = cat_ix * self.ny + cat_iy
                        uniq_flat, inv = np.unique(flat_h, return_inverse=True)
                        agg_wh = np.zeros(len(uniq_flat), dtype=np.float32)
                        if self.p02_cfg.per_frame_hit_cap is not None:
                            np.add.at(agg_wh, inv, cat_wh)
                            np.minimum(agg_wh, float(self.p02_cfg.per_frame_hit_cap), out=agg_wh)
                        else:
                            np.maximum.at(agg_wh, inv, cat_wh)
                        ux_h = uniq_flat // self.ny
                        uy_h = uniq_flat % self.ny
                        self.frame_hit_writes_dedup += int(len(uniq_flat))
                        if self.p02_cfg.bayes_split:
                            is_dyn = self.known_free_floor[ux_h, uy_h]
                            max_cap = np.where(is_dyn, self.p02_cfg.dyn_max_log_odds, 4.5).astype(np.float32)
                            self.log_odds[ux_h, uy_h] = np.clip(self.log_odds[ux_h, uy_h] + agg_wh, -4.0, max_cap)
                            self.last_obs_s[ux_h, uy_h] = now
                            self.dynamic_flagged[ux_h, uy_h] |= (is_dyn & (self.log_odds[ux_h, uy_h] >= 0.405))
                        elif self.p02_cfg.split_static_dynamic:
                            is_dyn = self.known_free_floor[ux_h, uy_h]
                            if np.any(is_dyn):
                                dx_u, dy_u, dw = ux_h[is_dyn], uy_h[is_dyn], agg_wh[is_dyn]
                                self.dyn_log_odds[dx_u, dy_u] = np.minimum(
                                    self.p02_cfg.dyn_max_log_odds, self.dyn_log_odds[dx_u, dy_u] + dw
                                )
                                self.dyn_last_obs_s[dx_u, dy_u] = now
                            if np.any(~is_dyn):
                                sx_u, sy_u, sw = ux_h[~is_dyn], uy_h[~is_dyn], agg_wh[~is_dyn]
                                self.static_log_odds[sx_u, sy_u] = np.clip(
                                    self.static_log_odds[sx_u, sy_u] + sw, -4.0, 4.5
                                )
                                self.static_last_obs_s[sx_u, sy_u] = now
                            self._sync_combined_view()
                        else:
                            self.log_odds[ux_h, uy_h] = np.clip(self.log_odds[ux_h, uy_h] + agg_wh, -4.0, 4.5)
                            self.last_obs_s[ux_h, uy_h] = now
                    else:
                        self.frame_hit_writes_dedup += int(len(cat_ix))
                        if self.p02_cfg.bayes_split:
                            np.add.at(self.log_odds, (cat_ix, cat_iy), cat_wh)
                            is_dyn = self.known_free_floor[cat_ix, cat_iy]
                            np.clip(self.log_odds, -4.0, 4.5, out=self.log_odds)
                            if np.any(is_dyn):
                                dx_u, dy_u = cat_ix[is_dyn], cat_iy[is_dyn]
                                self.log_odds[dx_u, dy_u] = np.minimum(self.p02_cfg.dyn_max_log_odds, self.log_odds[dx_u, dy_u])
                                self.dynamic_flagged[dx_u, dy_u] |= (self.log_odds[dx_u, dy_u] >= 0.405)
                            self.last_obs_s[cat_ix, cat_iy] = now
                        elif self.p02_cfg.split_static_dynamic:
                            # Preserved path if ever combined without dedup
                            is_dyn = self.known_free_floor[cat_ix, cat_iy]
                            if np.any(is_dyn):
                                np.add.at(self.dyn_log_odds, (cat_ix[is_dyn], cat_iy[is_dyn]), cat_wh[is_dyn])
                                np.clip(self.dyn_log_odds, 0.0, self.p02_cfg.dyn_max_log_odds, out=self.dyn_log_odds)
                                self.dyn_last_obs_s[cat_ix[is_dyn], cat_iy[is_dyn]] = now
                            if np.any(~is_dyn):
                                np.add.at(self.static_log_odds, (cat_ix[~is_dyn], cat_iy[~is_dyn]), cat_wh[~is_dyn])
                                np.clip(self.static_log_odds, -4.0, 4.5, out=self.static_log_odds)
                                self.static_last_obs_s[cat_ix[~is_dyn], cat_iy[~is_dyn]] = now
                            self._sync_combined_view()
                        else:
                            np.add.at(self.log_odds, (cat_ix, cat_iy), cat_wh)
                            np.clip(self.log_odds, -4.0, 4.5, out=self.log_odds)
                            self.last_obs_s[cat_ix, cat_iy] = now

        # 2b. Refresh ALREADY-occupied close obstacle cells aligned with clipped bottom-edge columns.
        # Under split_static_dynamic, refresh ONLY persistent static structures so departed actors do not lock.
        if clipped_cols is not None and len(clipped_cols):
            cc = np.asarray(clipped_cols, dtype=np.float64)[::2]
            if len(cc):
                angs_c = new_yaw - np.arctan((cc - DEFAULT_CX) / DEFAULT_FX)
                r_steps = np.array([0.12, 0.18, 0.24, 0.30], dtype=np.float64)
                cx_r = cam_x + np.cos(angs_c)[:, None] * r_steps[None, :]
                cy_r = cam_y + np.sin(angs_c)[:, None] * r_steps[None, :]
                ix_c, iy_c, ok_c = self._to_idx(cx_r.ravel(), cy_r.ravel())
                if np.any(ok_c):
                    ix_c, iy_c = ix_c[ok_c], iy_c[ok_c]
                    if self.p02_cfg.split_static_dynamic:
                        already_occ = (self.static_log_odds[ix_c, iy_c] >= 0.40) & (~self.known_free_floor[ix_c, iy_c])
                        if np.any(already_occ):
                            uo_x, uo_y = ix_c[already_occ], iy_c[already_occ]
                            self.static_log_odds[uo_x, uo_y] = np.minimum(4.5, self.static_log_odds[uo_x, uo_y] + 0.35)
                            self.static_last_obs_s[uo_x, uo_y] = now
                            self._sync_combined_view()
                    else:
                        if self.p02_cfg.bayes_split:
                            already_occ = (self.log_odds[ix_c, iy_c] >= 0.40) & (~self.dynamic_flagged[ix_c, iy_c])
                        else:
                            already_occ = self.log_odds[ix_c, iy_c] >= 0.40
                        if np.any(already_occ):
                            uo_x, uo_y = ix_c[already_occ], iy_c[already_occ]
                            self.log_odds[uo_x, uo_y] = np.minimum(4.5, self.log_odds[uo_x, uo_y] + 0.35)
                            self.last_obs_s[uo_x, uo_y] = now

        # Footprint beneath rover core chassis is free when no collision exists
        if not self.was_touching:
            fx = self.pose[0] + self._fp_x * cy - self._fp_y * sy
            fy = self.pose[1] + self._fp_x * sy + self._fp_y * cy
            ix, iy, ok = self._to_idx(fx, fy)
            if np.any(ok):
                ix, iy = ix[ok], iy[ok]
                if self.p02_cfg.split_static_dynamic:
                    non_obs = self.static_log_odds[ix, iy] < 0.25
                    ux_f, uy_f = ix[non_obs], iy[non_obs]
                    self.static_log_odds[ux_f, uy_f] = np.maximum(-4.0, self.static_log_odds[ux_f, uy_f] - 0.45)
                    self.static_last_obs_s[ux_f, uy_f] = now
                    self.known_free_floor[ux_f, uy_f] |= (self.static_log_odds[ux_f, uy_f] <= self.p02_cfg.free_floor_confirm_lo)
                    self.dyn_log_odds[ix, iy] = np.maximum(0.0, self.dyn_log_odds[ix, iy] - 0.65)
                    self._sync_combined_view()
                else:
                    non_obs = self.log_odds[ix, iy] < 0.25
                    self.log_odds[ix[non_obs], iy[non_obs]] = np.maximum(
                        -4.0, self.log_odds[ix[non_obs], iy[non_obs]] - 0.45
                    )
                    self.last_obs_s[ix[non_obs], iy[non_obs]] = now
                    if self.p02_cfg.bayes_split:
                        self.known_free_floor[ix[non_obs], iy[non_obs]] |= (
                            self.log_odds[ix[non_obs], iy[non_obs]] <= self.p02_cfg.free_floor_confirm_lo
                        )
                        self.dynamic_flagged[ix, iy] &= (self.log_odds[ix, iy] >= 0.0)

        return self.representation_metrics(now) if compute_metrics else {}


def _make_map_factory(cfg: P02Config):
    """Build a SensorLocalOccupancyMap factory bound to `cfg` without mutating frozen modules."""
    def _factory(*args, **kwargs):
        return ExperimentalP02OccupancyMap(*args, p02_cfg=cfg, **kwargs)
    return _factory


def _patch_occupancy_env(cfg: P02Config):
    """Context manager patching caller occupancy map constructors for an isolated P0-2 arm."""
    factory = _make_map_factory(cfg)
    stack = ExitStack()
    stack.enter_context(patch.object(som, "SensorLocalOccupancyMap", factory))
    stack.enter_context(patch.object(ev, "SensorLocalOccupancyMap", factory))
    stack.enter_context(patch.object(pm, "SensorLocalOccupancyMap", factory))
    return stack


def _eval_veto_replay_case(spec: dict, archived_report: dict, cfg: P02Config) -> dict:
    """Replay up to the archived funnel veto tick under P02Config and verify physical safety."""
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError("Sealed seed forbidden")
    target = int(archived_report["baseline"]["target"])
    decisions = archived_report["baseline"]["decisions"]
    history = [d["action"] for d in decisions[:target]]

    occ = ExperimentalP02OccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03, p02_cfg=cfg)
    sb = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon = ev.ObservationIntegrityMonitor()

    with ev.build_crossing_env(spec) as sim:
        prev = "brake"
        for t in range(target + 1):
            obs = sim.observe()
            ir = mon.step(obs, imu_enabled=True)
            bs = sb.update(
                obs,
                delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                action_cmd=prev,
            )
            occ.update(obs, prev, bs, ir, compute_metrics=False)
            if t < target:
                prev = history[t]
                sim.step(prev)
        now_val = float(obs["time_s"])
        res_fwd8 = occ.evaluate_batch([("fwd_8", SCORED)], now=now_val)[0][2]
        st_mat = occ.cell_states(now_val)
        wall_36_52_state = int(st_mat[36, 52]) if spec["name"] == "va_funnel_cross__approach_mid__gray__mR" else None
        cell_41_49_state = int(st_mat[41, 49]) if spec["name"] == "va_funnel_cross__approach_mid__gray__mR" else None
        state_at_target = sim.evaluator()

    phys = physical_rollout(spec, history, state_at_target)
    return {
        "name": spec["name"],
        "arm": cfg.name,
        "target_tick": target,
        "fwd8_safe": bool(res_fwd8["safe"]),
        "occupied_hits": int(res_fwd8["occupied_hits"]),
        "phys_end_contacts": int(phys["end_contacts"]),
        "phys_prefix_contacts": int(phys["prefix"]["contacts"]),
        "newly_unsafe_approval": bool(res_fwd8["safe"] and phys["end_contacts"] > 0),
        "wall_36_52_state": wall_36_52_state,
        "cell_41_49_state": cell_41_49_state,
        "raw_hit_writes": occ.frame_hit_writes_raw,
        "dedup_hit_writes": occ.frame_hit_writes_dedup,
        "global_cutouts_avoided": occ.frame_global_cutouts_avoided,
    }


def _worker_holdout_static(args: Tuple[int, P02Config]) -> dict:
    idx, cfg = args
    layout = chicane_layout(idx)
    with _patch_occupancy_env(cfg):
        rec = pm.run_matched_episode(
            "chicane_slalom",
            "lattice_sensor_only",
            77000 + idx,
            P710_WEIGHTS,
            "untouched",
            "holdout",
            80,
            layout,
        )
    rec["p02_arm"] = cfg.name
    rec["idx"] = idx
    return rec


def _worker_bio_episode(args: Tuple[dict, str, P02Config]) -> dict:
    spec, planner_arm, cfg = args
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError("Sealed seed forbidden")
    mode = "Full_T4T5" if planner_arm == "Full_T4T5" else None
    ckpt = CKPT_PATH if planner_arm == "Full_T4T5" else None
    with _patch_occupancy_env(cfg):
        res = ev.run_bio_crossing_episode(spec, planner_arm, mode=mode, ckpt_path=ckpt, deadline_ms=float("inf"))
    return {
        "name": spec["name"],
        "split": spec["split"],
        "layout_family": spec.get("layout_family"),
        "regime": spec.get("regime"),
        "planner_arm": planner_arm,
        "p02_arm": cfg.name,
        "cf_goal": bool(res["goal_reached"] and res["contacts"] == 0),
        "goal_reached": bool(res["goal_reached"]),
        "contacts": int(res["contacts"]),
        "contact_episode": bool(res["contact_episode"]),
        "contact_partners": list(res.get("contact_partners") or []),
        "final_dist_to_goal_m": float(res["final_dist_to_goal_m"]),
        "needless_stops": int(res["needless_stops"]),
        "delay_after_clearance_ticks": int(res["delay_after_clearance_ticks"]),
        "time_to_goal_ticks": res["time_to_goal_ticks"],
    }


def _agg_chic(rows: List[dict], cfg_name: str) -> dict:
    sub = [r for r in rows if r["p02_arm"] == cfg_name]
    return {
        "n": len(sub),
        "cf_goals": sum(1 for r in sub if r["collision_free_goal_completion"]),
        "b1_clear": sum(1 for r in sub if r.get("cleared_b1")),
        "b2_clear": sum(1 for r in sub if r.get("cleared_b2")),
        "contacts": sum(int(r["body_collisions"]) for r in sub),
        "stalls": sum(1 for r in sub if r.get("permanent_stall")),
    }


def _agg_bio(rows: List[dict], planner_arm: str, split: str, cfg_name: str) -> dict:
    sub = [r for r in rows if r["planner_arm"] == planner_arm and r["split"] == split and r["p02_arm"] == cfg_name]
    return {
        "n": len(sub),
        "cf_goals": sum(1 for r in sub if r["cf_goal"]),
        "contact_episodes": sum(1 for r in sub if r["contact_episode"]),
        "total_contacts": sum(r["contacts"] for r in sub),
        "moving_contact_eps": sum(1 for r in sub if "moving" in r["contact_partners"]),
        "static_contact_eps": sum(1 for r in sub if "static" in r["contact_partners"]),
        "mean_delay_after_clear_t": round(float(np.mean([r["delay_after_clearance_ticks"] for r in sub])), 2),
        "mean_needless_stops": round(float(np.mean([r["needless_stops"] for r in sub])), 2),
        "mean_final_dist_m": round(float(np.mean([r["final_dist_to_goal_m"] for r in sub])), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--arm", action="append", default=None, help="Optional subset of P02 arm names to run.")
    args = parser.parse_args()

    arms = [c for c in P02_ARMS if (not args.arm or c.name in args.arm)]
    if not arms:
        raise ValueError(f"No matching P02 arms for {args.arm}")

    out = ev.ROOT / "runs" / ("p02-occupancy-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=True)
    archive_source(out)
    (out / "command.txt").write_text(
        f"Set-Location D:\\rover\n.\\rover-python.ps1 VIGIL_NEURO_FINAL\\e4_experiment_p02_occupancy.py --workers {args.workers}\n",
        encoding="utf-8",
    )

    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    val_specs = manifest["val"]
    ctrl_specs = manifest["controls"]
    by_name = {s["name"]: s for s in val_specs}
    veto_pixels = json.loads((CLR_RUN / "veto_pixels.json").read_text(encoding="utf-8"))

    # 1. All 16 archived funnel vetoes across selected factorial P0-2 arms
    veto_by_arm: Dict[str, List[dict]] = {}
    veto_summary: Dict[str, dict] = {}
    for cfg in arms:
        rows = []
        for row in veto_pixels:
            nm = row["name"]
            archived = json.loads((CLR_RUN / f"{nm}.json").read_text(encoding="utf-8"))
            rows.append(_eval_veto_replay_case(by_name[nm], archived, cfg))
        veto_by_arm[cfg.name] = rows
        n_clr = sum(1 for r in rows if r["fwd8_safe"])
        n_unsafe = sum(1 for r in rows if r["newly_unsafe_approval"])
        wall_case = next((r for r in rows if r["name"] == "va_funnel_cross__approach_mid__gray__mR"), None)
        veto_summary[cfg.name] = {
            "vetoes_cleared_of_16": n_clr,
            "newly_unsafe_approvals": n_unsafe,
            "mean_occ_hits": round(float(np.mean([r["occupied_hits"] for r in rows])), 2),
            "total_raw_hit_writes": sum(r["raw_hit_writes"] for r in rows),
            "total_dedup_hit_writes": sum(r["dedup_hit_writes"] for r in rows),
            "total_global_cutouts_avoided": sum(r["global_cutouts_avoided"] for r in rows),
            "wall_36_52_state_at_mR68": wall_case["wall_36_52_state"] if wall_case else None,
            "cell_41_49_state_at_mR68": wall_case["cell_41_49_state"] if wall_case else None,
        }

    # Verify strict P0-1 parity against archived P0-1 result when P0_1 is in the run
    if "P0_1" in veto_summary:
        assert veto_summary["P0_1"]["vetoes_cleared_of_16"] == 4, veto_summary["P0_1"]
        assert veto_summary["P0_1"]["newly_unsafe_approvals"] == 0, veto_summary["P0_1"]

    # 2. Matched P7.10 static chicanes & BIO-1 val32 + controls12 across selected Planner_Only arms
    chic_jobs = [(i, cfg) for cfg in arms for i in range(16)]
    bio_jobs = [(sp, "Planner_Only", cfg) for cfg in arms for sp in (val_specs + ctrl_specs)]

    # Also test Full_T4T5_rep0 on first vs last arm to observe un-retrained shift
    t4_arms = [arms[0]] if len(arms) == 1 else [arms[0], arms[-1]]
    bio_jobs.extend((sp, "Full_T4T5", cfg) for cfg in t4_arms for sp in (val_specs + ctrl_specs))

    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        chic_rows = list(pool.map(_worker_holdout_static, chic_jobs))
        bio_rows = list(pool.map(_worker_bio_episode, bio_jobs))

    chic_summary = {cfg.name: _agg_chic(chic_rows, cfg.name) for cfg in arms}
    bio_summary: Dict[str, dict] = {"Planner_Only": {}, "Full_T4T5_rep0": {}}
    for cfg in arms:
        bio_summary["Planner_Only"][cfg.name] = {
            "val32": _agg_bio(bio_rows, "Planner_Only", "val", cfg.name),
            "controls12": _agg_bio(bio_rows, "Planner_Only", "controls", cfg.name),
        }
    for cfg in t4_arms:
        bio_summary["Full_T4T5_rep0"][cfg.name] = {
            "val32": _agg_bio(bio_rows, "Full_T4T5", "val", cfg.name),
            "controls12": _agg_bio(bio_rows, "Full_T4T5", "controls", cfg.name),
        }

    summary_payload = {
        "run_dir": out.relative_to(ev.ROOT).as_posix(),
        "funnel_veto_replay_16": veto_summary,
        "static_chicane_holdout16_80t": chic_summary,
        "bio_val32_and_controls12": bio_summary,
    }

    lines = [f"run_dir={summary_payload['run_dir']}"]
    lines.append("=== Funnel Vetoes (16 cases, safe phys check) ===")
    for cfg in arms:
        vs = veto_summary[cfg.name]
        lines.append(
            f"  {cfg.name}: cleared={vs['vetoes_cleared_of_16']}/16 newly_unsafe={vs['newly_unsafe_approvals']} "
            f"mean_occ_hits={vs['mean_occ_hits']} writes={vs['total_dedup_hit_writes']}/{vs['total_raw_hit_writes']} "
            f"cutouts_avoided={vs['total_global_cutouts_avoided']} wall[36,52]={vs['wall_36_52_state_at_mR68']} "
            f"cell[41,49]={vs['cell_41_49_state_at_mR68']}"
        )
    lines.append("=== Static Chicane Holdout (16 cases, 80t) ===")
    for cfg in arms:
        lines.append(f"  {cfg.name}: {chic_summary[cfg.name]}")
    lines.append("=== BIO-1 Val32 + Controls12 (Planner_Only) ===")
    for cfg in arms:
        d = bio_summary["Planner_Only"][cfg.name]
        lines.append(f"  {cfg.name} val32: {d['val32']}")
        lines.append(f"  {cfg.name} ctrl12: {d['controls12']}")
    lines.append("=== BIO-1 Val32 + Controls12 (Full_T4T5_rep0 frozen weights) ===")
    for cfg in t4_arms:
        d = bio_summary["Full_T4T5_rep0"][cfg.name]
        lines.append(f"  {cfg.name} val32: {d['val32']}")
        lines.append(f"  {cfg.name} ctrl12: {d['controls12']}")

    (out / "results.json").write_text(
        json.dumps({"summary": summary_payload, "veto_by_arm": veto_by_arm, "chicane_rows": chic_rows, "bio_rows": bio_rows}, indent=2),
        encoding="utf-8",
    )
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    hashes = {p.relative_to(ev.ROOT).as_posix(): ev._sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256.json"}
    (out / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
