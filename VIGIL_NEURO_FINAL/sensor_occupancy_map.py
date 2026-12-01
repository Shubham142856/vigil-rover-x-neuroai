"""Task 3: Pure Sensor-Derived 2D Local Bayesian Occupancy Map (Free, Occupied, Unknown & Age).

Maintains a metric 2D world-frame occupancy grid in the rover's estimated odometric frame
using strictly onboard camera RGB, odometry/IMU/encoder motion, heading estimate, and
tactile whiskers (zero simulator oracle pose or geometry keys).
"""
from __future__ import annotations

import math
from copy import deepcopy
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from ground_range_estimator import CAM_HEIGHT_M, CAM_OFFSET_X_M, CAM_TILT_DOWN_RAD
from p710_audit_observability import detect_column_ground_points
from t4_t5_vision import DEFAULT_CX, DEFAULT_FX

_EPS = 1e-6


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


@lru_cache(maxsize=512)
def _encode_action_sequence(seq: Tuple[str, ...]) -> Tuple[Tuple[float, ...], np.ndarray, np.ndarray, bool]:
    """Encode discrete lattice commands into cached immutable numeric arrays once per unique sequence."""
    tgt_list = tuple(0.35 if cmd == "forward" else (0.12 if cmd == "slow" else 0.0) for cmd in seq)
    t_arr = np.array(tgt_list, dtype=np.float64)
    s_arr = np.array([1.0 if cmd == "left" else (-1.0 if cmd == "right" else 0.0) for cmd in seq], dtype=np.float64)
    t_arr.setflags(write=False)
    s_arr.setflags(write=False)
    return tgt_list, t_arr, s_arr, bool(seq and seq[0] != "brake")


class SensorLocalOccupancyMap:
    """2D local metric Bayesian occupancy map updated strictly from onboard sensors."""

    def __init__(
        self,
        x_min: float = -0.45,
        x_max: float = 1.95,
        y_min: float = -0.95,
        y_max: float = 0.95,
        res_m: float = 0.03,
        max_age_s: float = 2.5,
        decay_tau_s: float = 5.0,
        half_x_pad_m: float = 0.118,
        half_y_pad_m: float = 0.094,
    ):
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.res_m = float(res_m)
        self.nx = int(round((x_max - x_min) / res_m))
        self.ny = int(round((y_max - y_min) / res_m))
        self.max_age_s = float(max_age_s)
        self.decay_tau_s = float(decay_tau_s)
        self.half_x_pad = float(half_x_pad_m)
        self.half_y_pad = float(half_y_pad_m)

        self.xs = self.x_min + (np.arange(self.nx) + 0.5) * self.res_m
        self.ys = self.y_min + (np.arange(self.ny) + 0.5) * self.res_m
        self.grid_x, self.grid_y = np.meshgrid(self.xs, self.ys, indexing="ij")

        # Bayesian occupancy log-odds (0 -> p=0.50 unknown) & per-cell last observation timestamp
        self.log_odds = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.last_obs_s = np.full((self.nx, self.ny), -np.inf, dtype=np.float32)

        # Dead-reckoned onboard state (NO oracle pose)
        self.pose = np.zeros(3, dtype=np.float64)  # x, y, yaw
        self.speed = 0.0
        self.pitch_rad = 0.0
        self.last_time_s: Optional[float] = None
        self.last_capture_s: Optional[float] = None
        self.was_touching = False
        self.heading_unc_rad = 0.03
        self.camera_healthy = False

        # Precompute rear/mid chassis footprint for under-rover clearing (never clear ahead of +0.06m bumper zone!)
        lx = np.linspace(-self.half_x_pad, 0.06, 4)
        ly = np.linspace(-self.half_y_pad * 0.85, self.half_y_pad * 0.85, 4)
        fx, fy = np.meshgrid(lx, ly, indexing="ij")
        self._fp_x = fx.ravel()
        self._fp_y = fy.ravel()

        # Precompute 5x7 rollout footprint (includes y=0 center line & <=0.031m Y spacing matching 0.03m grid cells!)
        r_lx = np.linspace(-self.half_x_pad, self.half_x_pad, 5)
        r_ly = np.linspace(-self.half_y_pad, self.half_y_pad, 7)
        r_fx, r_fy = np.meshgrid(r_lx, r_ly, indexing="ij")
        self._roll_fp_x = r_fx.ravel()
        self._roll_fp_y = r_fy.ravel()
        self.fp_sample_count = int(self._roll_fp_x.size)
        self._cached_occ_mask: Optional[np.ndarray] = None
        self._cached_edt_m: Optional[np.ndarray] = None
        self._cached_edt_flat: Optional[np.ndarray] = None

        self.cam_hfov_rad = 2.0 * math.atan(64.0 / DEFAULT_FX)

    def copy(self) -> SensorLocalOccupancyMap:
        return deepcopy(self)

    @property
    def occupancy_probs(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.log_odds, -8.0, 8.0)))

    def cell_states(self, now: float) -> np.ndarray:
        """Return uint8 map: 0=unknown/stale, 1=observed_free, 2=occupied."""
        p = self.occupancy_probs
        ages = np.where(np.isfinite(self.last_obs_s), np.maximum(0.0, now - self.last_obs_s), np.inf)
        out = np.zeros((self.nx, self.ny), dtype=np.uint8)
        fresh_free = ages <= self.max_age_s
        # Occupied obstacles persist longer (8s) while stationary unless cleared by explicit camera free rays
        fresh_occ = ages <= max(self.max_age_s, 8.0)
        out[fresh_free & (p < 0.35)] = 1
        out[fresh_occ & (p >= 0.60)] = 2
        return out

    def representation_metrics(self, now: Optional[float] = None) -> dict:
        if now is None:
            now = 0.0 if self.last_time_s is None else self.last_time_s
        p = self.occupancy_probs
        st = self.cell_states(now)
        obs_mask = st > 0
        ages = np.where(np.isfinite(self.last_obs_s), np.maximum(0.0, now - self.last_obs_s), np.inf)
        # Forward chicane corridor region x in [0.0, 1.1], |y| <= 0.35
        roi = (self.grid_x >= 0.0) & (self.grid_x <= 1.1) & (np.abs(self.grid_y) <= 0.35)
        return {
            "total_cells": int(self.nx * self.ny),
            "free_cells": int(np.sum(st == 1)),
            "occupied_cells": int(np.sum(st == 2)),
            "unknown_cells": int(np.sum(st == 0)),
            "roi_free_fraction": float(np.mean(st[roi] == 1)),
            "roi_occupied_fraction": float(np.mean(st[roi] == 2)),
            "roi_unknown_fraction": float(np.mean(st[roi] == 0)),
            "mean_observed_age_s": float(np.mean(ages[obs_mask])) if np.any(obs_mask) else None,
            "mean_entropy_bits": float(np.mean(_binary_entropy(p))),
            "roi_entropy_bits": float(np.mean(_binary_entropy(p[roi]))),
        }

    def _to_idx(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ix = np.floor((x - self.x_min) / self.res_m).astype(np.int32)
        iy = np.floor((y - self.y_min) / self.res_m).astype(np.int32)
        valid = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, valid

    def _mark_rays_free_batch(self, x0: float, y0: float, x1s: np.ndarray, y1s: np.ndarray, now: float, log_delta: float = -0.60) -> None:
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
            # Deduplicate flat cell indices per frame so multiple rays hitting the same cell count once
            flat = np.unique(ix[ok] * self.ny + iy[ok])
            ux, uy = flat // self.ny, flat % self.ny
            self.log_odds[ux, uy] = np.maximum(-4.0, self.log_odds[ux, uy] + log_delta)
            self.last_obs_s[ux, uy] = now

    def update(
        self,
        obs: dict,
        prev_action: str,
        belief_snap: dict,
        integrity,
        compute_metrics: bool = True,
    ) -> dict:
        """Advance onboard odometric pose & update 2D grid from camera rays and tactile whiskers."""
        now = float(obs["time_s"])
        dt = 0.05 if self.last_time_s is None else max(0.0, now - self.last_time_s)
        self.last_time_s = now

        # Update onboard speed & heading matching RoverSim/RealWorldEnv calibration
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
            new_yaw = float(_wrap(float(snap_yaw)))
        else:
            gz = getattr(integrity, "imu_gyro_z", None)
            dyaw = float(gz) * dt if (getattr(integrity, "imu_available", False) and gz is not None) else yaw_cmd * dt
            new_yaw = float(_wrap(old_yaw + dyaw))
        mid_yaw = old_yaw + 0.5 * _wrap(new_yaw - old_yaw)
        step_dist = 0.5 * (old_speed + self.speed) * dt
        self.pose[0] += step_dist * math.cos(mid_yaw)
        self.pose[1] += step_dist * math.sin(mid_yaw)
        self.pose[2] = new_yaw
        self.heading_unc_rad = float(belief_snap.get("heading_uncertainty_rad", 0.03))

        # Leaky pitch tracking if IMU y-axis rate available (avoids projecting pitched floor as wall)
        if getattr(integrity, "imu_available", False):
            gy = float(getattr(integrity, "imu_gyro_y", 0.0))
            self.pitch_rad = float(np.clip(0.90 * self.pitch_rad + gy * dt, -0.18, 0.18))
        else:
            self.pitch_rad *= math.exp(-dt / 0.5)

        # Gentle prior decay toward unknown over time
        if dt > 0.0:
            self.log_odds *= float(math.exp(-dt / self.decay_tau_s))

        # Immediate tactile obstacle injection (handles transparent glass walls!)
        cy, sy = math.cos(new_yaw), math.sin(new_yaw)
        for is_hit, lat_off in ((w_left, +0.07), (w_right, -0.07)):
            if is_hit:
                for rx_off in (0.125, 0.165):
                    wx = self.pose[0] + rx_off * cy - lat_off * sy
                    wy = self.pose[1] + rx_off * sy + lat_off * cy
                    ix, iy, ok = self._to_idx(np.array([wx]), np.array([wy]))
                    if ok[0]:
                        self.log_odds[ix[0], iy[0]] = min(5.0, self.log_odds[ix[0], iy[0]] + 3.0)
                        self.last_obs_s[ix[0], iy[0]] = now

        # Camera ray-casting ONLY on fresh, healthy, low-pitch-disturbance frames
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
        det = detect_column_ground_points(obs, pose_xyy=(self.pose[0], self.pose[1], new_yaw), pitch_rad=self.pitch_rad)

        cam_x = self.pose[0] + CAM_OFFSET_X_M * cy
        cam_y = self.pose[1] + CAM_OFFSET_X_M * sy

        # 1. Batch free-space ray clearing along clear sightlines (stride 3), masking any column within 3px of an obstacle hit
        free_cols = det["free_cols"]
        hit_cols = det["hit_cols"]
        clipped_cols = det.get("clipped_cols")
        n_clip = 0 if clipped_cols is None else len(clipped_cols)
        if len(free_cols) and n_clip < 35:
            # Exclude edge pixels immediately adjacent to obstacle hits or clipped close-in columns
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

        # 2. Obstacle-hit rays: stop free-ray prefix 0.10m BEFORE hit so pixel edge jitter never erases front barrier face!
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
                for step_d in (0.0, 0.025):
                    hx = pts_ok[:, 0] + step_d * ux
                    hy = pts_ok[:, 1] + step_d * uy
                    ix, iy, ok_h = self._to_idx(hx, hy)
                    if np.any(ok_h):
                        ix_h, iy_h, wh = ix[ok_h], iy[ok_h], w_hit[ok_h]
                        np.add.at(self.log_odds, (ix_h, iy_h), wh)
                        np.clip(self.log_odds, -4.0, 4.5, out=self.log_odds)
                        self.last_obs_s[ix_h, iy_h] = now

        # 2b. Refresh ALREADY-occupied close obstacle cells aligned with clipped bottom-edge columns so
        # obstacles directly in front of the bumper do not decay/expire out of memory while staring at them.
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
                    already_occ = self.log_odds[ix_c, iy_c] >= 0.40
                    if np.any(already_occ):
                        uo_x, uo_y = ix_c[already_occ], iy_c[already_occ]
                        self.log_odds[uo_x, uo_y] = np.minimum(4.5, self.log_odds[uo_x, uo_y] + 0.35)
                        self.last_obs_s[uo_x, uo_y] = now

        # Footprint beneath rover core chassis itself is free when no collision exists (never erase camera-confirmed obstacles!)
        if not self.was_touching:
            fx = self.pose[0] + self._fp_x * cy - self._fp_y * sy
            fy = self.pose[1] + self._fp_x * sy + self._fp_y * cy
            ix, iy, ok = self._to_idx(fx, fy)
            if np.any(ok):
                ix, iy = ix[ok], iy[ok]
                non_obs = self.log_odds[ix, iy] < 0.25
                self.log_odds[ix[non_obs], iy[non_obs]] = np.maximum(
                    -4.0, self.log_odds[ix[non_obs], iy[non_obs]] - 0.45
                )
                self.last_obs_s[ix[non_obs], iy[non_obs]] = now

        return self.representation_metrics(now) if compute_metrics else {}

    def _prepare_grid(self, now: float, extra_pad_m: float = 0.0):
        states = self.cell_states(now)
        occ_mask = states == 2
        if self._cached_occ_mask is not None and self._cached_edt_m is not None and np.array_equal(occ_mask, self._cached_occ_mask):
            edt_m = self._cached_edt_m
        else:
            edt_m = distance_transform_edt(~occ_mask) * self.res_m if np.any(occ_mask) else np.full((self.nx, self.ny), 2.0, dtype=np.float64)
            self._cached_occ_mask = occ_mask.copy()
            self._cached_edt_m = edt_m
            sent = self.nx * self.ny
            edt_flat = np.empty(sent + 1, dtype=np.float64)
            edt_flat[:sent] = edt_m.ravel()
            edt_flat[sent] = 2.0
            self._cached_edt_flat = edt_flat
        # Incremental information gain baseline: exclude unknown corridor cells already in CURRENT camera frustum
        x0, y0, yaw0 = float(self.pose[0]), float(self.pose[1]), float(self.pose[2])
        cam_x0 = x0 + CAM_OFFSET_X_M * math.cos(yaw0)
        cam_y0 = y0 + CAM_OFFSET_X_M * math.sin(yaw0)
        corridor_unk = (states == 0) & (self.grid_x >= x0 + 0.02) & (self.grid_x <= 1.25) & (np.abs(self.grid_y) <= 0.34)
        ux_all = self.grid_x[corridor_unk][::3]
        uy_all = self.grid_y[corridor_unk][::3]
        if len(ux_all):
            dx0 = ux_all - cam_x0
            dy0 = uy_all - cam_y0
            fwd0 = dx0 * math.cos(yaw0) + dy0 * math.sin(yaw0)
            lat0 = np.abs(-dx0 * math.sin(yaw0) + dy0 * math.cos(yaw0))
            tan_h = math.tan(0.5 * self.cam_hfov_rad)
            r2_0 = dx0 * dx0 + dy0 * dy0
            in_cur_fov = (fwd0 > 0.0) & (lat0 <= tan_h * fwd0) & (r2_0 >= 0.0484) & (r2_0 <= 1.1025)
            unk_pts = np.column_stack((ux_all[~in_cur_fov], uy_all[~in_cur_fov]))
        else:
            unk_pts = np.zeros((0, 2), dtype=np.float64)

        unc_pad = min(0.03, 0.10 * max(0.0, self.heading_unc_rad - 0.08)) + max(0.0, float(extra_pad_m))
        scale = 1.0 + unc_pad / max(self.half_x_pad, 1e-3)
        return states, edt_m, unk_pts, self._roll_fp_x * scale, self._roll_fp_y * scale

    def evaluate_batch(
        self,
        candidates: Sequence[Tuple[str, Sequence[str]]],
        now: Optional[float] = None,
        max_tail_ticks: int = 12,
        extra_pad_m: float = 0.0,
    ) -> List[Tuple[str, Sequence[str], dict]]:
        """Fully vectorized rollout + EDT clearance check across all candidates simultaneously."""
        if not candidates:
            return []
        if now is None:
            now = 0.0 if self.last_time_s is None else self.last_time_s
        states, edt_m, unk_pts, fp_x, fp_y = self._prepare_grid(now, extra_pad_m=extra_pad_m)

        n_cands = len(candidates)
        v0 = float(self.speed)
        encoded: List[Tuple[np.ndarray, np.ndarray, int, int]] = []
        lengths = np.empty(n_cands, dtype=np.int32)
        base_lens = np.empty(n_cands, dtype=np.int32)
        max_len = 0
        for idx_c, (_name, seq) in enumerate(candidates):
            t_list, t_arr, s_arr, need_tail = _encode_action_sequence(tuple(seq))
            L0 = len(t_list)
            base_lens[idx_c] = L0
            tail_n = 0
            if need_tail:
                v_tmp = v0
                for tgt in t_list:
                    d = tgt - v_tmp
                    v_tmp += 0.04 if d > 0.04 else (-0.04 if d < -0.04 else d)
                if v_tmp > 1e-4:
                    tail_n = min(max_tail_ticks, max(1, int(math.ceil(v_tmp / 0.04))))
            L = L0 + tail_n
            lengths[idx_c] = L
            encoded.append((t_arr, s_arr, L0, L))
            if L > max_len:
                max_len = L

        if max_len == 0:
            return [(n, s, self._evaluate_one(s, states, edt_m, unk_pts, fp_x, fp_y, False, 0)) for n, s in candidates]

        tgt_arr = np.zeros((n_cands, max_len), dtype=np.float64)
        sgn_arr = np.zeros((n_cands, max_len), dtype=np.float64)
        active = np.zeros((n_cands, max_len), dtype=bool)
        end_idx = np.maximum(0, lengths - 1)
        for idx_c, (t_arr, s_arr, L0, L) in enumerate(encoded):
            if L > 0:
                active[idx_c, :L] = True
            if L0 > 0:
                tgt_arr[idx_c, :L0] = t_arr
                sgn_arr[idx_c, :L0] = s_arr

        # Vectorized yaw and cumulative XY propagation across all N trajectories
        x0 = float(self.pose[0])
        y0 = float(self.pose[1])
        yaw0 = float(self.pose[2])
        sgn_active = np.where(active, sgn_arr, 0.0)
        yaws = yaw0 + np.cumsum(0.05 * sgn_active, axis=1)
        mid_yaws = np.empty_like(yaws)
        mid_yaws[:, 0] = yaw0 + 0.025 * sgn_active[:, 0]
        if max_len > 1:
            mid_yaws[:, 1:] = yaws[:, :-1] + 0.025 * sgn_active[:, 1:]

        spds = np.empty((n_cands, max_len), dtype=np.float64)
        travels = np.zeros((n_cands, max_len), dtype=np.float64)
        spd = np.full(n_cands, v0, dtype=np.float64)
        for t in range(max_len):
            m = active[:, t]
            next_spd = np.where(m, spd + np.clip(tgt_arr[:, t] - spd, -0.04, 0.04), spd)
            travels[:, t] = np.where(m, 0.025 * (spd + next_spd), 0.0)
            spd = next_spd
            spds[:, t] = spd

        xs = x0 + np.cumsum(travels * np.cos(mid_yaws), axis=1)
        ys = y0 + np.cumsum(travels * np.sin(mid_yaws), axis=1)

        # Transform ONLY active trajectory poses onto the 5x7 rollout footprint using in-place ops
        act_mask = active.ravel()
        x_k = xs.ravel()[act_mask]
        y_k = ys.ravel()[act_mask]
        yaws_k = yaws.ravel()[act_mask]
        cy_k = np.cos(yaws_k)
        sy_k = np.sin(yaws_k)

        gx = fp_x[None, :] * cy_k[:, None]
        gx -= fp_y[None, :] * sy_k[:, None]
        gx += x_k[:, None]
        gx -= self.x_min
        gx /= self.res_m
        np.floor(gx, out=gx)
        ix = gx.astype(np.int32)

        gy = fp_x[None, :] * sy_k[:, None]
        gy += fp_y[None, :] * cy_k[:, None]
        gy += y_k[:, None]
        gy -= self.y_min
        gy /= self.res_m
        np.floor(gy, out=gy)
        iy = gy.astype(np.int32)

        in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        sent = self.nx * self.ny
        flat_idx = np.where(in_b, ix * self.ny + iy, sent)

        st_flat = np.empty(sent + 1, dtype=np.uint8)
        st_flat[:sent] = states.ravel()
        st_flat[sent] = 1
        edt_flat = self._cached_edt_flat
        if edt_flat is None:
            edt_flat = np.empty(sent + 1, dtype=np.float64)
            edt_flat[:sent] = edt_m.ravel()
            edt_flat[sent] = 2.0
            self._cached_edt_flat = edt_flat

        vals = st_flat[flat_idx]
        occ_k = np.count_nonzero(vals == 2, axis=1)
        unk_k = np.count_nonzero(vals == 0, axis=1)
        roll_k = np.count_nonzero(in_b, axis=1)
        min_k = np.min(edt_flat[flat_idx], axis=1)

        if np.all(lengths > 0):
            starts = np.empty(n_cands, dtype=np.int32)
            starts[0] = 0
            if n_cands > 1:
                np.cumsum(lengths[:-1], out=starts[1:])
            occ_counts = np.add.reduceat(occ_k, starts)
            unk_counts = np.add.reduceat(unk_k, starts)
            roll_counts = np.add.reduceat(roll_k, starts)
            min_clears = np.minimum.reduceat(min_k, starts)
        else:
            act_n = np.nonzero(active)[0]
            occ_counts = np.bincount(act_n, weights=occ_k, minlength=n_cands).astype(np.int32)
            unk_counts = np.bincount(act_n, weights=unk_k, minlength=n_cands).astype(np.int32)
            roll_counts = np.bincount(act_n, weights=roll_k, minlength=n_cands).astype(np.int32)
            min_clears = np.full(n_cands, 2.0, dtype=np.float64)
            np.minimum.at(min_clears, act_n, min_k)

        tan_half = math.tan(0.5 * self.cam_hfov_rad)
        c_idx_arr = np.arange(n_cands)
        tx_all = xs[c_idx_arr, end_idx]
        ty_all = ys[c_idx_arr, end_idx]
        tyaw_all = ((yaws[c_idx_arr, end_idx] + math.pi) % (2.0 * math.pi)) - math.pi
        tspd_all = spds[c_idx_arr, end_idx]

        seen_unk_arr = np.zeros(n_cands, dtype=np.int32)
        safe_idx = np.flatnonzero(occ_counts == 0)
        if len(safe_idx) and unk_pts.shape[0] > 0:
            cos_t = np.cos(tyaw_all[safe_idx])
            sin_t = np.sin(tyaw_all[safe_idx])
            cam_xs = tx_all[safe_idx] + CAM_OFFSET_X_M * cos_t
            cam_ys = ty_all[safe_idx] + CAM_OFFSET_X_M * sin_t
            ux_m = unk_pts[None, :, 0] - cam_xs[:, None]
            uy_m = unk_pts[None, :, 1] - cam_ys[:, None]
            r2_m = ux_m * ux_m + uy_m * uy_m
            fwd_m = ux_m * cos_t[:, None] + uy_m * sin_t[:, None]
            lat_m = np.abs(-ux_m * sin_t[:, None] + uy_m * cos_t[:, None])
            vis_m = (
                (unk_pts[None, :, 0] >= tx_all[safe_idx, None] + 0.05)
                & (r2_m >= 0.0484)
                & (r2_m <= 1.1025)
                & (fwd_m > 0.0)
                & (lat_m <= tan_half * fwd_m)
            )
            seen_unk_arr[safe_idx] = np.sum(vis_m, axis=1).astype(np.int32) * 3

        out: List[Tuple[str, Sequence[str], dict]] = []
        for c_idx, (name, seq) in enumerate(candidates):
            occ_h = int(occ_counts[c_idx])
            out.append((
                name,
                seq,
                {
                    "safe": bool(occ_h == 0),
                    "occupied_hits": occ_h,
                    "unknown_hits": int(unk_counts[c_idx]),
                    "rollout_samples": int(roll_counts[c_idx]),
                    "min_clearance_m": round(float(min_clears[c_idx]), 4),
                    "terminal_pose": (float(tx_all[c_idx]), float(ty_all[c_idx]), float(tyaw_all[c_idx])),
                    "terminal_speed": float(tspd_all[c_idx]),
                    "progress_x_m": float(tx_all[c_idx]) - float(self.pose[0]),
                    "terminal_x_m": float(tx_all[c_idx]),
                    "terminal_y_m": float(ty_all[c_idx]),
                    "terminal_yaw_rad": float(tyaw_all[c_idx]),
                    "info_gain_cells": int(seen_unk_arr[c_idx]),
                    "ticks": int(base_lens[c_idx]),
                },
            ))
        return out

    def _evaluate_one(
        self,
        actions: Sequence[str],
        states: np.ndarray,
        edt_m: np.ndarray,
        unk_pts: np.ndarray,
        fp_x: np.ndarray,
        fp_y: np.ndarray,
        append_brake_tail: bool,
        max_tail_ticks: int,
    ) -> dict:
        x, y, yaw = float(self.pose[0]), float(self.pose[1]), float(self.pose[2])
        speed = float(self.speed)

        plan = list(actions)
        if append_brake_tail:
            v_tmp = speed
            for cmd in plan:
                tgt = 0.35 if cmd == "forward" else (0.12 if cmd == "slow" else 0.0)
                v_tmp += max(-0.04, min(0.04, tgt - v_tmp))
            tail_n = min(max_tail_ticks, max(1, int(math.ceil(v_tmp / 0.04)))) if v_tmp > 1e-4 else 0
            plan.extend(["brake"] * tail_n)

        t_len = len(plan)
        if t_len == 0:
            return {
                "safe": True,
                "occupied_hits": 0,
                "unknown_hits": 0,
                "min_clearance_m": 2.0,
                "terminal_pose": (x, y, yaw),
                "terminal_speed": speed,
                "progress_x_m": 0.0,
                "terminal_x_m": x,
                "terminal_y_m": y,
                "terminal_yaw_rad": yaw,
                "info_gain_cells": 0,
                "ticks": len(actions),
            }

        xs = np.empty(t_len, dtype=np.float64)
        ys = np.empty(t_len, dtype=np.float64)
        cys = np.empty(t_len, dtype=np.float64)
        sys = np.empty(t_len, dtype=np.float64)
        for i, cmd in enumerate(plan):
            tgt = 0.35 if cmd == "forward" else (0.12 if cmd == "slow" else 0.0)
            sign = 1.0 if cmd == "left" else (-1.0 if cmd == "right" else 0.0)
            next_spd = speed + max(-0.04, min(0.04, tgt - speed))
            travel = 0.025 * (speed + next_spd)
            mid_yaw = yaw + 0.025 * sign
            x += travel * math.cos(mid_yaw)
            y += travel * math.sin(mid_yaw)
            yaw = _wrap(yaw + 0.05 * sign)
            speed = next_spd
            xs[i], ys[i] = x, y
            cys[i], sys[i] = math.cos(yaw), math.sin(yaw)

        gx = xs[:, None] + fp_x[None, :] * cys[:, None] - fp_y[None, :] * sys[:, None]
        gy = ys[:, None] + fp_x[None, :] * sys[:, None] + fp_y[None, :] * cys[:, None]
        ix = np.floor((gx - self.x_min) / self.res_m).astype(np.int32)
        iy = np.floor((gy - self.y_min) / self.res_m).astype(np.int32)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ix_ok, iy_ok = ix[ok], iy[ok]
        c_vals = states[ix_ok, iy_ok]
        occ_hits = int(np.sum(c_vals == 2))
        unk_hits = int(np.sum(c_vals == 0))

        # Exact O(1) per-footprint-sample distance lookup via precomputed Euclidean distance transform
        min_clear = float(np.min(edt_m[ix_ok, iy_ok])) if len(ix_ok) else 2.0

        seen_unk = 0
        if occ_hits == 0 and unk_pts.shape[0] > 0:
            cam_x = x + CAM_OFFSET_X_M * math.cos(yaw)
            cam_y = y + CAM_OFFSET_X_M * math.sin(yaw)
            ux = unk_pts[:, 0] - cam_x
            uy = unk_pts[:, 1] - cam_y
            r2 = ux * ux + uy * uy
            in_r = (unk_pts[:, 0] >= x + 0.05) & (r2 >= 0.0484) & (r2 <= 1.1025)
            if np.any(in_r):
                ux_r, uy_r = ux[in_r], uy[in_r]
                fwd_proj = ux_r * math.cos(yaw) + uy_r * math.sin(yaw)
                lat_proj = np.abs(-ux_r * math.sin(yaw) + uy_r * math.cos(yaw))
                tan_half = math.tan(0.5 * self.cam_hfov_rad)
                seen_unk = int(np.sum((fwd_proj > 0.0) & (lat_proj <= tan_half * fwd_proj)) * 3)

        return {
            "safe": bool(occ_hits == 0),
            "occupied_hits": occ_hits,
            "unknown_hits": unk_hits,
            "rollout_samples": int(len(ix_ok)),
            "min_clearance_m": round(min_clear, 4),
            "terminal_pose": (float(x), float(y), float(yaw)),
            "terminal_speed": float(speed),
            "progress_x_m": float(x - self.pose[0]),
            "terminal_x_m": float(x),
            "terminal_y_m": float(y),
            "terminal_yaw_rad": float(yaw),
            "info_gain_cells": seen_unk,
            "ticks": len(actions),
        }

    def evaluate_sequence(
        self,
        actions: Sequence[str],
        append_brake_tail: bool = True,
        max_tail_ticks: int = 12,
        now: Optional[float] = None,
    ) -> dict:
        """Simulate differential-drive kinematics + braking tail against current 2D occupancy grid."""
        if now is None:
            now = 0.0 if self.last_time_s is None else self.last_time_s
        states, edt_m, unk_pts, fx_flat, fy_flat = self._prepare_grid(now)
        return self._evaluate_one(actions, states, edt_m, unk_pts, fx_flat, fy_flat, append_brake_tail, max_tail_ticks)
