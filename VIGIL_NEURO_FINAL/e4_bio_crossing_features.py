"""Temporal Motion History, Channel Inventory, Matched Ablation & Conventional Optical Flow.

Defines the exact input schema, temporal history window (W = 6 captures = 0.60 s),
verified action prefix contract (K = 10 control ticks = 0.50 s), downstream copy
inventory, directional-channel ablation, and IMU-compensated conventional Lucas-Kanade
optical flow control.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import uniform_filter

from p712_phase_e3_geometry import goal_kinematics
from p712_phase_e3_relational import BEARINGS_RAD, RANGES_M, extract_ego_polar_memory
from safety_arbitrator_v2 import IntegrityReport
from sensor_occupancy_map import SensorLocalOccupancyMap, _wrap
from t4_t5_vision import (
    DEFAULT_CX,
    DEFAULT_CY,
    DEFAULT_FX,
    DEFAULT_FY,
    to_normalized_luminance,
    warp_rotation_homography,
)

HISTORY_CAPTURES = 6     # 0.60 s at 10 Hz camera rate
SLOT_MOTION_DIM = 13     # [res_h(0:3), res_e(3:6), res_v(6:9), raw_h(9:12), lat_imb(12)]
SLOT_META_DIM = 4        # [feature_present, is_fresh_slot, gyro_z, speed]
SLOT_DIM = SLOT_MOTION_DIM + SLOT_META_DIM  # 17 per temporal slot
TEMPORAL_DIM = HISTORY_CAPTURES * SLOT_DIM  # 102

O_STATIC_DIM = 7         # [ipm_det, ipm_clr, brightness, contrast, raw_lplc2, res_lplc2, res_lc4]
M_DIM = 40               # 4x5 ego polar occupancy & knownness (single current snapshot only)
H_DIM = 6                # [cos(alpha), sin(alpha), d_goal/2, h_unc/0.5, speed/0.35, cam_healthy]
SHARED_DIM = O_STATIC_DIM + M_DIM + H_DIM  # 53
STATE_DIM = SHARED_DIM + TEMPORAL_DIM      # 155

PREFIX_TICKS = 10        # Validated 0.50 s candidate action prefix scored by neural checkpoint
PREFIX_DT_S = PREFIX_TICKS / 20.0
CAND_DIM = 14            # Pure prefix action + kinematics/clearance features (zero world/oracle leakage)

MODES = ("Full_T4T5", "Dir_Ablated", "Conv_Motion")

# Explicit downstream channel inventory documenting fixed state, intervention, and excluded copies
CHANNEL_INVENTORY: Dict[str, dict] = {
    "motion_temporal_window": {
        "dims": TEMPORAL_DIM,
        "window_captures": HISTORY_CAPTURES,
        "dt_between_captures_s": 0.10,
        "Full_T4T5": "DualPathwayT4T5Vision spatial_bio_13 (res_h[0:3], res_e[3:6], res_v[6:9], raw_h[9:12], lat_imb[12])",
        "Dir_Ablated": "Zeroes ALL signed directional channels (res_h[0:3], res_v[6:9], raw_h[9:12] -> 0) and pools res_e[3:6] to spatial FOV mean scalar so neither signed EMD nor cross-sector blob tracking leaks direction across time.",
        "Conv_Motion": "Matched 13-dim IMU-compensated + raw Lucas-Kanade spatiotemporal gradient optical flow over identical 3 horizontal central sectors.",
    },
    "shared_fixed_across_all_models": {
        "O_static": "ipm_detected, ipm_clearance_m, brightness, contrast, raw_lplc2, residual_lplc2, residual_lc4 (current snapshot only)",
        "M_t": "extract_ego_polar_memory 4x5 (p_occ, known_conf) from SensorLocalOccupancyMap (single current snapshot only)",
        "H_t": "cos(alpha_goal), sin(alpha_goal), d_goal, heading_unc_rad, speed, camera_healthy",
    },
    "explicitly_excluded_copies": [
        "ProbabilisticDynamicTracker (tk16 Kalman vx/vy velocity state)",
        "obs['obstacle_center'] & obs['looming_center'] (red-only heuristic)",
        "col_flow dense column vector",
        "evaluator pose, dynamic body_id, segmentation pixel masks, scene names, seeds, future contact times",
    ],
    "validated_prefix_contract": {
        "prefix_ticks": PREFIX_TICKS,
        "prefix_dt_s": PREFIX_DT_S,
        "note": "Neural predictor scores exact candidate action prefix [0..10] ticks; longer classical maneuvers retain geometry/VOI over full length.",
    },
}


class ConvOpticalFlowEstimator:
    """Conventional IMU-compensated Lucas-Kanade gradient flow over matched 3 sectors.

    Computes dense local least-squares velocity (u_x, u_y) from brightness constancy
    (I_x u + I_y v + I_t = 0) on both raw luminance and IMU rotation-warped luminance,
    emitting a 13-dim vector directly commensurate with DualPathwayT4T5Vision.
    """

    def __init__(
        self,
        fx: float = DEFAULT_FX,
        fy: float = DEFAULT_FY,
        cx: float = DEFAULT_CX,
        cy: float = DEFAULT_CY,
        win_size: int = 7,
        ridge: float = 1e-3,
    ):
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.win_size = int(win_size)
        self.ridge = float(ridge)
        self.prev_lum_raw: Optional[np.ndarray] = None
        self.prev_lum_res: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.prev_lum_raw = None
        self.prev_lum_res = None

    def _sector_lk_flow(self, prev_lum: np.ndarray, curr_lum: np.ndarray) -> Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...], float]:
        # Central-difference spatial gradients on mean image for stability under sensor read noise
        avg = 0.5 * (curr_lum + prev_lum)
        ix = np.zeros_like(avg)
        iy = np.zeros_like(avg)
        ix[:, 1:-1] = 0.5 * (avg[:, 2:] - avg[:, :-2])
        iy[1:-1, :] = 0.5 * (avg[2:, :] - avg[:-2, :])
        it = curr_lum - prev_lum

        # Local Lucas-Kanade 2x2 structure tensor pooled with uniform filter
        s_xx = uniform_filter(ix * ix, size=self.win_size) + self.ridge
        s_yy = uniform_filter(iy * iy, size=self.win_size) + self.ridge
        s_xy = uniform_filter(ix * iy, size=self.win_size)
        s_xt = uniform_filter(ix * it, size=self.win_size)
        s_yt = uniform_filter(iy * it, size=self.win_size)

        det = s_xx * s_yy - s_xy * s_xy + 1e-6
        u = np.clip((s_xy * s_yt - s_yy * s_xt) / det, -4.0, 4.0)
        v = np.clip((s_xy * s_xt - s_xx * s_yt) / det, -4.0, 4.0)

        h, w = curr_lum.shape
        cy_i, cx_i = (h - 1) // 2, (w - 1) // 2
        half = min(38, cy_i, cx_i)
        strip = min(18, cy_i, cx_i)
        band_u = u[cy_i - strip : cy_i + strip, :]
        band_v = v[cy_i - strip : cy_i + strip, :]

        hw = w - 1
        c1, c2 = hw // 3, (2 * hw) // 3
        sec_slices = (slice(0, c1), slice(c1, c2), slice(c2, hw))
        sec_h = tuple(float(band_u[:, s].mean() * 4.0) for s in sec_slices)
        sec_v = tuple(float(band_v[:, s].mean() * 4.0) for s in sec_slices)
        sec_e = tuple(float((np.abs(band_u[:, s]) + np.abs(band_v[:, s])).mean() * 4.0) for s in sec_slices)
        lat_imb = float(abs(float(u[cy_i - strip : cy_i + strip, cx_i - half : cx_i + half].mean())) * 4.0)
        return sec_h, sec_e, sec_v, lat_imb

    def step(
        self,
        rgb: np.ndarray,
        dt: float,
        gyro_z_rad_s: float = 0.0,
        gyro_y_rad_s: float = 0.0,
    ) -> np.ndarray:
        lum = to_normalized_luminance(rgb)
        if self.prev_lum_raw is None:
            self.prev_lum_raw = lum.copy()
            self.prev_lum_res = lum.copy()
            return np.zeros(SLOT_MOTION_DIM, dtype=np.float32)

        raw_h, _, _, _ = self._sector_lk_flow(self.prev_lum_raw, lum)
        dyaw = float(gyro_z_rad_s) * float(max(dt, 1e-3))
        dpitch = float(gyro_y_rad_s) * float(max(dt, 1e-3))
        if abs(dyaw) < 1e-7 and abs(dpitch) < 1e-7:
            warped_prev = self.prev_lum_res
        else:
            warped_prev = warp_rotation_homography(
                self.prev_lum_res,
                delta_yaw_rad=dyaw,
                delta_pitch_rad=dpitch,
                fx=self.fx,
                fy=self.fy,
                cx=self.cx,
                cy=self.cy,
            )
        res_h, res_e, res_v, lat_imb = self._sector_lk_flow(warped_prev, lum)
        self.prev_lum_raw = lum.copy()
        self.prev_lum_res = lum.copy()
        return np.array(list(res_h) + list(res_e) + list(res_v) + list(raw_h) + [lat_imb], dtype=np.float32)


def ablate_directional_13(bio13: np.ndarray) -> np.ndarray:
    """Apply exact directional-channel ablation to a 13-dim T4/T5 spatial vector.

    Zeroes signed directional EMD outputs (res_h[0:3], res_v[6:9], raw_h[9:12])
    and pools undirected energy res_e[3:6] to its FOV scalar mean so neither
    signed direction nor cross-sector position shifts leak motion direction.
    """
    arr = np.asarray(bio13, dtype=np.float32).copy()
    if arr.shape != (SLOT_MOTION_DIM,):
        arr = np.zeros(SLOT_MOTION_DIM, dtype=np.float32)
    e_mean = float(np.mean(arr[3:6]))
    arr[0:3] = 0.0
    arr[3:6] = e_mean
    arr[6:9] = 0.0
    arr[9:12] = 0.0
    return arr


@dataclass
class MotionHistoryBuffer:
    """Maintains chronological sliding window of capture-step motion & ego metadata."""

    max_len: int = HISTORY_CAPTURES
    bio_slots: List[np.ndarray] = field(default_factory=list)
    conv_slots: List[np.ndarray] = field(default_factory=list)
    last_capture_s: Optional[float] = None

    def reset(self) -> None:
        self.bio_slots.clear()
        self.conv_slots.clear()
        self.last_capture_s = None

    def update(
        self,
        cap_s: Optional[float],
        camera_healthy: bool,
        bio_13: Optional[np.ndarray],
        conv_13: Optional[np.ndarray],
        gyro_z: float,
        speed: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Push fresh capture or decay freshness; return dense [W*17] arrays for bio & conv."""
        is_fresh = bool(camera_healthy and cap_s is not None and cap_s != self.last_capture_s)
        if is_fresh:
            self.last_capture_s = float(cap_s)
            b_vec = np.asarray(bio_13, dtype=np.float32) if bio_13 is not None else np.zeros(SLOT_MOTION_DIM, dtype=np.float32)
            c_vec = np.asarray(conv_13, dtype=np.float32) if conv_13 is not None else np.zeros(SLOT_MOTION_DIM, dtype=np.float32)
            meta = np.array([1.0 if bio_13 is not None else 0.0, 1.0, float(gyro_z), float(speed) / 0.35], dtype=np.float32)
            self.bio_slots.append(np.concatenate([b_vec, meta]))
            self.conv_slots.append(np.concatenate([c_vec, meta]))
            if len(self.bio_slots) > self.max_len:
                self.bio_slots.pop(0)
                self.conv_slots.pop(0)

        def _pack(slots: List[np.ndarray], ablate: bool = False) -> np.ndarray:
            buf = np.zeros((self.max_len, SLOT_DIM), dtype=np.float32)
            if slots:
                n = len(slots)
                for idx, row in enumerate(slots):
                    dst_row = self.max_len - n + idx
                    r = row.copy()
                    if ablate:
                        r[:SLOT_MOTION_DIM] = ablate_directional_13(r[:SLOT_MOTION_DIM])
                    # Only mark very latest slot as current fresh if this exact tick received new camera frame
                    r[SLOT_MOTION_DIM + 1] = 1.0 if (is_fresh and idx == n - 1) else 0.0
                    buf[dst_row] = r
            return buf.reshape(-1)

        return _pack(self.bio_slots, ablate=False), _pack(self.conv_slots, ablate=False)

    def packed_ablated(self, is_fresh_now: bool = False) -> np.ndarray:
        """Assemble the matched Dir_Ablated temporal tensor from current bio slots."""
        buf = np.zeros((self.max_len, SLOT_DIM), dtype=np.float32)
        if self.bio_slots:
            n = len(self.bio_slots)
            for idx, row in enumerate(self.bio_slots):
                r = row.copy()
                r[:SLOT_MOTION_DIM] = ablate_directional_13(r[:SLOT_MOTION_DIM])
                r[SLOT_MOTION_DIM + 1] = 1.0 if (is_fresh_now and idx == n - 1) else 0.0
                buf[self.max_len - n + idx] = r
        return buf.reshape(-1)


def extract_shared_base_state(
    obs: dict,
    occ_map: SensorLocalOccupancyMap,
    roi: dict,
    vo: dict,
    ipm: dict,
    integrity: IntegrityReport,
) -> np.ndarray:
    """Extract fixed 53-dim non-directional base state shared across all compared models."""
    now = float(obs["time_s"])
    o_static = np.array([
        1.0 if ipm.get("obstacle_detected", False) else 0.0,
        min(1.0, float(ipm.get("estimated_clearance_m", 4.0)) / 2.0),
        float(obs.get("brightness", 0.5)),
        float(obs.get("contrast", 0.0)),
        float(vo.get("raw_lplc2", 0.0)),
        float(vo.get("residual_lplc2", 0.0)),
        float(vo.get("residual_lc4", 0.0)),
    ], dtype=np.float32)
    m_t = extract_ego_polar_memory(occ_map, now)
    gk = roi["gk"]
    alpha = float(gk["alpha_goal"])
    h_t = np.array([
        math.cos(alpha),
        math.sin(alpha),
        min(1.0, float(gk["d_goal"]) / 2.0),
        min(1.0, float(getattr(occ_map, "heading_unc_rad", 0.03)) / 0.5),
        float(occ_map.speed) / 0.35,
        1.0 if integrity.camera_healthy else 0.0,
    ], dtype=np.float32)
    return np.concatenate([o_static, m_t, h_t]).astype(np.float32)


def assemble_state_by_mode(
    shared_base: np.ndarray,
    hist_buf: MotionHistoryBuffer,
    is_fresh_now: bool,
) -> Dict[str, np.ndarray]:
    """Return exact aligned 155-dim state vectors for Full_T4T5, Dir_Ablated, and Conv_Motion."""
    # Rebuild fresh flags cleanly from hist_buf for current tick without mutating slots
    def _pack_raw(slots: List[np.ndarray]) -> np.ndarray:
        buf = np.zeros((HISTORY_CAPTURES, SLOT_DIM), dtype=np.float32)
        n = len(slots)
        for idx, row in enumerate(slots):
            r = row.copy()
            r[SLOT_MOTION_DIM + 1] = 1.0 if (is_fresh_now and idx == n - 1) else 0.0
            buf[HISTORY_CAPTURES - n + idx] = r
        return buf.reshape(-1)

    t_bio = _pack_raw(hist_buf.bio_slots)
    t_abl = hist_buf.packed_ablated(is_fresh_now=is_fresh_now)
    t_conv = _pack_raw(hist_buf.conv_slots)
    return {
        "Full_T4T5": np.concatenate([shared_base, t_bio]).astype(np.float32),
        "Dir_Ablated": np.concatenate([shared_base, t_abl]).astype(np.float32),
        "Conv_Motion": np.concatenate([shared_base, t_conv]).astype(np.float32),
    }


def extract_prefix_candidate_features(
    evaluated: List[Tuple[str, Sequence[str], dict]],
    occ_map: SensorLocalOccupancyMap,
    roi: dict,
) -> np.ndarray:
    """Compute [N, 14] goal-relative features describing ONLY the validated K=10 prefix.

    Also encodes prefix execution rollouts so longer geometric proposals remain grounded
    in the exact [0..10]-tick horizon where the trained checkpoint predicts conflict/wait.
    """
    gk = roi["gk"]
    now = float(occ_map.last_time_s or 0.0)
    # Deduplicate identical 10-tick action prefixes before batched occupancy rollout
    unique_prefs: Dict[Tuple[str, ...], str] = {}
    for nm, sq, _res in evaluated:
        key = tuple(sq[:PREFIX_TICKS])
        if key not in unique_prefs:
            unique_prefs[key] = nm
    unique_eval = occ_map.evaluate_batch([(nm, key) for key, nm in unique_prefs.items()], now=now) if unique_prefs else []
    res_by_key = {tuple(p_sq): p_res for _pnm, p_sq, p_res in unique_eval}
    pref_eval = [(nm, tuple(sq[:PREFIX_TICKS]), res_by_key[tuple(sq[:PREFIX_TICKS])]) for nm, sq, _res in evaluated]

    gx, gy, d_goal, theta_g = gk["gx"], gk["gy"], gk["d_goal"], gk["theta_goal"]
    u_gx, u_gy = gk["u_gx"], gk["u_gy"]
    n_gx, n_gy = -u_gy, u_gx
    x_r, y_r = gk["x_r"], gk["y_r"]
    fp_samples = max(getattr(occ_map, "fp_sample_count", 16), 1)

    rows = np.empty((len(evaluated), CAND_DIM), dtype=np.float32)
    for i, ((_nm, full_sq, _full_res), (_pnm, p_sq, p_res)) in enumerate(zip(evaluated, pref_eval)):
        plen = max(len(p_sq), 1)
        tx = float(p_res["terminal_x_m"])
        ty = float(p_res["terminal_y_m"])
        tyaw = float(p_res["terminal_yaw_rad"])
        goal_prog = float(d_goal - math.hypot(gx - tx, gy - ty))
        cross_end = float((tx - x_r) * n_gx + (ty - y_r) * n_gy)
        dyaw = _wrap(tyaw - theta_g)
        denom = max(float(p_res.get("rollout_samples", plen * fp_samples)), 1.0)
        unk_frac = float(p_res["unknown_hits"]) / denom
        a0 = p_sq[0]
        rows[i] = [
            1.0 if p_res["safe"] else 0.0,
            goal_prog,
            cross_end,
            math.sin(dyaw),
            math.cos(dyaw),
            min(0.30, float(p_res["min_clearance_m"])) / 0.30,
            unk_frac,
            float(sum(a == "brake" for a in p_sq)) / plen,
            float(sum(a in ("forward", "slow") for a in p_sq)) / plen,
            float(sum(a == "left" for a in p_sq) - sum(a == "right" for a in p_sq)) / plen,
            1.0 if a0 == "brake" else 0.0,
            1.0 if a0 in ("forward", "slow") else 0.0,
            float(len(p_sq)) / float(PREFIX_TICKS),
            1.0 if len(full_sq) <= PREFIX_TICKS else 0.0,
        ]
    return rows


def apply_mode_state_mask(s_batch: np.ndarray, mode: str) -> np.ndarray:
    """Enforce exact structural channel ablation per mode (no-op safety guard before train/infer)."""
    s = np.array(s_batch, dtype=np.float32, copy=True)
    if mode == "Dir_Ablated":
        t_view = s[:, SHARED_DIM:].reshape(-1, HISTORY_CAPTURES, SLOT_DIM)
        e_mean = np.mean(t_view[:, :, 3:6], axis=2, keepdims=True)
        t_view[:, :, 0:3] = 0.0
        t_view[:, :, 3:6] = e_mean
        t_view[:, :, 6:9] = 0.0
        t_view[:, :, 9:12] = 0.0
        s[:, SHARED_DIM:] = t_view.reshape(-1, TEMPORAL_DIM)
    return s


def mirror_bio_crossing_features(s_batch: np.ndarray, c_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact left<->right reflection of aligned [N, 155] states & [N, 14] prefix candidates."""
    s = np.array(s_batch, dtype=np.float32, copy=True)
    c = np.array(c_batch, dtype=np.float32, copy=True)

    # Shared M_t: starts after O_STATIC_DIM (7), size 40 = 2 x 4 x 5 -> flip bearing axis
    m0 = O_STATIC_DIM
    m1 = m0 + M_DIM
    m = s[:, m0:m1].reshape(-1, 2, len(RANGES_M), len(BEARINGS_RAD))
    s[:, m0:m1] = m[:, :, :, ::-1].reshape(-1, M_DIM)

    # Shared H_t: sin(alpha_goal) is at m1 + 1 -> negate
    s[:, m1 + 1] = -s[:, m1 + 1]

    # Temporal slots [N, W, 17]: mirror L<->R sectors and flip horizontal sign + gyro_z
    t_view = s[:, SHARED_DIM:].reshape(-1, HISTORY_CAPTURES, SLOT_DIM)
    b = t_view[:, :, :SLOT_MOTION_DIM].copy()
    t_view[:, :, 0:3] = -b[:, :, [2, 1, 0]]
    t_view[:, :, 3:6] = b[:, :, [5, 4, 3]]
    t_view[:, :, 6:9] = b[:, :, [8, 7, 6]]
    t_view[:, :, 9:12] = -b[:, :, [11, 10, 9]]
    # Meta idx 2 within meta (idx 15 overall) is gyro_z -> negate under L<->R mirror
    t_view[:, :, SLOT_MOTION_DIM + 2] = -t_view[:, :, SLOT_MOTION_DIM + 2]
    s[:, SHARED_DIM:] = t_view.reshape(-1, TEMPORAL_DIM)

    # Candidate prefix features: cross_end (2), sin(dyaw) (3), signed_turn_frac (9)
    c[:, 2] = -c[:, 2]
    c[:, 3] = -c[:, 3]
    c[:, 9] = -c[:, 9]
    return s, c
