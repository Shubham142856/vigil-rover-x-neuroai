"""Phase E Tasks 4 & 5: Oracle-free ray-cast brake-relative uncertainty reduction G_t,
Decision Value of Information (VOI), naive info-gain baseline, and shared-encoder recoverability head.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from safety_arbitrator_v2 import IntegrityReport
from sensor_occupancy_map import CAM_OFFSET_X_M, SensorLocalOccupancyMap, _wrap


def _bin_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def propagate_viewpoints(
    pose_xyy: Tuple[float, float, float],
    speed: float,
    seqs: Sequence[Sequence[str]],
    sample_fracs: Tuple[float, ...] = (0.55, 1.0),
) -> np.ndarray:
    """Propagate differential-drive kinematics for N sequences -> [N, K, 3] camera poses (cam_x, cam_y, yaw)."""
    n_cands = len(seqs)
    n_samp = len(sample_fracs)
    out = np.zeros((n_cands, n_samp, 3), dtype=np.float64)
    x0, y0, yaw0 = float(pose_xyy[0]), float(pose_xyy[1]), float(pose_xyy[2])
    v0 = float(speed)
    for idx, seq in enumerate(seqs):
        x, y, yaw, spd = x0, y0, yaw0, v0
        L = len(seq)
        if L == 0:
            cx = x + CAM_OFFSET_X_M * math.cos(yaw)
            cy = y + CAM_OFFSET_X_M * math.sin(yaw)
            out[idx, :, :] = (cx, cy, yaw)
            continue
        target_steps = [max(0, min(L - 1, int(round(f * L)) - 1)) for f in sample_fracs]
        traj = np.empty((L, 3), dtype=np.float64)
        for t, cmd in enumerate(seq):
            tgt = 0.35 if cmd == "forward" else (0.12 if cmd == "slow" else 0.0)
            sgn = 1.0 if cmd == "left" else (-1.0 if cmd == "right" else 0.0)
            next_spd = spd + max(-0.04, min(0.04, tgt - spd))
            travel = 0.025 * (spd + next_spd)
            mid_yaw = yaw + 0.025 * sgn
            x += travel * math.cos(mid_yaw)
            y += travel * math.sin(mid_yaw)
            yaw = _wrap(yaw + 0.05 * sgn)
            spd = next_spd
            traj[t, 0] = x + CAM_OFFSET_X_M * math.cos(yaw)
            traj[t, 1] = y + CAM_OFFSET_X_M * math.sin(yaw)
            traj[t, 2] = yaw
        for s_i, step_k in enumerate(target_steps):
            out[idx, s_i] = traj[step_k]
    return out


def compute_fixed_roi(
    occ_map: SensorLocalOccupancyMap,
    now: float,
    x_min_roi: Optional[float] = None,
    x_max_roi: float = 1.15,
    y_half_roi: float = 0.36,
) -> dict:
    """Extract fixed corridor ROI cells, invariant downstream weights, and current blocker state.

    Unknown/stale cells preserve p >= 0.50 uncertainty (never collapsed to free), whereas verified
    known-free cells contribute negligible residual entropy.
    """
    x0 = float(occ_map.pose[0])
    x_lo = max(0.05, x0 + 0.04) if x_min_roi is None else float(x_min_roi)
    states = occ_map.cell_states(now)
    probs = occ_map.occupancy_probs

    roi_mask = (
        (occ_map.grid_x >= x_lo)
        & (occ_map.grid_x <= x_max_roi)
        & (np.abs(occ_map.grid_y) <= y_half_roi)
    )
    rx = occ_map.grid_x[roi_mask]
    ry = occ_map.grid_y[roi_mask]
    rst = states[roi_mask]
    rp = probs[roi_mask]

    # Enforce unknown/stale != free: unknown/stale carries at least p=0.50 binary entropy + age uncertainty
    eff_p = np.where(rst == 0, 0.50, rp)
    cell_u = np.where(rst == 0, 1.0 + 0.35, _bin_entropy(eff_p))
    # Known-free cells (rst == 1) have tiny residual gain so open space never chases empty exploration
    cell_u = np.where(rst == 1, 0.08 * cell_u, cell_u)

    # Detect whether center forward strip is blocked downstream of rover
    center_occ = (rst == 2) & (np.abs(ry) <= 0.16)
    forward_blocked = bool(np.any(center_occ))
    x_blk = float(np.min(rx[center_occ])) if forward_blocked else x_max_roi

    center_unk = (rst == 0) & (np.abs(ry) <= 0.15)
    forward_clear = (not forward_blocked) and (float(np.mean(rst[np.abs(ry) <= 0.14] == 1)) >= 0.72 if np.any(np.abs(ry) <= 0.14) else False)
    heading_unc = float(getattr(occ_map, "heading_unc_rad", 0.03))

    # Invariant downstream decision importance weight w_t(c) across all candidate trajectories:
    # - When forward goal path is already verified clear (and heading reasonably settled), weights -> 0.
    # - When blocked at x_blk, focus weights downstream of blocker (x >= x_blk - 0.03) covering left/right flanks.
    # - When unblocked but center contains unknowns or high heading uncertainty, focus on forward strip.
    weights = np.zeros_like(cell_u)
    if forward_clear and heading_unc < 0.25:
        weights[:] = 0.0
    elif forward_blocked:
        downstream = rx >= (x_blk - 0.03)
        weights[downstream] = np.where(np.abs(ry[downstream]) <= 0.24, 1.0, 0.55)
    else:
        weights = np.where(np.abs(ry) <= 0.16, 1.0, 0.30 if heading_unc >= 0.25 else 0.05)

    w_sum = float(np.sum(weights * np.where(rst == 0, 1.0, 0.1)))
    u_roi = float(np.sum(weights * cell_u) / max(float(np.sum(weights)), 1e-6))

    # Side-specific bypass unknown fractions behind x_blk for VOI
    post_blk = rx >= (x_blk - 0.02) if forward_blocked else (rx >= x0 + 0.12)
    left_unk = float(np.mean((rst == 0)[post_blk & (ry >= 0.04) & (ry <= 0.28)])) if np.any(post_blk & (ry >= 0.04) & (ry <= 0.28)) else 0.0
    right_unk = float(np.mean((rst == 0)[post_blk & (ry <= -0.04) & (ry >= -0.28)])) if np.any(post_blk & (ry <= -0.04) & (ry >= -0.28)) else 0.0
    left_occ = bool(np.any((rst == 2) & post_blk & (ry >= 0.08) & (ry <= 0.26)))
    right_occ = bool(np.any((rst == 2) & post_blk & (ry <= -0.08) & (ry >= -0.26)))

    return {
        "states": states,
        "rx": rx,
        "ry": ry,
        "rst": rst,
        "cell_u": cell_u,
        "weights": weights,
        "w_norm": max(float(np.sum(weights)), 1e-6),
        "u_task_roi": u_roi,
        "forward_blocked": forward_blocked,
        "forward_clear": forward_clear,
        "x_blk": x_blk,
        "left_unk": left_unk,
        "right_unk": right_unk,
        "left_occ": left_occ,
        "right_occ": right_occ,
        "heading_unc": heading_unc,
        "post_blk_mask": post_blk,
    }


def _raycast_visible_mask(
    cam_poses: np.ndarray,
    roi_xy: np.ndarray,
    occ_states: np.ndarray,
    x_min: float,
    y_min: float,
    res_m: float,
    nx: int,
    ny: int,
    tan_half_fov: float,
) -> np.ndarray:
    """Vectorized 2D line-of-sight FOV + obstacle occlusion mask [N, M_roi] across K sample poses.

    Ray samples stop just before the target ROI cell (t in [0.06, 0.88]) so an occupied blocker
    prevents seeing any unknown cell behind it, while an edge ray past the blocker clears.
    """
    n_cands, n_samp, _ = cam_poses.shape
    m_roi = roi_xy.shape[0]
    vis_any = np.zeros((n_cands, m_roi), dtype=bool)
    if m_roi == 0:
        return vis_any

    # 18 float32 samples along [0.04, 0.90] (~0.045m step) prevents barrier tunneling in <5ms
    ts = np.linspace(0.04, 0.90, 18, dtype=np.float32)[None, :]  # [1, S]
    occ_grid = occ_states == 2
    roi_f = roi_xy.astype(np.float32)

    for k in range(n_samp):
        cx = cam_poses[:, k, 0:1].astype(np.float32)   # [N, 1]
        cy = cam_poses[:, k, 1:2].astype(np.float32)
        yaw = cam_poses[:, k, 2:3].astype(np.float32)
        cos_y = np.cos(yaw)
        sin_y = np.sin(yaw)

        dx = roi_f[None, :, 0] - cx  # [N, M]
        dy = roi_f[None, :, 1] - cy
        r2 = dx * dx + dy * dy
        fwd = dx * cos_y + dy * sin_y
        lat = np.abs(-dx * sin_y + dy * cos_y)
        in_fov = (r2 >= 0.0324) & (r2 <= 1.1664) & (fwd > 0.04) & (lat <= tan_half_fov * fwd)

        if not np.any(in_fov):
            continue

        ni, mi = np.nonzero(in_fov)
        rx_s = cx[ni, 0:1] + dx[ni, mi][:, None] * ts
        ry_s = cy[ni, 0:1] + dy[ni, mi][:, None] * ts
        ix = np.floor((rx_s - x_min) / res_m).astype(np.int32)
        iy = np.floor((ry_s - y_min) / res_m).astype(np.int32)
        in_g = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix_c = np.clip(ix, 0, nx - 1)
        iy_c = np.clip(iy, 0, ny - 1)
        blocked = np.any(in_g & occ_grid[ix_c, iy_c], axis=1)

        clear_idx = ~blocked
        vis_any[ni[clear_idx], mi[clear_idx]] = True
    return vis_any


def evaluate_causal_candidates(
    evaluated: List[Tuple[str, Sequence[str], dict]],
    occ_map: SensorLocalOccupancyMap,
    belief_snap: dict,
    integrity: IntegrityReport,
    mode: str = "causal_voi",  # "causal_voi" | "naive_ig" | "brake_hold" | "random_scan"
    rng: Optional[np.random.Generator] = None,
    causal_weight: float = 0.70,
    voi_weight: float = 0.85,
) -> Dict[str, dict]:
    """Compute per-candidate causal G_t, Decision VOI, admissibility, and score delta j_delta.

    Strictly oracle-free: uses only SensorLocalOccupancyMap, IntegrityReport, and belief_snap.
    """
    now = float(occ_map.last_time_s) if occ_map.last_time_s is not None else 0.0
    n_cands = len(evaluated)
    names = [nm for nm, _sq, _r in evaluated]
    seqs = [sq for _nm, sq, _r in evaluated]
    safe_mask = np.array([bool(r["safe"]) for _nm, _sq, r in evaluated], dtype=bool)

    # Hard outage guard: if camera unhealthy (blackout/frozen/glare/temp_delay), expected gain G_t == 0 & VOI == 0
    cam_ok = bool(integrity.camera_healthy and belief_snap.get("camera_healthy", True))
    roi = compute_fixed_roi(occ_map, now)

    out: Dict[str, dict] = {}
    if mode == "brake_hold":
        for nm, sq, res in evaluated:
            is_brake = nm == "hold_brake" or sq[0] == "brake"
            out[nm] = {
                "g_t": 0.0,
                "voi": 0.0,
                "admissible": True,
                "j_delta": 2.0 if is_brake and roi["forward_blocked"] else 0.0,
                "reason": "brake_hold_baseline",
            }
        return out

    if mode == "naive_ig":
        # Naive baseline: rewards raw info_gain_cells (no ray occlusion check, no brake-relative baseline, no VOI)
        for nm, sq, res in evaluated:
            if not res["safe"]:
                out[nm] = {"g_t": 0.0, "voi": 0.0, "admissible": False, "j_delta": -1e6, "reason": "unsafe"}
                continue
            raw_ig = float(res.get("info_gain_cells", 0)) / 120.0
            g_naive = float(min(1.0, raw_ig)) if cam_ok else 0.0
            out[nm] = {
                "g_t": g_naive,
                "voi": g_naive,
                "admissible": True,
                "j_delta": 0.45 * g_naive,
                "reason": "naive_ig",
            }
        return out

    if mode == "random_scan":
        if rng is None:
            rng = np.random.default_rng(0)
        rand_bonus = rng.uniform(0.0, 0.35, size=n_cands) if cam_ok else np.zeros(n_cands)
        for idx, (nm, sq, res) in enumerate(evaluated):
            is_scan = "scan_" in nm or "pe_peek_" in nm or "detour_" in nm
            b = float(rand_bonus[idx]) if (res["safe"] and is_scan and cam_ok) else 0.0
            out[nm] = {"g_t": 0.0, "voi": 0.0, "admissible": bool(res["safe"]), "j_delta": b, "reason": "random_scan"}
        return out

    # --- Causal brake-relative G_t & Bayesian Decision VOI ---
    if not cam_ok or roi["rx"].size == 0:
        for nm, _sq, res in evaluated:
            out[nm] = {
                "g_t": 0.0,
                "voi": 0.0,
                "g_left": 0.0,
                "g_right": 0.0,
                "admissible": bool(res["safe"]),
                "j_delta": 0.0,
                "reason": "camera_unhealthy_zero_gain" if not cam_ok else "empty_roi",
            }
        return out

    # Filter to unknown, nonzero-weight ROI cells BEFORE ray-casting (zero wasted work on known-free/zero-weight cells!)
    is_unk_roi = (roi["rst"] == 0) & (roi["weights"] > 0.0)
    if not np.any(is_unk_roi) or not np.any(safe_mask):
        for nm, _sq, res in evaluated:
            out[nm] = {
                "g_t": 0.0,
                "voi": 0.0,
                "g_left": 0.0,
                "g_right": 0.0,
                "admissible": bool(res["safe"]),
                "j_delta": 0.0,
                "reason": "known_free_or_no_safe",
            }
        return out

    # Subsample stride 4 across unknown ROI cells (~0.12m grid, ~100 pts) for <6ms real-time ray-casting
    unk_idx = np.flatnonzero(is_unk_roi)[::4]
    roi_xy = np.column_stack((roi["rx"][unk_idx], roi["ry"][unk_idx]))
    w_unk = roi["weights"][unk_idx]
    cu_unk = roi["cell_u"][unk_idx]
    post_unk = roi["post_blk_mask"][unk_idx]
    ry_unk = roi["ry"][unk_idx]
    tan_half = math.tan(0.5 * occ_map.cam_hfov_rad)

    # Sample both midpoint apex (0.55) and terminal pose (1.0) ONLY for safe multi-step trajectories
    # so S-curve bypasses see behind [0.55, 0.0] at their lateral apex without missing 50ms deadlines.
    safe_idx = np.flatnonzero(safe_mask)
    safe_seqs = [seqs[i] for i in safe_idx]
    x_br, y_br, yaw_br = float(occ_map.pose[0]), float(occ_map.pose[1]), float(occ_map.pose[2])
    brake_cam = np.array([[[x_br + CAM_OFFSET_X_M * math.cos(yaw_br), y_br + CAM_OFFSET_X_M * math.sin(yaw_br), yaw_br]]], dtype=np.float64)
    cand_cams_safe = propagate_viewpoints(occ_map.pose, occ_map.speed, safe_seqs, sample_fracs=(0.55, 1.0))

    brake_vis = _raycast_visible_mask(
        brake_cam, roi_xy, roi["states"], occ_map.x_min, occ_map.y_min, occ_map.res_m, occ_map.nx, occ_map.ny, tan_half
    )[0]  # [M_unk]
    cand_vis_safe = _raycast_visible_mask(
        cand_cams_safe, roi_xy, roi["states"], occ_map.x_min, occ_map.y_min, occ_map.res_m, occ_map.nx, occ_map.ny, tan_half
    )  # [N_safe, M_unk]

    # Only count currently UNKNOWN/STALE weighted cells revealed by tau that brake baseline does NOT see!
    eff_gain_per_cell = w_unk * (0.72 * cu_unk)
    # Rescale w_norm expectation smoothly since stride ::4 samples 1/4 of unk cells
    eff_gain_scaled = 4.0 * eff_gain_per_cell
    new_reveal_safe = cand_vis_safe & (~brake_vis[None, :])
    g_raw_safe = (new_reveal_safe @ eff_gain_scaled) / max(roi["w_norm"] * 0.45, 1e-6)
    g_vals = np.zeros(n_cands, dtype=np.float64)
    g_vals[safe_idx] = np.clip(g_raw_safe, 0.0, 1.0)

    # Side-specific gain over downstream bypass zones
    left_zone = post_unk & (ry_unk >= 0.04) & (ry_unk <= 0.30)
    right_zone = post_unk & (ry_unk <= -0.04) & (ry_unk >= -0.30)
    g_left = np.zeros(n_cands, dtype=np.float64)
    g_right = np.zeros(n_cands, dtype=np.float64)
    g_left[safe_idx] = np.clip(((new_reveal_safe & left_zone[None, :]) @ eff_gain_scaled) / max(roi["w_norm"] * 0.20, 1e-6), 0.0, 1.0)
    g_right[safe_idx] = np.clip(((new_reveal_safe & right_zone[None, :]) @ eff_gain_scaled) / max(roi["w_norm"] * 0.20, 1e-6), 0.0, 1.0)

    # Bayesian Decision VOI
    post_unk_frac = max(roi["left_unk"], roi["right_unk"])
    if roi["forward_clear"] and roi["heading_unc"] < 0.25:
        decision_sensitivity = 0.0
    elif roi["forward_blocked"]:
        u_pass = 0.85
        u_blocked_stay = -0.75
        u_alt_safe = 0.55 if not (roi["left_occ"] and roi["right_occ"]) else -0.20
        eu_prior_go = 0.5 * u_pass + 0.5 * u_blocked_stay
        max_eu_prior = max(eu_prior_go, u_alt_safe)
        eu_with_obs = 0.5 * max(u_pass, u_alt_safe) + 0.5 * u_alt_safe
        voi_base = max(0.0, eu_with_obs - max_eu_prior)
        decision_sensitivity = min(1.0, 2.2 * voi_base * (0.4 + 0.6 * post_unk_frac))
    else:
        fwd_unk = float(np.mean((roi["rst"] == 0) & (np.abs(roi["ry"]) <= 0.16))) if roi["rst"].size else 0.0
        decision_sensitivity = min(0.75, 0.65 * fwd_unk + (0.35 if roi["heading_unc"] >= 0.25 else 0.0))

    # VOI requires candidate to actually reveal decision-relevant downstream cells (not unrelated side margins)
    downstream_rel_safe = new_reveal_safe & post_unk[None, :] & (np.abs(ry_unk)[None, :] <= 0.28)
    rel_frac_safe = np.clip((downstream_rel_safe @ eff_gain_scaled) / max(roi["w_norm"] * 0.25, 1e-6), 0.0, 1.0)
    voi_vals = np.zeros(n_cands, dtype=np.float64)
    voi_vals[safe_idx] = np.clip(decision_sensitivity * rel_frac_safe, 0.0, 1.0)

    # Dead-end baffle myopia penalty when forward blocker is close & short fwd creeps would trap the rover
    best_bypass_x = max(
        (float(r["progress_x_m"]) for nm, sq, r in evaluated if r["safe"] and ("pe_" in nm or "detour_" in nm or "s_" in nm)),
        default=0.0,
    )

    for idx, (nm, sq, res) in enumerate(evaluated):
        gt = float(g_vals[idx])
        voi = float(voi_vals[idx])
        gl = float(g_left[idx])
        gr = float(g_right[idx])
        j_delta = causal_weight * gt + voi_weight * voi

        # Break baffle-trap myopia: if blocker is ahead AND safe flank bypass exists, don't creep straight into bumper lock
        if roi["forward_blocked"] and sq[0] in ("forward", "slow") and "pe_" not in nm and "detour_" not in nm and "s_" not in nm:
            if float(res["progress_x_m"]) < 0.26 and best_bypass_x >= 0.20:
                j_delta -= 0.30
        if nm == "hold_brake" and roi["forward_blocked"] and best_bypass_x >= 0.20:
            j_delta -= 0.15

        out[nm] = {
            "g_t": gt,
            "voi": voi,
            "g_left": gl,
            "g_right": gr,
            "admissible": bool(res["safe"]),
            "j_delta": float(j_delta),
            "forward_blocked": roi["forward_blocked"],
            "forward_clear": roi["forward_clear"],
            "reason": "causal_voi_ok" if voi > 0.02 else ("causal_gt_ok" if gt > 0.02 else "causal_zero"),
        }
    return out


class PortableRecoverabilityPredictor:
    """Task 5: Batched NumPy inference for shared-encoder recoverability & delta_u prediction."""

    def __init__(self, weights_dict: dict):
        self.mean = np.asarray(weights_dict["rec_feat_mean"], dtype=np.float32)
        self.std = np.asarray(weights_dict["rec_feat_std"], dtype=np.float32)
        self.w1 = np.asarray(weights_dict["rec_w1"], dtype=np.float32)
        self.b1 = np.asarray(weights_dict["rec_b1"], dtype=np.float32)
        self.w2 = np.asarray(weights_dict["rec_w2"], dtype=np.float32)
        self.b2 = np.asarray(weights_dict["rec_b2"], dtype=np.float32)

    @staticmethod
    def build_features_batch(
        obs_emb_mean: np.ndarray,
        m_vecs: np.ndarray,
        cand_scalars: np.ndarray,
    ) -> np.ndarray:
        """Assemble [N, D] features from shared 340-dim Phase D embedding + 27-dim maneuver + 6 scalars."""
        n = m_vecs.shape[0]
        emb_tile = np.broadcast_to(obs_emb_mean[None, :], (n, obs_emb_mean.shape[0]))
        return np.concatenate([emb_tile, m_vecs, cand_scalars], axis=1).astype(np.float32)

    def predict_batch(self, feats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_norm = (feats - self.mean[None, :]) / np.maximum(self.std[None, :], 1e-6)
        h = np.maximum(0.0, x_norm @ self.w1 + self.b1[None, :])
        logits = h @ self.w2 + self.b2[None, :]
        rec_logit = np.clip(logits[:, 0], -20.0, 20.0)
        du_logit = np.clip(logits[:, 1], -20.0, 20.0)
        p_rec = 1.0 / (1.0 + np.exp(-rec_logit))
        du_hat = 1.0 / (1.0 + np.exp(-du_logit))
        return p_rec, du_hat


def evaluate_learned_causal_candidates(
    evaluated: List[Tuple[str, Sequence[str], dict]],
    occ_map: SensorLocalOccupancyMap,
    belief_snap: dict,
    integrity: IntegrityReport,
    obs_emb_mean: np.ndarray,
    m_vecs: np.ndarray,
    rec_predictor: PortableRecoverabilityPredictor,
    causal_weight: float = 0.50,
    rec_weight: float = 0.45,
    voi_weight: float = 0.85,
) -> Dict[str, dict]:
    """Conservatively fuse frozen Phase D shared-encoder recoverability head with oracle-free VOI.

    Hard-suppressed under unhealthy camera or unsafe swept footprint (never hallucinates gain).
    """
    base = evaluate_causal_candidates(
        evaluated, occ_map, belief_snap, integrity, mode="causal_voi", causal_weight=causal_weight, voi_weight=voi_weight
    )
    cam_ok = bool(integrity.camera_healthy and belief_snap.get("camera_healthy", True))
    if not cam_ok or not evaluated:
        for v in base.values():
            v["p_rec"] = 0.0
            v["du_pred"] = 0.0
        return base

    now = float(occ_map.last_time_s) if occ_map.last_time_s is not None else 0.0
    roi = compute_fixed_roi(occ_map, now)
    sc_rows = np.empty((len(evaluated), 6), dtype=np.float32)
    for i, (_nm, _sq, res) in enumerate(evaluated):
        sc_rows[i] = [
            1.0 if res["safe"] else 0.0,
            float(res["progress_x_m"]),
            float(res["terminal_y_m"]),
            min(0.30, float(res["min_clearance_m"])),
            1.0,
            1.0 if roi["forward_blocked"] else 0.0,
        ]
    feats = rec_predictor.build_features_batch(obs_emb_mean, m_vecs, sc_rows)
    p_rec, du_hat = rec_predictor.predict_batch(feats)

    for i, (nm, sq, res) in enumerate(evaluated):
        b = base[nm]
        pr = float(p_rec[i]) if res["safe"] else 0.0
        du = float(du_hat[i]) if res["safe"] else 0.0
        b["p_rec"] = pr
        b["du_pred"] = du
        # Learned recoverability boosts j_delta ONLY when candidate has positive VOI & admissible trajectory
        if res["safe"] and b["voi"] > 0.01:
            b["j_delta"] = float(b["j_delta"]) + rec_weight * pr * du
        elif res["safe"] and roi["forward_clear"]:
            # Never override known-free open corridor with spurious learned recoverability
            b["p_rec"] = 0.0
            b["du_pred"] = 0.0
    return base
