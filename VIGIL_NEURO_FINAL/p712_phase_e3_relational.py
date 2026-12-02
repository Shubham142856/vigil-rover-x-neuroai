"""Phase E.3 Task 4: Compact Heading-Relative Relational Sensorimotor Representation.

Defines:
  z_t = f_theta(O_t, M_t, H_t, D_t)
where:
  - O_t (19): T4/T5 directional & looming pathway (`spatial_bio_13`) + visual ground/looming cues
  - M_t (40): Rover-heading-aligned 4x5 polar local occupancy & knownness memory from SensorLocalOccupancyMap
  - H_t (6) : Central-complex-inspired relative goal bearing `(cos alpha, sin alpha, d_goal, h_unc, v, cam_ok)`
  - D_t (8) : Dynamic tracker state summary (`tk16[:8]`)
Combined with 12-dim goal-relative candidate action features `c_{t,tau}` to predict actual physical
outcomes `(p_risk, pred_prog, pred_gain, pred_util)`.

Supports exact left<->right mirror transformation `mirror_features(S, C)` for equivariance testing
and mirror-augmented training, plus <2 ms portable NumPy inference (`PortableRelationalModel`).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from safety_arbitrator_v2 import IntegrityReport
    from sensor_occupancy_map import SensorLocalOccupancyMap

def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi

RANGES_M = (0.22, 0.44, 0.72, 1.05)
BEARINGS_RAD = (0.64, 0.30, 0.0, -0.30, -0.64)  # Left (+y) to Right (-y)

STATE_DIM = 73  # 19 (O_t) + 40 (M_t) + 6 (H_t) + 8 (D_t)
CAND_DIM = 11  # Pure kinematic/clearance/exposure trajectory features (no leaked VOI shortcut)


def extract_ego_polar_memory(occ_map: SensorLocalOccupancyMap, now: float) -> np.ndarray:
    """Sample a heading-aligned 4x5 polar patch of `(p_occ, known_conf)` ahead of the rover."""
    x_r, y_r, yaw_r = float(occ_map.pose[0]), float(occ_map.pose[1]), float(occ_map.pose[2])
    states = occ_map.cell_states(now)
    probs = occ_map.occupancy_probs
    out = np.empty((2, len(RANGES_M), len(BEARINGS_RAD)), dtype=np.float32)

    nx, ny = occ_map.nx, occ_map.ny
    x_min, y_min, res = occ_map.x_min, occ_map.y_min, occ_map.res_m

    for r_i, rng_m in enumerate(RANGES_M):
        for b_i, ang in enumerate(BEARINGS_RAD):
            wx = x_r + rng_m * math.cos(yaw_r + ang)
            wy = y_r + rng_m * math.sin(yaw_r + ang)
            ix = int(math.floor((wx - x_min) / res))
            iy = int(math.floor((wy - y_min) / res))
            if 0 <= ix < nx and 0 <= iy < ny:
                x0, x1 = max(0, ix - 1), min(nx, ix + 2)
                y0, y1 = max(0, iy - 1), min(ny, iy + 2)
                sub_p = probs[x0:x1, y0:y1]
                sub_s = states[x0:x1, y0:y1]
                out[0, r_i, b_i] = float(np.mean(sub_p))
                out[1, r_i, b_i] = float(np.mean(sub_s != 0))
            else:
                out[0, r_i, b_i] = 0.50
                out[1, r_i, b_i] = 0.0
    return out.reshape(-1)


def extract_relational_state(
    obs: dict,
    occ_map: SensorLocalOccupancyMap,
    roi: dict,
    vo: dict,
    ipm: dict,
    tk16: np.ndarray,
    integrity: IntegrityReport,
) -> np.ndarray:
    """Assemble 73-dim relational sensorimotor state `[O_t (19), M_t (40), H_t (6), D_t (8)]`."""
    now = float(obs["time_s"])
    bio13 = np.asarray(vo.get("spatial_bio_13", np.zeros(13)), dtype=np.float32).ravel()
    if bio13.shape[0] != 13:
        bio13 = np.zeros(13, dtype=np.float32)
    vis6 = np.array([
        float(obs.get("obstacle_center", 0.0)),
        float(obs.get("looming_center", 0.0)),
        1.0 if ipm.get("obstacle_detected", False) else 0.0,
        min(1.0, float(ipm.get("estimated_clearance_m", 4.0)) / 2.0),
        float(obs.get("brightness", 0.5)),
        float(obs.get("contrast", 0.0)),
    ], dtype=np.float32)
    o_t = np.concatenate([bio13, vis6])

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

    tk_arr = np.asarray(tk16, dtype=np.float32).ravel()
    d_t = tk_arr[:8] if tk_arr.shape[0] >= 8 else np.pad(tk_arr, (0, 8 - tk_arr.shape[0]))
    return np.concatenate([o_t, m_t, h_t, d_t]).astype(np.float32)


def extract_candidate_features(
    evaluated: List[Tuple[str, Sequence[str], dict]],
    occ_map: SensorLocalOccupancyMap,
    roi: dict,
    voi_map: Optional[Dict[str, dict]] = None,
) -> np.ndarray:
    """Compute [N, 12] goal- & heading-relative candidate features per trajectory."""
    gk = roi["gk"]
    gx, gy, d_goal, theta_g = gk["gx"], gk["gy"], gk["d_goal"], gk["theta_goal"]
    u_gx, u_gy = gk["u_gx"], gk["u_gy"]
    n_gx, n_gy = -u_gy, u_gx
    x_r, y_r = gk["x_r"], gk["y_r"]
    fp_samples = max(getattr(occ_map, "fp_sample_count", 16), 1)

    rows = np.empty((len(evaluated), CAND_DIM), dtype=np.float32)
    for i, (nm, sq, res) in enumerate(evaluated):
        tx, ty, tyaw = float(res["terminal_x_m"]), float(res["terminal_y_m"]), float(res["terminal_yaw_rad"])
        d_end = math.hypot(gx - tx, gy - ty)
        goal_prog = float(d_goal - d_end)
        # Signed lateral displacement relative to rover->goal vector (+left, -right)
        cross_end = float((tx - x_r) * n_gx + (ty - y_r) * n_gy)
        dyaw = _wrap(tyaw - theta_g)
        denom = max(float(res.get("rollout_samples", len(sq) * fp_samples)), 1.0)
        unk_frac = float(res["unknown_hits"]) / denom
        free_frac = max(0.0, 1.0 - unk_frac) if res["safe"] else 0.0
        turns = [1.0 if a == "left" else (-1.0 if a == "right" else 0.0) for a in sq]
        turn_frac = float(sum(1 for t in turns if t != 0.0)) / max(len(sq), 1)
        mean_turn = float(sum(turns)) / max(len(sq), 1)
        rows[i] = [
            1.0 if res["safe"] else 0.0,
            goal_prog,
            cross_end,
            math.sin(dyaw),
            math.cos(dyaw),
            min(0.30, float(res["min_clearance_m"])) / 0.30,
            unk_frac,
            free_frac,
            turn_frac,
            mean_turn,
            float(len(sq)) / 40.0,
        ]
    return rows


def mirror_features(state_batch: np.ndarray, cand_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact left<->right reflection of relational `(S_t, C_t)` vectors in body coordinates."""
    s = np.array(state_batch, dtype=np.float32, copy=True)
    c = np.array(cand_batch, dtype=np.float32, copy=True)

    # O_t[0:13]: spatial_bio_13 channel permutation + signed direction flip
    b = s[:, 0:13].copy()
    s[:, 0:3] = -b[:, [2, 1, 0]]
    s[:, 3:6] = b[:, [5, 4, 3]]
    s[:, 6:9] = b[:, [8, 7, 6]]
    s[:, 9:12] = -b[:, [11, 10, 9]]
    # M_t[19:59]: 2 channels x 4 ranges x 5 bearings -> reverse bearing axis [4,3,2,1,0]
    m = s[:, 19:59].reshape(-1, 2, len(RANGES_M), len(BEARINGS_RAD))
    s[:, 19:59] = m[:, :, :, ::-1].reshape(-1, 40)
    # H_t[59:65]: flip sin(alpha_goal) at index 60
    s[:, 60] = -s[:, 60]

    # Candidate features: flip cross_end (2), sin(dyaw) (3), mean_turn (9)
    c[:, 2] = -c[:, 2]
    c[:, 3] = -c[:, 3]
    c[:, 9] = -c[:, 9]
    return s, c


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * x * x * x)))


class PortableRelationalModel:
    """Fast batched NumPy inference for Model E (Relational Bio) and F (Controls)."""

    def __init__(self, weights: dict, mode: str = "E_learned_relational"):
        self.mode = mode
        self.s_mean = np.asarray(weights["s_mean"], dtype=np.float32)
        self.s_std = np.asarray(weights["s_std"], dtype=np.float32)
        self.c_mean = np.asarray(weights["c_mean"], dtype=np.float32)
        self.c_std = np.asarray(weights["c_std"], dtype=np.float32)
        self.enc_w1 = np.asarray(weights["enc_w1"], dtype=np.float32)
        self.enc_b1 = np.asarray(weights["enc_b1"], dtype=np.float32)
        self.enc_w2 = np.asarray(weights["enc_w2"], dtype=np.float32)
        self.enc_b2 = np.asarray(weights["enc_b2"], dtype=np.float32)
        self.head_w1 = np.asarray(weights["head_w1"], dtype=np.float32)
        self.head_b1 = np.asarray(weights["head_b1"], dtype=np.float32)
        self.head_w2 = np.asarray(weights["head_w2"], dtype=np.float32)
        self.head_b2 = np.asarray(weights["head_b2"], dtype=np.float32)

    @staticmethod
    def mask_for_mode(s_batch: np.ndarray, mode: str) -> np.ndarray:
        """Apply control ablation masks cleanly before encoding."""
        if mode == "F_control_conventional":
            # Conventional control strips T4/T5 spatial_bio_13 and ego polar spatial occupancy M_t
            out = np.zeros_like(s_batch, dtype=np.float32)
            out[:, 13:19] = s_batch[:, 13:19]
            out[:, 59:65] = s_batch[:, 59:65]
            return out
        return s_batch

    def encode_state(self, s_vec: np.ndarray) -> np.ndarray:
        """Encode 1D [73] or 2D [B, 73] state once per decision step -> [B, 64] latent z_t."""
        s_in = s_vec[None, :] if s_vec.ndim == 1 else s_vec
        s_in = self.mask_for_mode(s_in, self.mode)
        sn = (s_in - self.s_mean[None, :]) / np.maximum(self.s_std[None, :], 1e-6)
        h1 = _gelu_np(sn @ self.enc_w1 + self.enc_b1[None, :])
        z = np.tanh(h1 @ self.enc_w2 + self.enc_b2[None, :])
        return z[0] if s_vec.ndim == 1 else z

    def predict_candidates(self, z_state: np.ndarray, cands: np.ndarray) -> Dict[str, np.ndarray]:
        """Predict `[p_risk, pred_prog, pred_gain, pred_util]` for [N, 12] candidates given z_t."""
        n = cands.shape[0]
        if z_state.ndim == 1:
            z_b = np.broadcast_to(z_state[None, :], (n, z_state.shape[0]))
        else:
            z_b = z_state
        cn = (cands - self.c_mean[None, :]) / np.maximum(self.c_std[None, :], 1e-6)
        x = np.concatenate([z_b, cn], axis=1)
        h = _gelu_np(x @ self.head_w1 + self.head_b1[None, :])
        raw = h @ self.head_w2 + self.head_b2[None, :]
        r_clip = np.clip(raw[:, 0], -20.0, 20.0)
        g_clip = np.clip(raw[:, 2], -20.0, 20.0)
        return {
            "p_risk": 1.0 / (1.0 + np.exp(-r_clip)),
            "pred_prog": raw[:, 1],
            "pred_gain": 1.0 / (1.0 + np.exp(-g_clip)),
            "pred_util": raw[:, 3],
        }
