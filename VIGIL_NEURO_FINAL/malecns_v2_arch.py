"""VIGIL-MaleCNS V2 Architecture Prototype (Stage 4 — Design & Structural Verification).

Implements RD Section 5 & Stage 4 proposed mechanisms WITHOUT launching Stage 5 training yet:
  1. True Sequential Connectome Core (`encode_sequence` + online `step_observation`):
       h_t = (1 - alpha) * h_{t-1} + alpha * tanh(W_eff h_{t-1} + (B_in * M_sens) o_t + b_h)
     where W_eff = M_ij * s_ij * f(N_ij) * softplus(theta_ij) and h_t persists across genuine
     sequential physical observations o_{1..T} (fixing the constant-input h=0 snapshot limitation).
  2. Anatomically Structured Sensory Mask `M_sens`:
     Routes optic T4/T5 features strictly to `t4t5_directional_motion` neurons, looming features to
     `lc4_lplc2_looming`, CX heading to `central_complex_heading`, and spatial/tracker channels to
     `dynamic_predictive_belief` / `causal_active_perception`.
  3. Factored Bilinear State-Action Interaction Decoder (`d_cand` linear skip REMOVED):
       z_t = tanh(h_t[readout_idx] @ W_z)      (low-rank connectome bottleneck)
       e_a = tanh(a_feat @ W_a + b_a)          (engineered action representation)
       u_{t,a} = W_h z_t + W_ea e_a + U ((P z_t) * (Q e_a))
     forcing candidate consequences to depend multiplicatively on biological state h_t.
  4. Multi-Horizon Conditional Survival & Combined Loss (Eqs. B-F, reusing Phase C conventions):
     - Observation prediction error: o_hat_{t+1} = D(z_t, e_{a_t})  [L_pred / L_state]
     - T4/T5 auxiliary relative-motion head from `t4t5` activity     [L_motion]
     - Monotone cumulative risk R_H = 1 - prod_k (1 - q_k), k in [0.25, 0.5, 1.0, 2.0, 4.0]s [L_survival]
     - Candidate utility, progress, ranking, and post-maneuver future viability V_hat(b_{t+H}) [L_util + L_rank].
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse as sp_sparse

try:
    import cupy as cp
    import cupyx.scipy.sparse as cp_sparse
    HAS_CUPY = True
except Exception:
    cp = None
    cp_sparse = None
    HAS_CUPY = False

from malecns_lif import select_device, transform_synapse_counts


SURVIVAL_HORIZONS_S = (0.25, 0.50, 1.00, 2.00, 4.00)


def _softplus(x, xp):
    return xp.log1p(xp.exp(-xp.abs(x))) + xp.maximum(x, 0.0)


def _sigmoid(x, xp):
    xc = xp.clip(x, -25.0, 25.0)
    return 1.0 / (1.0 + xp.exp(-xc))


def build_sensory_pathway_mask(
    state_dim: int,
    sensory_idx: np.ndarray,
    groups: Dict[str, np.ndarray],
) -> np.ndarray:
    """Build [state_dim, n_sensory] biological routing mask M_sens honoring optic/CX pathways."""
    n_sens = len(sensory_idx)
    mask = np.zeros((state_dim, n_sens), dtype=np.float32)

    t4t5_cols = np.asarray([bool(groups.get("t4t5_directional_motion", np.zeros(1, bool))[nid]) for nid in sensory_idx], dtype=bool)
    lplc_cols = np.asarray([bool(groups.get("lc4_lplc2_looming", np.zeros(1, bool))[nid]) for nid in sensory_idx], dtype=bool)
    cx_cols = np.asarray([bool(groups.get("central_complex_heading", np.zeros(1, bool))[nid]) for nid in sensory_idx], dtype=bool)
    dyn_cols = np.asarray([bool(groups.get("dynamic_predictive_belief", np.zeros(1, bool))[nid]) for nid in sensory_idx], dtype=bool)
    cap_cols = np.asarray([bool(groups.get("causal_active_perception", np.zeros(1, bool))[nid]) for nid in sensory_idx], dtype=bool)

    if state_dim >= 155:
        # 0..3: ipm & brightness/contrast -> dynamic belief + looming + optic
        mask[0:4, lplc_cols | dyn_cols] = 1.0
        # 4..6: raw/res lplc2, lc4 -> lc4_lplc2_looming
        mask[4:7, lplc_cols] = 1.0
        # 7..46: 4x5 polar memory (p_occ, known_conf) -> spatial belief & active perception
        mask[7:47, dyn_cols | cap_cols | cx_cols] = 1.0
        # 47..52: H_t goal heading, unc, speed, camera_healthy -> central_complex_heading
        mask[47:53, cx_cols] = 1.0
        # 53..154: 6 historical frames x 17 dims (0..12 T4/T5 motion + 13..16 fresh/gyro/speed)
        for slot in range(6):
            s0 = 53 + slot * 17
            mask[s0 : s0 + 12, t4t5_cols] = 1.0
            mask[s0 + 12, t4t5_cols | lplc_cols] = 1.0
            mask[s0 + 13 : s0 + 17, cx_cols | t4t5_cols] = 1.0
        # 155..170: Phase D Kalman tracker summary -> dynamic_predictive_belief + cx
        if state_dim > 155:
            mask[155:state_dim, dyn_cols | cx_cols] = 1.0
    else:
        mask[:, :] = 1.0

    # Safety fallback: if a specific subset subgraph has no nodes in a group, allow all sensory cols for that row
    empty_rows = np.sum(mask, axis=1) < 0.5
    if np.any(empty_rows):
        mask[empty_rows, :] = 1.0
    return mask


class MaleCNSV2Network:
    """Sequential Sparse MaleCNS Encoder + Factored Bilinear State-Action Interaction Core."""

    def __init__(
        self,
        n_nodes: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        syn_counts: np.ndarray,
        edge_signs: np.ndarray,
        sensory_idx: np.ndarray,
        readout_idx: np.ndarray,
        groups: Dict[str, np.ndarray],
        state_dim: int = 171,
        cand_dim: int = 18,
        latent_dim: int = 32,
        n_horizons: int = 5,
        alpha: float = 0.45,
        obs_pred_dim: int = 24,
        motion_aux_dim: int = 4,
        device: str = "cpu",
        seed: int = 71203,
        allow_direct_bypass: bool = False,
    ):
        self.n_nodes = int(n_nodes)
        self.state_dim = int(state_dim)
        self.cand_dim = int(cand_dim)
        self.latent_dim = int(latent_dim)
        self.n_horizons = int(n_horizons)
        self.alpha = float(alpha)
        self.obs_pred_dim = int(obs_pred_dim)
        self.motion_aux_dim = int(motion_aux_dim)
        self.allow_direct_bypass = bool(allow_direct_bypass)

        self.indptr_cpu = np.asarray(indptr, dtype=np.int32)
        self.indices_cpu = np.asarray(indices, dtype=np.int32)
        self.nnz = int(len(self.indices_cpu))
        self.prior_cpu = transform_synapse_counts(syn_counts, "log1p_row_norm", indptr=self.indptr_cpu, n_nodes=self.n_nodes)
        self.signs_cpu = np.asarray(edge_signs, dtype=np.float32)

        self.sensory_idx_cpu = np.asarray(sensory_idx, dtype=np.int32)
        self.readout_idx_cpu = np.asarray(readout_idx, dtype=np.int32)
        self.t4t5_idx_cpu = np.flatnonzero(groups.get("t4t5_directional_motion", np.zeros(self.n_nodes, bool))).astype(np.int32)
        if len(self.t4t5_idx_cpu) == 0:
            self.t4t5_idx_cpu = self.sensory_idx_cpu

        self.device = select_device(device)
        self.xp = cp if (self.device == "cuda" and HAS_CUPY) else np
        xp = self.xp

        m_sens_cpu = build_sensory_pathway_mask(self.state_dim, self.sensory_idx_cpu, groups)
        self.m_sens_dev = xp.asarray(m_sens_cpu)

        n_sens = max(1, len(self.sensory_idx_cpu))
        n_read = max(1, len(self.readout_idx_cpu))
        n_t4 = max(1, len(self.t4t5_idx_cpu))
        L = self.latent_dim

        rng = np.random.default_rng(seed)
        self.theta_init = 0.54132485
        # Output tuple per candidate: [q_1..q_H (H), prog (1), util (1), viability (1)] -> H + 3
        out_dim = self.n_horizons + 3

        self.params: Dict[str, object] = {
            # Connectome edge conductance parameters & biologically routed sensory weights
            "theta": xp.asarray(np.full(self.nnz, self.theta_init, dtype=np.float32)),
            "b_in": xp.asarray((rng.normal(0.0, math.sqrt(1.5 / self.state_dim), size=(self.state_dim, n_sens)).astype(np.float32)) * m_sens_cpu),
            "h_bias": xp.asarray(np.zeros(n_sens, dtype=np.float32)),
            # Connectome bottleneck latent z_t = tanh(h_read @ w_z)
            "w_z": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / n_read), size=(n_read, L)).astype(np.float32)),
            # Action encoder e_a = tanh(c @ w_a + b_a)
            "w_a": xp.asarray(rng.normal(0.0, math.sqrt(1.5 / max(1, self.cand_dim)), size=(self.cand_dim, L)).astype(np.float32)),
            "b_a": xp.asarray(np.zeros(L, dtype=np.float32)),
            # Bilinear state-action interaction head: u = z @ W_hz + e @ W_ae + ((z @ P) * (e @ Q)) @ U
            "w_hz": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32)),
            "w_ae": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32)),
            "p_bil": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32)),
            "q_bil": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32)),
            "u_bil": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / L), size=(L, L)).astype(np.float32)),
            "w_out": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / L), size=(L, out_dim)).astype(np.float32)),
            "b_out": xp.asarray(np.zeros(out_dim, dtype=np.float32)),
            # Auxiliary pathway supervision heads (Eq. B observation pred + T4/T5 motion velocity head)
            "w_obs_pred": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / (2 * L)), size=(2 * L, self.obs_pred_dim)).astype(np.float32)),
            "b_obs_pred": xp.asarray(np.zeros(self.obs_pred_dim, dtype=np.float32)),
            "w_mot_aux": xp.asarray(rng.normal(0.0, math.sqrt(1.0 / n_t4), size=(n_t4, self.motion_aux_dim)).astype(np.float32)),
            "b_mot_aux": xp.asarray(np.zeros(self.motion_aux_dim, dtype=np.float32)),
        }
        if self.allow_direct_bypass:
            self.params["d_cand_opt"] = xp.asarray(np.zeros((self.cand_dim, out_dim), dtype=np.float32))

        self.indptr_dev = xp.asarray(self.indptr_cpu)
        self.indices_dev = xp.asarray(self.indices_cpu)
        self.prior_dev = xp.asarray(self.prior_cpu)
        self.signs_dev = xp.asarray(self.signs_cpu)
        self.sens_dev = xp.asarray(self.sensory_idx_cpu)
        self.read_dev = xp.asarray(self.readout_idx_cpu)
        self.t4t5_dev = xp.asarray(self.t4t5_idx_cpu)

        dummy = sp_sparse.csr_matrix(
            (np.arange(1, self.nnz + 1, dtype=np.float64), self.indices_cpu, self.indptr_cpu),
            shape=(self.n_nodes, self.n_nodes),
        )
        dummy_t = dummy.T.tocsr()
        self.perm_fwd_to_T_dev = xp.asarray((dummy_t.data.astype(np.int64) - 1).astype(np.int32))
        self.indptr_T_dev = xp.asarray(dummy_t.indptr.astype(np.int32))
        self.indices_T_dev = xp.asarray(dummy_t.indices.astype(np.int32))

        deg = np.diff(self.indptr_cpu)
        self.post_rows_dev = xp.asarray(np.repeat(np.arange(self.n_nodes, dtype=np.int32), deg))
        self.pre_cols_dev = xp.asarray(self.indices_cpu)

        # Online persistent biological state for closed-loop 20 Hz inference
        self.online_h = xp.zeros((self.n_nodes, 1), dtype=xp.float32)

    def reset_online_state(self) -> None:
        self.online_h = self.xp.zeros((self.n_nodes, 1), dtype=self.xp.float32)

    def _effective_edge_data(self):
        xp = self.xp
        g = _softplus(self.params["theta"], xp)
        return self.signs_dev * self.prior_dev * g, g

    def _make_csr(self, data_dev):
        if self.device == "cuda":
            return cp_sparse.csr_matrix((data_dev, self.indices_dev, self.indptr_dev), shape=(self.n_nodes, self.n_nodes))
        return sp_sparse.csr_matrix((data_dev, self.indices_cpu, self.indptr_cpu), shape=(self.n_nodes, self.n_nodes))

    def _make_csr_T(self, data_dev):
        t_data = data_dev[self.perm_fwd_to_T_dev]
        if self.device == "cuda":
            return cp_sparse.csr_matrix((t_data, self.indices_T_dev, self.indptr_T_dev), shape=(self.n_nodes, self.n_nodes))
        return sp_sparse.csr_matrix((t_data, self.indices_T_dev, self.indptr_T_dev), shape=(self.n_nodes, self.n_nodes))

    def step_observation(self, o_t: np.ndarray) -> np.ndarray:
        """Advance persistent biological connectome state h_t by ONE genuine physical tick o_t."""
        xp = self.xp
        o_vec = xp.asarray(np.asarray(o_t, dtype=np.float32).reshape(1, -1))
        w_csr = self._make_csr(self._effective_edge_data()[0])
        b_eff = self.params["b_in"] * self.m_sens_dev
        drive = (o_vec @ b_eff + self.params["h_bias"][None, :]).T
        ext = xp.zeros((self.n_nodes, 1), dtype=xp.float32)
        ext[self.sens_dev, :] += drive
        z = xp.tanh(w_csr @ self.online_h + ext)
        self.online_h = (1.0 - self.alpha) * self.online_h + self.alpha * z
        z_lat = xp.tanh(self.online_h[self.read_dev, :].T @ self.params["w_z"])
        return (cp.asnumpy(z_lat) if self.device == "cuda" else np.asarray(z_lat))[0]

    def decode_candidates(self, z_lat: np.ndarray, c_batch: np.ndarray) -> Dict[str, np.ndarray]:
        """Score K candidate actions using bilinear biological state-action interactions."""
        xp = self.xp
        z_dev = xp.asarray(np.asarray(z_lat, dtype=np.float32).reshape(1, -1))
        c_dev = xp.asarray(np.asarray(c_batch, dtype=np.float32))
        if c_dev.ndim == 1:
            c_dev = c_dev[None, :]
        z_rep = xp.repeat(z_dev, int(c_dev.shape[0]), axis=0)
        e_a = xp.tanh(c_dev @ self.params["w_a"] + self.params["b_a"][None, :])
        pz = z_rep @ self.params["p_bil"]
        qe = e_a @ self.params["q_bil"]
        inter = (pz * qe) @ self.params["u_bil"]
        u = xp.tanh(z_rep @ self.params["w_hz"] + e_a @ self.params["w_ae"] + inter)
        raw = u @ self.params["w_out"] + self.params["b_out"][None, :]
        if self.allow_direct_bypass:
            raw = raw + c_dev @ self.params["d_cand_opt"]
        q = xp.clip(_sigmoid(raw[:, : self.n_horizons], xp), 1e-5, 1.0 - 1e-5)
        r_cum = 1.0 - xp.cumprod(1.0 - q, axis=1)
        to_np = cp.asnumpy if self.device == "cuda" else np.asarray
        return {
            "q_hazards": to_np(q).astype(np.float32),
            "r_cum": to_np(r_cum).astype(np.float32),
            "pred_prog": to_np(raw[:, self.n_horizons]).astype(np.float32),
            "pred_util": to_np(raw[:, self.n_horizons + 1]).astype(np.float32),
            "pred_viability": to_np(raw[:, self.n_horizons + 2]).astype(np.float32),
        }

    def forward_sequence_and_grads(
        self,
        o_seq: np.ndarray,          # [B, T, state_dim] real observation trajectory
        c_final: np.ndarray,        # [B, cand_dim] action evaluated at terminal tick T-1
        a_prev_seq: Optional[np.ndarray] = None,  # unused placeholder for future action history
        y_surv_q: Optional[np.ndarray] = None,    # [B, H] discrete conditional hit targets
        y_surv_m: Optional[np.ndarray] = None,    # [B, H] censoring mask
        y_prog: Optional[np.ndarray] = None,      # [B]
        y_util: Optional[np.ndarray] = None,      # [B]
        y_viab: Optional[np.ndarray] = None,      # [B]
        y_motion: Optional[np.ndarray] = None,    # [B, motion_aux_dim] at t=T-1
        y_next_obs: Optional[np.ndarray] = None,  # [B, obs_pred_dim] predicted from (z_{T-1}, e_a)
        lambdas: Tuple[float, float, float, float, float] = (0.35, 0.30, 1.00, 0.80, 1.00),
    ) -> Tuple[float, Dict[str, object], Dict[str, np.ndarray]]:
        """Full sequence BPTT through T real observations o_{0..T-1} plus multi-head losses."""
        xp = self.xp
        o_dev = xp.asarray(o_seq, dtype=xp.float32)
        c_dev = xp.asarray(c_final, dtype=xp.float32)
        bsz, seq_t, _ = o_dev.shape

        w_data, _g = self._effective_edge_data()
        w_csr = self._make_csr(w_data)
        b_eff = self.params["b_in"] * self.m_sens_dev

        h_hist = []
        z_hist = []
        h = xp.zeros((self.n_nodes, bsz), dtype=xp.float32)
        for t in range(seq_t):
            h_hist.append(h)
            drive = (o_dev[:, t, :] @ b_eff + self.params["h_bias"][None, :]).T
            ext = xp.zeros((self.n_nodes, bsz), dtype=xp.float32)
            ext[self.sens_dev, :] += drive
            z = xp.tanh(w_csr @ h + ext)
            z_hist.append(z)
            h = (1.0 - self.alpha) * h + self.alpha * z

        # Terminal state readout -> low-rank biological state z_lat & auxiliary T4/T5 motion head
        h_read = h[self.read_dev, :].T
        z_lat_pre = h_read @ self.params["w_z"]
        z_lat = xp.tanh(z_lat_pre)
        h_t4 = h[self.t4t5_dev, :].T
        pred_motion = h_t4 @ self.params["w_mot_aux"] + self.params["b_mot_aux"][None, :]

        # Factored bilinear state-action interaction head
        e_a = xp.tanh(c_dev @ self.params["w_a"] + self.params["b_a"][None, :])
        pz = z_lat @ self.params["p_bil"]
        qe = e_a @ self.params["q_bil"]
        u_pre = z_lat @ self.params["w_hz"] + e_a @ self.params["w_ae"] + (pz * qe) @ self.params["u_bil"]
        u = xp.tanh(u_pre)
        raw = u @ self.params["w_out"] + self.params["b_out"][None, :]
        if self.allow_direct_bypass:
            raw = raw + c_dev @ self.params["d_cand_opt"]

        # Next observation prediction o_hat from [z_lat, e_a]
        ze = xp.concatenate([z_lat, e_a], axis=1)
        pred_next_obs = ze @ self.params["w_obs_pred"] + self.params["b_obs_pred"][None, :]

        q_logits = xp.clip(raw[:, : self.n_horizons], -20.0, 20.0)
        q = _sigmoid(q_logits, xp)
        r_cum = 1.0 - xp.cumprod(1.0 - q, axis=1)
        pred_prog = raw[:, self.n_horizons]
        pred_util = raw[:, self.n_horizons + 1]
        pred_viab = raw[:, self.n_horizons + 2]

        to_np = cp.asnumpy if self.device == "cuda" else np.asarray
        preds = {
            "q_hazards": to_np(q).astype(np.float32),
            "r_cum": to_np(r_cum).astype(np.float32),
            "pred_prog": to_np(pred_prog).astype(np.float32),
            "pred_util": to_np(pred_util).astype(np.float32),
            "pred_viability": to_np(pred_viab).astype(np.float32),
            "pred_motion": to_np(pred_motion).astype(np.float32),
            "pred_next_obs": to_np(pred_next_obs).astype(np.float32),
        }

        if y_surv_q is None:
            return 0.0, {}, preds

        l_mot_w, l_st_w, l_surv_w, l_prog_w, l_util_w = lambdas
        nf = float(max(bsz, 1))
        g_raw = xp.zeros_like(raw)
        total_loss = 0.0

        # 1. Discrete-time conditional survival hazard BCE (Phase C calibrated rule)
        yq = xp.asarray(y_surv_q, dtype=xp.float32)
        ym = xp.asarray(y_surv_m if y_surv_m is not None else np.ones_like(y_surv_q), dtype=xp.float32)
        denom = float(xp.maximum(xp.sum(ym), 1.0))
        loss_surv = float(xp.sum(ym * (xp.logaddexp(0.0, q_logits) - yq * q_logits)) / denom)
        total_loss += l_surv_w * loss_surv
        g_raw[:, : self.n_horizons] = l_surv_w * (ym * (q - yq)) / denom

        # 2. Progress, Utility & Future Viability MSE losses
        if y_prog is not None:
            yp = xp.asarray(y_prog, dtype=xp.float32)
            diff_p = pred_prog - yp
            total_loss += l_prog_w * 0.5 * float(xp.mean(diff_p * diff_p))
            g_raw[:, self.n_horizons] = l_prog_w * diff_p / nf
        if y_util is not None:
            yu = xp.asarray(y_util, dtype=xp.float32)
            diff_u = pred_util - yu
            total_loss += l_util_w * 0.5 * float(xp.mean(diff_u * diff_u))
            g_raw[:, self.n_horizons + 1] = l_util_w * diff_u / nf
        if y_viab is not None:
            yv = xp.asarray(y_viab, dtype=xp.float32)
            diff_v = pred_viab - yv
            total_loss += 0.5 * l_util_w * 0.5 * float(xp.mean(diff_v * diff_v))
            g_raw[:, self.n_horizons + 2] = 0.5 * l_util_w * diff_v / nf

        grads: Dict[str, object] = {k: xp.zeros_like(v) for k, v in self.params.items()}
        grads["w_out"] = u.T @ g_raw
        grads["b_out"] = xp.sum(g_raw, axis=0)
        if self.allow_direct_bypass:
            grads["d_cand_opt"] = c_dev.T @ g_raw

        g_u = g_raw @ self.params["w_out"].T
        g_u_pre = g_u * (1.0 - u * u)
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

        # Eq. B Observation prediction auxiliary MSE
        if y_next_obs is not None:
            yo = xp.asarray(y_next_obs, dtype=xp.float32)
            do = pred_next_obs - yo
            n_o = float(self.obs_pred_dim)
            total_loss += l_st_w * 0.5 * float(xp.mean(do * do))
            g_op = (l_st_w / (nf * n_o)) * do
            grads["w_obs_pred"] = ze.T @ g_op
            grads["b_obs_pred"] = xp.sum(g_op, axis=0)
            g_ze = g_op @ self.params["w_obs_pred"].T
            g_z_lat = g_z_lat + g_ze[:, : self.latent_dim]
            g_e_a = g_e_a + g_ze[:, self.latent_dim :]

        g_e_pre = g_e_a * (1.0 - e_a * e_a)
        grads["w_a"] = c_dev.T @ g_e_pre
        grads["b_a"] = xp.sum(g_e_pre, axis=0)

        g_z_pre = g_z_lat * (1.0 - z_lat * z_lat)
        grads["w_z"] = h_read.T @ g_z_pre
        g_h_read = g_z_pre @ self.params["w_z"].T

        # Backprop through terminal node states h -> sparse sequence BPTT over t = T-1 .. 0
        dh = xp.zeros((self.n_nodes, bsz), dtype=xp.float32)
        dh[self.read_dev, :] += g_h_read.T

        if y_motion is not None:
            ym_t4 = xp.asarray(y_motion, dtype=xp.float32)
            dm = pred_motion - ym_t4
            total_loss += l_mot_w * 0.5 * float(xp.mean(dm * dm))
            g_mot = (l_mot_w / (nf * float(self.motion_aux_dim))) * dm
            grads["w_mot_aux"] = h_t4.T @ g_mot
            grads["b_mot_aux"] = xp.sum(g_mot, axis=0)
            dh[self.t4t5_dev, :] += (g_mot @ self.params["w_mot_aux"].T).T

        w_csr_t = self._make_csr_T(w_data)
        d_w_data = xp.zeros(self.nnz, dtype=xp.float32)
        g_bin = xp.zeros_like(self.params["b_in"])
        g_hbias = xp.zeros_like(self.params["h_bias"])

        for t in range(seq_t - 1, -1, -1):
            z_t = z_hist[t]
            h_prev = h_hist[t]
            dz = self.alpha * dh
            dr = dz * (1.0 - z_t * z_t)
            dh_prev = (1.0 - self.alpha) * dh + (w_csr_t @ dr)

            g_sens_drive = dr[self.sens_dev, :].T
            g_bin += o_dev[:, t, :].T @ g_sens_drive
            g_hbias += xp.sum(g_sens_drive, axis=0)

            d_w_data += xp.sum(dr[self.post_rows_dev, :] * h_prev[self.pre_cols_dev, :], axis=1)
            dh = dh_prev

        grads["b_in"] = g_bin * self.m_sens_dev
        grads["h_bias"] = g_hbias
        sig_th = _sigmoid(self.params["theta"], xp)
        grads["theta"] = d_w_data * self.signs_dev * self.prior_dev * sig_th

        return float(total_loss), grads, preds
