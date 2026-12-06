"""Batched Sparse MaleCNS Weight-Gain Learner (RTX 4050 CUDA / CPU Analytical BPTT).

Overcomes the female FAFB v783 structural-planning gap (two disconnected brain-only
subgraphs totaling 467 neurons with no DN->VNC->AN closed loop) by training synaptic
conductance gains `g_ij = softplus(theta_ij) >= 0` across the unified MaleCNS
Optic -> CX (EPG/PEN/Delta7/PFL) -> MB -> DN -> VNC -> AN sensorimotor circuit.

Strictly honors connectome constraints:
  W_ij = M_ij * s_ij * f(N_ij) * g_ij
Zero edges outside anatomical CSR mask `M_ij` are created, and presynaptic
neurotransmitter signs `s_ij` remain preserved. Trains on frozen dataset rollouts
(excluding sealed seeds) and saves results into runs/malecns-batch-*/ without
modifying frozen controllers.

Example terminal usage (RTX 4050 GPU):
  .\\malecns-python.ps1 VIGIL_NEURO_FINAL\\malecns_batch_learn.py --mode functional_reduced --device cuda --batch-size 128 --epochs 20
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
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

from malecns_interface import CAND_DIM, FUNCTIONAL_CIRCUITS, STATE_DIM, WHEELBASE_M, WHEEL_RADIUS_M
from malecns_lif import select_device, transform_synapse_counts

try:
    from e4_bio_crossing_train import _ap_score, _pearson
except ImportError:
    def _ap_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
        y = (y_true > 0.5).astype(np.int32)
        pos = int(y.sum())
        if pos == 0:
            return 0.0
        order = np.argsort(-y_score, kind="mergesort")
        ys = y[order]
        tp = np.cumsum(ys)
        prec = tp / np.arange(1, len(ys) + 1)
        return float(np.sum(prec * ys) / pos)

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 2:
            return 0.0
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-8 or sb < 1e-8:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])


def _brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = (np.asarray(y_true, dtype=np.float64) > 0.5).astype(np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((p - y) ** 2)) if len(y) else 0.0


def _ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error across equal-width probability bins."""
    y = (np.asarray(y_true, dtype=np.float64) > 0.5).astype(np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def _fit_platt_calibrator(logits: np.ndarray, y_true: np.ndarray, steps: int = 250) -> Tuple[float, float]:
    """Fit post-hoc 1D logistic temperature/shift strictly on training logits."""
    z = np.clip(np.asarray(logits, dtype=np.float64), -20.0, 20.0)
    y = (np.asarray(y_true, dtype=np.float64) > 0.5).astype(np.float64)
    if len(y) < 10 or np.sum(y) < 1 or np.sum(1.0 - y) < 1:
        return 1.0, 0.0
    a, b = 1.0, 0.0
    lr_p = 0.05
    n = float(len(y))
    for _ in range(steps):
        lin = np.clip(a * z + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-lin))
        err = p - y
        ga = float(np.dot(err, z) / n) + 1e-4 * (a - 1.0)
        gb = float(np.mean(err)) + 1e-4 * b
        a = max(0.05, min(5.0, a - lr_p * ga))
        b = max(-6.0, min(6.0, b - lr_p * gb))
    return float(a), float(b)


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "runs" / "e4-bio-crossing-20261203-020200" / "data" / "bio_crossing_dataset.npz"
DEFAULT_CACHE_DIR = ROOT / "data" / "male-cns-v1.0" / "cache"


def _softplus(x, xp):
    return xp.log1p(xp.exp(-xp.abs(x))) + xp.maximum(x, 0.0)


def _sigmoid(x, xp):
    xc = xp.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + xp.exp(-xc))


def apply_circuit_ablation(
    node_groups: Dict[str, np.ndarray],
    indptr: np.ndarray,
    indices: np.ndarray,
    edge_signs: np.ndarray,
    syn_counts: np.ndarray,
    ablate: Optional[str] = None,
    rewired_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return possibly intervened CSR arrays without mutating canonical source tables."""
    ind_out = np.asarray(indptr, dtype=np.int32).copy()
    idx_out = np.asarray(indices, dtype=np.int32).copy()
    cnt_out = np.asarray(syn_counts, dtype=np.float32).copy()
    sgn_out = np.asarray(edge_signs, dtype=np.float32).copy()

    if ablate and ablate != "none":
        if ablate not in node_groups:
            raise ValueError(f"Unknown ablation target {ablate!r}; expected one of {sorted(node_groups)}")
        mask = np.asarray(node_groups[ablate], dtype=bool)
        # Zero incoming & outgoing synaptic weights for ablated circuit neurons
        deg = np.diff(ind_out)
        post_ids = np.repeat(np.arange(len(deg), dtype=np.int32), deg)
        kill_edge = mask[post_ids] | mask[idx_out]
        sgn_out[kill_edge] = 0.0

    if rewired_seed is not None:
        # Configuration-model degree-preserving edge shuffle across postsynaptic targets,
        # resolving rare within-row column collisions by random slot swaps to keep (row, col) unique.
        rng = np.random.default_rng(int(rewired_seed))
        rng.shuffle(idx_out)
        n_nodes = len(ind_out) - 1
        for r in range(n_nodes):
            s0, e0 = int(ind_out[r]), int(ind_out[r + 1])
            seen: set[int] = set()
            for pos in range(s0, e0):
                c = int(idx_out[pos])
                if c not in seen:
                    seen.add(c)
                    continue
                for _ in range(32):
                    other = int(rng.integers(0, len(idx_out)))
                    cand = int(idx_out[other])
                    if cand not in seen:
                        idx_out[pos], idx_out[other] = idx_out[other], idx_out[pos]
                        seen.add(cand)
                        break

    return ind_out, idx_out, cnt_out, sgn_out


class SparseMaleCNSRateNetwork:
    """Differentiable sparse connectome-constrained recurrent network (Eq. 2 + Eq. 3 + Adapter)."""

    def __init__(
        self,
        n_nodes: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        syn_counts: np.ndarray,
        edge_signs: np.ndarray,
        sensory_idx: np.ndarray,
        readout_idx: np.ndarray,
        cand_mod_idx: Optional[np.ndarray] = None,
        state_dim: int = STATE_DIM,
        cand_dim: int = CAND_DIM,
        bptt_steps: int = 3,
        alpha: float = 0.45,
        seed: int = 71203,
        device: str = "auto",
        edge_chunk_size: int = 65_536,
    ):
        self.n_nodes = int(n_nodes)
        self.indptr_cpu = np.asarray(indptr, dtype=np.int32)
        self.indices_cpu = np.asarray(indices, dtype=np.int32)
        self.nnz = int(len(self.indices_cpu))
        self.edge_chunk_size = int(edge_chunk_size)
        self.bptt_steps = int(bptt_steps)
        self.alpha = float(alpha)
        self.state_dim = int(state_dim)
        self.cand_dim = int(cand_dim)

        deg = np.diff(self.indptr_cpu)
        self.post_rows_cpu = np.repeat(np.arange(self.n_nodes, dtype=np.int32), deg)
        self.pre_cols_cpu = self.indices_cpu

        self.prior_cpu = transform_synapse_counts(syn_counts, "log1p_row_norm", indptr=self.indptr_cpu, n_nodes=self.n_nodes)
        self.signs_cpu = np.asarray(edge_signs, dtype=np.float32)

        self.sensory_idx_cpu = np.asarray(sensory_idx, dtype=np.int32)
        self.readout_idx_cpu = np.asarray(readout_idx, dtype=np.int32)
        self.cand_mod_idx_cpu = (
            self.sensory_idx_cpu if cand_mod_idx is None else np.asarray(cand_mod_idx, dtype=np.int32)
        )
        n_sens = max(1, len(self.sensory_idx_cpu))
        n_cmod = max(1, len(self.cand_mod_idx_cpu))
        n_read = max(1, len(self.readout_idx_cpu))

        self.device = select_device(device)
        self.xp = cp if self.device == "cuda" else np
        xp = self.xp

        rng = np.random.default_rng(seed)
        # Initialize theta = 0.541325 so softplus(theta) = 1.0 (matches baseline MaleCNS edge strengths)
        self.theta_init = 0.54132485
        theta0 = np.full(self.nnz, self.theta_init, dtype=np.float32)
        b_in0 = rng.normal(0.0, math.sqrt(1.5 / self.state_dim), size=(self.state_dim, n_sens)).astype(np.float32)
        b_cand0 = rng.normal(0.0, math.sqrt(1.5 / max(1, self.cand_dim)), size=(self.cand_dim, n_cmod)).astype(np.float32)
        # Readout emits [logit_risk, pred_prog, pred_util, motor_omega_L, motor_omega_R]
        c_out0 = rng.normal(0.0, math.sqrt(1.0 / n_read), size=(n_read, 5)).astype(np.float32)
        d_cand0 = rng.normal(0.0, math.sqrt(1.0 / max(1, self.cand_dim)), size=(self.cand_dim, 5)).astype(np.float32)
        bias_out0 = np.zeros(5, dtype=np.float32)
        h_bias0 = np.zeros(n_sens, dtype=np.float32)

        self.params: Dict[str, np.ndarray] = {
            "theta": xp.asarray(theta0),
            "b_in": xp.asarray(b_in0),
            "b_cand": xp.asarray(b_cand0),
            "c_out": xp.asarray(c_out0),
            "d_cand": xp.asarray(d_cand0),
            "bias_out": xp.asarray(bias_out0),
            "h_bias": xp.asarray(h_bias0),
        }

        self.indptr_dev = xp.asarray(self.indptr_cpu)
        self.indices_dev = xp.asarray(self.indices_cpu)
        self.post_rows_dev = xp.asarray(self.post_rows_cpu)
        self.pre_cols_dev = xp.asarray(self.pre_cols_cpu)
        self.prior_dev = xp.asarray(self.prior_cpu)
        self.signs_base_cpu = self.signs_cpu.copy()
        self.signs_dev = xp.asarray(self.signs_cpu)
        self.active_mask_dev = None
        self.sens_dev = xp.asarray(self.sensory_idx_cpu)
        self.cmod_dev = xp.asarray(self.cand_mod_idx_cpu)
        self.read_dev = xp.asarray(self.readout_idx_cpu)

        # Precompute transpose CSR topology so backprop W^T @ delta stays fast and sparse
        dummy = sp_sparse.csr_matrix(
            (np.arange(1, self.nnz + 1, dtype=np.float64), self.indices_cpu, self.indptr_cpu),
            shape=(self.n_nodes, self.n_nodes),
        )
        dummy_t = dummy.T.tocsr()
        # Permutation mapping forward edge IDs -> transpose CSR order (-1-based encoded into float64 exact up to 2^53)
        self.perm_fwd_to_T_cpu = (dummy_t.data.astype(np.int64) - 1).astype(np.int32)
        self.indptr_T_dev = xp.asarray(dummy_t.indptr.astype(np.int32))
        self.indices_T_dev = xp.asarray(dummy_t.indices.astype(np.int32))
        self.perm_fwd_to_T_dev = xp.asarray(self.perm_fwd_to_T_cpu)

    def set_node_ablation(self, ablated_node_mask: Optional[np.ndarray]) -> None:
        """Acutely silence or restore an annotated neuron group without altering learned parameters."""
        xp = self.xp
        if ablated_node_mask is None:
            self.signs_dev = xp.asarray(self.signs_base_cpu)
            self.active_mask_dev = None
            return
        mask = np.asarray(ablated_node_mask, dtype=bool).ravel()
        if len(mask) != self.n_nodes:
            raise ValueError(f"Expected node mask len {self.n_nodes}, got {len(mask)}")
        sgn = self.signs_base_cpu.copy()
        kill_edge = mask[self.post_rows_cpu] | mask[self.pre_cols_cpu]
        sgn[kill_edge] = 0.0
        self.signs_dev = xp.asarray(sgn)
        keep = (~mask).astype(np.float32)[:, None]
        self.active_mask_dev = xp.asarray(keep)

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

    def forward_and_grads(
        self,
        sn_batch: np.ndarray,
        cn_batch: np.ndarray,
        y_batch: Optional[np.ndarray] = None,
        pos_weight: float = 1.5,
        gain_l2_reg: float = 5e-4,
    ) -> Tuple[float, Dict[str, object], Dict[str, np.ndarray]]:
        """Run exact T-step connectome BPTT and compute parameter gradients.

        Returns (total_loss, grads_dict, predictions_dict).
        """
        xp = self.xp
        s_dev = xp.asarray(sn_batch, dtype=xp.float32)  # [B, state_dim]
        c_dev = xp.asarray(cn_batch, dtype=xp.float32)  # [B, cand_dim]
        bsz = int(s_dev.shape[0])

        w_data, _g = self._effective_edge_data()
        w_csr = self._make_csr(w_data)

        # Project onboard sensory inputs into annotated optic + CX sensory populations: [n_sens, B]
        drive_sens = (s_dev @ self.params["b_in"] + self.params["h_bias"][None, :]).T
        drive_cand = (c_dev @ self.params["b_cand"]).T  # [n_cmod, B]

        ext_col = xp.zeros((self.n_nodes, bsz), dtype=xp.float32)
        ext_col[self.sens_dev, :] += drive_sens
        ext_col[self.cmod_dev, :] += drive_cand
        if self.active_mask_dev is not None:
            ext_col *= self.active_mask_dev

        h_hist = []
        z_hist = []
        h = xp.zeros((self.n_nodes, bsz), dtype=xp.float32)
        for _step in range(self.bptt_steps):
            h_hist.append(h)
            r = w_csr @ h + ext_col
            z = xp.tanh(r)
            if self.active_mask_dev is not None:
                z = z * self.active_mask_dev
            z_hist.append(z)
            h = (1.0 - self.alpha) * h + self.alpha * z

        # Readout strictly from Descending (DN) + VNC/AN motor populations: [B, n_read]
        h_read = h[self.read_dev, :].T
        out = h_read @ self.params["c_out"] + c_dev @ self.params["d_cand"] + self.params["bias_out"][None, :]
        # Structural kinematics coherence from motor-wheel neurons (omega_L, omega_R):
        v_intent = 0.5 * WHEEL_RADIUS_M * (out[:, 3] + out[:, 4])
        yaw_rate_intent = (WHEEL_RADIUS_M / WHEELBASE_M) * (out[:, 4] - out[:, 3])

        preds = {
            "logit_risk": out[:, 0],
            "p_risk": _sigmoid(out[:, 0], xp),
            "pred_prog": out[:, 1],
            "pred_util": out[:, 2],
            "v_intent": v_intent,
            "yaw_rate_intent": yaw_rate_intent,
        }

        if y_batch is None:
            return 0.0, {}, preds

        y_dev = xp.asarray(y_batch, dtype=xp.float32)
        n_f = float(max(bsz, 1))

        # Weighted BCE on collision risk + Huber on progress & utility
        yr = y_dev[:, 0]
        logit = xp.clip(out[:, 0], -20.0, 20.0)
        prob = _sigmoid(logit, xp)
        wt = xp.where(yr > 0.5, float(pos_weight), 1.0)
        loss_r = float(xp.mean(wt * (xp.logaddexp(0.0, logit) - yr * logit)))
        g_out0 = (wt * (prob - yr)) / n_f

        def _huber(p_arr, t_arr, delta: float = 0.25):
            diff = p_arr - t_arr
            ad = xp.abs(diff)
            quad = ad <= delta
            loss_val = float(xp.mean(xp.where(quad, 0.5 * diff * diff, delta * (ad - 0.5 * delta))))
            grad_val = xp.where(quad, diff, delta * xp.sign(diff)) / n_f
            return loss_val, grad_val

        loss_p, g_out1 = _huber(out[:, 1], y_dev[:, 1])
        loss_u, g_out2 = _huber(out[:, 2], y_dev[:, 2])

        # Auxiliary physical motor-intent alignment: teach DN/VNC channels coherent speed braking under high risk
        target_v = xp.where(yr > 0.5, 0.0, xp.clip(y_dev[:, 1] / 0.35, -0.35, 0.35))
        diff_v = v_intent - target_v
        loss_m = 0.15 * float(xp.mean(diff_v * diff_v))
        g_v_intent = (0.30 * diff_v) / n_f
        g_out3 = g_v_intent * (0.5 * WHEEL_RADIUS_M)
        g_out4 = g_v_intent * (0.5 * WHEEL_RADIUS_M)

        diff_th = self.params["theta"] - self.theta_init
        loss_reg = 0.5 * gain_l2_reg * float(xp.mean(diff_th * diff_th))
        total_loss = loss_r + 0.8 * loss_p + 1.2 * loss_u + loss_m + loss_reg

        d_out = xp.stack([g_out0, 0.8 * g_out1, 1.2 * g_out2, g_out3, g_out4], axis=1)  # [B, 5]

        grads: Dict[str, object] = {}
        grads["c_out"] = h_read.T @ d_out
        grads["d_cand"] = c_dev.T @ d_out
        grads["bias_out"] = xp.sum(d_out, axis=0)

        d_h = xp.zeros((self.n_nodes, bsz), dtype=xp.float32)
        d_h[self.read_dev, :] = (d_out @ self.params["c_out"].T).T

        w_csr_t = self._make_csr_T(w_data)
        d_ext = xp.zeros_like(d_h)
        d_w_data = xp.zeros(self.nnz, dtype=xp.float32)

        # Backpropagate through T recurrent steps using memory-bounded edge chunking
        for step in range(self.bptt_steps - 1, -1, -1):
            h_prev = h_hist[step]
            z = z_hist[step]
            d_r = self.alpha * d_h * (1.0 - z * z)
            d_ext += d_r

            for e0 in range(0, self.nnz, self.edge_chunk_size):
                e1 = min(self.nnz, e0 + self.edge_chunk_size)
                rows_c = self.post_rows_dev[e0:e1]
                cols_c = self.pre_cols_dev[e0:e1]
                d_w_data[e0:e1] += xp.sum(d_r[rows_c, :] * h_prev[cols_c, :], axis=1)

            d_h = (1.0 - self.alpha) * d_h + (w_csr_t @ d_r)

        d_sens = d_ext[self.sens_dev, :].T  # [B, n_sens]
        d_cmod = d_ext[self.cmod_dev, :].T  # [B, n_cmod]
        grads["b_in"] = s_dev.T @ d_sens
        grads["h_bias"] = xp.sum(d_sens, axis=0)
        grads["b_cand"] = c_dev.T @ d_cmod

        # Exact chain rule for W_ij = M_ij * s_ij * f(N_ij) * softplus(theta_ij)
        sig_th = _sigmoid(self.params["theta"], xp)
        grads["theta"] = (
            d_w_data * self.signs_dev * self.prior_dev * sig_th
            + (gain_l2_reg / max(self.nnz, 1)) * diff_th
        )
        return total_loss, grads, preds

    def export_weights_cpu(self) -> Dict[str, np.ndarray]:
        to_np = cp.asnumpy if self.device == "cuda" else np.asarray
        out = {k: to_np(v).astype(np.float32) for k, v in self.params.items()}
        out["g_ij"] = np.log1p(np.exp(-np.abs(out["theta"]))) + np.maximum(out["theta"], 0.0)
        return out


class MaleCNSRateBackend:
    """NeuralControllerBackend adapter wrapping a SparseMaleCNSRateNetwork for Stage 6/8 evaluation."""

    def __init__(
        self,
        subgraph_name: str = "mode3_realtime_sub",
        cache_dir: Path = DEFAULT_CACHE_DIR,
        weights_npz: Optional[Path] = None,
        bptt_steps: int = 3,
        device: str = "cpu",
        seed: int = 71203,
        state_dim: Optional[int] = None,
        cand_dim: Optional[int] = None,
        ablate: Optional[str] = None,
        rewired_seed: Optional[int] = None,
    ):
        self.mode_name = str(subgraph_name)
        sub = load_cached_connectome_subgraph(cache_dir, subgraph_name)
        self.groups = sub["groups"]

        loaded_w = None
        if weights_npz is not None and Path(weights_npz).exists():
            with np.load(weights_npz, allow_pickle=False) as w:
                loaded_w = {k: np.asarray(w[k]) for k in w.files}

        s_dim = int(len(loaded_w["s_mean"])) if loaded_w is not None and "s_mean" in loaded_w else int(state_dim or STATE_DIM)
        c_dim = int(len(loaded_w["c_mean"])) if loaded_w is not None and "c_mean" in loaded_w else int(cand_dim or CAND_DIM)

        eff_rewired = rewired_seed
        if eff_rewired is None and loaded_w is not None and "rewired_seed" in loaded_w:
            rs_val = int(np.asarray(loaded_w["rewired_seed"]).ravel()[0])
            if rs_val >= 0:
                eff_rewired = rs_val

        indptr, indices, counts, signs = apply_circuit_ablation(
            sub["groups"], sub["indptr"], sub["indices"], sub["edge_signs"], sub["syn_counts"], ablate=None, rewired_seed=eff_rewired
        )

        self.net = SparseMaleCNSRateNetwork(
            n_nodes=sub["n_nodes"],
            indptr=indptr,
            indices=indices,
            syn_counts=counts,
            edge_signs=signs,
            sensory_idx=sub["sensory_idx"],
            readout_idx=sub["readout_idx"],
            cand_mod_idx=sub["cand_mod_idx"],
            state_dim=s_dim,
            cand_dim=c_dim,
            bptt_steps=bptt_steps,
            device=device,
            seed=seed,
        )
        self.s_mean = np.zeros(s_dim, dtype=np.float32)
        self.s_std = np.ones(s_dim, dtype=np.float32)
        self.c_mean = np.zeros(c_dim, dtype=np.float32)
        self.c_std = np.ones(c_dim, dtype=np.float32)
        self.cal_a = 1.0
        self.cal_b = 0.0
        if loaded_w is not None:
            self.s_mean = loaded_w["s_mean"].astype(np.float32)
            self.s_std = loaded_w["s_std"].astype(np.float32)
            self.c_mean = loaded_w["c_mean"].astype(np.float32)
            self.c_std = loaded_w["c_std"].astype(np.float32)
            if "cal_a" in loaded_w and "cal_b" in loaded_w:
                self.cal_a = float(np.asarray(loaded_w["cal_a"]).ravel()[0])
                self.cal_b = float(np.asarray(loaded_w["cal_b"]).ravel()[0])
            xp = self.net.xp
            for k in self.net.params:
                if k in loaded_w:
                    self.net.params[k] = xp.asarray(loaded_w[k], dtype=xp.float32)
        if ablate and ablate != "none":
            self.set_ablation(ablate)

    def set_ablation(self, ablate: Optional[str] = None) -> None:
        """Apply or clear acute functional circuit lesion on loaded connectome."""
        if not ablate or ablate == "none":
            self.net.set_node_ablation(None)
            return
        if ablate not in self.groups:
            raise ValueError(f"Unknown ablation target {ablate!r}; expected {sorted(self.groups)}")
        self.net.set_node_ablation(self.groups[ablate])

    def reset(self) -> None:
        # Each score_candidates call evaluates an explicit transient Euler trajectory from rest.
        pass

    def score_candidates(self, state_vec: np.ndarray, cand_matrix: np.ndarray) -> Dict[str, np.ndarray]:
        """Evaluate candidate trajectories over identical zero-oracle sensor features."""
        s = np.asarray(state_vec, dtype=np.float32).ravel()
        c = np.asarray(cand_matrix, dtype=np.float32)
        if c.ndim == 1:
            c = c[None, :]
        sn = ((s - self.s_mean) / np.maximum(self.s_std, 1e-3))[None, :]
        sn_batch = np.repeat(sn, len(c), axis=0)
        cn_batch = ((c - self.c_mean[None, :]) / np.maximum(self.c_std[None, :], 1e-3)).astype(np.float32)
        _, _, preds = self.net.forward_and_grads(sn_batch, cn_batch, y_batch=None)
        to_np = cp.asnumpy if self.net.device == "cuda" else np.asarray
        out = {k: to_np(v).astype(np.float32) for k, v in preds.items()}
        logit_cal = np.clip(self.cal_a * out["logit_risk"] + self.cal_b, -20.0, 20.0)
        out["p_risk_cal"] = (1.0 / (1.0 + np.exp(-logit_cal))).astype(np.float32)
        return out


def _prepare_arrays(
    dataset_npz: Path,
    mode_key: str = "Full_T4T5",
    cand_key: str = "C",
    mirror_aug: bool = False,
):
    with np.load(dataset_npz, allow_pickle=False) as ds:
        tr_s = ds[f"train_S_{mode_key}"].astype(np.float32)
        tr_c = ds[f"train_{cand_key}"].astype(np.float32)
        tr_y = ds["train_Y"].astype(np.float32)
        va_s = ds[f"val_S_{mode_key}"].astype(np.float32)
        va_c = ds[f"val_{cand_key}"].astype(np.float32)
        va_y = ds["val_Y"].astype(np.float32)

    if mirror_aug:
        from malecns_interface import mirror_crossing_batch

        ms, mc = mirror_crossing_batch(tr_s, tr_c)
        tr_s = np.concatenate([tr_s, ms], axis=0)
        tr_c = np.concatenate([tr_c, mc], axis=0)
        tr_y = np.concatenate([tr_y, tr_y], axis=0)

    s_mean = tr_s.mean(axis=0)
    s_std = np.maximum(tr_s.std(axis=0), 1e-3)
    c_mean = tr_c.mean(axis=0)
    c_std = np.maximum(tr_c.std(axis=0), 1e-3)

    return {
        "tr_sn": ((tr_s - s_mean[None, :]) / s_std[None, :]).astype(np.float32),
        "tr_cn": ((tr_c - c_mean[None, :]) / c_std[None, :]).astype(np.float32),
        "tr_y": tr_y,
        "va_sn": ((va_s - s_mean[None, :]) / s_std[None, :]).astype(np.float32),
        "va_cn": ((va_c - c_mean[None, :]) / c_std[None, :]).astype(np.float32),
        "va_y": va_y,
        "s_mean": s_mean,
        "s_std": s_std,
        "c_mean": c_mean,
        "c_std": c_std,
    }


def load_cached_connectome_subgraph(cache_dir: Path, subgraph_name: str) -> dict:
    """Load pre-extracted sparse MaleCNS subgraph + functional masks produced by malecns_data.py."""
    npz_path = cache_dir / f"{subgraph_name}.npz"
    meta_path = cache_dir / f"{subgraph_name}_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing MaleCNS subgraph cache {npz_path}. Run `.\\malecns-python.ps1 VIGIL_NEURO_FINAL\\malecns_data.py` first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as d:
        groups = {k[6:]: d[k].astype(bool) for k in d.files if k.startswith("group_")}
        return {
            "n_nodes": int(meta["n_nodes"]),
            "indptr": d["indptr"],
            "indices": d["indices"],
            "syn_counts": d["syn_counts"],
            "edge_signs": d["edge_signs"],
            "sensory_idx": d["sensory_idx"],
            "readout_idx": d["readout_idx"],
            "cand_mod_idx": d["cand_mod_idx"],
            "groups": groups,
            "meta": meta,
        }


def train_malecns_batches(
    subgraph_name: str = "mode2_functional_reduced",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    dataset_npz: Path = DEFAULT_DATASET,
    out_dir: Optional[Path] = None,
    device: str = "auto",
    batch_size: int = 128,
    epochs: int = 10,
    bptt_steps: int = 3,
    lr: float = 3e-3,
    ablate: Optional[str] = None,
    rewired_seed: Optional[int] = None,
    max_batches: Optional[int] = None,
    edge_chunk_size: int = 65_536,
    seed: int = 71203,
    mode_key: str = "Full_T4T5",
    cand_key: str = "C",
    mirror_aug: bool = False,
    freeze_gains: bool = False,
) -> dict:
    """Run batched AdamW gain optimization on MaleCNS sparse connectome graph."""
    sub = load_cached_connectome_subgraph(cache_dir, subgraph_name)
    indptr, indices, counts, signs = apply_circuit_ablation(
        sub["groups"], sub["indptr"], sub["indices"], sub["edge_signs"], sub["syn_counts"], ablate=ablate, rewired_seed=rewired_seed
    )
    data = _prepare_arrays(dataset_npz, mode_key=mode_key, cand_key=cand_key, mirror_aug=mirror_aug)

    net = SparseMaleCNSRateNetwork(
        n_nodes=sub["n_nodes"],
        indptr=indptr,
        indices=indices,
        syn_counts=counts,
        edge_signs=signs,
        sensory_idx=sub["sensory_idx"],
        readout_idx=sub["readout_idx"],
        cand_mod_idx=sub["cand_mod_idx"],
        state_dim=int(data["tr_sn"].shape[1]),
        cand_dim=int(data["tr_cn"].shape[1]),
        bptt_steps=bptt_steps,
        device=device,
        edge_chunk_size=edge_chunk_size,
        seed=seed,
    )
    xp = net.xp
    m = {k: xp.zeros_like(v) for k, v in net.params.items()}
    v = {k: xp.zeros_like(v) for k, v in net.params.items()}

    pos_cnt = float(max(1, np.sum(data["tr_y"][:, 0] > 0.5)))
    neg_cnt = float(max(1, np.sum(data["tr_y"][:, 0] <= 0.5)))
    pos_w = float(min(3.5, max(1.0, neg_cnt / pos_cnt)))

    rng = np.random.default_rng(seed)
    n_tr = len(data["tr_y"])
    step_num = 0
    history: List[dict] = []
    best_val_loss = float("inf")
    best_weights = net.export_weights_cpu()
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        perm = rng.permutation(n_tr)
        tr_losses = []
        last_theta_grad_norm = 0.0
        b_cnt = 0

        for i in range(0, n_tr, batch_size):
            if max_batches is not None and b_cnt >= max_batches:
                break
            b_cnt += 1
            idx = perm[i : i + batch_size]
            step_num += 1
            loss, grads, _ = net.forward_and_grads(
                data["tr_sn"][idx], data["tr_cn"][idx], data["tr_y"][idx], pos_weight=pos_w
            )
            tr_losses.append(loss)
            last_theta_grad_norm = float(xp.sqrt(xp.sum(grads["theta"] * grads["theta"])))

            bc1 = 1.0 - (0.9 ** step_num)
            bc2 = 1.0 - (0.999 ** step_num)
            for k in net.params:
                if freeze_gains and k == "theta":
                    continue
                g = grads[k]
                # Global clip per parameter group to guard recurrent exploding steps
                gn = float(xp.sqrt(xp.sum(g * g)))
                if gn > 5.0:
                    g = g * (5.0 / gn)
                if k in ("b_in", "b_cand", "c_out", "d_cand"):
                    net.params[k] *= (1.0 - lr * 1e-3)
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                net.params[k] -= lr * (m[k] / bc1) / (xp.sqrt(v[k] / bc2) + 1e-8)

        # Evaluate full validation split in clean batches
        va_probs, va_logits, va_progs, va_utils = [], [], [], []
        va_losses = []
        for j in range(0, len(data["va_y"]), batch_size):
            vl, _, vp = net.forward_and_grads(
                data["va_sn"][j : j + batch_size], data["va_cn"][j : j + batch_size], data["va_y"][j : j + batch_size], pos_weight=1.0
            )
            va_losses.append(vl)
            to_np = cp.asnumpy if net.device == "cuda" else np.asarray
            va_probs.append(to_np(vp["p_risk"]))
            va_logits.append(to_np(vp["logit_risk"]))
            va_progs.append(to_np(vp["pred_prog"]))
            va_utils.append(to_np(vp["pred_util"]))

        vp_all = np.concatenate(va_probs)
        vlog_all = np.concatenate(va_logits)
        vprog_all = np.concatenate(va_progs)
        vutil_all = np.concatenate(va_utils)
        mean_va = float(np.mean(va_losses))
        if mean_va < best_val_loss:
            best_val_loss = mean_va
            best_weights = net.export_weights_cpu()

        rec = {
            "epoch": ep,
            "batches": b_cnt,
            "train_loss": round(float(np.mean(tr_losses)), 5),
            "val_loss": round(mean_va, 5),
            "val_risk_ap": round(_ap_score(data["va_y"][:, 0], vp_all), 4),
            "val_brier_raw": round(_brier_score(data["va_y"][:, 0], vp_all), 4),
            "val_ece_raw": round(_ece_score(data["va_y"][:, 0], vp_all), 4),
            "val_prog_pearson": round(_pearson(data["va_y"][:, 1], vprog_all), 4),
            "val_util_pearson": round(_pearson(data["va_y"][:, 2], vutil_all), 4),
            "theta_grad_norm": round(last_theta_grad_norm, 6),
            "epoch_s": round(time.perf_counter() - ep_t0, 3),
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)

    # Restore best weights and fit post-hoc logistic calibrator strictly on train logits
    for k in net.params:
        net.params[k] = xp.asarray(best_weights[k], dtype=xp.float32)
    tr_logs = []
    for j in range(0, len(data["tr_y"]), batch_size):
        _, _, tp = net.forward_and_grads(data["tr_sn"][j : j + batch_size], data["tr_cn"][j : j + batch_size], y_batch=None)
        to_np = cp.asnumpy if net.device == "cuda" else np.asarray
        tr_logs.append(to_np(tp["logit_risk"]))
    cal_a, cal_b = _fit_platt_calibrator(np.concatenate(tr_logs), data["tr_y"][:, 0])

    va_logs_best = []
    for j in range(0, len(data["va_y"]), batch_size):
        _, _, vp = net.forward_and_grads(data["va_sn"][j : j + batch_size], data["va_cn"][j : j + batch_size], y_batch=None)
        to_np = cp.asnumpy if net.device == "cuda" else np.asarray
        va_logs_best.append(to_np(vp["logit_risk"]))
    va_log_best = np.concatenate(va_logs_best)
    va_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(va_log_best, -20.0, 20.0)))
    va_prob_cal = 1.0 / (1.0 + np.exp(-np.clip(cal_a * va_log_best + cal_b, -20.0, 20.0)))

    run_dir = out_dir or (ROOT / "runs" / f"malecns-batch-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        run_dir / "malecns_gains.npz",
        s_mean=data["s_mean"],
        s_std=data["s_std"],
        c_mean=data["c_mean"],
        c_std=data["c_std"],
        cal_a=np.array([cal_a], dtype=np.float32),
        cal_b=np.array([cal_b], dtype=np.float32),
        rewired_seed=np.array([-1 if rewired_seed is None else int(rewired_seed)], dtype=np.int32),
        **best_weights,
    )
    summary = {
        "subgraph": subgraph_name,
        "device": net.device,
        "state_dim": int(data["tr_sn"].shape[1]),
        "cand_dim": int(data["tr_cn"].shape[1]),
        "mode_key": mode_key,
        "cand_key": cand_key,
        "mirror_aug": bool(mirror_aug),
        "freeze_gains": bool(freeze_gains),
        "n_nodes": sub["n_nodes"],
        "n_edges": net.nnz,
        "n_sensory": int(len(sub["sensory_idx"])),
        "n_readout": int(len(sub["readout_idx"])),
        "batch_size": batch_size,
        "epochs": epochs,
        "bptt_steps": bptt_steps,
        "lr": lr,
        "ablate": ablate or "none",
        "rewired_seed": rewired_seed,
        "max_batches": max_batches,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "best_val_loss": round(best_val_loss, 5),
        "val_brier_raw": round(_brier_score(data["va_y"][:, 0], va_prob_raw), 4),
        "val_ece_raw": round(_ece_score(data["va_y"][:, 0], va_prob_raw), 4),
        "val_brier_cal": round(_brier_score(data["va_y"][:, 0], va_prob_cal), 4),
        "val_ece_cal": round(_ece_score(data["va_y"][:, 0], va_prob_cal), 4),
        "cal_a": round(cal_a, 4),
        "cal_b": round(cal_b, 4),
        "g_ij_min": round(float(np.min(best_weights["g_ij"])), 4),
        "g_ij_mean": round(float(np.mean(best_weights["g_ij"])), 4),
        "g_ij_max": round(float(np.max(best_weights["g_ij"])), 4),
        "history": history,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["run_dir"] = str(run_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subgraph", default="mode2_functional_reduced")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bptt-steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--ablate", default="none")
    parser.add_argument("--rewired-seed", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--edge-chunk-size", type=int, default=65_536)
    parser.add_argument("--seed", type=int, default=71203)
    parser.add_argument("--mode-key", default="Full_T4T5")
    parser.add_argument("--cand-key", default="C")
    parser.add_argument("--mirror-aug", action="store_true")
    parser.add_argument("--freeze-gains", action="store_true")
    args = parser.parse_args()

    res = train_malecns_batches(
        subgraph_name=args.subgraph,
        cache_dir=args.cache_dir,
        dataset_npz=args.dataset,
        out_dir=args.out_dir,
        device=args.device,
        batch_size=args.batch_size,
        epochs=args.epochs,
        bptt_steps=args.bptt_steps,
        lr=args.lr,
        ablate=None if args.ablate == "none" else args.ablate,
        rewired_seed=args.rewired_seed,
        max_batches=args.max_batches,
        edge_chunk_size=args.edge_chunk_size,
        seed=args.seed,
        mode_key=args.mode_key,
        cand_key=args.cand_key,
        mirror_aug=args.mirror_aug,
        freeze_gains=args.freeze_gains,
    )
    print(json.dumps({"run_dir": res["run_dir"], "best_val_loss": res["best_val_loss"], "elapsed_s": res["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
