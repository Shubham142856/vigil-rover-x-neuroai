"""Stage 3: Connectome-Constrained Spiking (Shiu et al. 2024 LIF) & Firing-Rate Core.

Implements:
  - Eq. 1: Leaky Integrate-and-Fire (LIF) reference following Shiu et al. (Nature 2024,
    DOI 10.1038/s41586-024-07763-9) over compressed CSR sparse MaleCNS adjacency matrices.
  - Eq. 2: Connectome-constrained synaptic parameterization
        W_ij = M_ij * s_ij * f(N_ij) * g_ij,  where g_ij >= 0 is trainable gain.
  - Eq. 3: Continuous / Euler firing-rate recurrent approximation for low-latency control.
  - Multi-mode RTX 4050 CUDA (CuPy CSR) + CPU (SciPy/NumPy) benchmarks covering:
      Mode 1: Whole-CNS spiking LIF (~166k neurons)
      Mode 2: Functional Reduced CNS (~3k-15k neurons)
      Mode 3: Real-time sparse operational subnetwork (<50 ms budget)

Commented throughout on numerical tolerances, units (mV, ms, s), and sign assumptions.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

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


@dataclass(frozen=True)
class ShiuLIFParams:
    """Biophysical neuron parameters grounded in Shiu et al. (Nature 2024)."""

    v_rest_mv: float = -52.0
    v_reset_mv: float = -52.0
    v_thresh_mv: float = -45.0
    tau_m_ms: float = 20.0
    t_refrac_ms: float = 2.0
    tau_syn_ms: float = 5.0
    w_syn_mv: float = 0.275      # postsynaptic potential deflection scale per unit normalized synapse
    dt_ms: float = 1.0           # numerical integration step [ms]
    delay_steps: int = 1         # discrete axonal/synaptic delay [steps]


def transform_synapse_counts(counts: np.ndarray, mode: str = "log1p_row_norm", indptr: Optional[np.ndarray] = None, n_nodes: Optional[int] = None) -> np.ndarray:
    """Compute anatomical prior strength f(N_ij) from integer synapse counts N_ij."""
    c = np.maximum(np.asarray(counts, dtype=np.float32), 0.0)
    if mode == "linear":
        base = c
    elif mode == "sqrt":
        base = np.sqrt(c)
    else:
        base = np.log1p(c)

    if indptr is not None and n_nodes is not None:
        # Vectorized row-sum normalization over incoming edges (zero dense allocation)
        indptr_arr = np.asarray(indptr, dtype=np.int64)
        deg = np.diff(indptr_arr)
        post_ids = np.repeat(np.arange(n_nodes, dtype=np.int32), deg)
        row_sums = np.bincount(post_ids, weights=base, minlength=n_nodes).astype(np.float32)
        denom = np.repeat(np.maximum(row_sums, 1.0), deg)
        return (base / denom).astype(np.float32)
    return base.astype(np.float32)


def build_effective_csr(
    n_nodes: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    syn_counts: np.ndarray,
    edge_signs: np.ndarray,
    gains: Optional[np.ndarray] = None,
    weight_scale: float = 1.0,
) -> sp_sparse.csr_matrix:
    """Construct exact sparse W_ij = M_ij * s_ij * f(N_ij) * g_ij matrix without dense allocation."""
    prior = transform_synapse_counts(syn_counts, "log1p_row_norm", indptr=indptr, n_nodes=n_nodes)
    g = np.ones_like(prior) if gains is None else np.maximum(np.asarray(gains, dtype=np.float32), 0.0)
    data = (np.asarray(edge_signs, dtype=np.float32) * prior * g * float(weight_scale)).astype(np.float32)
    return sp_sparse.csr_matrix((data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)), shape=(n_nodes, n_nodes))


def analytic_lif_firing_rate_hz(i_const_mv_equiv: float, p: ShiuLIFParams = ShiuLIFParams()) -> float:
    """Analytical noiseless LIF firing rate for Eq. 1 verification:
        f = 1 / (t_ref + tau_m * ln(I / (I - (V_thr - V_rest))))
    where I is asymptotic depolarization (R_m * I_in) above V_rest in mV.
    """
    dv_thr = p.v_thresh_mv - p.v_rest_mv
    if i_const_mv_equiv <= dv_thr + 1e-9:
        return 0.0
    t_isi_ms = p.t_refrac_ms + p.tau_m_ms * np.log(i_const_mv_equiv / (i_const_mv_equiv - dv_thr))
    return float(1000.0 / t_isi_ms)


def select_device(requested: str = "auto") -> str:
    """Select 'cuda' when CuPy RTX 4050 runtime succeeds cleanly, else 'cpu'."""
    if requested == "cpu":
        return "cpu"
    if HAS_CUPY:
        try:
            if cp.cuda.runtime.getDeviceCount() > 0:
                _ = cp.zeros(1, dtype=cp.float32)
                return "cuda"
        except Exception:
            if requested == "cuda":
                raise
    elif requested == "cuda":
        raise RuntimeError("CUDA requested but CuPy is not functional in this Python environment")
    return "cpu"


class ConnectomeLIFSimulator:
    """Batched sparse CSR Shiu et al. (2024) LIF simulator running on RTX 4050 CUDA or CPU."""

    def __init__(
        self,
        w_csr: sp_sparse.csr_matrix,
        params: ShiuLIFParams = ShiuLIFParams(),
        device: str = "auto",
        batch_size: int = 1,
    ):
        self.params = params
        self.n_nodes = int(w_csr.shape[0])
        self.nnz = int(w_csr.nnz)
        self.batch_size = int(batch_size)
        self.device = select_device(device)
        self.xp = cp if self.device == "cuda" else np

        # Row-normalized CSR weight matrix transposed so y = x_spikes @ W^T = W @ x (or CSR SpMM directly)
        # Keep shape [N, N] row=post, col=pre -> W @ x_col gives postsynaptic current I_post
        if self.device == "cuda":
            self.W = cp_sparse.csr_matrix(w_csr.astype(np.float32))
        else:
            self.W = w_csr.astype(np.float32)

        self.beta_v = float(np.exp(-params.dt_ms / params.tau_m_ms))
        self.beta_s = float(np.exp(-params.dt_ms / max(params.tau_syn_ms, 1e-3)))
        self.refrac_steps = max(0, int(round(params.t_refrac_ms / params.dt_ms)))
        self.reset(batch_size)

    def reset(self, batch_size: Optional[int] = None) -> None:
        if batch_size is not None:
            self.batch_size = int(batch_size)
        xp = self.xp
        shape = (self.n_nodes, self.batch_size)
        self.v = xp.full(shape, self.params.v_rest_mv, dtype=xp.float32)
        self.g_syn = xp.zeros(shape, dtype=xp.float32)
        self.refrac_rem = xp.zeros(shape, dtype=xp.int32)
        # Delay buffer holds recent binary spike matrices [delay_steps + 1, N, B]
        self._delay_buf = [xp.zeros(shape, dtype=xp.float32) for _ in range(max(1, self.params.delay_steps))]
        self._buf_ptr = 0

    def step(self, ext_current_mv: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Advance one LIF timestep dt_ms. Returns (spikes [B, N], v_mv [B, N]) on numpy or device."""
        xp = self.xp
        p = self.params
        delayed_spk = self._delay_buf[self._buf_ptr]

        # Sparse postsynaptic current injection from presynaptic spikes (N x N) @ (N x B) -> (N x B)
        syn_in = self.W @ delayed_spk
        self.g_syn = self.beta_s * self.g_syn + p.w_syn_mv * syn_in

        drive = self.g_syn
        if ext_current_mv is not None:
            ext = xp.asarray(ext_current_mv, dtype=xp.float32)
            # Accept either [N], [B, N], or [N, B] cleanly
            if ext.ndim == 1:
                ext = ext[:, None]
            elif ext.shape[0] == self.batch_size and ext.shape[1] == self.n_nodes:
                ext = ext.T
            drive = drive + ext

        active = self.refrac_rem <= 0
        # Exact zero-order-hold exponential Euler update for Eq. 1 membrane ODE:
        #   tau_m dV/dt = -(V - V_rest) + R_m I(t)
        v_target = p.v_rest_mv + drive
        v_next = self.beta_v * self.v + (1.0 - self.beta_v) * v_target
        self.v = xp.where(active, v_next, p.v_reset_mv)

        fired = (self.v >= p.v_thresh_mv) & active
        spk = fired.astype(xp.float32)
        self.v = xp.where(fired, p.v_reset_mv, self.v)
        self.refrac_rem = xp.where(fired, self.refrac_steps, xp.maximum(0, self.refrac_rem - 1))

        # Record new spikes into circular delay buffer
        self._delay_buf[self._buf_ptr] = spk
        self._buf_ptr = (self._buf_ptr + 1) % len(self._delay_buf)
        return spk.T, self.v.T


class ConnectomeRateSimulator:
    """Reduced Firing-Rate Model (Eq. 3): tau_i dh_i/dt = -h_i + tanh(W h + B o_t)."""

    def __init__(
        self,
        w_csr: sp_sparse.csr_matrix,
        tau_ms: float = 20.0,
        dt_ms: float = 10.0,
        device: str = "auto",
        batch_size: int = 1,
    ):
        self.n_nodes = int(w_csr.shape[0])
        self.nnz = int(w_csr.nnz)
        self.alpha = float(min(1.0, dt_ms / max(tau_ms, 1e-3)))
        self.device = select_device(device)
        self.xp = cp if self.device == "cuda" else np
        self.W = cp_sparse.csr_matrix(w_csr.astype(np.float32)) if self.device == "cuda" else w_csr.astype(np.float32)
        self.batch_size = int(batch_size)
        self.h = self.xp.zeros((self.n_nodes, self.batch_size), dtype=self.xp.float32)

    def reset(self, batch_size: Optional[int] = None) -> None:
        if batch_size is not None:
            self.batch_size = int(batch_size)
        self.h = self.xp.zeros((self.n_nodes, self.batch_size), dtype=self.xp.float32)

    def step(self, ext_drive: Optional[np.ndarray] = None) -> np.ndarray:
        xp = self.xp
        rec = self.W @ self.h
        if ext_drive is not None:
            ext = xp.asarray(ext_drive, dtype=xp.float32)
            if ext.ndim == 1:
                ext = ext[:, None]
            elif ext.shape[0] == self.batch_size and ext.shape[1] == self.n_nodes:
                ext = ext.T
            rec = rec + ext
        target = xp.tanh(rec)
        self.h = (1.0 - self.alpha) * self.h + self.alpha * target
        return self.h.T


def gpu_memory_snapshot() -> dict:
    """Query actual RTX 4050 VRAM usage (never guessed or mocked)."""
    if not HAS_CUPY:
        return {"cuda_available": False}
    try:
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        return {
            "cuda_available": True,
            "device_name": cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8", "ignore"),
            "vram_total_mb": round(total_b / (1024 * 1024), 2),
            "vram_free_mb": round(free_b / (1024 * 1024), 2),
            "vram_used_mb": round((total_b - free_b) / (1024 * 1024), 2),
            "cupy_pool_used_mb": round(pool.used_bytes() / (1024 * 1024), 2),
            "cupy_pool_total_mb": round(pool.total_bytes() / (1024 * 1024), 2),
        }
    except Exception as exc:
        return {"cuda_available": False, "error": str(exc)}


def benchmark_sparse_cns_modes(
    modes: Dict[str, sp_sparse.csr_matrix],
    batch_size: int = 8,
    n_lif_steps: int = 50,
    n_rate_steps: int = 5,
    device: str = "auto",
) -> dict:
    """Measure real initialization, step latency, and VRAM across Modes 1/2/3."""
    dev = select_device(device)
    out = {"device": dev, "batch_size": batch_size, "modes": {}}

    for label, w_csr in modes.items():
        if dev == "cuda":
            cp.get_default_memory_pool().free_all_blocks()
        t_init0 = time.perf_counter()
        lif = ConnectomeLIFSimulator(w_csr, device=dev, batch_size=batch_size)
        if dev == "cuda":
            cp.cuda.Stream.null.synchronize()
        init_ms = (time.perf_counter() - t_init0) * 1000.0

        rng = np.random.default_rng(712)
        ext = rng.uniform(0.0, 2.0, size=(min(64, w_csr.shape[0]),)).astype(np.float32)
        ext_full = np.zeros((w_csr.shape[0], batch_size), dtype=np.float32)
        ext_full[: len(ext), :] = ext[:, None]
        ext_dev = cp.asarray(ext_full) if dev == "cuda" else ext_full

        # Warmup 2 steps
        for _ in range(2):
            lif.step(ext_dev)
        if dev == "cuda":
            cp.cuda.Stream.null.synchronize()

        t0 = time.perf_counter()
        spk_tot = 0.0
        for _ in range(n_lif_steps):
            spk, _ = lif.step(ext_dev)
        if dev == "cuda":
            cp.cuda.Stream.null.synchronize()
        lif_ms = (time.perf_counter() - t0) * 1000.0
        spk_tot = float(spk.sum())

        rate = ConnectomeRateSimulator(w_csr, device=dev, batch_size=batch_size)
        for _ in range(2):
            rate.step(ext_dev)
        if dev == "cuda":
            cp.cuda.Stream.null.synchronize()
        t1 = time.perf_counter()
        for _ in range(n_rate_steps):
            _ = rate.step(ext_dev)
        if dev == "cuda":
            cp.cuda.Stream.null.synchronize()
        rate_ms = (time.perf_counter() - t1) * 1000.0

        mem = gpu_memory_snapshot()
        # 50ms control tick requires <= 50ms per control step (e.g. n_rate_steps for 50ms Euler or 50 x 1ms LIF)
        out["modes"][label] = {
            "n_nodes": int(w_csr.shape[0]),
            "n_edges": int(w_csr.nnz),
            "csr_bytes_mb": round((w_csr.data.nbytes + w_csr.indices.nbytes + w_csr.indptr.nbytes) / (1024 * 1024), 2),
            "init_ms": round(init_ms, 2),
            "lif_steps": n_lif_steps,
            "lif_total_ms": round(lif_ms, 2),
            "lif_ms_per_1ms_step": round(lif_ms / max(n_lif_steps, 1), 3),
            "rate_steps": n_rate_steps,
            "rate_total_ms_per_50ms_tick": round(rate_ms, 2),
            "fits_50ms_tick_rate": bool(rate_ms <= 48.0),
            "fits_50ms_tick_lif": bool(lif_ms <= 48.0),
            "last_step_spikes": round(spk_tot, 1),
            "gpu_mem": mem,
        }
        del lif, rate, ext_dev
        if dev == "cuda":
            cp.get_default_memory_pool().free_all_blocks()

    return out
