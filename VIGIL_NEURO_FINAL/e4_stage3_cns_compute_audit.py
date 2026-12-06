"""Stage 3 Biological Computational Dependency, Temporal Semantics & Adapter Audit.

Audits the converged MaleCNS checkpoints (`runs/controlled-cns-cycle-v1/ckpts/MaleCNS_*`)
quantitatively without retraining or altering frozen baselines:
  1. Per-tensor parameter counts vs connectome edge count.
  2. Exact decomposition of `out = h_read @ c_out + c_dev @ d_cand + bias_out`:
     - Full model vs Connectome-only (`d_cand=0`) vs Direct bypass (`h_read=0`)
     - Converged `theta` vs reset `theta_init` (`g_ij = 1.0`) keeping adapters intact
     - Variance & AP / Pearson r breakdown.
  3. Activation std, tanh saturation (`|z| > 0.95`), `|g_ij - 1.0|` quantiles (`p50/p90/p99/max`),
     and exact BPTT gradient norms across parameter groups & functional pathways.
  4. Exact structural hop-distance (`BFS` on active CSR graph) from sensory pathway neurons
     (`t4t5_directional_motion`, `lc4_lplc2_looming`, `central_complex_heading`, etc.) to `readout_idx`,
     plus temporal semantics verification of `bptt_steps=3`.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from malecns_batch_learn import (
    DEFAULT_CACHE_DIR,
    MaleCNSRateBackend,
    _ap_score,
    _brier_score,
    _ece_score,
    _pearson,
    _softplus,
    load_cached_connectome_subgraph,
)


def _shortest_hops_to_readout(n_nodes: int, indptr: np.ndarray, indices: np.ndarray, readout_idx: np.ndarray) -> np.ndarray:
    """Compute minimum directed edge hops from every node `u` to any `readout_idx` node."""
    # Reverse CSR adjacency (pre <- post becomes out edges in reverse graph from readout)
    # In forward CSR row `post`, col `pre` means pre -> post. So reverse traversal starts at readout and walks row -> cols!
    dist = np.full(n_nodes, -1, dtype=np.int32)
    q: deque[int] = deque()
    for r in readout_idx:
        ri = int(r)
        if dist[ri] == -1:
            dist[ri] = 0
            q.append(ri)
    while q:
        v = q.popleft()
        d_next = dist[v] + 1
        s0, e0 = int(indptr[v]), int(indptr[v + 1])
        for pos in range(s0, e0):
            u = int(indices[pos])
            if dist[u] == -1:
                dist[u] = d_next
                q.append(u)
    return dist


def audit_checkpoint(
    arm_name: str,
    subgraph_name: str,
    ckpt_npz: Path,
    va_s: np.ndarray,
    va_c: np.ndarray,
    va_y: np.ndarray,
    rewired_seed: Optional[int] = None,
) -> dict:
    sub = load_cached_connectome_subgraph(DEFAULT_CACHE_DIR, subgraph_name)
    backend = MaleCNSRateBackend(
        subgraph_name=subgraph_name,
        cache_dir=DEFAULT_CACHE_DIR,
        weights_npz=ckpt_npz,
        bptt_steps=3,
        device="cpu",
        rewired_seed=rewired_seed,
    )
    net = backend.net
    sn = ((va_s - backend.s_mean[None, :]) / np.maximum(backend.s_std[None, :], 1e-3)).astype(np.float32)
    cn = ((va_c - backend.c_mean[None, :]) / np.maximum(backend.c_std[None, :], 1e-3)).astype(np.float32)

    # 1. Exact Parameter Inventory
    param_counts = {k: int(v.size) for k, v in net.params.items()}
    total_params = sum(param_counts.values())

    # 2. Manual exact forward trace to decompose bypass vs connectome readout + activation stats
    w_data, g_vec = net._effective_edge_data()
    w_csr = net._make_csr(w_data)
    drive_sens = (sn @ net.params["b_in"] + net.params["h_bias"][None, :]).T
    drive_cand = (cn @ net.params["b_cand"]).T
    ext_col = np.zeros((net.n_nodes, len(sn)), dtype=np.float32)
    ext_col[net.sens_dev, :] += drive_sens
    ext_col[net.cmod_dev, :] += drive_cand

    h = np.zeros((net.n_nodes, len(sn)), dtype=np.float32)
    z_steps = []
    h_steps = []
    for _step in range(net.bptt_steps):
        r = w_csr @ h + ext_col
        z = np.tanh(r)
        h = (1.0 - net.alpha) * h + net.alpha * z
        z_steps.append(z)
        h_steps.append(h)

    z_stack = np.stack(z_steps, axis=0)
    sat_frac = float(np.mean(np.abs(z_stack) > 0.95))
    h_read = h[net.read_dev, :].T
    bias_out = net.params["bias_out"][None, :]
    out_cns = h_read @ net.params["c_out"]
    out_bypass = cn @ net.params["d_cand"]
    out_full = out_cns + out_bypass + bias_out

    def _eval_out(o_mat: np.ndarray) -> dict:
        lg = np.clip(o_mat[:, 0], -20.0, 20.0)
        lcal = np.clip(backend.cal_a * lg + backend.cal_b, -20.0, 20.0)
        pcal = 1.0 / (1.0 + np.exp(-lcal))
        return {
            "ap": round(_ap_score(va_y[:, 0], pcal), 4),
            "brier_cal": round(_brier_score(va_y[:, 0], pcal), 4),
            "ece_cal": round(_ece_score(va_y[:, 0], pcal), 4),
            "prog_r": round(_pearson(va_y[:, 1], o_mat[:, 1]), 4),
            "util_r": round(_pearson(va_y[:, 2], o_mat[:, 2]), 4),
            "logit_std": round(float(np.std(o_mat[:, 0])), 4),
            "util_std": round(float(np.std(o_mat[:, 2])), 4),
        }

    # Check effect of resetting ONLY theta -> theta_init (g_ij = 1.0) while preserving trained adapters
    theta_saved = net.params["theta"].copy()
    net.params["theta"][:] = net.theta_init
    _, _, pr_g1 = net.forward_and_grads(sn, cn, y_batch=None)
    net.params["theta"] = theta_saved
    logit_g1 = np.asarray(pr_g1["logit_risk"], dtype=np.float32)
    util_g1 = np.asarray(pr_g1["pred_util"], dtype=np.float32)

    # Check effect of setting candidate inputs to zero inside connectome (`b_cand=0`) + removing `d_cand`
    out_state_only = out_full.copy()  # placeholder compute below with b_cand=0
    drive_sens_only = np.zeros_like(ext_col)
    drive_sens_only[net.sens_dev, :] += drive_sens
    h_so = np.zeros_like(h)
    for _step in range(net.bptt_steps):
        h_so = (1.0 - net.alpha) * h_so + net.alpha * np.tanh(w_csr @ h_so + drive_sens_only)
    out_sensory_cns_only = h_so[net.read_dev, :].T @ net.params["c_out"] + bias_out

    # 3. Exact gain deviation distribution & BPTT gradient flow breakdown
    dg = np.abs(g_vec - 1.0)
    pos_cnt = float(max(1, np.sum(va_y[:, 0] > 0.5)))
    neg_cnt = float(max(1, np.sum(va_y[:, 0] <= 0.5)))
    pos_w = float(min(3.5, max(1.0, neg_cnt / pos_cnt)))
    _, grads, _ = net.forward_and_grads(sn[:256], cn[:256], va_y[:256], pos_weight=pos_w)

    grad_stats = {
        k: {
            "l2_norm": round(float(np.linalg.norm(g)), 6),
            "rms": round(float(np.sqrt(np.mean(g * g))), 6),
            "max_abs": round(float(np.max(np.abs(g))), 6),
            "nonzero_frac": round(float(np.mean(np.abs(g) > 1e-12)), 4),
        }
        for k, g in grads.items()
    }

    # 4. Per-pathway internal activity, gain shift, gradient flow & shortest hops to readout_idx
    hops = _shortest_hops_to_readout(net.n_nodes, net.indptr_cpu, net.indices_cpu, net.readout_idx_cpu)
    sens_lookup = {int(nid): idx for idx, nid in enumerate(net.sensory_idx_cpu)}
    cmod_lookup = {int(nid): idx for idx, nid in enumerate(net.cand_mod_idx_cpu)}
    read_set = set(int(x) for x in net.readout_idx_cpu)
    g_grad = grads["theta"]

    pathway_audit = {}
    for gname, nmask in sub["groups"].items():
        nids = np.flatnonzero(nmask)
        edge_mask = nmask[net.post_rows_cpu] | nmask[net.pre_cols_cpu]
        sens_cols = [sens_lookup[int(nid)] for nid in nids if int(nid) in sens_lookup]
        cmod_cols = [cmod_lookup[int(nid)] for nid in nids if int(nid) in cmod_lookup]
        h_g = h[nids, :]
        h_so_g = h_so[nids, :]
        h_hops = hops[nids]
        reach = h_hops[h_hops >= 0]
        b_in_norm = float(np.linalg.norm(net.params["b_in"][:, sens_cols])) if sens_cols else 0.0
        b_cand_norm = float(np.linalg.norm(net.params["b_cand"][:, cmod_cols])) if cmod_cols else 0.0
        pathway_audit[gname] = {
            "n_nodes": int(len(nids)),
            "n_edges_incident": int(np.sum(edge_mask)),
            "n_in_sensory": len(sens_cols),
            "n_in_cand_mod": len(cmod_cols),
            "n_in_readout": int(sum(1 for nid in nids if int(nid) in read_set)),
            "b_in_l2": round(b_in_norm, 4),
            "b_cand_l2": round(b_cand_norm, 4),
            "act_rms_full": round(float(np.sqrt(np.mean(h_g * h_g))), 5),
            "act_std_across_samples": round(float(np.mean(np.std(h_g, axis=1))), 5),
            "act_rms_sensory_only": round(float(np.sqrt(np.mean(h_so_g * h_so_g))), 5),
            "hops_to_readout_min": None if len(reach) == 0 else int(np.min(reach)),
            "hops_to_readout_median": None if len(reach) == 0 else float(np.median(reach)),
            "frac_within_3hops": round(float(np.mean((h_hops >= 0) & (h_hops <= 3))), 4),
            "g_abs_diff_p90": round(float(np.percentile(dg[edge_mask], 90)), 5) if np.any(edge_mask) else 0.0,
            "g_abs_diff_max": round(float(np.max(dg[edge_mask])), 5) if np.any(edge_mask) else 0.0,
            "theta_grad_l2": round(float(np.linalg.norm(g_grad[edge_mask])), 6) if np.any(edge_mask) else 0.0,
        }

    return {
        "arm": arm_name,
        "subgraph": subgraph_name,
        "n_nodes": net.n_nodes,
        "n_edges": net.nnz,
        "param_counts": param_counts,
        "total_params": total_params,
        "adapter_to_connectome_param_ratio": round((total_params - param_counts["theta"]) / max(param_counts["theta"], 1), 3),
        "bptt_semantics": {
            "bptt_steps": net.bptt_steps,
            "init_h": "zeros_per_sample",
            "input_per_step": "constant_ext_col_over_all_steps",
            "carries_state_across_control_ticks": False,
        },
        "hidden_saturation_abs_gt_095": round(sat_frac, 5),
        "gain_deviation_quantiles": {
            "mean": round(float(np.mean(dg)), 5),
            "p50": round(float(np.percentile(dg, 50)), 5),
            "p90": round(float(np.percentile(dg, 90)), 5),
            "p99": round(float(np.percentile(dg, 99)), 5),
            "max": round(float(np.max(dg)), 5),
            "frac_gt_005": round(float(np.mean(dg > 0.05)), 4),
            "frac_gt_020": round(float(np.mean(dg > 0.20)), 4),
        },
        "decomposition": {
            "full": _eval_out(out_full),
            "cns_readout_no_d_cand": _eval_out(out_cns + bias_out),
            "d_cand_bypass_only": _eval_out(out_bypass + bias_out),
            "sensory_cns_only_no_cand": _eval_out(out_sensory_cns_only),
            "reset_theta_to_g1_keep_adapters": {
                "ap": round(_ap_score(va_y[:, 0], 1.0 / (1.0 + np.exp(-np.clip(backend.cal_a * logit_g1 + backend.cal_b, -20.0, 20.0)))), 4),
                "util_r": round(_pearson(va_y[:, 2], util_g1), 4),
                "mean_abs_logit_diff_vs_full": round(float(np.mean(np.abs(logit_g1 - out_full[:, 0]))), 5),
            },
            "var_cns_logit": round(float(np.var(out_cns[:, 0])), 5),
            "var_bypass_logit": round(float(np.var(out_bypass[:, 0])), 5),
            "corr_bypass_vs_full_logit": round(_pearson(out_bypass[:, 0], out_full[:, 0]), 4),
            "corr_cns_vs_full_logit": round(_pearson(out_cns[:, 0], out_full[:, 0]), 4),
            "var_cns_util": round(float(np.var(out_cns[:, 2])), 5),
            "var_bypass_util": round(float(np.var(out_bypass[:, 2])), 5),
            "corr_bypass_vs_full_util": round(_pearson(out_bypass[:, 2], out_full[:, 2]), 4),
            "corr_cns_vs_full_util": round(_pearson(out_cns[:, 2], out_full[:, 2]), 4),
        },
        "gradients": grad_stats,
        "pathways": pathway_audit,
    }


def main() -> None:
    ds_p = ROOT / "runs" / "p02-clean-dataset-verified" / "bio_crossing_clean_dataset.npz"
    ckpt_root = ROOT / "runs" / "controlled-cns-cycle-v1" / "ckpts"
    with np.load(ds_p, allow_pickle=False) as ds:
        va_s = ds["val_S_Full_T4T5"].astype(np.float32)
        va_c = ds["val_C"].astype(np.float32)
        va_y = ds["val_Y"].astype(np.float32)

    targets = [
        ("MaleCNS_Mode2", "mode2_functional_reduced", None),
        ("MaleCNS_Mode3", "mode3_realtime_sub", None),
        ("MaleCNS_UntrainedGains", "mode2_functional_reduced", None),
        ("MaleCNS_Rewired", "mode2_functional_reduced", 42),
    ]
    out = {arm: audit_checkpoint(arm, sub, ckpt_root / arm / "malecns_gains.npz", va_s, va_c, va_y, rewired_seed=rseed) for arm, sub, rseed in targets}

    run_dir = ROOT / "runs" / f"stage3-compute-audit-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED: {run_dir.relative_to(ROOT).as_posix()}", flush=True)
    for arm, d in out.items():
        dec = d["decomposition"]
        print(
            f"\n=== {arm} === params={d['total_params']} theta={d['param_counts']['theta']} "
            f"ratio_adap/theta={d['adapter_to_connectome_param_ratio']} sat={d['hidden_saturation_abs_gt_095']}"
        )
        print("  gain_dev:", d["gain_deviation_quantiles"])
        print("  full:", dec["full"])
        print("  cns_no_dcand:", dec["cns_readout_no_d_cand"])
        print("  bypass_only:", dec["d_cand_bypass_only"])
        print("  sensory_cns_only:", dec["sensory_cns_only_no_cand"])
        print("  theta_reset_g1:", dec["reset_theta_to_g1_keep_adapters"])
        print(
            f"  logit var cns={dec['var_cns_logit']} bypass={dec['var_bypass_logit']} "
            f"| corr(bypass,full)={dec['corr_bypass_vs_full_logit']} corr(cns,full)={dec['corr_cns_vs_full_logit']}"
        )
        print(
            f"  util  var cns={dec['var_cns_util']} bypass={dec['var_bypass_util']} "
            f"| corr(bypass,full)={dec['corr_bypass_vs_full_util']} corr(cns,full)={dec['corr_cns_vs_full_util']}"
        )
        if arm == "MaleCNS_Mode2":
            print("  Mode2 pathways (hops <=3, act_std, theta_grad_l2):")
            for pn, pd in d["pathways"].items():
                print(f"    {pn:32s}: min_hop={pd['hops_to_readout_min']} <=3h={pd['frac_within_3hops']} act_std={pd['act_std_across_samples']} dg_p90={pd['g_abs_diff_p90']} dg_max={pd['g_abs_diff_max']} th_grad={pd['theta_grad_l2']}")


if __name__ == "__main__":
    main()
