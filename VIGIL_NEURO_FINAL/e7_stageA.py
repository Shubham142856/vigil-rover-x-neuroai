#!/usr/bin/env python3
"""E.7 Stage A: controlled RelayDN training on the frozen Stage 5 motion-history go/wait task.

The training loop is a verbatim copy of e5_stage5_experiment._train_and_eval_arm (same splits, fit-only
standardisation, mirror augmentation, losses and lambdas, Adam, cosine LR, clipping, checkpoint selection
on the dev 'sel' pairs) with three explicit hooks: a model factory per arm, an optional training-time
input ablation (EMD channels only), and evaluation under inference-time interventions. Stage 5 code is
not modified. Reproduction of the historical Stage 5 Mode 3 and MLP runs validates the copy.

Arms (5 seeds 71203-71207):
  A_RelayDN                trainable gains, mode3_relaydn_v1
  B_RelayDN_FrozenGains    theta frozen at init, all other parameters trained
  C_CtrlDN                 matched non-relay readout control, mode3_ctrldn_v1
  D_RelayDN_Rewired        mode3_relaydn_v1 edges, historical degree-preserving shuffle (seed 42)
  E_RelayDN_NoEMD          mode3_relaydn_v1, EMD motion channels removed in training and evaluation
  F_Variant                mode3_motion_relay_v1
  G_Mode3                  mode3_realtime_sub (historical MaleCNS_V2_Full)
  H_MLP64                  historical MLP_V2_Matched (64-unit dense recurrent)
  I_DenseRec_ParamMatched  dense recurrent sized to RelayDN's trainable parameter count

Run:  python -B VIGIL_NEURO_FINAL/e7_stageA.py --workers 12
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e5_stage5_experiment as s5  # noqa: E402
import e6_motion_transmission as e6  # noqa: E402
from malecns_batch_learn import DEFAULT_CACHE_DIR, apply_circuit_ablation, load_cached_connectome_subgraph  # noqa: E402
from malecns_v2_arch import MaleCNSV2Network  # noqa: E402
from predictive_belief_interface import PRED_CAND_DIM, PRED_STATE_DIM  # noqa: E402

ROOT = PKG.parent
DEFAULT_OUT = ROOT / "runs" / "e7-stageA-v1"
STAGE5_DIR = ROOT / "runs" / "e5-stage5-full-v1"
BENCH = s5.DEFAULT_BENCHMARK_DIR
SEEDS = (71203, 71204, 71205, 71206, 71207)
EPOCHS = 30
CG = e6.channel_groups(PRED_STATE_DIM)
EMD = CG["emd_motion"]
N_SLOTS = 6  # motion-history slots per observation (13 EMD dims each = 78)
assert len(EMD) % N_SLOTS == 0
LOOM = np.arange(4, 7)  # raw/res LPLC2, LC4 looming channels (routed only to LC4/LPLC2 nodes)
I_HIDDEN_DEFAULT = 192  # replaced by the parameter-matched size computed in the preregistration

ARMS: Dict[str, dict] = {
    "A_RelayDN": {"kind": "malecns", "sub": "mode3_relaydn_v1"},
    "B_RelayDN_FrozenGains": {"kind": "malecns", "sub": "mode3_relaydn_v1", "freeze": True},
    "C_CtrlDN": {"kind": "malecns", "sub": "mode3_ctrldn_v1"},
    "D_RelayDN_Rewired": {"kind": "malecns", "sub": "mode3_relaydn_v1", "rewired": 42},
    "E_RelayDN_NoEMD": {"kind": "malecns", "sub": "mode3_relaydn_v1", "train_ablate": "emd"},
    "F_Variant": {"kind": "malecns", "sub": "mode3_motion_relay_v1"},
    "G_Mode3": {"kind": "malecns", "sub": "mode3_realtime_sub"},
    "H_MLP64": {"kind": "dense", "n_hidden": 64},
    "I_DenseRec_ParamMatched": {"kind": "dense", "n_hidden": None},
}


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
def make_model(arm: str, seed: int, i_hidden: int):
    spec = ARMS[arm]
    if spec["kind"] == "dense":
        nh = spec["n_hidden"] or i_hidden
        return s5.DenseRecurrentV2Baseline(n_hidden=int(nh), latent_dim=32, seed=seed), {"sub": None}
    sub = load_cached_connectome_subgraph(DEFAULT_CACHE_DIR, spec["sub"])
    indptr, indices, counts, signs = apply_circuit_ablation(
        sub["groups"], sub["indptr"], sub["indices"], sub["edge_signs"], sub["syn_counts"],
        ablate=None, rewired_seed=spec.get("rewired"))
    net = MaleCNSV2Network(n_nodes=sub["n_nodes"], indptr=indptr, indices=indices, syn_counts=counts, edge_signs=signs,
                           sensory_idx=sub["sensory_idx"], readout_idx=sub["readout_idx"], groups=sub["groups"],
                           state_dim=PRED_STATE_DIM, cand_dim=PRED_CAND_DIM, latent_dim=32, device="cpu", seed=seed,
                           allow_direct_bypass=False)
    return net, {"sub": sub}


def trainable_param_count(arm: str, net) -> int:
    n = 0
    for k, v in net.params.items():
        if ARMS[arm].get("freeze") and k == "theta":
            continue
        if k == "b_in" and hasattr(net, "m_sens_dev"):
            n += int(np.count_nonzero(np.asarray(net.m_sens_dev)))
        else:
            n += int(np.asarray(v).size)
    return n


def emd_zero_raw(o: np.ndarray) -> np.ndarray:
    o = np.array(o, dtype=np.float32, copy=True)
    o[..., EMD] = 0.0
    return o


TRAIN_ABLATIONS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {"emd": emd_zero_raw}


# ----------------------------------------------------------------------------------------------
# Training (verbatim Stage 5 loop with hooks)
# ----------------------------------------------------------------------------------------------
def dev_fit_sel(arr: dict):
    """Stage 5 dev split: the last max(2, n//4) pairs of each family are held out for checkpoint selection."""
    fam_dev, pid_dev = arr["dev_all_fam_id"], arr["dev_all_pair_idx"]
    unique_pids, seen = [], set()
    for pid in pid_dev:
        if int(pid) not in seen:
            seen.add(int(pid))
            unique_pids.append(int(pid))
    sel_pids = set()
    for fid in (0, 1, 2):
        f_pids = [pid for pid in unique_pids if int(fam_dev[np.flatnonzero(pid_dev == pid)[0]]) == fid]
        n_sel = max(2, len(f_pids) // 4)
        sel_pids.update(f_pids[-n_sel:])
    fit_mask_h = np.array([int(pid) not in sel_pids for pid in pid_dev], dtype=bool)
    return fit_mask_h, ~fit_mask_h, sorted(sel_pids)


def train_arm(arm: str, seed: int, arr: dict, out_dir: Path, i_hidden: int, epochs: int = EPOCHS,
              batch_size: int = 32, lr: float = 2.5e-3, weight_decay: float = 1e-4) -> dict:
    spec = ARMS[arm]
    abl = TRAIN_ABLATIONS.get(spec.get("train_ablate", ""), None)
    freeze_gains = bool(spec.get("freeze"))
    o_dev = abl(arr["dev_all_o_seq"]) if abl else arr["dev_all_o_seq"]
    c_dev, ym_dev, yn_dev = arr["dev_all_c_pair"], arr["dev_all_y_motion"], arr["dev_all_y_next"]
    q_dev, m_dev, p_dev = arr["dev_all_q_pair"], arr["dev_all_m_pair"], arr["dev_all_prog_pair"]
    v_dev, u_dev, g_dev = arr["dev_all_viab_pair"], arr["dev_all_util_pair"], arr["dev_all_goal_pair"]
    fam_dev, pid_dev = arr["dev_all_fam_id"], arr["dev_all_pair_idx"]
    fit_mask_h, sel_mask_h, _ = dev_fit_sel(arr)

    o_fit = o_dev[fit_mask_h]
    s_mean = o_fit.mean(axis=(0, 1)).astype(np.float32)
    s_std = np.maximum(o_fit.std(axis=(0, 1)), 1e-3).astype(np.float32)
    c_fit = c_dev[fit_mask_h].reshape(-1, PRED_CAND_DIM)
    c_mean = c_fit.mean(axis=0).astype(np.float32)
    c_std = np.maximum(c_fit.std(axis=0), 1e-3).astype(np.float32)
    yn_fit = yn_dev[fit_mask_h]
    yn_mean = yn_fit.mean(axis=0).astype(np.float32)
    yn_std = np.maximum(yn_fit.std(axis=0), 1e-3).astype(np.float32)
    ym_fit = ym_dev[fit_mask_h]
    ym_mean = ym_fit.mean(axis=0).astype(np.float32)
    ym_std = np.maximum(ym_fit.std(axis=0), 1e-3).astype(np.float32)

    fit_idxs = np.flatnonzero(fit_mask_h)
    rows = {k: [] for k in ("o", "c", "q", "m", "p", "v", "u", "mot", "nxt")}
    for hi in fit_idxs:
        o_n = ((o_dev[hi] - s_mean[None, :]) / s_std[None, :]).astype(np.float32)
        mot_n = ((ym_dev[hi] - ym_mean) / ym_std).astype(np.float32)
        nxt_n = ((yn_dev[hi] - yn_mean) / yn_std).astype(np.float32)
        for a_i in (0, 1):
            rows["o"].append(o_n)
            rows["c"].append(((c_dev[hi, a_i] - c_mean) / c_std).astype(np.float32))
            rows["q"].append(q_dev[hi, a_i])
            rows["m"].append(m_dev[hi, a_i])
            rows["p"].append(p_dev[hi, a_i])
            rows["v"].append(v_dev[hi, a_i])
            rows["u"].append(u_dev[hi, a_i])
            rows["mot"].append(mot_n)
            rows["nxt"].append(nxt_n)
    X_o, X_c = np.stack(rows["o"]), np.stack(rows["c"])
    Y_q, Y_m = np.stack(rows["q"]), np.stack(rows["m"])
    Y_p, Y_v, Y_u = (np.array(rows[k], dtype=np.float32) for k in ("p", "v", "u"))
    Y_mot, Y_nxt = np.stack(rows["mot"]), np.stack(rows["nxt"])

    raw_o, raw_c, raw_mot = [], [], []
    for hi in fit_idxs:
        for a_i in (0, 1):
            raw_o.append(o_dev[hi])  # as in Stage 5 (ablation, if any, re-applied after mirroring)
            raw_c.append(c_dev[hi, a_i])
            raw_mot.append(ym_dev[hi])
    mo_raw, mc_raw, mmot_raw = s5.mirror_sequence_sample_batch(np.stack(raw_o), np.stack(raw_c), np.stack(raw_mot))
    yn_mir_raw = np.concatenate([mo_raw[:, -1, 0:12], mo_raw[:, -1, 138:150]], axis=1).astype(np.float32)
    if abl:
        mo_raw = abl(mo_raw)
    X_o_aug = np.concatenate([X_o, ((mo_raw - s_mean[None, None, :]) / s_std[None, None, :]).astype(np.float32)])
    X_c_aug = np.concatenate([X_c, ((mc_raw - c_mean[None, :]) / c_std[None, :]).astype(np.float32)])
    Y_q_aug, Y_m_aug = np.concatenate([Y_q, Y_q]), np.concatenate([Y_m, Y_m])
    Y_p_aug, Y_v_aug, Y_u_aug = np.concatenate([Y_p, Y_p]), np.concatenate([Y_v, Y_v]), np.concatenate([Y_u, Y_u])
    Y_mot_aug = np.concatenate([Y_mot, ((mmot_raw - ym_mean[None, :]) / ym_std[None, :]).astype(np.float32)])
    Y_nxt_aug = np.concatenate([Y_nxt, ((yn_mir_raw - yn_mean[None, :]) / yn_std[None, :]).astype(np.float32)])

    net, extra = make_model(arm, seed, i_hidden)
    init_hash = hashlib.sha256(b"".join(np.ascontiguousarray(np.asarray(net.params[k])).tobytes() for k in sorted(net.params))).hexdigest()
    adam_m = {k: np.zeros_like(v) for k, v in net.params.items()}
    adam_v = {k: np.zeros_like(p) for k, p in net.params.items()}
    rng = np.random.default_rng(seed)
    best_score, best_params, best_epoch, step_num = (-1.0, -1.0, 1e9), None, 0, 0
    t_start = perf_counter()
    curve: List[dict] = []
    n_train = len(X_o_aug)
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        ep_losses: List[float] = []
        lr_ep = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs))))
        for s0 in range(0, n_train, batch_size):
            idx = perm[s0: s0 + batch_size]
            loss, grads, _ = net.forward_sequence_and_grads(
                X_o_aug[idx], X_c_aug[idx], y_surv_q=Y_q_aug[idx], y_surv_m=Y_m_aug[idx], y_prog=Y_p_aug[idx],
                y_util=Y_u_aug[idx], y_viab=Y_v_aug[idx], y_motion=Y_mot_aug[idx], y_next_obs=Y_nxt_aug[idx],
                lambdas=(0.45, 0.20, 1.00, 0.50, 1.40))
            ep_losses.append(loss)
            step_num += 1
            for k, param in net.params.items():
                if freeze_gains and k == "theta":
                    continue
                g = np.asarray(grads[k], dtype=np.float32)
                gnorm = float(np.linalg.norm(g))
                if gnorm > 5.0:
                    g = g * (5.0 / gnorm)
                if k == "theta":
                    g = g + 1e-5 * (param - float(net.theta_init))
                elif k.startswith("w_") or k in ("b_in", "p_bil", "q_bil", "u_bil"):
                    g = g + weight_decay * param
                adam_m[k] = 0.9 * adam_m[k] + 0.1 * g
                adam_v[k] = 0.999 * adam_v[k] + 0.001 * (g * g)
                m_hat = adam_m[k] / (1.0 - 0.9 ** step_num)
                v_hat = adam_v[k] / (1.0 - 0.999 ** step_num)
                param -= lr_ep * m_hat / (np.sqrt(v_hat) + 1e-8)
                if k == "b_in" and hasattr(net, "m_sens_dev"):
                    param *= net.m_sens_dev
        sel_ev = s5._evaluate_histories(net, o_dev[sel_mask_h], c_dev[sel_mask_h], g_dev[sel_mask_h], fam_dev[sel_mask_h],
                                        pid_dev[sel_mask_h], s_mean, s_std, c_mean, c_std, dir_ablate=False)
        mean_ep_loss = float(np.mean(ep_losses))
        score_key = (float(sel_ev["both_pair_rate"]), float(sel_ev["goal_rate"]), -mean_ep_loss)
        if best_params is None or score_key > best_score:
            best_score, best_epoch = score_key, ep
            best_params = {k: np.array(v, copy=True) for k, v in net.params.items()}
        curve.append({"epoch": ep, "train_loss": round(mean_ep_loss, 5), "sel_goal_rate": sel_ev["goal_rate"],
                      "sel_pair_rate": sel_ev["both_pair_rate"]})
    assert best_params is not None
    net.params = best_params
    train_s = perf_counter() - t_start

    ckpt = out_dir / "ckpts" / f"{arm}__s{seed}" / "weights_v2.npz"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ckpt, s_mean=s_mean, s_std=s_std, c_mean=c_mean, c_std=c_std, **net.params)
    norm = {"s_mean": s_mean, "s_std": s_std, "c_mean": c_mean, "c_std": c_std}
    return {"net": net, "extra": extra, "norm": norm, "abl": abl, "train_seconds": round(train_s, 2), "best_epoch": best_epoch,
            "curve": curve, "init_sha256": init_hash, "ckpt": ckpt, "ckpt_sha256": s5._sha256_file(ckpt),
            "trainable_params": trainable_param_count(arm, net)}


# ----------------------------------------------------------------------------------------------
# Evaluation under interventions (sequential deployed path: step_observation + decode_candidates)
# ----------------------------------------------------------------------------------------------
def evaluate(net, o_raw: np.ndarray, c_raw: np.ndarray, goal: np.ndarray, norm: dict, abl=None,
             transform: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> dict:
    o_w = abl(o_raw) if abl else o_raw
    o_n = ((o_w - norm["s_mean"][None, None, :]) / norm["s_std"][None, None, :]).astype(np.float32)
    if transform is not None:
        o_n = transform(o_n).astype(np.float32)
    c_n = ((c_raw - norm["c_mean"][None, None, :]) / norm["c_std"][None, None, :]).astype(np.float32)
    n = len(o_n)
    choice, goals, jd, risk, tick = np.zeros(n, int), np.zeros(n), np.zeros(n), np.zeros((n, 2)), []
    for i in range(n):
        net.reset_online_state()
        z = None
        for t in range(o_n.shape[1]):
            t0 = perf_counter()
            z = net.step_observation(o_n[i, t])
            tick.append((perf_counter() - t0) * 1e3)
        t0 = perf_counter()
        dec = net.decode_candidates(z, c_n[i])
        tick[-1] += (perf_counter() - t0) * 1e3
        j = s5._score_decision(dec)
        choice[i] = int(np.argmax(j))
        goals[i] = float(goal[i, choice[i]])
        jd[i] = float(j[0] - j[1])
        risk[i] = np.asarray(dec["r_cum"])[:, -1]
    return {"choice": choice, "goal": goals, "j_go_minus_wait": jd, "risk4s": risk, "tick_ms": np.asarray(tick)}


def interventions(arr_pid: np.ndarray, seed: int) -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    part = e6.partner_index(arr_pid)
    rng = np.random.default_rng(seed + 7)

    def emd_mean(o):
        o = o.copy()
        o[:, :, EMD] = 0.0  # normalised 0 = fit-split mean
        return o

    def emd_swap(o):
        o2 = o.copy()
        o2[:, :, EMD] = o[part][:, :, EMD]
        return o2

    def emd_time_shuffle(o):
        o2 = o.copy()
        T = o.shape[1]
        for i in range(len(o)):
            p = rng.permutation(T)
            while np.all(p == np.arange(T)):
                p = rng.permutation(T)
            o2[i][:, EMD] = o[i][p][:, EMD]
        return o2

    def loom_mean(o):
        o = o.copy()
        o[:, :, LOOM] = 0.0
        return o

    def nonmotion_swap(o):
        o2 = o.copy()
        nm = CG["non_motion"]
        o2[:, :, nm] = o[part][:, :, nm]
        return o2

    return {"emd_mean": emd_mean, "emd_swap": emd_swap, "emd_time_shuffle": emd_time_shuffle, "loom_mean": loom_mean,
            "nonmotion_swap": nonmotion_swap}


def collision_labels(q: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per (history, action): 1 = collision observed within 4 s, 0 = observed collision-free to 4 s, nan = censored."""
    hit = np.max(q * m, axis=-1)
    full = np.all(m > 0.5, axis=-1)
    lab = np.where(hit > 0.5, 1.0, np.where(full, 0.0, np.nan))
    return lab


def calibration(p: np.ndarray, y: np.ndarray, base_rate: float) -> dict:
    ok = ~np.isnan(y)
    p, y = np.clip(p[ok], 0, 1), y[ok]
    brier = float(np.mean((p - y) ** 2))
    ref = float(np.mean((base_rate - y) ** 2))
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = float(sum(np.abs(p[bins == b].mean() - y[bins == b].mean()) * np.mean(bins == b) for b in range(10) if np.any(bins == b)))
    return {"n": int(ok.sum()), "brier": round(brier, 4), "brier_ref_base_rate": round(ref, 4),
            "brier_skill": round(1 - brier / ref, 4) if ref > 0 else None, "ece10": round(ece, 4)}


def info_age(net, norm: dict, o_raw: np.ndarray, c_raw: np.ndarray, abl=None, seed: int = 0) -> Optional[dict]:
    """Decision-gradient mass on EMD inputs by capture k and by history slot, plus decoder-free readout gains of
    the EMD and looming channels (E.6 Hutchinson estimator). MaleCNS arms only."""
    if not hasattr(net, "m_sens_dev"):
        return None
    import e6_transmission_dynamics as td
    import e6_variant_transmission as vt
    o_w = abl(o_raw) if abl else o_raw
    o_n = ((o_w - norm["s_mean"]) / norm["s_std"]).astype(np.float64)
    c_n = ((c_raw - norm["c_mean"]) / norm["c_std"]).astype(np.float64)
    rep = e6.BatchedReplay(net)
    dyn = td.Dyn(rep)
    dec = td.Decoder64(net)
    fw = dyn.forward(o_n, 1, 0)
    sF = dyn.decision_substep(fw)
    se = dyn.vjp_to_ext(fw, dec.grad_h(fw["h"][sF], c_n), sF)
    T = o_n.shape[1]
    slots = EMD.reshape(N_SLOTS, -1)
    by_k = np.zeros(T)
    by_slot = np.zeros(len(slots))
    loom_k = np.zeros(T)
    for k in range(T):
        d_o = (dyn.b_eff @ se[k][dyn.sens, :]).T
        by_k[k] = float(np.mean(np.linalg.norm(d_o[:, EMD], axis=1)))
        loom_k[k] = float(np.mean(np.linalg.norm(d_o[:, LOOM], axis=1)))
        for s, sl in enumerate(slots):
            by_slot[s] += float(np.mean(np.linalg.norm(d_o[:, sl], axis=1)))
    w = by_k / max(by_k.sum(), 1e-30)
    rng = np.random.default_rng(12345 + seed)
    ro = {"emd_motion": vt.channel_gain(dyn, fw, EMD, rep.read, T, rng), "looming": vt.channel_gain(dyn, fw, LOOM, rep.read, T, rng)}
    return {"readout_channel_gain": {ch: {str(k): float(f"{v:.4g}") for k, v in d.items()} for ch, d in ro.items()},
            "G_readout_emd": float(np.mean(list(ro["emd_motion"].values()))), "G_readout_looming": float(np.mean(list(ro["looming"].values()))),
            "finite": bool(np.all(np.isfinite(by_k)) and np.all(np.isfinite(loom_k))),"emd_decision_grad_by_capture": [float(f"{x:.4g}") for x in by_k],
            "loom_decision_grad_by_capture": [float(f"{x:.4g}") for x in loom_k],
            "emd_decision_grad_by_history_slot": [float(f"{x:.4g}") for x in by_slot],
            "emd_mass_weighted_capture_age_ms": round(float(np.sum(w * (T - 1 - np.arange(T)) * 100.0)), 1),
            "G_emd_channel": float(np.mean(by_k)), "G_looming_channel": float(np.mean(loom_k))}


def run_job(arm: str, seed: int, out_dir: str, i_hidden: int) -> dict:
    import os
    import psutil
    out = Path(out_dir)
    rpath = out / "per_run" / f"{arm}__s{seed}.json"
    if rpath.exists():
        return json.loads(rpath.read_text(encoding="utf-8"))
    data = s5.build_or_load_stage5_dataset(BENCH, cache_npz=STAGE5_DIR / "e5_stage5_sequences.npz", workers=1)
    arr = data["arrays"]
    t0 = perf_counter()
    tr = train_arm(arm, seed, arr, out, i_hidden)
    net, norm, abl = tr["net"], tr["norm"], tr["abl"]
    res: dict = {"arm": arm, "seed": seed, "train_seconds": tr["train_seconds"], "best_epoch": tr["best_epoch"], "curve": tr["curve"],
                 "init_sha256": tr["init_sha256"], "ckpt_sha256": tr["ckpt_sha256"], "trainable_params": tr["trainable_params"],
                 "n_nodes": int(getattr(net, "n_nodes", 0)), "n_edges": int(getattr(net, "nnz", 0)),
                 "n_readout": int(len(getattr(net, "readout_idx_cpu", []))) or None, "cond": {}}
    if "theta" in net.params:
        th = np.asarray(net.params["theta"])
        g = np.log1p(np.exp(-np.abs(th))) + np.maximum(th, 0.0)
        res["gain_stats"] = {"g_min": float(g.min()), "g_mean": float(g.mean()), "g_max": float(g.max()),
                             "frac_changed_gt_0.05": float(np.mean(np.abs(g - 1.0) > 0.05))}
    bal_pids = {int(p["pair_idx"]) for p in data["dp"]["eval_balanced_manifest"]}
    for split in ("eval_all", "unfiltered", "dev_all"):
        o, c, gp, pid = (arr[f"{split}_{k}"] for k in ("o_seq", "c_pair", "goal_pair", "pair_idx"))
        conds = {"intact": None}
        if split != "dev_all":
            conds.update(interventions(pid, seed))
        for cname, tf in conds.items():
            ev = evaluate(net, o, c, gp, norm, abl, tf)
            r = {"goal_rate": round(float(ev["goal"].mean()), 4), "per_history_goal": ev["goal"].astype(int).tolist(),
                 "per_history_choice": ev["choice"].tolist(), "j_go_minus_wait": [round(float(x), 4) for x in ev["j_go_minus_wait"]],
                 "risk4s": ev["risk4s"].round(5).tolist()}
            if cname == "intact":
                tk = ev["tick_ms"]
                r["tick_ms"] = {q: round(float(np.percentile(tk, p)), 3) for q, p in (("p50", 50), ("p95", 95), ("p99", 99))}
                r["tick_ms"]["max"] = round(float(tk.max()), 3)
                if split == "eval_all":
                    r["balanced_goal_rate"] = round(float(ev["goal"][[int(p) in bal_pids for p in pid]].mean()), 4)
            res["cond"][f"{split}/{cname}"] = r
    # calibration of 4 s collision risk on eval_all (both candidate actions)
    lab = collision_labels(arr["eval_all_q_pair"], arr["eval_all_m_pair"])
    base = float(np.nanmean(collision_labels(arr["dev_all_q_pair"], arr["dev_all_m_pair"])))
    res["calibration_eval_all"] = calibration(np.asarray(res["cond"]["eval_all/intact"]["risk4s"]).ravel(), lab.ravel(), base)
    res["info_age_eval_all"] = info_age(net, norm, arr["eval_all_o_seq"], arr["eval_all_c_pair"], abl, seed)
    res["params_finite"] = bool(all(np.all(np.isfinite(np.asarray(v))) for v in net.params.values()))
    res["elapsed_s"] = round(perf_counter() - t0, 1)
    res["peak_rss_mb"] = round(psutil.Process(os.getpid()).memory_info().peak_wset / 2**20, 1) if hasattr(psutil.Process().memory_info(), "peak_wset") else None
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(res), encoding="utf-8")
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=12,
                    help="worker processes (default 12, user-requested); 0 = auto: every logical CPU, reduced only if "
                         "available RAM cannot hold that many workers")
    ap.add_argument("--mb-per-worker", type=int, default=120,
                    help="RAM budget per worker for the auto rule (measured peak working set ~152 MB for RelayDN)")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    args = ap.parse_args(argv)
    # one BLAS thread per worker: parallelism comes from processes, and results do not depend on worker count
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    if args.workers <= 0:
        import psutil
        ncpu = os.cpu_count() or 1
        avail_mb = psutil.virtual_memory().available / 2**20
        args.workers = max(1, min(ncpu, int(avail_mb // args.mb_per_worker)))
        print(f"[E7A] auto workers={args.workers} (logical CPUs={ncpu}, available RAM={avail_mb:.0f} MB, "
              f"budget {args.mb_per_worker} MB/worker)", flush=True)
    out = args.out_dir
    pre = json.loads((out / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    for nm, h in pre["graph_cache_sha256"].items():
        assert s5._sha256_file(DEFAULT_CACHE_DIR / f"{nm}.npz") == h, f"graph cache {nm} changed since preregistration"
    assert s5._sha256_file(STAGE5_DIR / "e5_stage5_sequences.npz") == pre["dataset_sha256"], "dataset changed"
    i_hidden = int(pre["arms"]["I_DenseRec_ParamMatched"]["n_hidden"])
    # longest jobs first (large connectome graphs) so the pool ends with short jobs and keeps every core busy
    jobs = sorted(((a, s) for s in args.seeds for a in args.arms), key=lambda j: ARMS[j[0]]["kind"] != "malecns")
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_job, a, s, str(out), i_hidden): (a, s) for a, s in jobs}
        for f in as_completed(futs):
            a, s = futs[f]
            r = f.result()
            print(f"[E7A] {a} s{s}: eval={r['cond']['eval_all/intact']['goal_rate']:.3f} "
                  f"emd_mean={r['cond']['eval_all/emd_mean']['goal_rate']:.3f} unf={r['cond']['unfiltered/intact']['goal_rate']:.3f} "
                  f"best_ep={r['best_epoch']} train={r['train_seconds']}s", flush=True)
    print(f"[E7A] all jobs done in {perf_counter() - t0:.0f}s ({datetime.now().isoformat(timespec='seconds')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
