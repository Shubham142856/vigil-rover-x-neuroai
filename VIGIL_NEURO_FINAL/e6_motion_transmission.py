#!/usr/bin/env python3
"""E.6 Steps 1-2: score audit and motion-signal transmission on frozen Stage 5 checkpoints.

Step 1 (audit)
  * Re-derive every archived Stage 5 decision with a batched replay and check it against
    `arm_results/*.json` (choices and goals must match exactly).
  * Trace one matched go/wait pair from observation history through the decision score
    to the archived counterfactual outcome record in the frozen benchmark JSON.
  * Recompute contrast intervals with a family-stratified pair-cluster bootstrap
    (seeds fixed, and seeds resampled), plus a pair-level sign-flip permutation test.
  * Report which observation channel groups and candidate features differ inside a pair.

Step 2 (transmission)
  * Replay identical histories through frozen checkpoints with single-step (pulse) and
    all-step (sustained) perturbations, then restore and verify the baseline bit-for-bit.
  * Node-drive perturbations: zero or A<->B swap the observation-driven input into
    T4/T5, LC4/LPLC2 (positive control) and the heading/belief sensory nodes.
  * Input-channel perturbations: A<->B swap of EMD motion channels, tracker channels,
    and the remaining non-motion channels; separate swap of the candidate features.
  * Measures: go-minus-wait score at each recurrent step, transfer fraction of the
    within-pair decision gap, decision flips, and hidden-state propagation to readout.

CPU only. No training. Reads `runs/e5-stage5-full-v1` and the frozen E5 benchmark.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e5_stage5_experiment as s5  # noqa: E402
from e4_bio_crossing_features import (  # noqa: E402
    HISTORY_CAPTURES,
    M_DIM,
    O_STATIC_DIM,
    SHARED_DIM,
    SLOT_DIM,
    SLOT_MOTION_DIM,
    STATE_DIM,
    apply_mode_state_mask,
)

DEFAULT_STAGE5_DIR = ROOT / "runs" / "e5-stage5-full-v1"
DEFAULT_OUT_DIR = ROOT / "runs" / "e6-motion-transmission-v1"
FAM_NAMES = ("patrol_reversal_rail", "pedestrian_cart_corridor", "two_actor_scissors")
SEEDS = s5.DEFAULT_SEEDS
ARMS_ALL = (
    "MLP_V2_Matched",
    "MaleCNS_V2_Full",
    "MaleCNS_V2_FrozenGains",
    "MaleCNS_V2_Rewired",
    "MaleCNS_V2_T4T5_Ablated",
)
TRANSMISSION_ARMS = ("MaleCNS_V2_Full", "MaleCNS_V2_Rewired", "MLP_V2_Matched", "MaleCNS_V2_T4T5_Ablated")

# --------------------------------------------------------------------------------------
# Observation channel layout (171 = 7 static + 40 polar memory + 6 heading + 6x17 history + 16 tracker)
# --------------------------------------------------------------------------------------


def channel_groups(state_dim: int = 171) -> Dict[str, np.ndarray]:
    idx = np.arange(state_dim)
    g: Dict[str, np.ndarray] = {}
    g["static_looming"] = idx[0:O_STATIC_DIM]
    g["polar_memory"] = idx[O_STATIC_DIM : O_STATIC_DIM + M_DIM]
    g["heading"] = idx[O_STATIC_DIM + M_DIM : SHARED_DIM]
    emd, meta = [], []
    for slot in range(HISTORY_CAPTURES):
        s0 = SHARED_DIM + slot * SLOT_DIM
        emd.extend(range(s0, s0 + SLOT_MOTION_DIM))
        meta.extend(range(s0 + SLOT_MOTION_DIM, s0 + SLOT_DIM))
    g["emd_motion"] = np.asarray(emd)
    g["slot_meta"] = np.asarray(meta)
    g["tracker"] = idx[STATE_DIM:state_dim]
    g["tracker_signed_vel"] = STATE_DIM + np.asarray([3, 4, 10, 11])
    motion = np.union1d(g["emd_motion"], g["tracker"])
    g["all_motion"] = motion
    g["non_motion"] = np.setdiff1d(idx, motion)
    return g


# --------------------------------------------------------------------------------------
# Checkpoint loading and batched replay
# --------------------------------------------------------------------------------------


def load_checkpoint(arm: str, seed: int, stage5_dir: Path) -> Tuple[object, dict, dict]:
    ckpt = stage5_dir / "ckpts" / f"{arm}__s{seed}" / "weights_v2.npz"
    net, extra = s5._make_v2_model(arm, seed=seed)
    with np.load(ckpt, allow_pickle=False) as d:
        norm = {k: d[k].astype(np.float32) for k in ("s_mean", "s_std", "c_mean", "c_std")}
        for k in list(net.params):
            net.params[k] = np.array(d[k], dtype=np.float32)
    return net, norm, extra


def normalize(o_raw: np.ndarray, c_raw: np.ndarray, norm: dict, dir_ablate: bool) -> Tuple[np.ndarray, np.ndarray]:
    o_w = s5.ablate_sequence_inputs(o_raw) if dir_ablate else o_raw
    o_n = ((o_w - norm["s_mean"][None, None, :]) / norm["s_std"][None, None, :]).astype(np.float32)
    c_n = ((c_raw - norm["c_mean"][None, None, :]) / norm["c_std"][None, None, :]).astype(np.float32)
    return o_n, c_n


def _decode_scores(params: dict, n_h: int, z: np.ndarray, c_n: np.ndarray) -> np.ndarray:
    """Batched decode_candidates + _score_decision. z [B, L], c_n [B, K, C] -> J [B, K] (float64)."""
    e = np.tanh(c_n @ params["w_a"] + params["b_a"])  # [B,K,L]
    zr = z[:, None, :]
    pz = zr @ params["p_bil"]
    qe = e @ params["q_bil"]
    u = np.tanh(zr @ params["w_hz"] + e @ params["w_ae"] + (pz * qe) @ params["u_bil"])
    raw = u @ params["w_out"] + params["b_out"]
    if "d_cand_opt" in params:
        raw = raw + c_n @ params["d_cand_opt"]
    q = np.clip(s5._sigmoid_np(raw[..., :n_h]), 1e-5, 1.0 - 1e-5).astype(np.float32)
    r_cum = 1.0 - np.cumprod(1.0 - q, axis=-1)
    return raw[..., n_h + 1].astype(np.float64) + 0.5 * raw[..., n_h + 2].astype(np.float64) - 1.5 * r_cum[..., -1].astype(np.float64)


class BatchedReplay:
    """Batched, hookable re-implementation of step_observation/decode_candidates for one frozen model.

    drive_hook(t, drive[B, n_sens]) -> drive   : edit observation-driven sensory drive at step t
    Returns per-step go-minus-wait scores and (optionally) the full hidden trajectory.
    """

    def __init__(self, net: object):
        self.net = net
        self.is_malecns = hasattr(net, "sensory_idx_cpu")
        p = net.params
        self.params = p
        self.n_h = int(net.n_horizons)
        if self.is_malecns:
            self.W = net._make_csr(net._effective_edge_data()[0])
            self.b_eff = np.asarray(p["b_in"] * net.m_sens_dev, dtype=np.float32)
            self.sens = net.sensory_idx_cpu
            self.read = net.readout_idx_cpu

    def run(
        self,
        o_n: np.ndarray,
        c_n: np.ndarray,
        drive_hook: Optional[Callable[[int, np.ndarray], np.ndarray]] = None,
        keep_h: bool = False,
    ) -> dict:
        B, T, _ = o_n.shape
        p = self.params
        a = float(self.net.alpha)
        J = np.zeros((B, T, c_n.shape[1]), dtype=np.float64)
        hs = []
        if self.is_malecns:
            n = int(self.net.n_nodes)
            h = np.zeros((n, B), dtype=np.float32)
            for t in range(T):
                drive = o_n[:, t, :] @ self.b_eff
                if drive_hook is not None:
                    drive = drive_hook(t, drive)
                drive = drive + p["h_bias"][None, :]
                ext = np.zeros((n, B), dtype=np.float32)
                ext[self.sens, :] += drive.T
                z = np.tanh(self.W @ h + ext)
                h = ((1.0 - a) * h + a * z).astype(np.float32)
                zl = np.tanh(h[self.read, :].T @ p["w_z"])
                J[:, t, :] = _decode_scores(p, self.n_h, zl, c_n)
                if keep_h:
                    hs.append(h.T.copy())
        else:
            H = int(self.net.n_nodes)
            h = np.zeros((B, H), dtype=np.float32)
            for t in range(T):
                drive = o_n[:, t, :] @ p["b_in"]
                if drive_hook is not None:
                    drive = drive_hook(t, drive)
                z = np.tanh(h @ p["w_hh"] + drive + p["h_bias"][None, :])
                h = ((1.0 - a) * h + a * z).astype(np.float32)
                zl = np.tanh(h @ p["w_z"])
                J[:, t, :] = _decode_scores(p, self.n_h, zl, c_n)
                if keep_h:
                    hs.append(h.copy())
        out = {"J": J, "delta": J[:, :, 0] - J[:, :, 1], "choice": np.argmax(J[:, -1, :], axis=1).astype(np.int32)}
        if keep_h:
            out["h"] = np.stack(hs, axis=1)  # [B, T, n]
        return out


def sequential_reference(net: object, o_n: np.ndarray, c_n: np.ndarray) -> np.ndarray:
    """The original Stage 5 evaluation path (one history at a time)."""
    out = np.zeros((len(o_n), c_n.shape[1]), dtype=np.float64)
    for i in range(len(o_n)):
        net.reset_online_state()
        z = None
        for t in range(o_n.shape[1]):
            z = net.step_observation(o_n[i, t])
        out[i] = s5._score_decision(net.decode_candidates(z, c_n[i]))
    return out


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def iid_bootstrap(diff: np.ndarray, n_boot: int, seed: int) -> List[float]:
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, dtype=np.float64).ravel()
    b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def cluster_bootstrap(
    diff_sh: np.ndarray,  # [S, N_h] per-seed, per-history differences
    pair_ids: np.ndarray,
    fam_ids: np.ndarray,
    n_boot: int,
    seed: int,
    resample_seeds: bool,
) -> List[float]:
    """Family-stratified bootstrap over pairs (both histories kept together, all seeds kept together)."""
    rng = np.random.default_rng(seed)
    S = diff_sh.shape[0]
    pids = np.unique(pair_ids)
    pair_rows = {int(p): np.flatnonzero(pair_ids == p) for p in pids}
    fam_of = {int(p): int(fam_ids[pair_rows[int(p)][0]]) for p in pids}
    strata = [np.array([p for p in pids if fam_of[int(p)] == f]) for f in sorted(set(fam_of.values()))]
    stats = np.zeros(n_boot)
    for b in range(n_boot):
        rows = np.concatenate([np.concatenate([pair_rows[int(p)] for p in rng.choice(st, size=len(st), replace=True)]) for st in strata])
        s_idx = rng.integers(0, S, size=S) if resample_seeds else np.arange(S)
        stats[b] = diff_sh[np.ix_(s_idx, rows)].mean()
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def pair_signflip_test(diff_sh: np.ndarray, pair_ids: np.ndarray, n_perm: int, seed: int) -> float:
    """Two-sided sign-flip permutation p-value on pair-level mean differences."""
    rng = np.random.default_rng(seed)
    pids = np.unique(pair_ids)
    d_p = np.array([diff_sh[:, pair_ids == p].mean() for p in pids])
    obs = abs(d_p.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d_p)))
    null = np.abs((flips * d_p[None, :]).mean(axis=1))
    return float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))


# --------------------------------------------------------------------------------------
# Step 1: audit
# --------------------------------------------------------------------------------------


def partner_index(pair_ids: np.ndarray) -> np.ndarray:
    part = np.zeros(len(pair_ids), dtype=np.int64)
    for p in np.unique(pair_ids):
        ix = np.flatnonzero(pair_ids == p)
        assert len(ix) == 2, f"pair {p} has {len(ix)} histories"
        part[ix[0]], part[ix[1]] = ix[1], ix[0]
    return part


def run_audit(arr: dict, stage5_dir: Path, bench_dir: Path, models: dict, n_boot: int) -> dict:
    audit: dict = {}
    dp = json.loads((bench_dir / "decisive_pairs.json").read_text(encoding="utf-8"))
    up = json.loads((bench_dir / "unfiltered_panel.json").read_text(encoding="utf-8"))
    split_pairs = {"eval_all": dp["eval_all_observable"], "unfiltered": up["pairs"]}

    # 1a. The scored outcome table in the npz must equal the archived benchmark outcome records.
    prov = {}
    for split, pairs in split_pairs.items():
        rows = []
        for p in pairs:
            for hk in ("A", "B"):
                rows.append([float(bool(p["outcomes"][f"{hk}_go"]["goal"])), float(bool(p["outcomes"][f"{hk}_wait"]["goal"]))])
        rows = np.asarray(rows)
        prov[split] = {
            "n_histories": int(len(rows)),
            "goal_pair_matches_benchmark_json": bool(np.array_equal(rows, arr[f"{split}_goal_pair"])),
            "histories_where_actions_differ": int(np.sum(rows[:, 0] != rows[:, 1])),
            "histories_both_succeed": int(np.sum((rows[:, 0] == 1) & (rows[:, 1] == 1))),
            "histories_both_fail": int(np.sum((rows[:, 0] == 0) & (rows[:, 1] == 0))),
        }
        if split == "unfiltered":
            prov[split]["decisive_pairs"] = int(sum(1 for p in pairs if p.get("observable_decisive")))
            prov[split]["n_pairs"] = len(pairs)
    audit["outcome_provenance"] = prov

    # 1b. Re-derive every Stage 5 decision with the batched replay; compare to archived arm_results.
    rederive = {}
    per_arm_goals: Dict[str, Dict[str, np.ndarray]] = {}
    for arm in ARMS_ALL:
        for split in ("eval_all", "unfiltered"):
            g_rows, mism_c, mism_g = [], 0, 0
            for seed in SEEDS:
                rep, norm, dir_ab = models[(arm, seed)]
                o_n, c_n = normalize(arr[f"{split}_o_seq"], arr[f"{split}_c_pair"], norm, dir_ab)
                ch = rep.run(o_n, c_n)["choice"]
                goals = arr[f"{split}_goal_pair"][np.arange(len(ch)), ch]
                ref = json.loads((stage5_dir / "arm_results" / f"{arm}__s{seed}.json").read_text(encoding="utf-8"))[split]
                mism_c += int(np.sum(ch != np.asarray(ref["per_history_choices"])))
                mism_g += int(np.sum(goals != np.asarray(ref["per_history_goals"])))
                g_rows.append(goals)
            per_arm_goals.setdefault(arm, {})[split] = np.stack(g_rows, axis=0)
            rederive[f"{arm}/{split}"] = {"choice_mismatches": mism_c, "goal_mismatches": mism_g,
                                          "goals": int(per_arm_goals[arm][split].sum()), "n": int(per_arm_goals[arm][split].size)}
    audit["rederived_vs_archived"] = rederive

    # 1c. Intervals: naive iid (as reported) vs pair-cluster bootstrap.
    contrasts = {}
    for split in ("eval_all", "unfiltered"):
        pid = arr[f"{split}_pair_idx"]
        fam = arr[f"{split}_fam_id"]
        gp = arr[f"{split}_goal_pair"]
        const = {"Always_Go": np.tile(gp[:, 0], (len(SEEDS), 1)), "Always_Wait": np.tile(gp[:, 1], (len(SEEDS), 1))}
        others = {k: per_arm_goals[k][split] for k in ARMS_ALL if k != "MaleCNS_V2_Full"}
        others.update(const)
        a = per_arm_goals["MaleCNS_V2_Full"][split]
        for name, b in others.items():
            d = (a - b).astype(np.float64)
            per_seed = [round(float(x), 4) for x in d.mean(axis=1)]
            pair_level = np.array([d[:, pid == p].mean() for p in np.unique(pid)])
            contrasts[f"{split}: Full - {name}"] = {
                "mean_diff": round(float(d.mean()), 4),
                "per_seed_mean_diff": per_seed,
                "ci95_iid_204_rows (as reported)": [round(x, 4) for x in iid_bootstrap(d, n_boot, 71203)],
                "ci95_pair_cluster_seeds_fixed": [round(x, 4) for x in cluster_bootstrap(d, pid, fam, n_boot, 71203, False)],
                "ci95_pair_cluster_seeds_resampled": [round(x, 4) for x in cluster_bootstrap(d, pid, fam, n_boot, 71203, True)],
                "pair_signflip_p": round(pair_signflip_test(d, pid, 20000, 71203), 5),
                "n_pairs": int(len(pair_level)),
                "pairs_better_worse_tied": [int(np.sum(pair_level > 1e-9)), int(np.sum(pair_level < -1e-9)), int(np.sum(np.abs(pair_level) <= 1e-9))],
                "by_family_mean_diff": {FAM_NAMES[f]: round(float(d[:, fam == f].mean()), 4) for f in np.unique(fam)},
            }
    audit["contrasts"] = contrasts

    # 1d. Independent evidence budget for eval_all.
    pid = arr["eval_all_pair_idx"]
    fam = arr["eval_all_fam_id"]
    audit["evidence_budget_eval_all"] = {
        "scored_decisions": int(len(SEEDS) * len(pid)),
        "histories": int(len(pid)),
        "pairs": int(len(np.unique(pid))),
        "world_seeds": int(len(np.unique(arr["eval_all_seed"]))),
        "training_seeds": len(SEEDS),
        "pairs_by_family": {FAM_NAMES[f]: int(len(np.unique(pid[fam == f]))) for f in np.unique(fam)},
        "go_correct_history_label_by_family": {
            fn: sorted({p["go_only_history"] for p in dp["eval_all_observable"] if p["family"] == fn}) for fn in FAM_NAMES
        },
    }

    # 1e. What differs inside a pair: observation channel groups and candidate features.
    cg = channel_groups(arr["eval_all_o_seq"].shape[2])
    diffs = {}
    for split in ("dev_all", "eval_all"):
        o = arr[f"{split}_o_seq"]
        c = arr[f"{split}_c_pair"]
        part = partner_index(arr[f"{split}_pair_idx"])
        first = np.array([i < part[i] for i in range(len(part))])
        s_std = np.maximum(o.reshape(-1, o.shape[2]).std(axis=0), 1e-3)
        res = {}
        for gname in ("static_looming", "polar_memory", "heading", "emd_motion", "slot_meta", "tracker", "tracker_signed_vel"):
            gi = cg[gname]
            dz = np.abs(o[first][:, :, gi] - o[part[first]][:, :, gi]) / s_std[gi]
            res[gname] = {
                "final_frame_mean_abs_z": round(float(dz[:, -1].mean()), 4),
                "pairs_differing_final_frame(>0.05z)": int(np.sum(dz[:, -1].max(axis=1) > 0.05)),
                "first_frame_mean_abs_z": round(float(dz[:, 0].mean()), 4),
            }
        dc = np.abs(c[first] - c[part[first]])
        res["candidate_features_c_pair"] = {
            "pairs_differing(>1e-3)": int(np.sum(dc.reshape(len(dc), -1).max(axis=1) > 1e-3)),
            "mean_abs_diff_per_feature": [round(float(x), 4) for x in dc.mean(axis=(0, 1))],
        }
        res["n_pairs"] = int(first.sum())
        diffs[split] = res
    audit["within_pair_differences"] = diffs

    # 1f. Matched-pair trace through the decision (first eval pair).
    p0 = dp["eval_all_observable"][0]
    rows = np.flatnonzero(arr["eval_all_pair_idx"] == int(p0["pair_idx"]))
    trace = {"pair_idx": int(p0["pair_idx"]), "family": p0["family"], "world_seed": int(p0["seed"]),
             "go_only_history": p0["go_only_history"], "wait_only_history": p0["wait_only_history"],
             "endpoint_sha256": p0["endpoint_sha256"], "endpoint_identical": p0["endpoint_identical"], "histories": {}}
    for r, hk in zip(rows, ("A", "B")):
        vis = p0["outcomes"][f"{hk}_go"]["actor_visibility"]["actor_0"]
        h = {
            "actor0_world_y_over_captures": [v["world_xy"][1] for v in vis],
            "actor0_visible_over_captures": [bool(v["visible"]) for v in vis],
            "o_seq_emd_motion_l1_per_step": [round(float(x), 3) for x in np.abs(arr["eval_all_o_seq"][r][:, cg["emd_motion"]]).sum(axis=1)],
            "c_pair_go": [round(float(x), 4) for x in arr["eval_all_c_pair"][r, 0]],
            "c_pair_wait": [round(float(x), 4) for x in arr["eval_all_c_pair"][r, 1]],
            "archived_outcomes": {
                a: {k: p0["outcomes"][f"{hk}_{a}"][k] for k in ("wait", "goal", "failure_reason", "first_contact", "ticks", "final_dist_m")}
                for a in ("go", "wait")
            },
            "models": {},
        }
        for arm in ("MaleCNS_V2_Full", "MLP_V2_Matched", "MaleCNS_V2_Rewired"):
            rep, norm, dir_ab = models[(arm, SEEDS[0])]
            o_n, c_n = normalize(arr["eval_all_o_seq"][[r]], arr["eval_all_c_pair"][[r]], norm, dir_ab)
            out = rep.run(o_n, c_n)
            ch = int(out["choice"][0])
            h["models"][f"{arm}__s{SEEDS[0]}"] = {
                "J_go_final": round(float(out["J"][0, -1, 0]), 4),
                "J_wait_final": round(float(out["J"][0, -1, 1]), 4),
                "go_minus_wait_per_step": [round(float(x), 4) for x in out["delta"][0]],
                "chosen": ("go_now", "wait_then")[ch],
                "scored_goal": int(arr["eval_all_goal_pair"][r, ch]),
                "scored_from": f"outcomes['{hk}_{('go', 'wait')[ch]}']['goal']",
            }
        trace["histories"][hk] = h
    audit["matched_pair_trace"] = trace
    return audit


# --------------------------------------------------------------------------------------
# Step 2: transmission
# --------------------------------------------------------------------------------------


def node_group_columns(extra: dict) -> Dict[str, np.ndarray]:
    """Boolean masks over sensory columns for each perturbation target."""
    sub = extra["sub"]
    g = sub["groups"]
    sens = sub["sensory_idx"]
    t4 = g["t4t5_directional_motion"][sens]
    lc = g["lc4_lplc2_looming"][sens]
    cx = g["central_complex_heading"][sens]
    dyn = g["dynamic_predictive_belief"][sens]
    return {
        "T4T5": t4,
        "LC4_LPLC2": lc,
        "heading_belief_shared": cx & dyn,
        "heading_only": cx & ~dyn,
        "belief_only": dyn & ~cx,
    }


def readout_hop_profile(extra: dict, rewired_seed: Optional[int], max_hops: int = 10) -> Dict[str, List[int]]:
    """Cumulative number of readout nodes reachable from each sensory group within h synaptic hops.

    Readout nodes receive no direct input, so an observation at capture k can influence the
    final (k=T-1) decision only through paths of at most (T-1-k) hops.
    """
    sub = extra["sub"]
    g = sub["groups"]
    n = int(sub["n_nodes"])
    indptr, idx, _, sgn = s5.apply_circuit_ablation(
        g, sub["indptr"], sub["indices"], sub["edge_signs"], sub["syn_counts"], rewired_seed=rewired_seed
    )
    post = np.repeat(np.arange(n), np.diff(indptr))
    live = sgn != 0
    read = np.zeros(n, bool)
    read[sub["readout_idx"]] = True
    prof: Dict[str, List[int]] = {}
    for gname in ("t4t5_directional_motion", "lc4_lplc2_looming", "central_complex_heading"):
        dist = np.full(n, -1)
        dist[g[gname]] = 0
        frontier = g[gname].copy()
        cum = []
        for d in range(1, max_hops + 1):
            nxt = np.zeros(n, bool)
            nxt[post[frontier[idx] & live]] = True
            nxt &= dist < 0
            dist[nxt] = d
            frontier = nxt
            cum.append(int(np.sum((dist >= 0) & read)))
        prof[gname] = cum
    prof["n_readout"] = [int(read.sum())]
    return prof


def _transfer(delta_pert: np.ndarray, delta_base: np.ndarray, delta_partner: np.ndarray) -> Tuple[float, np.ndarray]:
    gap = delta_partner - delta_base
    ok = np.abs(gap) > 1e-6
    frac = np.full(len(gap), np.nan)
    frac[ok] = (delta_pert[ok] - delta_base[ok]) / gap[ok]
    return float(np.nanmedian(frac)) if np.any(ok) else float("nan"), frac


def run_transmission(arr: dict, models: dict, extras: dict, split: str = "eval_all") -> dict:
    o_raw = arr[f"{split}_o_seq"]
    c_raw = arr[f"{split}_c_pair"]
    gp = arr[f"{split}_goal_pair"]
    part = partner_index(arr[f"{split}_pair_idx"])
    B, T, D = o_raw.shape
    cg = channel_groups(D)
    out: dict = {"split": split, "n_histories": int(B), "steps": int(T), "checkpoints": {}}
    ex_full, ex_rew = extras[("MaleCNS_V2_Full", SEEDS[0])], extras[("MaleCNS_V2_Rewired", SEEDS[0])]
    out["readout_hop_profile"] = {
        "intact": readout_hop_profile(ex_full, None),
        "rewired": readout_hop_profile(ex_rew, ex_rew.get("rewired_seed")),
    }

    for arm in TRANSMISSION_ARMS:
        for seed in SEEDS:
            rep, norm, dir_ab = models[(arm, seed)]
            o_n, c_n = normalize(o_raw, c_raw, norm, dir_ab)
            o_np, c_np = o_n[part], c_n[part]
            base = rep.run(o_n, c_n, keep_h=rep.is_malecns)
            partner = rep.run(o_np, c_np)
            d_base, d_part = base["delta"], partner["delta"]
            scale = float(np.mean(np.abs(d_base[:, -1])))
            gap_final = np.abs(d_part[:, -1] - d_base[:, -1])
            res: dict = {
                "baseline_goal_rate": round(float(gp[np.arange(B), base["choice"]].mean()), 4),
                "mean_abs_go_minus_wait_final": round(scale, 4),
                "mean_abs_within_pair_gap_final": round(float(gap_final.mean()), 4),
                "go_minus_wait_mean_abs_by_step": [round(float(x), 4) for x in np.abs(d_base).mean(axis=0)],
                "perturbations": {},
            }

            def record(name: str, pert: dict, k: Optional[int]) -> dict:
                dp_ = pert["delta"]
                eff = np.abs(dp_ - d_base)  # [B,T]
                med_tf, _ = _transfer(dp_[:, -1], d_base[:, -1], d_part[:, -1])
                r = {
                    "effect_mean_abs_by_step": [round(float(x), 5) for x in eff.mean(axis=0)],
                    "final_effect_rel_to_decision_scale": round(float(eff[:, -1].mean() / max(scale, 1e-9)), 4),
                    "final_effect_rel_to_pair_gap": round(float(eff[:, -1].mean() / max(gap_final.mean(), 1e-9)), 4),
                    "decision_flips": int(np.sum(pert["choice"] != base["choice"])),
                    "goal_rate": round(float(gp[np.arange(B), pert["choice"]].mean()), 4),
                }
                if name.startswith("swap"):
                    r["median_transfer_fraction_of_pair_gap"] = round(med_tf, 4)
                    r["choices_matching_partner"] = int(np.sum(pert["choice"] == partner["choice"]))
                if k is not None:
                    post = eff[:, k:].mean(axis=0)
                    peak = int(np.argmax(post))
                    r["pulse_step"] = int(k)
                    r["peak_lag_steps"] = peak
                    r["persistence_final_over_peak"] = round(float(post[-1] / max(post[peak], 1e-12)), 4)
                if rep.is_malecns and "h" in pert:
                    dh = pert["h"] - base["h"]  # [B,T,n]
                    read = rep.read
                    r["readout_dh_rms_by_step"] = [round(float(x), 6) for x in np.sqrt((dh[:, :, read] ** 2).mean(axis=(0, 2)))]
                return r

            # --- input-channel swaps (A<->B) and ablations, sustained and pulsed ---
            def chan_swap(idx: np.ndarray, steps: Sequence[int]) -> np.ndarray:
                o2 = o_n.copy()
                for t in steps:
                    o2[:, t, idx] = o_np[:, t, idx]
                return o2

            sustained = list(range(T))
            in_specs = {
                "swap_emd_motion": cg["emd_motion"],
                "swap_tracker": cg["tracker"],
                "swap_all_motion": cg["all_motion"],
                "swap_non_motion": cg["non_motion"],
                "swap_all_observations": np.arange(D),
            }
            for name, idx in in_specs.items():
                pert = rep.run(chan_swap(idx, sustained), c_n, keep_h=rep.is_malecns)
                res["perturbations"][f"{name}/sustained"] = record(name, pert, None)
                if name in ("swap_emd_motion", "swap_all_motion"):
                    for k in range(T):
                        pk = rep.run(chan_swap(idx, [k]), c_n)
                        res["perturbations"][f"{name}/pulse_t{k}"] = record(name, pk, k)
            pert = rep.run(o_n, c_np, keep_h=rep.is_malecns)
            res["perturbations"]["swap_candidate_features/c_pair"] = record("swap_c", pert, None)

            # Matched T4/T5 input ablation as trained in the T4T5_Ablated arm (raw-space, then normalized)
            if not dir_ab:
                o_ab, _ = normalize(o_raw, c_raw, norm, True)
                pert = rep.run(o_ab, c_n, keep_h=rep.is_malecns)
                res["perturbations"]["ablate_dir_and_track_vel/sustained"] = record("ablate", pert, None)

            # --- node-drive perturbations (MaleCNS only) ---
            if rep.is_malecns:
                cols_by = node_group_columns(extras[(arm, seed)])
                drive_part = o_np @ rep.b_eff  # [B,T,n_sens] partner's observation drive
                res["node_group_sensory_counts"] = {k: int(v.sum()) for k, v in cols_by.items()}
                for gname, cols in cols_by.items():
                    if not np.any(cols):
                        continue
                    for mode in ("zero", "swap"):
                        def mk(steps: Sequence[int], cols=cols, mode=mode):
                            st = set(steps)

                            def hook(t: int, drive: np.ndarray) -> np.ndarray:
                                if t in st:
                                    drive = drive.copy()
                                    drive[:, cols] = 0.0 if mode == "zero" else drive_part[:, t][:, cols]
                                return drive
                            return hook
                        nm = f"{mode}_{gname}" if mode == "zero" else f"swap_{gname}_drive"
                        pert = rep.run(o_n, c_n, drive_hook=mk(sustained), keep_h=True)
                        res["perturbations"][f"{nm}/sustained"] = record(nm, pert, None)
                        if gname in ("T4T5", "LC4_LPLC2"):
                            for k in range(T):
                                pk = rep.run(o_n, c_n, drive_hook=mk([k]), keep_h=True)
                                res["perturbations"][f"{nm}/pulse_t{k}"] = record(nm, pk, k)

                # Linear readout sensitivity: how strongly each group's drive maps to readout state
                # (fraction of baseline readout variance across histories explained by group drive alone)
            # Restoration: baseline must be bit-identical after all perturbations
            again = rep.run(o_n, c_n)
            res["restoration_max_abs_diff"] = float(np.max(np.abs(again["J"] - base["J"])))
            out["checkpoints"][f"{arm}__s{seed}"] = res
            print(f"[E6 transmission] {arm}__s{seed} done", flush=True)
    return out


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


def _fmt_ci(ci: Sequence[float]) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def aggregate_transmission(tr: dict) -> dict:
    """Mean over seeds per arm for the headline perturbations."""
    agg: dict = {}
    for key, res in tr["checkpoints"].items():
        arm = key.split("__")[0]
        a = agg.setdefault(arm, {})
        for pname, r in res["perturbations"].items():
            if "/pulse_t" in pname:
                continue
            e = a.setdefault(pname, {"tf": [], "flips": [], "rel_gap": [], "match_partner": []})
            if "median_transfer_fraction_of_pair_gap" in r:
                e["tf"].append(r["median_transfer_fraction_of_pair_gap"])
                e["match_partner"].append(r["choices_matching_partner"])
            e["flips"].append(r["decision_flips"])
            e["rel_gap"].append(r["final_effect_rel_to_pair_gap"])
    return agg


def pulse_profile(tr: dict, arm: str, pname: str) -> List[float]:
    """Mean over seeds of final-step effect for a pulse at each step k (relative to pair gap)."""
    vals = []
    T = tr["steps"]
    for k in range(T):
        xs = [res["perturbations"][f"{pname}/pulse_t{k}"]["final_effect_rel_to_pair_gap"]
              for key, res in tr["checkpoints"].items() if key.startswith(arm + "__") and f"{pname}/pulse_t{k}" in res["perturbations"]]
        vals.append(float(np.mean(xs)) if xs else float("nan"))
    return vals


def write_report(out_dir: Path, audit: dict, tr: dict, meta: dict) -> None:
    L: List[str] = []
    L.append("# E.6 Steps 1-2: Score Audit and Motion-Signal Transmission (frozen Stage 5 checkpoints)\n")
    L.append(f"**Run:** `{s5._rel_display(out_dir)}` · **Source:** `{meta['stage5_dir']}` · **Created:** {meta['created_at']} · CPU replay, no training\n")

    L.append("## Step 1: score audit\n")
    L.append("### 1.1 How a decision is scored\n")
    L.append("- Every Stage 5 model score is an **archived counterfactual lookup**. The model replays a 9-capture warmup history (`o_seq`), scores two fixed candidates (`go_now` = forward immediately, `wait_then` = 45-tick brake then forward) using `c_pair`, and takes the argmax. The scored outcome is `outcomes['<A|B>_<go|wait>']['goal']` from the frozen benchmark: one PyBullet rollout per (history, action), recorded when the benchmark was built. No model ever drives the robot in Stage 5.")
    L.append("- `Planner_Only` is different: a **live closed-loop** `BioCrossingPlanner` rollout in PyBullet that picks an action each tick from the full action set. Its 19.1% is a different protocol and does not sit on the same scale as the model rows.")
    prov = audit["outcome_provenance"]
    L.append(f"- The npz `goal_pair` table matches the benchmark JSON outcome records: eval_all `{prov['eval_all']['goal_pair_matches_benchmark_json']}`, unfiltered `{prov['unfiltered']['goal_pair_matches_benchmark_json']}`.")
    u = prov["unfiltered"]
    L.append(f"- Unfiltered panel: only **{u['decisive_pairs']}/{u['n_pairs']}** pairs are decisive. In {u['histories_both_succeed']} of {u['n_histories']} histories both actions succeed and in {u['histories_both_fail']} both fail, so only **{u['histories_where_actions_differ']}** histories can separate any two policies. This explains why every model lands near always-go there; the panel has almost no resolving power.\n")

    rd = audit["rederived_vs_archived"]
    bad = {k: v for k, v in rd.items() if v["choice_mismatches"] or v["goal_mismatches"]}
    L.append("### 1.2 Re-derivation of archived decisions\n")
    L.append(f"Batched replay of all {len(ARMS_ALL)} arms × {len(SEEDS)} seeds on eval_all and unfiltered: **{'all choices and goals match `arm_results` exactly' if not bad else 'MISMATCHES: ' + json.dumps(bad)}**.\n")

    tr0 = audit["matched_pair_trace"]
    L.append(f"### 1.3 One matched pair, end to end (eval pair {tr0['pair_idx']}, `{tr0['family']}`)\n")
    L.append(f"Endpoint RGB identical: `{tr0['endpoint_identical']}` (sha `{tr0['endpoint_sha256'][:16]}…`). Go-correct history: **{tr0['go_only_history']}**; wait-correct: **{tr0['wait_only_history']}**.\n")
    L.append("| History | Actor-0 y over captures (m) | Archived go | Archived wait | Model | J_go | J_wait | Chosen | Scored |")
    L.append("|---|---|---|---|---|---:|---:|---|---:|")
    for hk, h in tr0["histories"].items():
        ys = h["actor0_world_y_over_captures"]
        og, ow = h["archived_outcomes"]["go"], h["archived_outcomes"]["wait"]
        for mname, m in h["models"].items():
            L.append(f"| {hk} | {ys[0]:.3f} → {ys[-1]:.3f} | goal={og['goal']} ({og['failure_reason']}, t={og['ticks']}) | goal={ow['goal']} ({ow['failure_reason']}, t={ow['ticks']}) | `{mname}` | {m['J_go_final']:+.3f} | {m['J_wait_final']:+.3f} | {m['chosen']} | {m['scored_goal']} |")
    L.append("")

    eb = audit["evidence_budget_eval_all"]
    L.append("### 1.4 Independent evidence and recomputed intervals\n")
    L.append(f"eval_all: **{eb['scored_decisions']}** scored decisions = {eb['histories']} histories × {eb['training_seeds']} training seeds, from **{eb['pairs']} pairs** ({eb['world_seeds']} world seeds); pairs by family {eb['pairs_by_family']}. The correct action is fixed by history label within each family: {eb['go_correct_history_label_by_family']}.\n")
    L.append("Intervals below: the reported iid bootstrap over 204 rows; a family-stratified bootstrap over pairs with seeds fixed; the same with seeds also resampled; and a pair-level sign-flip permutation p-value.\n")
    L.append("| Contrast | Mean diff | Per-seed | 95% CI iid (reported) | 95% CI pair-cluster | 95% CI pair+seed | Pairs better/worse/tied | Sign-flip p |")
    L.append("|---|---:|---|---|---|---|---|---:|")
    for k, c in audit["contrasts"].items():
        L.append(f"| {k} | {c['mean_diff']:+.3f} | {', '.join(f'{x:+.2f}' for x in c['per_seed_mean_diff'])} | {_fmt_ci(c['ci95_iid_204_rows (as reported)'])} | {_fmt_ci(c['ci95_pair_cluster_seeds_fixed'])} | {_fmt_ci(c['ci95_pair_cluster_seeds_resampled'])} | {'/'.join(map(str, c['pairs_better_worse_tied']))} | {c['pair_signflip_p']:.4f} |")
    L.append("")
    L.append("Family breakdown of the eval_all contrasts (mean diff):\n")
    for k, c in audit["contrasts"].items():
        if k.startswith("eval_all"):
            L.append(f"- {k}: " + ", ".join(f"`{f}` {v:+.3f}" for f, v in c["by_family_mean_diff"].items()))
    L.append("")

    wd = audit["within_pair_differences"]["eval_all"]
    L.append("### 1.5 What differs between the two histories of a pair (eval_all)\n")
    L.append("Mean |A−B| in units of the channel's std, and the number of pairs (of %d) that differ at the final capture:\n" % wd["n_pairs"])
    L.append("| Channel group | Final frame mean abs z | Pairs differing at final frame | First frame mean abs z |")
    L.append("|---|---:|---:|---:|")
    for g, v in wd.items():
        if g in ("n_pairs", "candidate_features_c_pair"):
            continue
        L.append(f"| `{g}` | {v['final_frame_mean_abs_z']:.3f} | {v['pairs_differing_final_frame(>0.05z)']} | {v['first_frame_mean_abs_z']:.3f} |")
    L.append(f"| `c_pair` (candidate features, fed straight to the decoder) | — | {wd['candidate_features_c_pair']['pairs_differing(>1e-3)']} | — |")
    L.append("")

    L.append("## Step 2: signal transmission\n")
    L.append("All perturbations are applied to frozen checkpoints on identical eval_all histories; the baseline is re-run afterwards and must match bit-for-bit.")
    L.append("**Transfer fraction** = (Δ_perturbed − Δ_own) / (Δ_partner − Δ_own) at the final step, where Δ = J_go − J_wait and *partner* is the other history of the same pair (identical endpoint RGB, opposite correct action). 0 means the swapped inputs carry none of the pair's decision gap; 1 means they carry all of it. Median over histories, then mean over 3 seeds.\n")
    agg = aggregate_transmission(tr)
    rows = [
        ("swap_all_observations/sustained", "Swap entire observation history `o_seq` (circuit path)"),
        ("swap_candidate_features/c_pair", "Swap candidate features `c_pair` only (decoder path)"),
        ("swap_all_motion/sustained", "Swap all motion channels (EMD + tracker)"),
        ("swap_emd_motion/sustained", "Swap EMD (T4/T5) motion channels"),
        ("swap_tracker/sustained", "Swap Kalman tracker channels"),
        ("swap_non_motion/sustained", "Swap non-motion channels (memory, heading, looming, slot meta)"),
        ("swap_T4T5_drive/sustained", "Swap observation drive into T4/T5 nodes"),
        ("swap_LC4_LPLC2_drive/sustained", "Swap drive into LC4/LPLC2 nodes"),
        ("swap_heading_belief_shared_drive/sustained", "Swap drive into the 272 heading/belief sensory nodes"),
    ]
    arms = [a for a in TRANSMISSION_ARMS if a in agg]
    L.append("| Perturbation (sustained, all 9 steps) | " + " | ".join(f"`{a}` transfer / flips" for a in arms) + " |")
    L.append("|---|" + "---|" * len(arms))
    for pk, label in rows:
        cells = []
        for a in arms:
            e = agg[a].get(pk)
            if not e or not e["tf"]:
                cells.append("—")
            else:
                cells.append(f"{np.mean(e['tf']):+.2f} / {np.mean(e['flips']):.1f}")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Zeroing perturbations (sustained), effect at the final step relative to the mean within-pair gap, and decision flips (of 68):\n")
    zrows = [
        ("zero_T4T5/sustained", "Zero T4/T5 drive"),
        ("zero_LC4_LPLC2/sustained", "Zero LC4/LPLC2 drive (positive control)"),
        ("zero_heading_belief_shared/sustained", "Zero the 272 heading/belief sensory nodes"),
        ("ablate_dir_and_track_vel/sustained", "Input ablation used to train `T4T5_Ablated`"),
    ]
    L.append("| Perturbation | " + " | ".join(f"`{a}` effect / flips" for a in arms) + " |")
    L.append("|---|" + "---|" * len(arms))
    for pk, label in zrows:
        cells = []
        for a in arms:
            e = agg[a].get(pk)
            cells.append("—" if not e else f"{np.mean(e['rel_gap']):.3f} / {np.mean(e['flips']):.1f}")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("### 2.1 Timing: single-step pulses\n")
    L.append("Final-step effect (relative to mean pair gap) of a perturbation applied at only one capture step k; mean over seeds.\n")
    L.append("| Arm | Pulse | " + " | ".join(f"k={k}" for k in range(tr["steps"])) + " |")
    L.append("|---|---|" + "---:|" * tr["steps"])
    for a in arms:
        for pn in ("swap_all_motion", "swap_T4T5_drive", "zero_T4T5", "zero_LC4_LPLC2"):
            prof = pulse_profile(tr, a, pn)
            if all(np.isnan(prof)):
                continue
            L.append(f"| `{a}` | `{pn}` | " + " | ".join(f"{x:.3f}" for x in prof) + " |")
    L.append("")
    hp = tr.get("readout_hop_profile")
    if hp:
        L.append("Readout nodes reachable from each sensory group within h synaptic hops (cumulative, of %d). Readout nodes take no direct input, so a capture at step k reaches the final decision only through paths of at most %d−k hops.\n" % (hp["intact"]["n_readout"][0], tr["steps"] - 1))
        L.append("| Graph | Source group | " + " | ".join(f"h={h}" for h in range(1, 7)) + " |")
        L.append("|---|---|" + "---:|" * 6)
        for gl in ("intact", "rewired"):
            for gname in ("t4t5_directional_motion", "lc4_lplc2_looming", "central_complex_heading"):
                L.append(f"| {gl} | `{gname}` | " + " | ".join(str(x) for x in hp[gl][gname][:6]) + " |")
        L.append("")
    L.append("### 2.2 Group audit: heading vs belief\n")
    any_key = next(k for k in tr["checkpoints"] if k.startswith("MaleCNS_V2_Full"))
    L.append(f"Sensory-node counts per perturbation target (`mode3_realtime_sub`): {tr['checkpoints'][any_key].get('node_group_sensory_counts')}. `central_complex_heading` (272 nodes) is exactly the sensory part of `dynamic_predictive_belief` (472 = 272 + 200 non-sensory `recurrent_temporal_memory` nodes). Their Stage 5 lesions therefore removed the same input and produced identical results; they cannot be attributed separately with input-side perturbations.\n")
    rest = {k: v["restoration_max_abs_diff"] for k, v in tr["checkpoints"].items()}
    L.append(f"Restoration check (max |ΔJ| after all perturbations): max over checkpoints = `{max(rest.values()):.2e}`.\n")
    (out_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage5-dir", type=Path, default=DEFAULT_STAGE5_DIR)
    ap.add_argument("--benchmark-dir", type=Path, default=s5.DEFAULT_BENCHMARK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--skip-transmission", action="store_true")
    args = ap.parse_args(argv)

    t0 = perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.stage5_dir / "e5_stage5_sequences.npz", allow_pickle=False) as d:
        arr = {k: d[k] for k in d.files}

    models, extras = {}, {}
    parity = {}
    for arm in ARMS_ALL:
        for seed in SEEDS:
            net, norm, extra = load_checkpoint(arm, seed, args.stage5_dir)
            dir_ab = arm == "MaleCNS_V2_T4T5_Ablated"
            rep = BatchedReplay(net)
            models[(arm, seed)] = (rep, norm, dir_ab)
            extras[(arm, seed)] = extra
            o_n, c_n = normalize(arr["eval_all_o_seq"][:6], arr["eval_all_c_pair"][:6], norm, dir_ab)
            ref = sequential_reference(net, o_n, c_n)
            parity[f"{arm}__s{seed}"] = float(np.max(np.abs(rep.run(o_n, c_n)["J"][:, -1, :] - ref)))
    print(f"[E6] loaded {len(models)} checkpoints; batched-vs-sequential max |ΔJ| = {max(parity.values()):.2e}", flush=True)

    audit = run_audit(arr, args.stage5_dir, args.benchmark_dir, models, args.n_boot)
    audit["batched_vs_sequential_parity_max_abs_J"] = parity
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[E6] audit written ({perf_counter() - t0:.1f}s)", flush=True)

    tr = {"checkpoints": {}, "steps": int(arr["eval_all_o_seq"].shape[1])}
    if not args.skip_transmission:
        tr = run_transmission(arr, models, extras, "eval_all")
        (out_dir / "transmission.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage5_dir": s5._rel_display(args.stage5_dir),
        "benchmark_dir": s5._rel_display(args.benchmark_dir),
        "n_boot": args.n_boot,
        "elapsed_s": round(perf_counter() - t0, 1),
        "inputs_sha256": {
            "e5_stage5_sequences.npz": s5._sha256_file(args.stage5_dir / "e5_stage5_sequences.npz"),
            "decisive_pairs.json": s5._sha256_file(args.benchmark_dir / "decisive_pairs.json"),
            "unfiltered_panel.json": s5._sha256_file(args.benchmark_dir / "unfiltered_panel.json"),
            "script": s5._sha256_file(Path(__file__)),
        },
    }
    if tr["checkpoints"]:
        write_report(out_dir, audit, tr, meta)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    hashes = {p.name: s5._sha256_file(p) for p in sorted(out_dir.iterdir()) if p.is_file() and p.name != "SHA256.json"}
    (out_dir / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"[E6] done in {perf_counter() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
