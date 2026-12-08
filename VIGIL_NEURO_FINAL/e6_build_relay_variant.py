#!/usr/bin/env python3
"""E.6 Task 3: build the frozen pathway-preserving Mode 3 variant and a size-matched control.

Variant  `mode3_motion_relay_v1` = Mode 3 + every neuron of the 26 relay types frozen in
         runs/e6-relay-audit-v1/relay_audit.json["proposed_variant"] (rule fixed before evaluation).
Control  `mode3_size_ctrl_v1`   = Mode 3 + the same number of non-relay neurons, chosen by a fixed
         rule (no navigation outcomes): for each added relay neuron, the unused candidate whose
         number of >=5-synapse edges to/from Mode 3 (then total synapses with Mode 3) is closest.
         Candidates exclude T4/T5, relay types, looming/CX/MB sensory-group types and readout
         classes (DN/VNC/AN), so the sensory and readout definitions cannot change.

Both graphs keep Mode 3's exact sensory (743), readout (731) and candidate-modulation sets and
group labels (copied by bodyId). Added neurons get no direct input and are not read out; they
are labelled in a new group (`lobula_plate_relay` or `size_matched_expansion`).

Verification: Mode 3 edges are reproduced exactly from the whole-CNS cache, and every edge of both
new graphs is recomputed from the raw connectome-weights feather (sum over ROIs, >= 5 synapses).

Run with the MaleCNS runtime:  .\\malecns-python.ps1 VIGIL_NEURO_FINAL\\e6_build_relay_variant.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Dict, Optional, Sequence

import numpy as np
import pyarrow.feather as pf
from scipy import sparse as sp

import e6_relay_audit as ra

ROOT = ra.ROOT
CACHE = ra.CACHE
DATA = ra.DATA
DEFAULT_OUT = ROOT / "runs" / "e6-relay-variant-v1"
VARIANT_NAME = "mode3_motion_relay_v1"
CONTROL_NAME = "mode3_size_ctrl_v1"
MIN_SYN = 5
CTRL_SEED = 0


def load_mode(name: str) -> dict:
    with np.load(CACHE / f"{name}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def package(W: sp.csr_matrix, signs: np.ndarray, body: np.ndarray, node_idx: np.ndarray, m3: dict,
            extra_group: str) -> dict:
    """Restrict the full graph to node_idx (sorted) and carry Mode 3 labels over by bodyId."""
    node_idx = np.sort(node_idx)
    sub = W[node_idx][:, node_idx].tocsr()
    sub.sort_indices()
    sub_body = body[node_idx]
    pos = {int(b): i for i, b in enumerate(sub_body)}
    m3_body = m3["body_ids"]
    m3_pos = np.array([pos[int(b)] for b in m3_body], dtype=np.int64)
    n = len(node_idx)
    groups: Dict[str, np.ndarray] = {}
    for k in m3:
        if k.startswith("group_"):
            g = np.zeros(n, dtype=bool)
            g[m3_pos] = m3[k].astype(bool)
            groups[k[6:]] = g
    added = np.ones(n, dtype=bool)
    added[m3_pos] = False
    groups[extra_group] = added
    remap = lambda key: np.sort(m3_pos[m3[key]]).astype(np.int32)  # noqa: E731
    return {
        "n_nodes": int(n),
        "n_edges": int(sub.nnz),
        "min_syn": MIN_SYN,
        "body_ids": sub_body.astype(np.int64),
        "indptr": sub.indptr.astype(np.int32),
        "indices": sub.indices.astype(np.int32),
        "syn_counts": sub.data.astype(np.float32),
        "edge_signs": signs[node_idx][sub.indices].astype(np.float32),
        "sensory_idx": remap("sensory_idx"),
        "cand_mod_idx": remap("cand_mod_idx"),
        "readout_idx": remap("readout_idx"),
        "groups": groups,
    }


def save(name: str, sub: dict, rule: str) -> None:
    arrays = {k: sub[k] for k in ("body_ids", "indptr", "indices", "syn_counts", "edge_signs", "sensory_idx", "cand_mod_idx", "readout_idx")}
    for gk, gv in sub["groups"].items():
        arrays[f"group_{gk}"] = gv.astype(np.uint8)
    np.savez_compressed(CACHE / f"{name}.npz", **arrays)
    meta = {
        "name": name, "n_nodes": sub["n_nodes"], "n_edges": sub["n_edges"], "min_syn": sub["min_syn"],
        "n_sensory": int(len(sub["sensory_idx"])), "n_cand_mod": int(len(sub["cand_mod_idx"])),
        "n_readout": int(len(sub["readout_idx"])),
        "group_counts": {gk: int(np.sum(gv)) for gk, gv in sub["groups"].items()},
        "derived_from": "mode3_realtime_sub", "rule": rule,
    }
    (CACHE / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _in_sorted(x: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    j = np.searchsorted(sorted_set, x)
    j = np.minimum(j, len(sorted_set) - 1)
    return sorted_set[j] == x


def load_raw_union(body_union: np.ndarray) -> Dict[tuple, float]:
    """All raw edges (summed over ROI rows) whose pre and post are both in body_union. Loaded once."""
    su = np.unique(body_union.astype(np.int64))
    t = pf.read_table(DATA / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
                      columns=["body_pre", "body_post", "weight"])
    keep = None
    pre = t["body_pre"].to_numpy(zero_copy_only=False)
    m_pre = _in_sorted(pre.astype(np.int64, copy=False), su)
    del pre
    post = t["body_post"].to_numpy(zero_copy_only=False)
    keep = m_pre & _in_sorted(post.astype(np.int64, copy=False), su)
    del m_pre
    post = post[keep].astype(np.int64)
    pre = t["body_pre"].to_numpy(zero_copy_only=False)[keep].astype(np.int64)
    w = t["weight"].to_numpy(zero_copy_only=False)[keep].astype(np.float64)
    del t, keep
    ok = w > 0
    pre, post, w = pre[ok], post[ok], w[ok]
    agg: Dict[tuple, float] = {}
    order = np.lexsort((post, pre))
    pre, post, w = pre[order], post[order], w[order]
    brk = np.flatnonzero((np.diff(pre) != 0) | (np.diff(post) != 0)) + 1
    starts = np.concatenate([[0], brk])
    sums = np.add.reduceat(w, starts) if len(w) else np.array([])
    for s, v in zip(starts, sums):
        agg[(int(pre[s]), int(post[s]))] = float(v)
    return agg


_RAW: Dict[tuple, float] = {}


def verify_against_raw(sub: dict) -> dict:
    body = sub["body_ids"]
    bs = np.sort(body)
    raw = {k: v for k, v in _RAW.items() if v >= MIN_SYN
           and bs[min(np.searchsorted(bs, k[0]), len(bs) - 1)] == k[0]
           and bs[min(np.searchsorted(bs, k[1]), len(bs) - 1)] == k[1]}
    n = sub["n_nodes"]
    post = np.repeat(np.arange(n), np.diff(sub["indptr"]))
    pre = sub["indices"]
    built = {(int(body[p]), int(body[q])): float(c) for q, p, c in zip(post, pre, sub["syn_counts"])}
    missing = set(raw) - set(built)
    extra = set(built) - set(raw)
    mism = sum(1 for k in set(raw) & set(built) if abs(raw[k] - built[k]) > 0.5)
    return {"raw_edges": len(raw), "built_edges": len(built), "missing_in_built": len(missing),
            "not_in_raw": len(extra), "synapse_count_mismatches": int(mism),
            "exact_match": bool(not missing and not extra and mism == 0)}


def size_matched_control(W, ann, body, in3: np.ndarray, relay_add: np.ndarray, masks: dict) -> np.ndarray:
    """Pick one non-relay neuron per added relay neuron, matched on connectivity to Mode 3."""
    Wb = W.copy()
    Wb.data[:] = 1.0
    m3v = in3.astype(np.float64)
    deg_to_m3 = np.asarray(Wb[:, in3].sum(axis=1)).ravel() + np.asarray(Wb[in3, :].sum(axis=0)).ravel()
    syn_to_m3 = np.asarray(W[:, in3].sum(axis=1)).ravel() + np.asarray(W[in3, :].sum(axis=0)).ravel()
    tp = ann["type"].fillna("").to_numpy()
    relay_types = set(tp[relay_add])
    excl = (in3 | relay_add | masks["t4t5"] | masks["readout_class"] | masks["sensory_group_types"]
            | np.isin(tp, list(relay_types)))
    pool = np.flatnonzero(~excl & (deg_to_m3 > 0))
    targets = np.flatnonzero(relay_add)
    rng = np.random.default_rng(CTRL_SEED)
    # order pool by (degree, synapses, random tiebreak) and match targets greedily to nearest unused
    tb = rng.random(len(pool))
    order = np.lexsort((tb, syn_to_m3[pool], deg_to_m3[pool]))
    pool = pool[order]
    pkey = deg_to_m3[pool] * 1e6 + syn_to_m3[pool]
    used = np.zeros(len(pool), dtype=bool)
    chosen = []
    for t in targets[np.lexsort((syn_to_m3[targets], deg_to_m3[targets]))]:
        key = deg_to_m3[t] * 1e6 + syn_to_m3[t]
        j = int(np.searchsorted(pkey, key))
        lo, hi = j - 1, j
        while True:
            while lo >= 0 and used[lo]:
                lo -= 1
            while hi < len(pool) and used[hi]:
                hi += 1
            cands = [x for x in (lo, hi) if 0 <= x < len(pool)]
            if not cands:
                raise RuntimeError("control pool exhausted")
            best = min(cands, key=lambda x: abs(pkey[x] - key))
            used[best] = True
            chosen.append(pool[best])
            break
    sel = np.zeros(len(in3), dtype=bool)
    sel[np.asarray(chosen)] = True
    return sel, {"pool_size": int(len(pool)),
                 "relay_deg_to_mode3_quantiles": np.percentile(deg_to_m3[targets], [10, 50, 90]).tolist(),
                 "control_deg_to_mode3_quantiles": np.percentile(deg_to_m3[sel], [10, 50, 90]).tolist(),
                 "relay_syn_to_mode3_quantiles": np.percentile(syn_to_m3[targets], [10, 50, 90]).tolist(),
                 "control_syn_to_mode3_quantiles": np.percentile(syn_to_m3[sel], [10, 50, 90]).tolist()}


def graph_stats(sub: dict, added_mask: np.ndarray) -> dict:
    n = sub["n_nodes"]
    post = np.repeat(np.arange(n), np.diff(sub["indptr"]))
    pre = sub["indices"]
    touch = added_mask[post] | added_mask[pre]
    s = sub["edge_signs"]
    c = sub["syn_counts"]
    return {
        "nodes": n, "edges": sub["n_edges"], "edges_touching_added": int(touch.sum()),
        "edges_added_to_added": int((added_mask[post] & added_mask[pre]).sum()),
        "edges_from_added_into_mode3": int((added_mask[pre] & ~added_mask[post]).sum()),
        "edges_from_mode3_into_added": int((~added_mask[pre] & added_mask[post]).sum()),
        "added_edge_sign_frac": {"exc": round(float(np.mean(s[touch] > 0)), 4), "inh": round(float(np.mean(s[touch] < 0)), 4),
                                 "zero_unknown": round(float(np.mean(s[touch] == 0)), 4)},
        "added_edge_syn_quantiles_10_50_90": [float(x) for x in np.percentile(c[touch], [10, 50, 90])] if touch.any() else [],
        "all_edge_syn_quantiles_10_50_90": [float(x) for x in np.percentile(c, [10, 50, 90])],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    audit = json.loads((ROOT / "runs" / "e6-relay-audit-v1" / "relay_audit.json").read_text(encoding="utf-8"))
    pv = audit["proposed_variant"]
    relay_types = [t["type"] for t in pv["relay_types"]]

    W, body, ann = ra.load_graph()
    signs = ann["sign"].to_numpy(dtype=np.float32)
    mk = ra.masks(ann)
    tp = ann["type"].fillna("")
    mk["sensory_group_types"] = (
        tp.isin(["LC4", "LPLC2", "LPLC1", "LPLC4"]).to_numpy()
        | tp.str.contains(r"^(?:EPG|EPGt|PEG|PEN_a|PEN_b|Delta7|PFL[123]|PFN|hDelta)", regex=True).to_numpy()
        | tp.str.contains(r"^(?:KC|MBON|PAM|PPL1|APL)", regex=True).to_numpy()
    )
    m3 = load_mode("mode3_realtime_sub")
    in3 = np.isin(body, m3["body_ids"])
    m3_idx = np.flatnonzero(in3)

    # 1. Mode 3 reproduction from the whole-CNS cache
    rep3 = package(W, signs, body, m3_idx, m3, "_none")
    mode3_repro = {k: bool(np.array_equal(rep3[k], m3[k])) for k in ("body_ids", "indptr", "indices", "syn_counts", "edge_signs", "sensory_idx", "readout_idx", "cand_mod_idx")}

    # 2. Variant (frozen rule)
    relay_mask = tp.isin(relay_types).to_numpy()
    relay_add = relay_mask & ~in3
    var = package(W, signs, body, np.flatnonzero(in3 | relay_add), m3, "lobula_plate_relay")
    assert var["n_nodes"] == pv["n_neurons"], (var["n_nodes"], pv["n_neurons"])

    # 3. Size-matched control (fixed rule, no navigation outcomes)
    ctrl_add, ctrl_info = size_matched_control(W, ann, body, in3, relay_add, mk)
    ctrl = package(W, signs, body, np.flatnonzero(in3 | ctrl_add), m3, "size_matched_expansion")

    # 4. Raw-feather verification of every edge (raw table loaded once, filtered to the union)
    _RAW.update(load_raw_union(np.concatenate([var["body_ids"], ctrl["body_ids"]])))
    ver = {"mode3": verify_against_raw({**rep3, "body_ids": rep3["body_ids"]}),
           "variant": verify_against_raw(var), "control": verify_against_raw(ctrl)}

    # 5. Pathway coverage (same flow measure as the relay audit) for Mode 3 / variant / control
    tot_in = np.asarray(W.sum(axis=1)).ravel()
    A = (sp.diags(1.0 / np.maximum(tot_in, 1.0)) @ W).tocsr()
    s3 = ra.mode_t4t5_mask(body, "mode3_realtime_sub")
    r3 = ra.mode_readout_mask(body, "mode3_realtime_sub")
    lc = np.isin(tp.to_numpy(), ["LC4", "LPLC2"])
    cov = {}
    for nm, keep in (("mode3", in3), ("variant", in3 | relay_add), ("control", in3 | ctrl_add)):
        f_full = ra.flows(A, s3, r3)
        f_k = ra.flows(A, s3, r3, keep.astype(np.float64))
        l_full = ra.flows(A, lc, r3)
        l_k = ra.flows(A, lc, r3, keep.astype(np.float64))
        cov[nm] = {"T4T5_to_readout_retained_h1_4": [round(b / a, 4) if a > 0 else None for a, b in zip(f_full, f_k)],
                   "LC4LPLC2_to_readout_retained_h1_4": [round(b / a, 4) if a > 0 else None for a, b in zip(l_full, l_k)]}

    # 6. Per-type inventory of added relay neurons
    added_types = []
    for t in relay_types:
        m = relay_add & (tp.to_numpy() == t)
        added_types.append({"type": t, "n_added": int(m.sum()), "nt": str(ann.loc[m, "nt"].mode().iat[0]) if m.any() else "",
                            "sign": float(np.mean(signs[m])) if m.any() else None,
                            "superclass": str(ann.loc[m, "superclass"].mode().iat[0]) if m.any() else ""})

    var_rule = "Mode3 + all neurons of relay types with full-graph <=3-hop T4/T5->DN knockout drop >= 1% (frozen in runs/e6-relay-audit-v1)"
    ctrl_rule = ("Mode3 + one non-relay neuron per added relay neuron, nearest in (#>=5-syn edges with Mode3, synapses with Mode3), "
                 f"excluding T4/T5, relay types, sensory-group types and DN/VNC/AN; tiebreak rng seed {CTRL_SEED}")
    all_ok = all(mode3_repro.values()) and all(v["exact_match"] for v in ver.values())
    if all_ok:
        save(VARIANT_NAME, var, var_rule)
        save(CONTROL_NAME, ctrl, ctrl_rule)

    res = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode3_reproduced_exactly": mode3_repro,
        "raw_feather_verification": ver,
        "saved": all_ok,
        "variant": {"name": VARIANT_NAME, "rule": var_rule, "stats": graph_stats(var, var["groups"]["lobula_plate_relay"]), "added_types": added_types},
        "control": {"name": CONTROL_NAME, "rule": ctrl_rule, "stats": graph_stats(ctrl, ctrl["groups"]["size_matched_expansion"]),
                    "matching": ctrl_info,
                    "added_superclasses": {str(k): int(v) for k, v in ann.loc[ctrl_add, "superclass"].fillna("").value_counts().head(12).items()},
                    "added_top_types": {str(k): int(v) for k, v in ann.loc[ctrl_add, "type"].fillna("").value_counts().head(15).items()}},
        "sensory_readout_preserved": {
            nm: {k: bool(np.array_equal(g["body_ids"][g[k]], m3["body_ids"][m3[k]])) for k in ("sensory_idx", "readout_idx", "cand_mod_idx")}
            for nm, g in (("variant", var), ("control", ctrl))
        },
        "pathway_coverage": cov,
        "cache_sha256": {f"{nm}.npz": ra._sha(CACHE / f"{nm}.npz") for nm in (VARIANT_NAME, CONTROL_NAME)} if all_ok else {},
        "script_sha256": ra._sha(Path(__file__)),
    }
    (out / "build.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("mode3_reproduced_exactly", "raw_feather_verification", "saved", "sensory_readout_preserved", "pathway_coverage")}, indent=1))
    print(json.dumps(res["variant"]["stats"], indent=1))
    print(json.dumps(res["control"]["stats"], indent=1), json.dumps(ctrl_info))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
