#!/usr/bin/env python3
"""E.6 RelayDN: build the readout-placement graphs (frozen rule from e6_output_placement.py section 5).

  mode3_relay_dnexp_v1  C  Variant + the 156 relay-fed DNs; ORIGINAL 731 readout (graph expansion only)
  mode3_relaydn_v1      D  same nodes as C; readout = 731 - 156 ANs + the 156 relay-fed DNs
  mode3_ctrldn_v1       E  Variant + 156 non-relay DNs matched on total input synapses; same readout swap

The 156 dropped ascending neurons stay in every graph as computational nodes; only their readout
membership changes. Sensory (743) and candidate-modulation (472) sets are copied by bodyId from the
Variant. Every edge is recomputed from the raw connectome-weights feather (sum over ROIs, >= 5
synapses) and must match exactly; otherwise nothing is saved. No artificial edges.

Run:  python -B VIGIL_NEURO_FINAL/e6_build_relaydn.py   (OPENBLAS_NUM_THREADS=1)
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import sparse as sp

import e6_build_relay_variant as bv
import e6_relay_audit as ra

ROOT = ra.ROOT
CACHE = ra.CACHE
DEFAULT_OUT = ROOT / "runs" / "e6-relaydn-build-v1"
OP_JSON = ROOT / "runs" / "e6-output-placement-v1" / "output_placement.json"
NAMES = {"DNexp": "mode3_relay_dnexp_v1", "RelayDN": "mode3_relaydn_v1", "CtrlDN": "mode3_ctrldn_v1"}


def package(W: sp.csr_matrix, signs: np.ndarray, body: np.ndarray, node_bodies: np.ndarray, ref: dict,
            readout_bodies: np.ndarray, extra_groups: Dict[str, np.ndarray], dn_bodies: np.ndarray) -> dict:
    node_idx = np.flatnonzero(np.isin(body, node_bodies))  # sorted by bodyId, as in every cached graph
    sub = W[node_idx][:, node_idx].tocsr()
    sub.sort_indices()
    sb = body[node_idx]
    pos = {int(b): i for i, b in enumerate(sb)}
    rb = ref["body_ids"]
    rpos = np.array([pos[int(b)] for b in rb], dtype=np.int64)
    n = len(node_idx)
    groups: Dict[str, np.ndarray] = {}
    for k in ref:
        if k.startswith("group_"):
            g = np.zeros(n, dtype=bool)
            g[rpos] = ref[k].astype(bool)
            groups[k[6:]] = g
    groups["descending_command_circuitry"] |= np.isin(sb, dn_bodies)  # added DNs are DNs
    for gk, gb in extra_groups.items():
        groups[gk] = np.isin(sb, gb)
    remap = lambda key: np.sort(rpos[ref[key]]).astype(np.int32)  # noqa: E731
    return {
        "n_nodes": int(n), "n_edges": int(sub.nnz), "min_syn": bv.MIN_SYN,
        "body_ids": sb.astype(np.int64), "indptr": sub.indptr.astype(np.int32), "indices": sub.indices.astype(np.int32),
        "syn_counts": sub.data.astype(np.float32), "edge_signs": signs[node_idx][sub.indices].astype(np.float32),
        "sensory_idx": remap("sensory_idx"), "cand_mod_idx": remap("cand_mod_idx"),
        "readout_idx": np.flatnonzero(np.isin(sb, readout_bodies)).astype(np.int32),
        "groups": groups,
    }


def save(name: str, sub: dict, rule: str) -> None:
    arrays = {k: sub[k] for k in ("body_ids", "indptr", "indices", "syn_counts", "edge_signs", "sensory_idx", "cand_mod_idx", "readout_idx")}
    for gk, gv in sub["groups"].items():
        arrays[f"group_{gk}"] = gv.astype(np.uint8)
    np.savez_compressed(CACHE / f"{name}.npz", **arrays)
    meta = {"name": name, "n_nodes": sub["n_nodes"], "n_edges": sub["n_edges"], "min_syn": sub["min_syn"],
            "n_sensory": int(len(sub["sensory_idx"])), "n_cand_mod": int(len(sub["cand_mod_idx"])), "n_readout": int(len(sub["readout_idx"])),
            "group_counts": {gk: int(np.sum(gv)) for gk, gv in sub["groups"].items()}, "derived_from": "mode3_motion_relay_v1", "rule": rule}
    (CACHE / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    fd = json.loads(OP_JSON.read_text(encoding="utf-8"))["followup_design"]
    new_dn = np.array(fd["new_dn_body_ids"], dtype=np.int64)
    ctrl_dn = np.array(fd["ctrl_dn_body_ids"], dtype=np.int64)
    drop_an = np.array(fd["dropped_AN_body_ids"], dtype=np.int64)

    W, body, ann = ra.load_graph()
    signs = ann["sign"].to_numpy(dtype=np.float32)
    mk = ra.masks(ann)
    var = bv.load_mode("mode3_motion_relay_v1")
    vb = var["body_ids"]
    var_ro = vb[var["readout_idx"]]

    # Re-derive the frozen selection from the graph and check it matches the audit exactly
    tp = ann["type"].fillna("").to_numpy()
    relay_types = [t for t in json.loads(OP_JSON.read_text(encoding="utf-8"))["relay_types_26"]]
    relay = np.isin(tp, relay_types)
    in_var = np.isin(body, vb)
    dn = mk["dn"]
    relay_in = np.asarray(W @ relay.astype(np.float64)).ravel()
    rederived = np.sort(body[dn & ~in_var & (relay_in >= 5)])
    checks = {
        "new_dn_rederived_exactly": bool(np.array_equal(rederived, np.sort(new_dn))),
        "ctrl_dn_have_zero_relay_input": bool(np.all(relay_in[np.isin(body, ctrl_dn)] == 0)),
        "new_and_ctrl_are_DNs": bool(dn[np.isin(body, new_dn)].all() and dn[np.isin(body, ctrl_dn)].all()),
        "new_and_ctrl_absent_from_variant": bool(not np.isin(new_dn, vb).any() and not np.isin(ctrl_dn, vb).any()),
        "new_ctrl_disjoint": bool(not np.intersect1d(new_dn, ctrl_dn).size),
        "dropped_are_readout_ANs": bool(np.isin(drop_an, var_ro).all() and mk["an"][np.isin(body, drop_an)].all()),
        "sizes": [int(len(new_dn)), int(len(ctrl_dn)), int(len(drop_an))],
    }

    ro_swap_new = np.union1d(np.setdiff1d(var_ro, drop_an), new_dn)
    ro_swap_ctrl = np.union1d(np.setdiff1d(var_ro, drop_an), ctrl_dn)
    subs = {
        "DNexp": package(W, signs, body, np.union1d(vb, new_dn), var, var_ro, {"relay_fed_dn": new_dn}, new_dn),
        "RelayDN": package(W, signs, body, np.union1d(vb, new_dn), var, ro_swap_new, {"relay_fed_dn": new_dn, "an_removed_from_readout": drop_an}, new_dn),
        "CtrlDN": package(W, signs, body, np.union1d(vb, ctrl_dn), var, ro_swap_ctrl, {"matched_ctrl_dn": ctrl_dn, "an_removed_from_readout": drop_an}, ctrl_dn),
    }

    # Structural invariants
    for k, s in subs.items():
        sb = s["body_ids"]
        checks[f"{k}_sensory_bodies_same_order"] = bool(np.array_equal(sb[s["sensory_idx"]], vb[var["sensory_idx"]]))
        checks[f"{k}_cand_mod_bodies_same"] = bool(np.array_equal(sb[s["cand_mod_idx"]], vb[var["cand_mod_idx"]]))
        checks[f"{k}_readout_size"] = int(len(s["readout_idx"]))
        checks[f"{k}_dropped_ANs_kept_as_nodes"] = bool(np.isin(drop_an, sb).all())
        checks[f"{k}_variant_nodes_all_kept"] = bool(np.isin(vb, sb).all())
    checks["RelayDN_readout_excludes_dropped_ANs"] = bool(not np.isin(drop_an, subs["RelayDN"]["body_ids"][subs["RelayDN"]["readout_idx"]]).any())
    checks["DNexp_RelayDN_identical_graph"] = bool(all(np.array_equal(subs["DNexp"][k], subs["RelayDN"][k]) for k in ("body_ids", "indptr", "indices", "syn_counts", "edge_signs")))

    # Raw feather verification of every edge (no artificial edges)
    bv._RAW.update(bv.load_raw_union(np.concatenate([subs["DNexp"]["body_ids"], subs["CtrlDN"]["body_ids"]])))
    ver = {k: bv.verify_against_raw(s) for k, s in subs.items()}

    # Structural flow prediction (same measure as the audit), per graph, T4/T5 160 and LC4/LPLC2 311
    tot_in = np.asarray(W.sum(axis=1)).ravel()
    A = (sp.diags(1.0 / np.maximum(tot_in, 1.0)) @ W).tocsr()
    t4 = np.isin(body, vb[var["group_t4t5_directional_motion"].astype(bool)])
    lm = np.isin(body, vb[var["group_lc4_lplc2_looming"].astype(bool)])
    m3 = bv.load_mode("mode3_realtime_sub")
    graphs_nodes = {"Mode3": (m3["body_ids"], m3["body_ids"][m3["readout_idx"]]), "Variant": (vb, var_ro)}
    graphs_nodes.update({k: (s["body_ids"], s["body_ids"][s["readout_idx"]]) for k, s in subs.items()})
    structural = {}
    for k, (nb, rb) in graphs_nodes.items():
        keep = np.isin(body, nb).astype(np.float64)
        tgt = np.isin(body, rb)
        ft, fl = ra.flows(A, t4, tgt, keep), ra.flows(A, lm, tgt, keep)
        structural[k] = {"T4T5_sum_h1_4": float(f"{sum(ft):.5g}"), "LC4_sum_h1_4": float(f"{sum(fl):.5g}")}
    for k in structural:
        structural[k]["T4T5_vs_Mode3"] = round(structural[k]["T4T5_sum_h1_4"] / structural["Mode3"]["T4T5_sum_h1_4"], 3)
        structural[k]["T4T5_vs_Variant"] = round(structural[k]["T4T5_sum_h1_4"] / structural["Variant"]["T4T5_sum_h1_4"], 3)

    edge_stats = {}
    for k, s in subs.items():
        added = np.isin(s["body_ids"], new_dn if k != "CtrlDN" else ctrl_dn)
        edge_stats[k] = bv.graph_stats(s, added)

    all_ok = all(v for k, v in checks.items() if isinstance(v, bool)) and all(v["exact_match"] for v in ver.values()) \
        and all(checks[f"{k}_readout_size"] == 731 for k in subs)
    rules = {
        "DNexp": "mode3_motion_relay_v1 + 156 DNs absent from it with >=1 relay edge (>=5 syn); original 731 readout",
        "RelayDN": "same nodes as mode3_relay_dnexp_v1; readout = 731 - 156 ANs (seed-0 draw, kept as nodes) + the 156 relay-fed DNs",
        "CtrlDN": "mode3_motion_relay_v1 + 156 DNs with zero relay input matched on total input synapses; readout = 731 - same 156 ANs + these DNs",
    }
    if all_ok:
        for k, s in subs.items():
            save(NAMES[k], s, rules[k])
    res = {"created_at": datetime.now().isoformat(timespec="seconds"), "saved": all_ok, "checks": checks,
           "raw_feather_verification": ver, "graphs": {k: {"name": NAMES[k], "rule": rules[k], "n_nodes": s["n_nodes"], "n_edges": s["n_edges"],
                                                         "edge_stats_added_DNs": edge_stats[k]} for k, s in subs.items()},
           "structural_flow_prediction": structural,
           "cache_sha256": {f"{NAMES[k]}.npz": ra._sha(CACHE / f"{NAMES[k]}.npz") for k in subs} if all_ok else {},
           "script_sha256": ra._sha(Path(__file__)), "input_sha256": {"output_placement.json": ra._sha(OP_JSON)}}
    (out / "build.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("saved", "checks", "raw_feather_verification", "structural_flow_prediction")}, indent=1))
    print(json.dumps({k: (v["n_nodes"], v["n_edges"]) for k, v in res["graphs"].items()}))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
