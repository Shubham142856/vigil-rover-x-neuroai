#!/usr/bin/env python3
"""E.6 Task 1: full MaleCNS pathway audit from T4/T5 to readout populations.

Uses the whole traced MaleCNS v1.0 graph (165,122 neurons, edges >= 5 synapses, cached as
`mode1_whole_cns_min5.npz`, CSR row = postsynaptic, column = presynaptic).

For sources (all T4/T5, and the 160 T4/T5 kept in Mode 3) and targets (the current readout
class DN+VNC+AN, descending neurons only, and the exact 731 Mode 3 readout neurons) it reports:
  * directed shortest-path hop distributions in the full graph, Mode 2 and Mode 3;
  * input-normalized path flow per hop (A[post, pre] = fraction of post's input synapses from pre)
    and the fraction of that flow retained when intermediates are restricted to Mode 2 / Mode 3;
  * relay cell types ranked by the <=3-hop flow passing through them, with sign, counts in
    full / Mode 2 / Mode 3, and the flow lost when each type is removed (knockout);
  * an inventory of canonical lobula-plate output types (HS, VS, H1/H2, LPLC, LLPC, LPC, LPi, Y, LPT).

Run with the MaleCNS runtime (needs pyarrow):  .\\malecns-python.ps1 VIGIL_NEURO_FINAL\\e6_relay_audit.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyarrow.feather as pf
from scipy import sparse as sp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "male-cns-v1.0"
CACHE = DATA / "cache"
DEFAULT_OUT = ROOT / "runs" / "e6-relay-audit-v1"
MAX_HOPS = 6
FLOW_HOPS = 4
LP_PATTERNS = {
    "HS": r"^HS[ENST]$",
    "VS": r"^VS",
    "H1/H2": r"^H[12]$",
    "LPLC": r"^LPLC",
    "LLPC": r"^LLPC",
    "LPC": r"^LPC",
    "LPi": r"^LPi",
    "Y": r"^Y\d",
    "LPT": r"^LPT",
}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_graph():
    W = sp.load_npz(CACHE / "mode1_whole_cns_min5.npz").tocsr().astype(np.float64)  # [post, pre]
    with np.load(CACHE / "mode1_whole_cns_nodes.npz") as d:
        body = d["body_ids"].astype(np.int64)
        signs = d["node_signs"].astype(np.float32)
    ann = pf.read_table(
        DATA / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        columns=["bodyId", "status", "superclass", "class", "type"],
    ).to_pandas()
    ann = ann[ann["status"] == "Traced"].copy()
    ann["bodyId"] = ann["bodyId"].astype(np.int64)
    ann = ann.sort_values("bodyId").reset_index(drop=True)
    assert np.array_equal(ann["bodyId"].to_numpy(), body), "annotation order != cached node order"
    nt = pf.read_table(DATA / "body-neurotransmitters-male-cns-v1.0.feather", columns=["body", "consensus_nt"]).to_pandas()
    nt["body"] = nt["body"].astype(np.int64)
    nt = nt.drop_duplicates("body").set_index("body")["consensus_nt"]
    ann["nt"] = ann["bodyId"].map(nt).fillna("unknown")
    ann["sign"] = signs
    return W, body, ann


def masks(ann) -> Dict[str, np.ndarray]:
    tp = ann["type"].fillna("")
    sc = ann["superclass"].fillna("")
    m = {
        "t4t5": tp.str.contains(r"^T[45][abcd]", regex=True).to_numpy(),
        "dn": (sc == "descending_neuron").to_numpy() | tp.str.contains(r"^DN[abpge]", regex=True).to_numpy(),
        "vnc": sc.isin(["vnc_intrinsic", "vnc_motor", "vnc_efferent"]).to_numpy(),
        "an": sc.isin(["ascending_neuron", "sensory_ascending"]).to_numpy() | tp.str.contains(r"^AN", regex=True).to_numpy(),
    }
    m["readout_class"] = m["dn"] | m["vnc"] | m["an"]
    return m


def subset_mask(body: np.ndarray, name: str) -> np.ndarray:
    with np.load(CACHE / f"{name}.npz") as d:
        ids = d["body_ids"].astype(np.int64)
    return np.isin(body, ids)


def mode_readout_mask(body: np.ndarray, name: str) -> np.ndarray:
    with np.load(CACHE / f"{name}.npz") as d:
        ids = d["body_ids"].astype(np.int64)[d["readout_idx"]]
    return np.isin(body, ids)


def mode_t4t5_mask(body: np.ndarray, name: str) -> np.ndarray:
    with np.load(CACHE / f"{name}.npz") as d:
        ids = d["body_ids"].astype(np.int64)[d["group_t4t5_directional_motion"].astype(bool)]
    return np.isin(body, ids)


def hop_profile(W_bin_T: sp.csr_matrix, src: np.ndarray, tgt: np.ndarray, allowed: Optional[np.ndarray] = None) -> List[int]:
    """Cumulative #targets reached within k directed hops (pre -> post), BFS over allowed nodes."""
    n = len(src)
    allow = np.ones(n, bool) if allowed is None else allowed
    dist = np.full(n, -1, dtype=np.int32)
    front = src & allow
    dist[front] = 0
    out = []
    for k in range(1, MAX_HOPS + 1):
        reach = (W_bin_T @ front.astype(np.float32)) > 0  # W_bin_T[post, pre]: post reached from pre
        nxt = reach & (dist < 0) & allow
        dist[nxt] = k
        front = nxt
        out.append(int(np.sum((dist > 0) & tgt)))
    return out


def flows(A: sp.csr_matrix, src: np.ndarray, tgt: np.ndarray, keep: Optional[np.ndarray] = None) -> List[float]:
    """f_k = 1_tgt^T A^k s for k = 1..FLOW_HOPS, A[post, pre] input fractions; keep restricts all nodes."""
    s = src.astype(np.float64)
    if keep is not None:
        s = s * keep
    out = []
    for _ in range(FLOW_HOPS):
        s = A @ s
        if keep is not None:
            s = s * keep
        out.append(float(s[tgt].sum()))
    return out


def through_flow(A: sp.csr_matrix, AT: sp.csr_matrix, src: np.ndarray, tgt: np.ndarray, max_len: int = 3) -> np.ndarray:
    """Per-node flow on source->target paths of length <= max_len that pass through the node as an intermediate."""
    n = A.shape[0]
    fwd = [src.astype(np.float64)]
    bwd = [tgt.astype(np.float64)]
    for _ in range(max_len - 1):
        fwd.append(A @ fwd[-1])   # fwd[a][x]: flow arriving at x after a hops
        bwd.append(AT @ bwd[-1])  # bwd[b][x]: flow from x reaching targets in b hops
    tf = np.zeros(n)
    for a in range(1, max_len):
        for b in range(1, max_len - a + 1):
            tf += fwd[a] * bwd[b]
    return tf


def _pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{100 * x:.2f}%"


def write_report(out_dir: Path, r: dict) -> None:
    L: List[str] = []
    gr = r["graph"]
    L.append("# E.6 Task 1: Full MaleCNS T4/T5 → Readout Pathway Audit\n")
    L.append(f"**Graph:** {gr['neurons']:,} traced neurons, {gr['edges_ge5']:,} directed edges with ≥ 5 synapses (MaleCNS v1.0, `mode1_whole_cns_min5`). Mode 2 = {gr['mode2_neurons']:,} neurons, Mode 3 = {gr['mode3_neurons']:,} ({100 * gr['mode3_neurons'] / gr['neurons']:.2f}% of the traced graph).\n")
    L.append("**Flow measure:** A[post, pre] = fraction of the postsynaptic neuron's input synapses from pre; k-hop flow = 1ᵀ_targets Aᵏ 1_sources. *Retained* = flow when every node on the path (sources, relays, targets) must lie inside the subgraph, divided by full-graph flow.\n")

    L.append("## 1. Reachability (cumulative targets reached within h directed hops)\n")
    L.append("| Sources → targets | Graph | h=1 | h=2 | h=3 | h=4 |")
    L.append("|---|---|---:|---:|---:|---:|")
    for k in ("all_T4T5 -> descending_neurons", "mode3_T4T5_160 -> mode3_readout_731"):
        v = r["hops"][k]
        for gname in ("full_graph", "within_mode2_nodes", "within_mode3_nodes"):
            L.append(f"| {k} | {gname} | " + " | ".join(str(x) for x in v[gname][:4]) + " |")
    L.append("\nT4/T5 never contact a descending neuron directly; every route needs ≥ 2 hops.\n")

    L.append("## 2. How much T4/T5 → descending flow each reduced graph keeps\n")
    L.append("| Sources → targets | full-graph flow (h=1..4) | Mode 2 retained | Mode 3 retained |")
    L.append("|---|---|---|---|")
    for k, v in r["flow"].items():
        L.append(f"| {k} | " + ", ".join(f"{x:.3g}" for x in v["full"]) + " | " + ", ".join(_pct(x) for x in v.get("mode2_retained_frac", [None] * 4)) + " | " + ", ".join(_pct(x) for x in v["mode3_retained_frac"]) + " |")
    fo = r["mode3_T4T5_first_hop_outputs"]
    L.append(f"\nThe 160 T4/T5 neurons kept in Mode 3 send {fo['total_output_synapses_full']:,} output synapses (≥ 5 per edge) in the full graph; **{_pct(fo['retained_in_mode3_frac'])}** land on neurons inside Mode 3 and {_pct(fo['retained_in_mode2_frac'])} inside Mode 2. Main first-hop partners: " + ", ".join(f"{t['type']} {_pct(t['frac'])}" for t in fo["top_post_types"][:10]) + ".\n")

    L.append("## 3. Relay cell types on ≤ 3-hop T4/T5 → DN paths\n")
    L.append("Ranked by the flow passing through each type. *KO drop* = fraction of full-graph ≤ 3-hop (≤ 4-hop) T4/T5 → DN flow lost when every neuron of that type is removed.\n")
    L.append("| Type | Superclass | NT | n | in Mode 2 | in Mode 3 | synapses from T4/T5 | synapses to DN | share of ≤3-hop flow | KO drop ≤3 | KO drop ≤4 |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in r["relay_types_top"]:
        ko3 = "target" if t["is_tgt"] else _pct(t["ko_le3_drop"])
        ko4 = "target" if t["is_tgt"] else _pct(t["ko_le4_drop"])
        L.append(f"| {t['type']} | {t['superclass']} | {t['nt']} | {t['n']} | {t['in_mode2']} | {t['in_mode3']} | {t['syn_from_t4t5']:,.0f} | {t['syn_to_dn']:,.0f} | {_pct(t['share_of_le3hop_flow'])} | {ko3} | {ko4} |")
    L.append("")
    L.append("## 4. Canonical lobula-plate output populations\n")
    L.append("| Family | n full | in Mode 2 | in Mode 3 | synapses from T4/T5 | synapses to DN | share of ≤3-hop T4/T5→DN flow |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for lab, v in r["lobula_plate_inventory"].items():
        L.append(f"| {lab} | {v['n_full']} | {v['n_mode2']} | {v['n_mode3']} | {v['syn_from_t4t5']:,} | {v['syn_to_dn']:,} | {_pct(v['share_le3hop_flow_T4T5_to_DN'])} |")
    L.append("\nShares overlap (a path can cross two relay types), so they do not sum to 100%.\n")

    pv = r["proposed_variant"]
    L.append("## 5. Proposed pathway-preserving variant (rule frozen before any evaluation)\n")
    L.append(f"**Rule:** {pv['rule']}. Sensory T4/T5 stays the Mode 3 set of 160; readout stays the exact Mode 3 set of 731; only intermediate relays are added.\n")
    L.append(f"**Size:** {pv['n_neurons']:,} neurons (+{pv['n_added']:,} over Mode 3), {pv['edges_ge5_within']:,} edges ≥ 5 synapses (Mode 3: {pv['edges_ge5_within_mode3']:,}).\n")
    L.append("Relay types added: " + ", ".join(f"{t['type']} ({t['n']}, {t['nt'][:4]}, KO {_pct(t['ko_le3_drop'])}{', already in Mode 3' if t['already_in_mode3'] else ''})" for t in pv["relay_types"]) + ".\n")
    f1, f2 = pv["flow_mode3T4T5_to_mode3readout"], pv["flow_LC4LPLC2_to_mode3readout"]
    L.append("| Flow (h = 1..4) | Mode 3 retained | Variant retained |")
    L.append("|---|---|---|")
    L.append("| Mode 3 T4/T5 (160) → Mode 3 readout (731) | " + ", ".join(_pct(x) for x in f1["mode3_retained_frac"]) + " | " + ", ".join(_pct(x) for x in f1["variant_retained_frac"]) + " |")
    L.append("| LC4/LPLC2 → Mode 3 readout (control) | " + ", ".join(_pct(x) for x in f2["mode3_retained_frac"]) + " | " + ", ".join(_pct(x) for x in f2["variant_retained_frac"]) + " |")
    L.append(f"\nReadout neurons reached from the 160 T4/T5 within h hops: Mode 3 {pv['hops_mode3T4T5_to_mode3readout_within_mode3'][:4]}, variant {pv['hops_mode3T4T5_to_mode3readout_within_variant'][:4]}.\n")
    L.append("This is a structural statement only. Whether the restored routes transmit motion to the decision must be measured on the dynamics before any navigation evaluation.\n")
    (out_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    W, body, ann = load_graph()
    n = W.shape[0]
    m = masks(ann)
    in2 = subset_mask(body, "mode2_functional_reduced")
    in3 = subset_mask(body, "mode3_realtime_sub")
    tp = ann["type"].fillna("").to_numpy()
    sc = ann["superclass"].fillna("").to_numpy()

    tot_in = np.asarray(W.sum(axis=1)).ravel()
    A = sp.diags(1.0 / np.maximum(tot_in, 1.0)) @ W  # row-normalized: fraction of post's input from pre
    A = A.tocsr()
    AT = A.T.tocsr()
    Wb = W.copy()
    Wb.data[:] = 1.0

    sources = {
        "all_T4T5": m["t4t5"],
        "mode3_T4T5_160": mode_t4t5_mask(body, "mode3_realtime_sub"),
        "mode2_T4T5": mode_t4t5_mask(body, "mode2_functional_reduced"),
    }
    targets = {
        "readout_class_DN_VNC_AN": m["readout_class"],
        "descending_neurons": m["dn"],
        "mode3_readout_731": mode_readout_mask(body, "mode3_realtime_sub"),
    }
    res: dict = {
        "graph": {"neurons": int(n), "edges_ge5": int(W.nnz), "mode2_neurons": int(in2.sum()), "mode3_neurons": int(in3.sum())},
        "source_sizes": {k: int(v.sum()) for k, v in sources.items()},
        "target_sizes": {k: int(v.sum()) for k, v in targets.items()},
        "hops": {},
        "flow": {},
    }

    # Hop reachability: full graph vs graph restricted to Mode 2 / Mode 3 node sets
    for sk in ("all_T4T5", "mode3_T4T5_160"):
        for tk in targets:
            res["hops"][f"{sk} -> {tk}"] = {
                "full_graph": hop_profile(Wb, sources[sk], targets[tk]),
                "within_mode2_nodes": hop_profile(Wb, sources[sk], targets[tk], in2),
                "within_mode3_nodes": hop_profile(Wb, sources[sk], targets[tk], in3),
                "n_targets": int(targets[tk].sum()),
                "n_targets_in_mode3": int((targets[tk] & in3).sum()),
            }

    # Input-normalized flow per hop and retention under node restriction
    for sk in ("all_T4T5", "mode3_T4T5_160"):
        for tk in ("readout_class_DN_VNC_AN", "descending_neurons"):
            f_full = flows(A, sources[sk], targets[tk])
            f2 = flows(A, sources[sk], targets[tk], in2.astype(np.float64))
            f3 = flows(A, sources[sk], targets[tk], in3.astype(np.float64))
            res["flow"][f"{sk} -> {tk}"] = {
                "full": [float(f"{x:.6g}") for x in f_full],
                "mode2_retained_frac": [round(b / a, 4) if a > 0 else None for a, b in zip(f_full, f2)],
                "mode3_retained_frac": [round(b / a, 4) if a > 0 else None for a, b in zip(f_full, f3)],
            }

    # Reference: LC4/LPLC2 (positive control) -> DN flow, same measure
    lc = np.isin(tp, ["LC4", "LPLC2"])
    res["flow"]["LC4_LPLC2 -> descending_neurons"] = {
        "full": [float(f"{x:.6g}") for x in flows(A, lc, m["dn"])],
        "mode3_retained_frac": [round(b / a, 4) if a > 0 else None for a, b in zip(flows(A, lc, m["dn"]), flows(A, lc, m["dn"], in3.astype(np.float64)))],
    }

    # Relay ranking by type on <=3-hop T4/T5 -> DN paths (all T4/T5 as source)
    src, tgt = m["t4t5"], m["dn"]
    tf = through_flow(A, AT, src, tgt, 3)
    total3 = sum(flows(A, src, tgt)[:3])
    t4t5_out = np.asarray(W[:, src].sum(axis=1)).ravel()  # synapses each node receives from T4/T5
    to_dn = np.asarray(W[tgt, :].sum(axis=0)).ravel()      # synapses each node sends to DNs
    import pandas as pd

    df = pd.DataFrame({"type": tp, "superclass": sc, "nt": ann["nt"].to_numpy(), "sign": ann["sign"].to_numpy(),
                       "tf": tf, "in2": in2, "in3": in3, "from_t4t5": t4t5_out, "to_dn": to_dn, "is_src": src, "is_tgt": tgt})
    df.loc[df["type"] == "", "type"] = "(untyped:" + df["superclass"] + ")"
    g = df.groupby("type").agg(
        n=("tf", "size"), flow=("tf", "sum"), in_mode2=("in2", "sum"), in_mode3=("in3", "sum"),
        syn_from_t4t5=("from_t4t5", "sum"), syn_to_dn=("to_dn", "sum"),
        superclass=("superclass", lambda s: s.mode().iat[0] if len(s) else ""),
        nt=("nt", lambda s: s.mode().iat[0] if len(s) else ""), sign=("sign", "mean"),
        is_src=("is_src", "any"), is_tgt=("is_tgt", "any"),
    ).sort_values("flow", ascending=False)
    g["share_of_le3hop_flow"] = g["flow"] / max(total3, 1e-30)
    top = g.head(args.top).copy()

    # Knockout: remove each top relay type (non-source, non-target) and recompute <=3 and <=4-hop flow
    total4 = sum(flows(A, src, tgt))
    ko = {}
    for t in top.index:
        if bool(top.loc[t, "is_src"]) or bool(top.loc[t, "is_tgt"]):
            continue
        keep = (tp != t) if not t.startswith("(untyped:") else ~((df["type"] == t).to_numpy())
        f = flows(A, src, tgt, keep.astype(np.float64))
        ko[t] = {"le3_drop_frac": round(1 - sum(f[:3]) / total3, 4), "le4_drop_frac": round(1 - sum(f) / total4, 4)}
    top["ko_le3_drop"] = [ko.get(t, {}).get("le3_drop_frac") for t in top.index]
    top["ko_le4_drop"] = [ko.get(t, {}).get("le4_drop_frac") for t in top.index]
    res["relay_types_top"] = json.loads(top.reset_index().to_json(orient="records"))
    res["le3_total_flow_T4T5_to_DN"] = total3

    # Canonical lobula-plate output inventory
    inv = {}
    for lab, pat in LP_PATTERNS.items():
        mk = pd.Series(tp).str.contains(pat, regex=True).to_numpy()
        inv[lab] = {
            "n_full": int(mk.sum()), "n_mode2": int((mk & in2).sum()), "n_mode3": int((mk & in3).sum()),
            "syn_from_t4t5": int(t4t5_out[mk].sum()), "syn_to_dn": int(to_dn[mk].sum()),
            "share_le3hop_flow_T4T5_to_DN": round(float(tf[mk].sum() / max(total3, 1e-30)), 4),
            "types": sorted(set(tp[mk]))[:20],
        }
    res["lobula_plate_inventory"] = inv

    # Mode 3 T4/T5: where do their outputs go (first hop) in full graph vs in Mode 3
    s3 = sources["mode3_T4T5_160"]
    post_syn = np.asarray(W[:, s3].sum(axis=1)).ravel()
    tot = post_syn.sum()
    res["mode3_T4T5_first_hop_outputs"] = {
        "total_output_synapses_full": int(tot),
        "retained_in_mode3_frac": round(float(post_syn[in3].sum() / tot), 4),
        "retained_in_mode2_frac": round(float(post_syn[in2].sum() / tot), 4),
        "top_post_types": [
            {"type": t, "synapses": int(v), "frac": round(float(v / tot), 4)}
            for t, v in pd.Series(post_syn, index=tp).groupby(level=0).sum().sort_values(ascending=False).head(15).items()
        ],
    }

    # Proposed pathway-preserving variant (rule frozen here, before any navigation evaluation):
    #   V = Mode 3 nodes  U  every neuron of each relay type whose removal drops the full-graph
    #   <=3-hop T4/T5 -> DN flow by >= KO_THRESHOLD, excluding source (T4/T5) and target (DN) types.
    #   Readout stays the exact Mode 3 readout set (731), sensory T4/T5 stays the Mode 3 160.
    KO_THRESHOLD = 0.01
    all_types = g[(~g["is_src"]) & (~g["is_tgt"])].index
    ko_all = {}
    for t in all_types[: max(args.top, 60)]:  # ranked by through-flow; lower-ranked types cannot reach the threshold
        keep = ~((df["type"] == t).to_numpy())
        f = flows(A, src, tgt, keep.astype(np.float64))
        ko_all[t] = 1 - sum(f[:3]) / total3
    relay_types = sorted([t for t, v in ko_all.items() if v >= KO_THRESHOLD], key=lambda t: -ko_all[t])
    add = df["type"].isin(relay_types).to_numpy()
    variant = in3 | add
    s3 = sources["mode3_T4T5_160"]
    r3 = targets["mode3_readout_731"]
    f_full = flows(A, s3, r3)
    f_m3 = flows(A, s3, r3, in3.astype(np.float64))
    f_v = flows(A, s3, r3, variant.astype(np.float64))
    f_lc_full = flows(A, lc, r3)
    f_lc_v = flows(A, lc, r3, variant.astype(np.float64))
    f_lc_m3 = flows(A, lc, r3, in3.astype(np.float64))
    res["proposed_variant"] = {
        "rule": f"Mode3 U all neurons of non-source/non-target types whose knockout drops full-graph <=3-hop T4/T5->DN flow by >= {KO_THRESHOLD:.0%}",
        "relay_types": [{"type": t, "ko_le3_drop": round(ko_all[t], 4), "n": int((df["type"] == t).sum()),
                         "nt": str(g.loc[t, "nt"]), "already_in_mode3": int(g.loc[t, "in_mode3"])} for t in relay_types],
        "n_neurons": int(variant.sum()),
        "n_added": int((variant & ~in3).sum()),
        "edges_ge5_within": int(W[variant][:, variant].nnz),
        "edges_ge5_within_mode3": int(W[in3][:, in3].nnz),
        "flow_mode3T4T5_to_mode3readout": {
            "full": [float(f"{x:.6g}") for x in f_full],
            "mode3_retained_frac": [round(b / a, 4) if a > 0 else None for a, b in zip(f_full, f_m3)],
            "variant_retained_frac": [round(b / a, 4) if a > 0 else None for a, b in zip(f_full, f_v)],
        },
        "flow_LC4LPLC2_to_mode3readout": {
            "mode3_retained_frac": [round(b / a, 4) if a > 0 else None for a, b in zip(f_lc_full, f_lc_m3)],
            "variant_retained_frac": [round(b / a, 4) if a > 0 else None for a, b in zip(f_lc_full, f_lc_v)],
        },
        "hops_mode3T4T5_to_mode3readout_within_variant": hop_profile(Wb, s3, r3, variant),
        "hops_mode3T4T5_to_mode3readout_within_mode3": hop_profile(Wb, s3, r3, in3),
    }

    res["meta"] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "inputs_sha256": {p.name: _sha(p) for p in (CACHE / "mode1_whole_cns_min5.npz", CACHE / "mode1_whole_cns_nodes.npz",
                                                    CACHE / "mode2_functional_reduced.npz", CACHE / "mode3_realtime_sub.npz")},
        "script_sha256": _sha(Path(__file__)),
    }
    (out_dir / "relay_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_report(out_dir, res)
    print(json.dumps({k: res[k] for k in ("graph", "source_sizes", "target_sizes")}, indent=1))
    print(f"[relay audit] written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
