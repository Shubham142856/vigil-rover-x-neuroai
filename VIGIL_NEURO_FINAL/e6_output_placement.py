#!/usr/bin/env python3
"""E.6 Task 2: output-placement audit (graph analysis only, no dynamics, no training).

Question: is the frozen Mode 3 readout set (731 neurons = every DN, VNC and AN neuron that
happened to be in Mode 3) poorly positioned to receive what the 26 restored lobula-plate relay
types carry?

Uses the whole traced MaleCNS v1.0 graph (>= 5 synapses per edge, W[post, pre]) and the frozen
graphs mode3_realtime_sub / mode3_motion_relay_v1 / mode3_size_ctrl_v1. Reports:
  1. what the 731 readout neurons are (DN / VNC / AN, literature function labels);
  2. where relay -> DN synapses land: on readout DNs, on DNs inside the graph but not read out,
     or on DNs absent from the graph (LC4/LPLC2 -> DN as the comparison);
  3. the named DNp01-06 / DNp11 types: direct inputs (synapses, input fraction, sign), 2-hop
     input-normalized flow from T4/T5 and LC4/LPLC2, hop distance within the variant;
  4. a structural counterfactual: T4/T5 and LC4/LPLC2 flow reaching (a) the current readout and
     (b) DNs outside it, when those DNs are allowed into the variant with their real edges only.

Function labels come from dnan_cluster_function_20260509.csv (published annotations); they are
reported, not assumed. Nothing here selects neurons by navigation or transmission outcomes.

Run:  .\\malecns-python.ps1 VIGIL_NEURO_FINAL\\e6_output_placement.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse as sp

import e6_relay_audit as ra

ROOT = ra.ROOT
CACHE = ra.CACHE
DATA = ra.DATA
DEFAULT_OUT = ROOT / "runs" / "e6-output-placement-v1"
NAMED_DN = ["DNp01", "DNp02", "DNp03", "DNp04", "DNp05", "DNp06", "DNp11"]
GRAPHS = {"Mode3": "mode3_realtime_sub", "Variant": "mode3_motion_relay_v1", "SizeCtrl": "mode3_size_ctrl_v1"}
HOPS = 4


def load_sub(name: str) -> dict:
    with np.load(CACHE / f"{name}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def bfs_dist(Wb: sp.csr_matrix, src: np.ndarray, allow: np.ndarray, max_hops: int = 8) -> np.ndarray:
    """Directed hop distance pre -> post from any source node, through allowed nodes only (-1 = unreached)."""
    dist = np.full(len(src), -1, dtype=np.int32)
    front = src & allow
    dist[front] = 0
    for k in range(1, max_hops + 1):
        nxt = ((Wb @ front.astype(np.float32)) > 0) & (dist < 0) & allow
        if not nxt.any():
            break
        dist[nxt] = k
        front = nxt
    return dist


def node_flow(A: sp.csr_matrix, src: np.ndarray, keep: Optional[np.ndarray] = None, hops: int = HOPS) -> List[np.ndarray]:
    """Per-node input-normalized flow after h = 1..hops steps (A[post, pre]); keep restricts every node on the path."""
    s = src.astype(np.float64)
    if keep is not None:
        s = s * keep
    out = []
    for _ in range(hops):
        s = A @ s
        if keep is not None:
            s = s * keep
        out.append(s.copy())
    return out


def _r(x: float, n: int = 4) -> float:
    return float(round(float(x), n))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    W, body, ann = ra.load_graph()
    n = W.shape[0]
    mk = ra.masks(ann)
    tp = ann["type"].fillna("").to_numpy()
    sc = ann["superclass"].fillna("").to_numpy()
    sign = ann["sign"].to_numpy(dtype=np.float64)
    nt = ann["nt"].to_numpy()

    audit = json.loads((ROOT / "runs" / "e6-relay-audit-v1" / "relay_audit.json").read_text(encoding="utf-8"))
    relay_types_all = [t["type"] for t in audit["proposed_variant"]["relay_types"]]
    relay_types = [t for t in relay_types_all if t != "LPLC2"]  # LPLC2 is already a Mode 3 looming input
    relay = np.isin(tp, relay_types)
    dn = mk["dn"]
    t4t5_all = mk["t4t5"]

    fun = pd.read_csv(DATA / "supplemental" / "dnan_cluster_function_20260509.csv")
    fun["bodyId"] = fun["bodyId"].astype(np.int64)
    fun_by_body = dict(zip(fun["bodyId"], fun["function"].fillna("").astype(str)))
    ref_by_type = fun.groupby("type")["reference"].agg(lambda s: "; ".join(sorted(set(map(str, s.dropna())))))
    fun_by_type = fun.groupby("type")["function"].agg(lambda s: "; ".join(sorted(set(map(str, s.dropna())))))

    subs = {k: load_sub(v) for k, v in GRAPHS.items()}
    node = {k: np.isin(body, s["body_ids"]) for k, s in subs.items()}
    readout = np.isin(body, subs["Mode3"]["body_ids"][subs["Mode3"]["readout_idx"]])
    for k, s in subs.items():  # all three graphs share the exact same readout bodies
        assert np.array_equal(np.sort(s["body_ids"][s["readout_idx"]]), np.sort(subs["Mode3"]["body_ids"][subs["Mode3"]["readout_idx"]])), k
    t4t5_160 = np.isin(body, subs["Mode3"]["body_ids"][subs["Mode3"]["group_t4t5_directional_motion"].astype(bool)])
    loom_311 = np.isin(body, subs["Mode3"]["body_ids"][subs["Mode3"]["group_lc4_lplc2_looming"].astype(bool)])

    tot_in = np.asarray(W.sum(axis=1)).ravel()
    A = (sp.diags(1.0 / np.maximum(tot_in, 1.0)) @ W).tocsr()
    Wb = W.copy()
    Wb.data[:] = 1.0

    res: Dict = {"relay_types_26": relay_types, "n_relay_neurons_full_graph": int(relay.sum())}

    # ---------- 1. What the 731 readout neurons are ----------
    cat = np.where(dn, "DN", np.where(mk["vnc"], "VNC", np.where(mk["an"], "AN", "other")))
    ro_idx = np.flatnonzero(readout)
    ro_fun = pd.Series([fun_by_body.get(int(b), "") for b in body[ro_idx]])
    dn_ro = readout & dn
    res["readout_composition"] = {
        "n_readout": int(readout.sum()),
        "by_class": {c: int((cat[ro_idx] == c).sum()) for c in ("DN", "VNC", "AN", "other")},
        "dn_in_readout": int(dn_ro.sum()), "dn_total_full_graph": int(dn.sum()),
        "readout_dn_with_function_label": int(sum(1 for b in body[np.flatnonzero(dn_ro)] if fun_by_body.get(int(b), ""))),
        "readout_function_labels_top": {str(k): int(v) for k, v in ro_fun[ro_fun != ""].value_counts().head(15).items()},
        "vnc_superclasses": {str(k): int(v) for k, v in pd.Series(sc[readout & mk["vnc"]]).value_counts().items()},
        "an_superclasses": {str(k): int(v) for k, v in pd.Series(sc[readout & mk["an"]]).value_counts().items()},
    }

    # ---------- 2. Where relay -> DN synapses land ----------
    dn_idx = np.flatnonzero(dn)
    Wdn = W[dn_idx].tocsr()  # rows: DNs, cols: all presynaptic

    def into_dn(pre_mask: np.ndarray) -> np.ndarray:
        return np.asarray(Wdn @ pre_mask.astype(np.float64)).ravel()

    syn_relay = into_dn(relay)
    syn_relay_exc = into_dn(relay & (sign > 0))
    syn_relay_inh = into_dn(relay & (sign < 0))
    syn_loom = into_dn(np.isin(tp, ["LC4", "LPLC2"]))
    syn_t4t5 = into_dn(t4t5_all)
    dn_tot_in = tot_in[dn_idx]
    in_ro = readout[dn_idx]
    in_var = node["Variant"][dn_idx]

    def landing(v: np.ndarray) -> dict:
        tot = float(v.sum())
        return {"total_synapses": int(tot),
                "on_readout_DNs": _r(v[in_ro].sum() / tot) if tot else None,
                "on_DNs_in_variant_not_read_out": _r(v[in_var & ~in_ro].sum() / tot) if tot else None,
                "on_DNs_absent_from_variant": _r(v[~in_var].sum() / tot) if tot else None,
                "n_DNs_receiving_ge5": int((v >= 5).sum()),
                "n_of_those_in_readout": int(((v >= 5) & in_ro).sum())}

    res["dn_landing"] = {"relay26_to_DN": landing(syn_relay), "relay26_exc_to_DN": landing(syn_relay_exc),
                         "relay26_inh_to_DN": landing(syn_relay_inh), "LC4_LPLC2_to_DN": landing(syn_loom),
                         "T4T5_direct_to_DN": landing(syn_t4t5)}

    # per DN type, ranked by synapses received from relays
    relay_idx = np.flatnonzero(relay)
    Wdr = Wdn[:, relay_idx].tocsc()
    rel_tp = tp[relay_idx]
    df = pd.DataFrame({"type": tp[dn_idx], "syn_relay": syn_relay, "exc": syn_relay_exc, "inh": syn_relay_inh,
                       "loom": syn_loom, "tot_in": dn_tot_in, "in_ro": in_ro, "in_var": in_var})
    df["frac_relay"] = df["syn_relay"] / np.maximum(df["tot_in"], 1)
    df["frac_loom"] = df["loom"] / np.maximum(df["tot_in"], 1)
    rows = []
    for t, g in df.groupby("type"):
        if g["syn_relay"].sum() <= 0:
            continue
        sub_rows = g.index.to_numpy()
        per_rel = pd.Series(np.asarray(Wdr[sub_rows].sum(axis=0)).ravel(), index=rel_tp).groupby(level=0).sum().sort_values(ascending=False)
        rows.append({"type": t, "n": int(len(g)), "n_in_readout": int(g["in_ro"].sum()), "n_in_variant": int(g["in_var"].sum()),
                     "syn_from_relays": int(g["syn_relay"].sum()),
                     "mean_input_frac_from_relays": _r(g["frac_relay"].mean()),
                     "relay_exc_share": _r(g["exc"].sum() / max(g["syn_relay"].sum(), 1)),
                     "relay_inh_share": _r(g["inh"].sum() / max(g["syn_relay"].sum(), 1)),
                     "mean_input_frac_from_LC4_LPLC2": _r(g["frac_loom"].mean()),
                     "top_relay_inputs": {str(k): int(v) for k, v in per_rel.head(3).items() if v > 0},
                     "function_label": fun_by_type.get(t, "")})
    rows.sort(key=lambda r: -r["syn_from_relays"])
    res["dn_types_by_relay_input"] = rows[:40]
    res["dn_types_receiving_relays_total"] = len(rows)
    # same list ranked by input fraction (how much of the DN's drive is relay drive), types with >= 100 relay synapses
    rows_f = sorted([r for r in rows if r["syn_from_relays"] >= 100], key=lambda r: -r["mean_input_frac_from_relays"])
    res["dn_types_by_relay_input_fraction"] = rows_f[:25]

    # ---------- 3. Named descending neurons ----------
    f_t4_full = node_flow(A, t4t5_160)
    f_lm_full = node_flow(A, loom_311)
    f_t4_var = node_flow(A, t4t5_160, node["Variant"].astype(np.float64))
    f_lm_var = node_flow(A, loom_311, node["Variant"].astype(np.float64))
    f_t4_m3 = node_flow(A, t4t5_160, node["Mode3"].astype(np.float64))
    dist_var = bfs_dist(Wb, t4t5_160, node["Variant"])
    dist_m3 = bfs_dist(Wb, t4t5_160, node["Mode3"])
    named = {}
    for t in NAMED_DN:
        m = tp == t
        idx = np.flatnonzero(m)
        if not len(idx):
            named[t] = {"present": False}
            continue
        Wt = W[idx]
        pre_syn = np.asarray(Wt.sum(axis=0)).ravel()
        by_type = pd.Series(pre_syn, index=tp).groupby(level=0).sum().sort_values(ascending=False)
        rel_syn = float(pre_syn[relay].sum())
        tin = float(tot_in[idx].sum())

        def fl(f: List[np.ndarray]) -> List[float]:
            return [float(f"{x[idx].mean():.3g}") for x in f]

        named[t] = {
            "present": True, "n": int(len(idx)), "in_mode3": int(node["Mode3"][idx].sum()), "in_readout": int(readout[idx].sum()),
            "function_label": fun_by_type.get(t, ""), "reference": ref_by_type.get(t, ""),
            "total_input_synapses_per_neuron": _r(tin / len(idx), 1),
            "from_relays": {"synapses": int(rel_syn), "input_frac": _r(rel_syn / max(tin, 1)),
                            "exc_synapses": int(pre_syn[relay & (sign > 0)].sum()), "inh_synapses": int(pre_syn[relay & (sign < 0)].sum()),
                            "top_relay_types": {str(k): int(v) for k, v in by_type[by_type.index.isin(relay_types)].head(4).items() if v > 0}},
            "from_LC4_LPLC2": {"synapses": int(pre_syn[np.isin(tp, ["LC4", "LPLC2"])].sum()),
                               "input_frac": _r(pre_syn[np.isin(tp, ["LC4", "LPLC2"])].sum() / max(tin, 1))},
            "from_T4T5_direct": int(pre_syn[t4t5_all].sum()),
            "top_input_types": [{"type": str(k), "synapses": int(v), "nt": str(pd.Series(nt[tp == k]).mode().iat[0]) if (tp == k).any() else ""}
                                for k, v in by_type.head(6).items()],
            "flow_T4T5_160_h1_4": {"full_graph": fl(f_t4_full), "within_variant": fl(f_t4_var), "within_mode3": fl(f_t4_m3)},
            "flow_LC4_LPLC2_311_h1_4": {"full_graph": fl(f_lm_full), "within_variant": fl(f_lm_var)},
            "hop_from_T4T5_160": {"within_variant": sorted(set(int(x) for x in dist_var[idx])),
                                  "within_mode3": sorted(set(int(x) for x in dist_m3[idx]))},
        }
    res["named_dn"] = named

    # ---------- 4. Structural counterfactual: current readout vs DNs outside it ----------
    def flow_tot(src: np.ndarray, keep: np.ndarray, tgt: np.ndarray) -> List[float]:
        return [float(x[tgt].sum()) for x in node_flow(A, src, keep.astype(np.float64))]

    cf = {}
    for gname in ("Mode3", "Variant", "SizeCtrl"):
        keep = node[gname]
        keep_dn = keep | dn
        t_cur = flow_tot(t4t5_160, keep, readout)
        l_cur = flow_tot(loom_311, keep, readout)
        out_dn = dn & ~readout
        t_out = flow_tot(t4t5_160, keep_dn, out_dn)
        l_out = flow_tot(loom_311, keep_dn, out_dn)
        t_cur_dn = flow_tot(t4t5_160, keep_dn, readout)
        l_cur_dn = flow_tot(loom_311, keep_dn, readout)
        cf[gname] = {
            "current_readout_731": {"T4T5": [float(f"{x:.4g}") for x in t_cur], "LC4": [float(f"{x:.4g}") for x in l_cur],
                                    "T4T5_over_LC4_sum": _r(sum(t_cur) / max(sum(l_cur), 1e-30))},
            "graph_plus_all_DNs__to_current_readout": {"T4T5": [float(f"{x:.4g}") for x in t_cur_dn], "LC4": [float(f"{x:.4g}") for x in l_cur_dn]},
            "graph_plus_all_DNs__to_DNs_not_read_out": {"n_targets": int(out_dn.sum()),
                                                        "T4T5": [float(f"{x:.4g}") for x in t_out], "LC4": [float(f"{x:.4g}") for x in l_out],
                                                        "T4T5_over_LC4_sum": _r(sum(t_out) / max(sum(l_out), 1e-30))},
        }
    res["placement_counterfactual"] = cf

    # concentration of T4/T5 flow over the current readout within the variant
    per = sum(f_t4_var)[readout]
    per_l = sum(f_lm_var)[readout]
    order = np.sort(per)[::-1]
    c = np.cumsum(order) / max(order.sum(), 1e-30)
    ro_types = tp[readout]
    top_ro = pd.Series(per, index=ro_types).groupby(level=0).sum().sort_values(ascending=False)
    res["readout_flow_concentration_variant"] = {
        "readout_with_nonzero_T4T5_flow_h1_4": int((per > 0).sum()),
        "n_neurons_for_50pct": int(np.searchsorted(c, 0.5) + 1), "n_neurons_for_90pct": int(np.searchsorted(c, 0.9) + 1),
        "top_readout_types_by_T4T5_flow": [{"type": str(k), "share": _r(v / max(per.sum(), 1e-30)),
                                            "class": str(pd.Series(cat[readout][ro_types == k]).mode().iat[0])} for k, v in top_ro.head(12).items()],
        "T4T5_flow_share_by_class": {cl: _r(per[cat[readout] == cl].sum() / max(per.sum(), 1e-30)) for cl in ("DN", "VNC", "AN")},
        "LC4_flow_share_by_class": {cl: _r(per_l[cat[readout] == cl].sum() / max(per_l.sum(), 1e-30)) for cl in ("DN", "VNC", "AN")},
    }

    # ---------- 5. Proposed follow-up readout (rule frozen here; structural prediction only) ----------
    # Arm "RelayDN": Variant + every DN absent from the Variant that receives >= 1 relay edge (>= 5 synapses).
    #   Readout = 731 minus K ascending neurons (fixed-seed draw; ANs are feedback, not motor output)
    #   plus the K new relay-fed DNs, so readout size and decoder capacity are unchanged.
    # Arm "CtrlDN": same, but the K added DNs receive no relay edge and are matched one-to-one on total
    #   input synapses (nearest unused). Same K ANs dropped. Same node count as RelayDN.
    var_n = node["Variant"]
    relay_edge = (np.asarray(Wdn @ relay.astype(np.float64)).ravel() >= 5)  # any >=5-syn edge: W entries are >=5 already
    new_dn = dn_idx[relay_edge & ~var_n[dn_idx]]
    pool = dn_idx[(syn_relay == 0) & ~var_n[dn_idx]]
    rng = np.random.default_rng(0)
    pool = pool[np.lexsort((rng.random(len(pool)), tot_in[pool]))]
    used = np.zeros(len(pool), bool)
    ctrl_dn = []
    for t_ in new_dn[np.argsort(tot_in[new_dn])]:
        j = int(np.searchsorted(tot_in[pool], tot_in[t_]))
        lo, hi = j - 1, j
        while lo >= 0 and used[lo]:
            lo -= 1
        while hi < len(pool) and used[hi]:
            hi += 1
        best = min([x for x in (lo, hi) if 0 <= x < len(pool)], key=lambda x: abs(tot_in[pool[x]] - tot_in[t_]))
        used[best] = True
        ctrl_dn.append(pool[best])
    ctrl_dn = np.asarray(ctrl_dn)
    K = len(new_dn)
    an_ro = np.flatnonzero(readout & mk["an"])
    drop_an = np.sort(np.random.default_rng(0).choice(an_ro, size=min(K, len(an_ro)), replace=False))

    def mask_of(ix: np.ndarray) -> np.ndarray:
        m_ = np.zeros(n, bool)
        m_[ix] = True
        return m_

    arms = {"Variant_original_readout": (var_n, readout)}
    base_ro = readout & ~mask_of(drop_an)
    arms["RelayDN"] = (var_n | mask_of(new_dn), base_ro | mask_of(new_dn))
    arms["CtrlDN"] = (var_n | mask_of(ctrl_dn), base_ro | mask_of(ctrl_dn))
    arms["Mode3_original_readout"] = (node["Mode3"], readout)
    pred = {}
    for a, (keep, ro) in arms.items():
        t_ = flow_tot(t4t5_160, keep, ro)
        l_ = flow_tot(loom_311, keep, ro)
        pred[a] = {"n_nodes": int(keep.sum()), "n_readout": int(ro.sum()),
                   "T4T5_h1_4": [float(f"{x:.4g}") for x in t_], "LC4_h1_4": [float(f"{x:.4g}") for x in l_],
                   "T4T5_sum": float(f"{sum(t_):.4g}"), "LC4_sum": float(f"{sum(l_):.4g}"),
                   "T4T5_over_LC4": _r(sum(t_) / max(sum(l_), 1e-30))}
    for a in ("RelayDN", "CtrlDN"):
        pred[a]["T4T5_vs_variant"] = _r(pred[a]["T4T5_sum"] / pred["Variant_original_readout"]["T4T5_sum"], 3)
        pred[a]["LC4_vs_variant"] = _r(pred[a]["LC4_sum"] / pred["Variant_original_readout"]["LC4_sum"], 3)
    res["followup_design"] = {
        "K_new_relay_fed_DNs": int(K),
        "new_dn_types": {str(k): int(v) for k, v in pd.Series(tp[new_dn]).value_counts().items()},
        "ctrl_dn_types_top": {str(k): int(v) for k, v in pd.Series(tp[ctrl_dn]).value_counts().head(20).items()},
        "input_synapse_quantiles_new_vs_ctrl": [np.percentile(tot_in[new_dn], [10, 50, 90]).round(0).tolist(),
                                                np.percentile(tot_in[ctrl_dn], [10, 50, 90]).round(0).tolist()],
        "dropped_AN_body_ids": body[drop_an].tolist(),
        "new_dn_body_ids": body[new_dn].tolist(), "ctrl_dn_body_ids": body[ctrl_dn].tolist(),
        "structural_prediction": pred,
    }

    res["meta"] = {"created_at": datetime.now().isoformat(timespec="seconds"), "script_sha256": ra._sha(Path(__file__)),
                   "inputs_sha256": {p.name: ra._sha(p) for p in [CACHE / "mode1_whole_cns_min5.npz", CACHE / "mode1_whole_cns_nodes.npz"]
                                     + [CACHE / f"{v}.npz" for v in GRAPHS.values()]
                                     + [DATA / "supplemental" / "dnan_cluster_function_20260509.csv"]}}
    (out / "output_placement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    fd = {k: v for k, v in res["followup_design"].items() if not k.endswith("body_ids")}
    print(json.dumps(fd, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
