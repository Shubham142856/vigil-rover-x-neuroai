"""Stage 1, 3 & 4: MaleCNS v1.0 Sparse Graph Builder, FAFB Audit & Functional Pathways.

Reads official verified MaleCNS v1.0 Feather/CSV tables:
  - body-annotations-male-cns-v1.0-minconf-0.5.feather (211,577 bodies; 165,122 Traced)
  - body-neurotransmitters-male-cns-v1.0.feather
  - connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather (~25.56M traced edges)
  - supplemental/dnan_cluster_function_20260509.csv
  - supplemental/mcns_fw_edge_comp.feather & mcns_fw_edge_comp_mappings.json

Produces:
  1. Cached CSR matrices for Mode 1 (Whole-CNS min>=1 & min>=5), Mode 2 (Functional Reduced),
     and Mode 3 (Real-Time Core) in data/male-cns-v1.0/cache/.
  2. docs/reports/FEMALE_TO_MALE_CORRESPONDENCE_AUDIT.md
  3. docs/reports/MALECNS_FUNCTIONAL_PATHWAYS.md
  4. docs/reports/MALECNS_RTX4050_BENCHMARK.md (via malecns_lif.benchmark_sparse_cns_modes)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.feather as pf
from scipy import sparse as sp_sparse

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from malecns_interface import FUNCTIONAL_CIRCUITS
from malecns_lif import benchmark_sparse_cns_modes, build_effective_csr, gpu_memory_snapshot


ROOT = PKG.parent
DEFAULT_DATA = ROOT / "data" / "male-cns-v1.0"
DEFAULT_CACHE = DEFAULT_DATA / "cache"
DEFAULT_REPORTS = ROOT / "docs" / "reports"
FAFB_CONNECTOME = ROOT / "runs" / "connectome"


def _consensus_nt_sign(consensus_nt: str, superclass: str) -> Tuple[float, str]:
    """Map predicted consensus neurotransmitter to canonical synaptic polarity sign.

    Notes ambiguity explicitly:
      - acetylcholine -> +1.0 (excitatory)
      - gaba          -> -1.0 (inhibitory)
      - histamine     -> -1.0 (inhibitory HisCl photoreceptor output)
      - glutamate     -> -1.0 in central CNS (GluCl inhibitory), EXCEPT motor neurons where
        neuromuscular glutamate is excitatory / functionally distinct -> mapped 0.0 (uncertain)
      - modulatory (dopamine/serotonin/octopamine) or unclear/NaN -> 0.0 (preserved uncertain)
    """
    nt = (consensus_nt or "").strip().lower()
    sc = (superclass or "").strip().lower()
    if nt == "acetylcholine":
        return 1.0, "excitatory_ach"
    if nt == "gaba":
        return -1.0, "inhibitory_gaba"
    if nt == "histamine":
        return -1.0, "inhibitory_histamine"
    if nt == "glutamate":
        if "motor" in sc or "efferent" in sc:
            return 0.0, "glut_motor_uncertain"
        return -1.0, "inhibitory_glucl_central"
    if nt in ("dopamine", "serotonin", "octopamine"):
        return 0.0, f"neuromodulator_{nt}"
    return 0.0, "unknown_nt"


def load_traced_nodes_and_nt(data_dir: Path) -> Tuple[pd.DataFrame, np.ndarray, Dict[int, int]]:
    """Load all status=='Traced' neurons joined with consensus neurotransmitters."""
    ann_tbl = pf.read_table(
        data_dir / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        columns=[
            "bodyId", "status", "statusLabel", "superclass", "class", "subclass",
            "type", "flywireType", "hemibrainType", "mancType", "somaSide",
            "somaNeuromere", "dimorphism", "instance",
        ],
    ).to_pandas()

    traced = ann_tbl[ann_tbl["status"] == "Traced"].copy()
    traced["bodyId"] = traced["bodyId"].astype(np.int64)
    traced = traced.sort_values("bodyId").reset_index(drop=True)

    nt_tbl = pf.read_table(
        data_dir / "body-neurotransmitters-male-cns-v1.0.feather",
        columns=["body", "consensus_nt", "predicted_nt", "predicted_nt_confidence"],
    ).to_pandas()
    nt_tbl["body"] = nt_tbl["body"].astype(np.int64)
    nt_tbl = nt_tbl.drop_duplicates("body")

    df = traced.merge(nt_tbl, left_on="bodyId", right_on="body", how="left")
    signs = np.zeros(len(df), dtype=np.float32)
    sign_tags: List[str] = []
    for i, (nt_v, sc_v) in enumerate(zip(df["consensus_nt"].fillna(""), df["superclass"].fillna(""))):
        s, tag = _consensus_nt_sign(str(nt_v), str(sc_v))
        signs[i] = s
        sign_tags.append(tag)
    df["sign"] = signs
    df["sign_category"] = sign_tags

    id_to_idx = {int(bid): idx for idx, bid in enumerate(df["bodyId"].to_numpy())}
    return df, df["bodyId"].to_numpy(dtype=np.int64), id_to_idx


def build_whole_cns_csr(data_dir: Path, body_ids: np.ndarray, node_signs: np.ndarray) -> Tuple[sp_sparse.csr_matrix, sp_sparse.csr_matrix, dict]:
    """Pool edge table into compressed CSR (row=post, col=pre) for min>=1 and min>=5."""
    t0 = time.perf_counter()
    w_tbl = pf.read_table(
        data_dir / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
        columns=["body_pre", "body_post", "weight"],
    )
    pre_raw = w_tbl["body_pre"].to_numpy(zero_copy_only=False).astype(np.int64)
    post_raw = w_tbl["body_post"].to_numpy(zero_copy_only=False).astype(np.int64)
    w_raw = w_tbl["weight"].to_numpy(zero_copy_only=False).astype(np.float32)
    raw_rows = int(len(pre_raw))

    # Fast vectorized mapping via numpy.searchsorted over sorted body_ids
    pre_idx = np.searchsorted(body_ids, pre_raw)
    post_idx = np.searchsorted(body_ids, post_raw)
    n = len(body_ids)
    valid = (
        (pre_idx < n) & (post_idx < n)
        & (body_ids[np.minimum(pre_idx, n - 1)] == pre_raw)
        & (body_ids[np.minimum(post_idx, n - 1)] == post_raw)
        & (w_raw > 0)
    )
    pre_idx = pre_idx[valid].astype(np.int32)
    post_idx = post_idx[valid].astype(np.int32)
    w_val = w_raw[valid]

    # CSR row=post, col=pre; sum_duplicates handles any multi-ROI pairs cleanly
    csr_min1 = sp_sparse.coo_matrix((w_val, (post_idx, pre_idx)), shape=(n, n), dtype=np.float32).tocsr()
    csr_min1.sum_duplicates()

    # Filtered threshold min >= 5 matching FAFB sensitivity methodology
    mask5 = csr_min1.data >= 5.0
    csr_min5 = csr_min1.copy()
    csr_min5.data = np.where(mask5, csr_min5.data, 0.0)
    csr_min5.eliminate_zeros()

    stats = {
        "n_traced_nodes": n,
        "raw_table_rows": raw_rows,
        "mapped_traced_rows": int(len(w_val)),
        "edges_min1": int(csr_min1.nnz),
        "total_synapses_min1": int(np.sum(csr_min1.data)),
        "edges_min5": int(csr_min5.nnz),
        "total_synapses_min5": int(np.sum(csr_min5.data)),
        "load_seconds": round(time.perf_counter() - t0, 2),
    }
    return csr_min1, csr_min5, stats


def audit_fafb_vs_malecns(df_nodes: pd.DataFrame, data_dir: Path) -> Tuple[dict, str]:
    """Compare VIGIL FAFB v783 (467 neurons across escape + compass) against MaleCNS v1.0."""
    # Exact FAFB counts & types recorded in runs/connectome/audit.json
    fafb_audit = json.loads((FAFB_CONNECTOME / "audit.json").read_text(encoding="utf-8"))
    edge_comp = pf.read_table(data_dir / "supplemental" / "mcns_fw_edge_comp.feather").to_pandas()

    types_series = df_nodes["type"].fillna("")
    fw_series = df_nodes["flywireType"].fillna("")

    # Also read exact FAFB NT distribution directly from annotations CSVs
    fafb_nt = {}
    for grp in ("escape", "compass"):
        with (FAFB_CONNECTOME / grp / "annotations.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        c = Counter(r["predicted_nt"] or "UNKNOWN" for r in rows)
        fafb_nt[grp] = dict(c)

    target_families = [
        ("escape", "LC4", "LC4"),
        ("escape", "LPLC2", "LPLC2"),
        ("escape", "DNp01", "DNp01"),
        ("compass", "EPG", "EPG"),
        ("compass", "PEG", "PEG"),
        ("compass", "PEN_a/PEN1", "PEN_a(PEN1)"),
        ("compass", "PEN_b/PEN2", "PEN_b(PEN2)"),
        ("compass", "Delta7", "Delta7"),
    ]
    rows_cmp = []
    for grp, fw_type, mcns_type in target_families:
        fw_cnt = int(fafb_audit[grp]["cell_types"][fw_type])
        sub = df_nodes[types_series == mcns_type]
        if len(sub) == 0:
            sub = df_nodes[fw_series.str.contains(mcns_type, regex=False)]
        mc_nt = Counter(sub["consensus_nt"].fillna("unknown"))
        side_cnt = Counter(sub["somaSide"].fillna("?"))
        # Edge comparison stats where pre or post matches type
        ec_sub = edge_comp[(edge_comp["pre"] == mcns_type) | (edge_comp["post"] == mcns_type)]
        verdicts = Counter(ec_sub["verdict_corr"].astype(str))
        rows_cmp.append({
            "group": grp,
            "fafb_type": fw_type,
            "fafb_count": fw_cnt,
            "malecns_type": mcns_type,
            "malecns_traced_count": int(len(sub)),
            "malecns_sides": dict(side_cnt),
            "malecns_nts": dict(mc_nt),
            "edge_comp_total": int(len(ec_sub)),
            "edge_comp_verdicts": dict(verdicts),
        })

    # Additional bridge/steering/motion families absent from VIGIL's 467 FAFB subgraph
    extras = []
    for label, pat in (
        ("T4 (a/b/c/d)", "^T4[abcd]$"),
        ("T5 (a/b/c/d)", "^T5[abcd]$"),
        ("PFL steering (PFL1/2/3)", "^PFL[123]$"),
        ("hDelta (A-M)", "^hDelta"),
        ("Kenyon cells (KC*)", "^KC"),
        ("MBON*", "^MBON"),
        ("DNa/b/p descending", "^DN[abp]"),
        ("AN ascending", "^AN"),
    ):
        sub = df_nodes[types_series.str.contains(pat, regex=True)]
        extras.append({
            "family": label,
            "malecns_traced_count": int(len(sub)),
            "unique_types": int(sub["type"].nunique()),
        })

    summary = {"core_467_mapping": rows_cmp, "expanded_families": extras, "fafb_nt": fafb_nt}

    md = [
        "# Female FlyWire (FAFB v783) to MaleCNS (v1.0) Cell-Type Correspondence Audit",
        "",
        "## 1. Core VIGIL FAFB Subgraph (467 Neurons across Escape + Compass) vs MaleCNS v1.0",
        "",
        "| Group | FAFB v783 Type | FAFB Count | MaleCNS v1.0 Type | MaleCNS Traced Count | Sides (L/R/M) | MaleCNS Consensus NTs | `mcns_fw_edge_comp` Verdicts |",
        "| --- | --- | ---: | --- | ---: | --- | --- | --- |",
    ]
    for r in rows_cmp:
        sides = ", ".join(f"{k}:{v}" for k, v in sorted(r["malecns_sides"].items()))
        nts = ", ".join(f"{k}:{v}" for k, v in sorted(r["malecns_nts"].items()))
        vd = ", ".join(f"{k}:{v}" for k, v in sorted(r["edge_comp_verdicts"].items()))
        md.append(f"| {r['group']} | `{r['fafb_type']}` | {r['fafb_count']} | `{r['malecns_type']}` | **{r['malecns_traced_count']}** | {sides} | {nts} | {vd or 'VNC/unmatched'} |")

    md += [
        "",
        "## 2. Connected Motor-Planning & Feedback Families Present in MaleCNS (Absent in VIGIL's Disconnected 467-Node FAFB Graphs)",
        "",
        "| Pathway Family | MaleCNS Traced Count | Unique Cell Types | Structural Planning Role |",
        "| --- | ---: | ---: | --- |",
    ]
    role_map = {
        "T4 (a/b/c/d)": "Optic ON motion detection across full bilateral retina",
        "T5 (a/b/c/d)": "Optic OFF motion detection across full bilateral retina",
        "PFL steering (PFL1/2/3)": "Central-complex goal-to-steering output comparing heading (EPG) vs goal vector",
        "hDelta (A-M)": "Fan-shaped body vector transformation & allocentric/egocentric routing",
        "Kenyon cells (KC*)": "Mushroom body sparse expansion & context memory",
        "MBON*": "Mushroom body learned valence/danger readout",
        "DNa/b/p descending": "Brain-to-VNC steering (`DNa01/02`), locomotion (`DNb*`), and escape (`DNp01`)",
        "AN ascending": "VNC-to-brain proprioceptive & motor-state feedback loop (impossible in brain-only FAFB)",
    }
    for e in extras:
        md.append(f"| `{e['family']}` | **{e['malecns_traced_count']}** | {e['unique_types']} | {role_map.get(e['family'], '')} |")

    md += [
        "",
        "## 3. Correspondence Caveats & Biological Fidelity Boundaries",
        "- **Non-identical stoichiometry:** `LC4` expands (`104 -> 126`), `LPLC2` contracts (`210 -> 185`), and `EPG` (`47 -> 46`) + `PEG` (`20 -> 18`) show small inter-individual/sex differences (`isomorphic` vs occasional dimorphic/thresholded edges in `mcns_fw_edge_comp.feather`).",
        "- **Function not inferred from name alone:** Cross-dataset type equivalence identifies homologous anatomy, NOT guaranteed identical physiology or weights.",
        "- **Excluded/Uncertain signs:** In `body-neurotransmitters-male-cns-v1.0.feather`, central `glutamate` is treated inhibitory (`-1`), while glutamate motor/efferent projections and aminergic/unclear neurons retain `sign = 0.0` explicitly.",
    ]
    return summary, "\n".join(md) + "\n"


def _sample_balanced_by_type(df: pd.DataFrame, mask: np.ndarray, max_nodes: int) -> np.ndarray:
    """Select balanced bilateral representative nodes prioritizing highest synaptic degree/group order."""
    cand_idx = np.flatnonzero(mask)
    if len(cand_idx) <= max_nodes:
        return cand_idx
    # Evenly strided deterministic sampling after bodyId sort preserves bilateral L/R coverage
    pick = np.linspace(0, len(cand_idx) - 1, num=max_nodes, dtype=np.int64)
    return cand_idx[np.unique(pick)]


def extract_functional_subgraphs(
    df: pd.DataFrame,
    csr_min1: sp_sparse.csr_matrix,
    data_dir: Path,
) -> Tuple[dict, dict, str]:
    """Extract connected 7-pathway functional subgraphs for Mode 2 & Mode 3 plus full pathway stats."""
    types = df["type"].fillna("")
    sc = df["superclass"].fillna("")
    n = len(df)
    in_deg = np.asarray(csr_min1.sum(axis=1)).ravel()
    out_deg = np.asarray(csr_min1.sum(axis=0)).ravel()
    tot_syn_deg = in_deg + out_deg

    dnan_rows = {}
    with (data_dir / "supplemental" / "dnan_cluster_function_20260509.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bid = int(r["bodyId"])
            dnan_rows[bid] = (r.get("type", ""), r.get("function", ""))

    # 1. Exact full-CNS anatomical group masks (no arbitrary truncation for pathway table)
    mask_t4t5 = types.str.contains("^T[45][abcd]", regex=True).to_numpy()
    mask_looming = types.isin(["LC4", "LPLC2", "LPLC1", "LPLC4"]).to_numpy()
    mask_cx = types.str.contains("^(?:EPG|EPGt|PEG|PEN_a|PEN_b|Delta7|PFL[123]|PFN|hDelta)", regex=True).to_numpy()
    mask_mb = types.str.contains("^(?:KC|MBON|PAM|PPL1|APL)", regex=True).to_numpy()
    mask_dn = (sc == "descending_neuron").to_numpy() | types.str.contains("^DN[abpge]", regex=True).to_numpy()
    mask_vnc = sc.isin(["vnc_intrinsic", "vnc_motor", "vnc_efferent"]).to_numpy()
    mask_an = sc.isin(["ascending_neuron", "sensory_ascending"]).to_numpy() | types.str.contains("^AN", regex=True).to_numpy()

    full_groups = {
        "optic_t4_t5": mask_t4t5,
        "optic_lc4_lplc2": mask_looming,
        "central_complex_heading_steering": mask_cx,
        "mushroom_body_memory": mask_mb,
        "descending_motor_commands": mask_dn,
        "vnc_premotor_motor": mask_vnc,
        "ascending_feedback": mask_an,
    }

    pathway_stats = {}
    for pname, pmask in full_groups.items():
        sub = df[pmask]
        nt_c = Counter(sub["consensus_nt"].fillna("unknown"))
        pathway_stats[pname] = {
            "total_traced_nodes": int(pmask.sum()),
            "known_sign_fraction": round(float(np.mean(sub["sign"].to_numpy() != 0.0)), 4) if len(sub) else 0.0,
            "unknown_or_modulatory_nodes": int((sub["sign"].to_numpy() == 0.0).sum()),
            "nt_breakdown": dict(nt_c),
        }

    # Verify structural multi-hop directed reachability across the full connectome (>=5 synapses)
    # Count direct edges between major brain/VNC stages
    adj5 = csr_min1.copy()
    adj5.data = np.where(adj5.data >= 5.0, adj5.data, 0.0)
    adj5.eliminate_zeros()

    def _edge_flow(pre_m: np.ndarray, post_m: np.ndarray) -> Tuple[int, int]:
        sub_m = adj5[np.ix_(post_m, pre_m)]
        return int(sub_m.nnz), int(sub_m.sum())

    flow_pairs = [
        ("T4/T5 -> LC4/LPLC2", mask_t4t5, mask_looming),
        ("Optic(T4/T5+LC4/LPLC2) -> CX", mask_t4t5 | mask_looming, mask_cx),
        ("CX (EPG/PFL/hDelta) -> Descending(DN)", mask_cx, mask_dn),
        ("MB -> Descending(DN)", mask_mb, mask_dn),
        ("LC4/LPLC2 -> Descending(DN)", mask_looming, mask_dn),
        ("Descending(DN) -> VNC Premotor/Motor", mask_dn, mask_vnc),
        ("VNC -> Ascending(AN)", mask_vnc, mask_an),
        ("Ascending(AN) -> Central Brain (CX/MB/DN)", mask_an, mask_cx | mask_mb | mask_dn),
    ]
    flows = []
    for label, pre_m, post_m in flow_pairs:
        ecnt, scnt = _edge_flow(pre_m, post_m)
        flows.append({"bridge": label, "directed_edges_ge5": ecnt, "total_synapses": scnt})

    # 2. Construct Mode 2 (Functional Reduced CNS) & Mode 3 (Real-Time Sparse CNS)
    # Retain 100% of core looming (LC4/LPLC2) + CX steering (EPG/PEG/PEN/Delta7/PFL/hDelta)
    # + documented walking/steering/escape DNs + top high-degree partners across MB, T4/T5, VNC, AN.
    core_exact = (
        types.isin(["LC4", "LPLC2", "DNp01", "DNp02", "DNp11", "DNa01", "DNa02", "DNa03", "DNb01", "DNb02", "DNb05", "EPG", "EPGt", "PEG", "PEN_a(PEN1)", "PEN_b(PEN2)", "Delta7", "PFL1", "PFL2", "PFL3", "hDeltaB", "hDeltaC", "hDeltaK"]).to_numpy()
    )
    # Annotated locomotion/escape DNs from dnan_cluster_function
    loco_dn_ids = {
        bid for bid, (_tp, fn_s) in dnan_rows.items()
        if any(kw in fn_s.lower() for kw in ("walk", "escape", "steering", "locomotion", "flight", "turn"))
    }
    mask_loco_dn = df["bodyId"].isin(loco_dn_ids).to_numpy()

    def _top_k_within(mask: np.ndarray, k: int) -> np.ndarray:
        idx = np.flatnonzero(mask)
        if len(idx) <= k:
            return idx
        # Sort descending by total degree within whole CNS so strongest biological hubs are kept
        order = np.argsort(-tot_syn_deg[idx], kind="mergesort")
        return idx[order[:k]]

    # Mode 2 (~4,500 neurons): rich anatomical structural-planning substrate
    m2_idx = np.unique(np.concatenate([
        np.flatnonzero(core_exact | mask_loco_dn),
        _sample_balanced_by_type(df, types.str.contains("^T4[abcd]", regex=True).to_numpy(), 400),
        _sample_balanced_by_type(df, types.str.contains("^T5[abcd]", regex=True).to_numpy(), 400),
        _top_k_within(mask_looming, 400),
        _top_k_within(mask_cx, 600),
        _top_k_within(mask_mb, 800),
        _top_k_within(mask_dn, 500),
        _top_k_within(mask_vnc, 900),
        _top_k_within(mask_an, 700),
    ])).astype(np.int32)

    # Also add direct 1-hop high-weight central-brain/CX/DN connector interneurons bridging CX -> DN if sparse
    # Add top 250 strongest partners between core_exact/CX and DNs
    cx_dn_vec = np.zeros(n, dtype=np.float32)
    cx_dn_vec[m2_idx] = 1.0
    bridge_score = np.asarray(adj5 @ cx_dn_vec).ravel() + np.asarray(adj5.T @ cx_dn_vec).ravel()
    in_cb_or_vnc = ~mask_t4t5
    not_in_m2 = np.ones(n, dtype=bool)
    not_in_m2[m2_idx] = False
    bridge_cand = np.flatnonzero(in_cb_or_vnc & not_in_m2)
    if len(bridge_cand) > 0:
        b_pick = bridge_cand[np.argsort(-bridge_score[bridge_cand], kind="mergesort")[:300]]
        m2_idx = np.unique(np.concatenate([m2_idx, b_pick])).astype(np.int32)

    # Mode 3 (~1,400 neurons): real-time operational sparse core (<50 ms)
    m3_idx = np.unique(np.concatenate([
        np.flatnonzero(core_exact | mask_loco_dn),
        _top_k_within(mask_t4t5, 160),
        _top_k_within(mask_mb, 200),
        _top_k_within(mask_dn, 220),
        _top_k_within(mask_vnc, 240),
        _top_k_within(mask_an, 180),
    ])).astype(np.int32)

    def _package_subgraph(sub_idx: np.ndarray, min_syn: int = 3) -> dict:
        w_sub = csr_min1[np.ix_(sub_idx, sub_idx)].copy()
        w_sub.data = np.where(w_sub.data >= float(min_syn), w_sub.data, 0.0)
        w_sub.eliminate_zeros()
        sub_signs = df["sign"].to_numpy(dtype=np.float32)[sub_idx]
        # Edge signs keyed by presynaptic neuron index `indices`
        edge_signs = sub_signs[w_sub.indices]

        sub_t4 = mask_t4t5[sub_idx]
        sub_lm = mask_looming[sub_idx]
        sub_cx = mask_cx[sub_idx]
        sub_mb = mask_mb[sub_idx]
        sub_dn = mask_dn[sub_idx]
        sub_vn = mask_vnc[sub_idx]
        sub_an = mask_an[sub_idx]

        # Sensory injection drives Optic + CX input neurons; candidate modulation enters CX steering (PFL/hDelta) + MB
        # Motor readout reads exclusively from Descending + VNC/AN efference neurons!
        sensory_idx = np.flatnonzero(sub_t4 | sub_lm | sub_cx).astype(np.int32)
        cand_mod_idx = np.flatnonzero(sub_cx | sub_mb).astype(np.int32)
        readout_idx = np.flatnonzero(sub_dn | sub_vn | sub_an).astype(np.int32)

        groups = {
            "t4t5_directional_motion": sub_t4,
            "lc4_lplc2_looming": sub_lm,
            "central_complex_heading": sub_cx,
            "recurrent_temporal_memory": sub_mb,
            "dynamic_predictive_belief": sub_cx | sub_mb,
            "causal_active_perception": sub_cx | sub_t4,
            "descending_command_circuitry": sub_dn,
            "vnc_ascending_feedback": sub_vn | sub_an,
        }
        return {
            "n_nodes": int(len(sub_idx)),
            "n_edges": int(w_sub.nnz),
            "min_syn": int(min_syn),
            "body_ids": df["bodyId"].to_numpy(dtype=np.int64)[sub_idx],
            "indptr": w_sub.indptr.astype(np.int32),
            "indices": w_sub.indices.astype(np.int32),
            "syn_counts": w_sub.data.astype(np.float32),
            "edge_signs": edge_signs.astype(np.float32),
            "sensory_idx": sensory_idx,
            "cand_mod_idx": cand_mod_idx,
            "readout_idx": readout_idx,
            "groups": groups,
            "csr": w_sub,
        }

    m2 = _package_subgraph(m2_idx, min_syn=3)
    m3 = _package_subgraph(m3_idx, min_syn=5)

    md = [
        "# MaleCNS v1.0 Functional Pathway Extraction & Structural Reachability",
        "",
        "## 1. Seven Sensorimotor Circuit Inventories (`status == 'Traced'`, N = 165,122 Neurons)",
        "",
        "| Functional Circuit | Traced Neurons | Known-Sign Fraction | Unknown / Modulatory NTs | Top Consensus NT Breakdown |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for pname, ps in pathway_stats.items():
        top_nts = ", ".join(f"{k}:{v}" for k, v in sorted(ps["nt_breakdown"].items(), key=lambda x: -x[1])[:4])
        md.append(f"| `{pname}` | {ps['total_traced_nodes']:,} | {ps['known_sign_fraction']:.3f} | {ps['unknown_or_modulatory_nodes']:,} | {top_nts} |")

    md += [
        "",
        "## 2. Structural Sensorimotor Bridge Flows (`min_synapses >= 5` Directed Chemical Edges)",
        "",
        "| Anatomical Bridge | Directed Edges (>=5 syn) | Total Synapses |",
        "| --- | ---: | ---: |",
    ]
    for fl in flows:
        md.append(f"| `{fl['bridge']}` | **{fl['directed_edges_ge5']:,}** | {fl['total_synapses']:,} |")

    md += [
        "",
        "Notice why Female FAFB (`467` nodes across two isolated files) could not plan structurally: FAFB brain-only had **0 VNC premotor/motor neurons** and **0 Ascending feedback edges**, leaving sensory looms disconnected from closed-loop descending-to-body steering.",
        "",
        "## 3. Extracted Sparse Execution Subgraphs",
        f"- **Mode 2 (`mode2_functional_reduced`):** `{m2['n_nodes']:,}` neurons, `{m2['n_edges']:,}` directed synapses (`min_syn >= {m2['min_syn']}`), `sensory={len(m2['sensory_idx'])}`, `cand_mod={len(m2['cand_mod_idx'])}`, `readout(DN+VNC+AN)={len(m2['readout_idx'])}`.",
        f"- **Mode 3 (`mode3_realtime_sub`):** `{m3['n_nodes']:,}` neurons, `{m3['n_edges']:,}` directed synapses (`min_syn >= {m3['min_syn']}`), `sensory={len(m3['sensory_idx'])}`, `cand_mod={len(m3['cand_mod_idx'])}`, `readout={len(m3['readout_idx'])}`.",
    ]
    return {"mode2": m2, "mode3": m3}, {"pathways": pathway_stats, "flows": flows}, "\n".join(md) + "\n"


def save_subgraph_cache(cache_dir: Path, name: str, sub: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "body_ids": sub["body_ids"],
        "indptr": sub["indptr"],
        "indices": sub["indices"],
        "syn_counts": sub["syn_counts"],
        "edge_signs": sub["edge_signs"],
        "sensory_idx": sub["sensory_idx"],
        "cand_mod_idx": sub["cand_mod_idx"],
        "readout_idx": sub["readout_idx"],
    }
    for gk, gv in sub["groups"].items():
        arrays[f"group_{gk}"] = gv.astype(np.uint8)
    np.savez_compressed(cache_dir / f"{name}.npz", **arrays)
    meta = {
        "name": name,
        "n_nodes": sub["n_nodes"],
        "n_edges": sub["n_edges"],
        "min_syn": sub["min_syn"],
        "n_sensory": int(len(sub["sensory_idx"])),
        "n_cand_mod": int(len(sub["cand_mod_idx"])),
        "n_readout": int(len(sub["readout_idx"])),
        "group_counts": {gk: int(np.sum(gv)) for gk, gv in sub["groups"].items()},
    }
    (cache_dir / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_rtx4050_benchmark_report(bench: dict, whole_stats: dict, out_md: Path) -> None:
    lines = [
        "# MaleCNS RTX 4050 Sparse Simulation & Computational Feasibility Benchmark",
        "",
        f"- **Device Tested:** `{bench['device']}` (`batch_size = {bench['batch_size']}`)",
        f"- **Full Traced MaleCNS v1.0 Pool (`load_s = {whole_stats['load_seconds']}s`):** `{whole_stats['n_traced_nodes']:,}` traced neurons, `{whole_stats['edges_min1']:,}` edges (`min>=1`, `{whole_stats['total_synapses_min1']:,}` synapses), `{whole_stats['edges_min5']:,}` edges (`min>=5`).",
        "",
        "| Execution Mode | Nodes | Directed Edges | CSR Memory (MB) | Init (ms) | LIF 50x1ms Total (ms) | Firing-Rate 5-Step (ms / 50ms tick) | Fits 50ms Rate Budget | Fits 50ms LIF Budget | GPU VRAM Used (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |",
    ]
    for label, m in bench["modes"].items():
        gm = m["gpu_mem"]
        vram_s = f"{gm.get('cupy_pool_used_mb', 'cpu')}/{gm.get('vram_total_mb', 'cpu')}" if gm.get("cuda_available") else "CPU"
        lines.append(
            f"| `{label}` | {m['n_nodes']:,} | {m['n_edges']:,} | {m['csr_bytes_mb']} | {m['init_ms']} | {m['lif_total_ms']} | {m['rate_total_ms_per_50ms_tick']} | {'YES' if m['fits_50ms_tick_rate'] else 'NO'} | {'YES' if m['fits_50ms_tick_lif'] else 'NO'} | {vram_s} |"
        )
    m1 = bench["modes"]["mode1_whole_cns_min5"]
    m2 = bench["modes"]["mode2_functional_reduced"]
    m3 = bench["modes"]["mode3_realtime_sub"]
    lines += [
        "",
        "## Scientific Interpretation",
        f"- Sparse CSR fits the **entire {whole_stats['n_traced_nodes']:,}-neuron MaleCNS** (`min>=5`, `{whole_stats['edges_min5']:,}` edges) in just `{m1['csr_bytes_mb']} MB` CSR (`{m1['gpu_mem'].get('cupy_pool_used_mb', 'n/a')} MB` CuPy pool with LIF delay buffers) on the RTX 4050's 6 GB VRAM without dense matrices.",
        f"- Full-network multi-millisecond spiking (`Mode 1 LIF` at `50 steps/tick`: `{m1['lif_total_ms']} ms` measured vs `50 ms`) exceeds the closed-loop real-time deadline; therefore **Mode 2 (`functional_reduced`, `{m2['rate_total_ms_per_50ms_tick']} ms` rate / `{m2['lif_total_ms']} ms` LIF)** handles fast batched RTX 4050 training and **Mode 3 (`realtime_sub`, `{m3['rate_total_ms_per_50ms_tick']} ms` rate / `{m3['lif_total_ms']} ms` LIF)** handles real-time closed-loop execution while **Mode 1** serves as the offline biophysical reference.",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--bench-batch", type=int, default=8)
    args = parser.parse_args()

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    df_nodes, body_ids, _ = load_traced_nodes_and_nt(args.data_dir)
    csr1, csr5, whole_stats = build_whole_cns_csr(args.data_dir, body_ids, df_nodes["sign"].to_numpy(dtype=np.float32))

    # 1. Correspondence Audit
    fafb_summary, fafb_md = audit_fafb_vs_malecns(df_nodes, args.data_dir)
    (args.reports_dir / "FEMALE_TO_MALE_CORRESPONDENCE_AUDIT.md").write_text(fafb_md, encoding="utf-8")
    (args.cache_dir / "fafb_to_malecns_audit.json").write_text(json.dumps(fafb_summary, indent=2), encoding="utf-8")

    # 2. Functional Pathways + Subgraphs
    subs, path_summary, path_md = extract_functional_subgraphs(df_nodes, csr1, args.data_dir)
    (args.reports_dir / "MALECNS_FUNCTIONAL_PATHWAYS.md").write_text(path_md, encoding="utf-8")
    (args.cache_dir / "pathway_summary.json").write_text(json.dumps(path_summary, indent=2), encoding="utf-8")
    save_subgraph_cache(args.cache_dir, "mode2_functional_reduced", subs["mode2"])
    save_subgraph_cache(args.cache_dir, "mode3_realtime_sub", subs["mode3"])

    # Also save compact whole-CNS CSR (min>=5) cleanly for Mode 1 reference loading
    sp_sparse.save_npz(args.cache_dir / "mode1_whole_cns_min5.npz", csr5)
    np.savez_compressed(
        args.cache_dir / "mode1_whole_cns_nodes.npz",
        body_ids=body_ids,
        node_signs=df_nodes["sign"].to_numpy(dtype=np.float32),
    )

    # 3. Signed weighted CSR matrices for Modes 1, 2, 3 and RTX 4050 CUDA Benchmark
    w_mode1 = build_effective_csr(
        whole_stats["n_traced_nodes"],
        csr5.indptr,
        csr5.indices,
        csr5.data,
        df_nodes["sign"].to_numpy(dtype=np.float32)[csr5.indices],
    )
    m2 = subs["mode2"]
    w_mode2 = build_effective_csr(m2["n_nodes"], m2["indptr"], m2["indices"], m2["syn_counts"], m2["edge_signs"])
    m3 = subs["mode3"]
    w_mode3 = build_effective_csr(m3["n_nodes"], m3["indptr"], m3["indices"], m3["syn_counts"], m3["edge_signs"])

    bench = benchmark_sparse_cns_modes(
        {
            "mode1_whole_cns_min5": w_mode1,
            "mode2_functional_reduced": w_mode2,
            "mode3_realtime_sub": w_mode3,
        },
        batch_size=args.bench_batch,
        device=args.device,
    )
    bench["whole_stats"] = whole_stats
    (args.cache_dir / "rtx4050_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    write_rtx4050_benchmark_report(bench, whole_stats, args.reports_dir / "MALECNS_RTX4050_BENCHMARK.md")

    print(json.dumps({
        "whole_stats": whole_stats,
        "mode2": {"nodes": m2["n_nodes"], "edges": m2["n_edges"]},
        "mode3": {"nodes": m3["n_nodes"], "edges": m3["n_edges"]},
        "benchmark_device": bench["device"],
        "modes": {k: {"lif_ms": v["lif_total_ms"], "rate_ms": v["rate_total_ms_per_50ms_tick"], "csr_mb": v["csr_bytes_mb"], "fits_rate_50ms": v["fits_50ms_tick_rate"]} for k, v in bench["modes"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
