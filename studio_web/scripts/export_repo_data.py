"""Read-only asset exporter for VIGIL X Studio Web.

Reads real MaleCNS graph matrices (Mode 3, Relay-Restored Variant, Mode 2) and frozen E5 PyBullet
crossing replays strictly read-only, exporting compact browser-ready JSON files into
studio_web/public/assets/data/ without modifying any backend or research file.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parents[1] / "public" / "assets" / "data"

# Canonical 3D neuropil layout anchors (x, y, z) ordered sensory -> relay -> central -> descending
GROUP_META = {
    "t4t5_directional_motion": {"label": "T4/T5 Directional Motion", "color": "#14b8a6", "center": [-4.4, 0.4, 0.0], "spread": [0.7, 1.8, 1.4]},
    "lobula_plate_relay": {"label": "Lobula Plate Relays (VS/LPT/LLPC/LPi/HS/LPC)", "color": "#22d3ee", "center": [-2.5, 0.7, 0.2], "spread": [0.8, 2.0, 1.5]},
    "lc4_lplc2_looming": {"label": "LC4 / LPLC2 Looming", "color": "#f59e0b", "center": [-2.7, -1.2, -0.5], "spread": [0.7, 1.2, 1.2]},
    "central_complex_heading": {"label": "Central Complex (Heading / CX)", "color": "#38bdf8", "center": [-0.6, 0.5, 0.0], "spread": [0.8, 1.2, 1.2]},
    "recurrent_temporal_memory": {"label": "Recurrent Temporal Memory", "color": "#a78bfa", "center": [0.4, -0.9, 0.4], "spread": [0.8, 1.3, 1.1]},
    "dynamic_predictive_belief": {"label": "Dynamic Predictive Belief", "color": "#60a5fa", "center": [1.5, 0.8, -0.2], "spread": [0.8, 1.4, 1.2]},
    "causal_active_perception": {"label": "Causal Active Perception", "color": "#34d399", "center": [1.5, -0.7, -0.6], "spread": [0.8, 1.3, 1.1]},
    "descending_command_circuitry": {"label": "Descending Command Neurons (DN)", "color": "#f43f5e", "center": [3.5, 0.3, 0.0], "spread": [0.7, 1.3, 1.2]},
    "vnc_ascending_feedback": {"label": "VNC Ascending Feedback", "color": "#94a3b8", "center": [4.7, -0.6, 0.3], "spread": [0.6, 1.4, 1.3]},
}

PRIORITY_ORDER = [
    "lobula_plate_relay",
    "t4t5_directional_motion",
    "lc4_lplc2_looming",
    "central_complex_heading",
    "descending_command_circuitry",
    "dynamic_predictive_belief",
    "causal_active_perception",
    "recurrent_temporal_memory",
    "vnc_ascending_feedback",
]


def _extract_graph(npz_name: str, meta_name: str, max_edges: int = 3600) -> dict:
    npz_path = REPO / "data" / "male-cns-v1.0" / "cache" / npz_name
    meta_path = REPO / "data" / "male-cns-v1.0" / "cache" / meta_name
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    arr = np.load(npz_path, allow_pickle=True)

    body_ids = arr["body_ids"]
    indptr = arr["indptr"]
    indices = arr["indices"]
    syn_counts = arr["syn_counts"]
    edge_signs = arr["edge_signs"]
    n_nodes = int(len(body_ids))

    # Assign each neuron to its primary biological population
    node_group = ["unassigned"] * n_nodes
    for gkey in PRIORITY_ORDER:
        k = f"group_{gkey}"
        if k in arr:
            for idx in arr[k]:
                ii = int(idx)
                if 0 <= ii < n_nodes and node_group[ii] == "unassigned":
                    node_group[ii] = gkey

    # Deterministic spherical layout grouped by neuropil region so biological flow reads cleanly in 3D
    group_lists = {}
    for i, gk in enumerate(node_group):
        group_lists.setdefault(gk, []).append(i)

    positions = [None] * n_nodes
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for gk, idxs in group_lists.items():
        cfg = GROUP_META.get(gk, {"center": [0.0, 0.0, 0.0], "spread": [1.0, 1.0, 1.0]})
        cx, cy, cz = cfg["center"]
        sx, sy, sz = cfg["spread"]
        m = max(1, len(idxs))
        for k, ni in enumerate(idxs):
            t = (k + 0.5) / m
            y_unit = 1.0 - 2.0 * t
            r_xy = math.sqrt(max(0.0, 1.0 - y_unit * y_unit))
            theta = golden * k
            rad_scale = 0.45 + 0.55 * ((k * 0.6180339887) % 1.0)
            px = cx + rad_scale * sx * r_xy * math.cos(theta)
            py = cy + rad_scale * sy * y_unit
            pz = cz + rad_scale * sz * r_xy * math.sin(theta)
            positions[ni] = [round(px, 3), round(py, 3), round(pz, 3)]

    # Flatten CSR into top-weight synapse edges up to max_edges while prioritizing T4/T5 and relay paths
    u_all = np.repeat(np.arange(n_nodes, dtype=np.int32), np.diff(indptr))
    v_all = indices.astype(np.int32)
    w_all = syn_counts.astype(np.float32)
    s_all = edge_signs.astype(np.int8)

    # Boost sampling weight slightly for motion-relay & T4/T5->DN pathways so pathway differences are visible
    boost = np.ones_like(w_all)
    for e_i in range(len(w_all)):
        gu = node_group[int(u_all[e_i])]
        gv = node_group[int(v_all[e_i])]
        if gu in ("t4t5_directional_motion", "lobula_plate_relay") or gv in ("lobula_plate_relay", "descending_command_circuitry"):
            boost[e_i] = 2.0

    score = w_all * boost
    if len(score) > max_edges:
        top_idx = np.argpartition(score, -max_edges)[-max_edges:]
        top_idx = top_idx[np.argsort(-w_all[top_idx])]
    else:
        top_idx = np.argsort(-w_all)

    edges = [
        [int(u_all[i]), int(v_all[i]), int(s_all[i]), int(round(float(w_all[i])))]
        for i in top_idx
    ]

    return {
        "name": meta["name"],
        "n_nodes": int(meta["n_nodes"]),
        "n_edges": int(meta["n_edges"]),
        "min_syn": int(meta["min_syn"]),
        "group_counts": meta["group_counts"],
        "nodes": [{"id": int(body_ids[i]), "g": node_group[i], "p": positions[i]} for i in range(n_nodes)],
        "edges_sampled": edges,
        "edges_sampled_note": f"Top {len(edges)} weighted directed synapses shown via GPU buffer LOD from {int(meta['n_edges']):,} total edges.",
    }


def export_malecns():
    pathway_summary = json.loads((REPO / "data" / "male-cns-v1.0" / "cache" / "pathway_summary.json").read_text(encoding="utf-8"))
    payload = {
        "source": "male-cns:v1.0 (minconf=0.5, traced-only)",
        "full_traced_summary": {
            "total_traced_neurons": 165122,
            "directed_edges_min1": 25560000,
            "pathways": pathway_summary.get("pathways", {}),
            "e6_findings": {
                "variant_path_gain_ratio_t4t5": 3.72,
                "variant_path_gain_ratio_lc4": 0.69,
                "preregistered_gate": ">= 5.0x (FAILED)",
                "directional_readability_variant": 0.967,
                "directional_readability_mode3": 0.766,
                "disclaimer": "Frozen anatomical & untrained E.6 diagnostics ONLY. The relay-restored 3,147-neuron graph has NOT been trained or validated for autonomous escape.",
            },
        },
        "group_meta": GROUP_META,
        "variants": {
            "mode3": _extract_graph("mode3_realtime_sub.npz", "mode3_realtime_sub_meta.json", max_edges=3000),
            "relay_restored_3147": _extract_graph("mode3_motion_relay_v1.npz", "mode3_motion_relay_v1_meta.json", max_edges=3600),
            "mode2": _extract_graph("mode2_functional_reduced.npz", "mode2_functional_reduced_meta.json", max_edges=4000),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "malecns_graphs.json"
    out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"WROTE {out} ({out.stat().st_size / 1048576:.2f} MB)")


def export_replays():
    rep_root = REPO / "runs" / "e5-crossing-benchmark-20261205-014942" / "replays"
    tags = ["rep_pedestrian_cart_corridor", "rep_patrol_reversal_rail", "rep_two_actor_scissors"]
    bundles = []
    for tag in tags:
        rdir = rep_root / tag
        data = json.loads((rdir / "replay.json").read_text(encoding="utf-8"))
        frames_a = [
            "data:image/png;base64," + base64.b64encode((rdir / f"A_cap{i:02d}.png").read_bytes()).decode("ascii")
            for i in range(9)
        ]
        frames_b = [
            "data:image/png;base64," + base64.b64encode((rdir / f"B_cap{i:02d}.png").read_bytes()).decode("ascii")
            for i in range(9)
        ]
        bundles.append({
            "tag": data["tag"],
            "family": data["family"],
            "mirror_dir": data["mirror_dir"],
            "observable_decisive": data["observable_decisive"],
            "endpoint_sha256": data["endpoint_sha256"],
            "capture_times_s": data["capture_times_s"],
            "delivery_times_s": data["delivery_times_s"],
            "features_A": data["features_A"],
            "features_B": data["features_B"],
            "actor_visibility_A": data.get("actor_visibility_A", {}),
            "actor_visibility_B": data.get("actor_visibility_B", {}),
            "outcomes": data.get("outcomes", {}),
            "trajectories": data.get("trajectories", {}),
            "frames_A_b64": frames_a,
            "frames_B_b64": frames_b,
        })
    out = OUT_DIR / "recorded_replays.json"
    out.write_text(json.dumps({"replays": bundles}), encoding="utf-8")
    print(f"WROTE {out} ({out.stat().st_size / 1048576:.2f} MB)")


if __name__ == "__main__":
    export_malecns()
    export_replays()
