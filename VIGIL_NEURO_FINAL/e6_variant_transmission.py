#!/usr/bin/env python3
"""E.6 Task 3 step 1: frozen-weight (untrained) transmission test of the pathway-preserving variant.

Graphs (all with Mode 3's exact sensory, readout and candidate sets):
  Mode3            mode3_realtime_sub                     (frozen reference)
  Variant          mode3_motion_relay_v1                  (anatomical relay restoration)
  SizeCtrl         mode3_size_ctrl_v1                     (size-matched non-relay expansion)
  Mode3_Rewired    Mode 3 edges, degree-preserving shuffle (seed 42)
  Variant_Rewired  Variant edges, degree-preserving shuffle (seed 42)

Matched initialisation: MaleCNSV2Network with the same declared seed gives identical b_in, h_bias,
w_z, decoder and auxiliary parameters in every graph (same sensory/readout sizes; verified), and
every edge conductance starts at theta_init. New edges follow the existing rule:
weight = sign(pre NT) x log1p_row_norm(synapses) x softplus(theta_init).

No training. No navigation outcomes are used. The gate below is written to PREREGISTRATION.json
before any measurement is computed.

Run with the rover runtime:  .\\rover-python.ps1 VIGIL_NEURO_FINAL\\e6_variant_transmission.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Dict, List, Optional, Sequence

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e5_stage5_experiment as s5  # noqa: E402
import e6_motion_transmission as e6  # noqa: E402
import e6_transmission_dynamics as td  # noqa: E402

ROOT = PKG.parent
DEFAULT_OUT = ROOT / "runs" / "e6-variant-transmission-v1"
INIT_SEEDS = (71203, 71204, 71205)
GRAPHS = {
    "Mode3": ("MaleCNS_V2_Full", "mode3_realtime_sub"),
    "Variant": ("MaleCNS_V2_Full", "mode3_motion_relay_v1"),
    "SizeCtrl": ("MaleCNS_V2_Full", "mode3_size_ctrl_v1"),
    "Mode3_Rewired": ("MaleCNS_V2_Rewired", "mode3_realtime_sub"),
    "Variant_Rewired": ("MaleCNS_V2_Rewired", "mode3_motion_relay_v1"),
}
GROUPS = ("T4T5", "LC4_LPLC2", "heading_belief_shared")
CHANNELS = ("emd_motion", "looming", "ipm", "brightness_contrast", "polar_memory", "tracker")
HUTCH_PROBES = 8
HUTCH_CAPTURES = (0, 3, 6)
RIDGE_LAMBDA = 10.0
EXTRA_HOLD = 12

PREREG = {
    "primary_statistic": "G(group) = mean over captures k=0..8 of decision path gain (RMS per sensory node of dDelta/d drive, "
                         "Delta = J_go - J_wait at capture 8), on eval_all (68 histories), untrained network",
    "ratio": "R(group) = geometric mean over init seeds 71203-71205 of G_Variant(group) / G_Mode3(group)",
    "pass_if": "R(T4T5) >= 5.0 AND 0.5 <= R(LC4_LPLC2) <= 1.5",
    "secondary_not_gating": [
        "same ratios on decoder-free readout gain (RMS of dh_readout at the decision per unit-energy drive impulse)",
        "absolute T4T5 / LC4_LPLC2 gain ratio within each graph",
        "directional discriminability: leave-one-pair-out ridge decoding (lambda=10, standardized) of actor lateral motion sign "
        "from final readout state when only EMD channels differ within each pair (all other channels pair-averaged); "
        "floor = same with T4/T5 drive zeroed; ceiling = raw final-capture EMD channels",
        "SizeCtrl and rewired ratios (anatomical specificity)",
        "per-channel-group decoder-free input gain (looming, IPM, brightness/contrast, polar memory, EMD, tracker)",
        "saturation, held-input boundedness, local Jacobian spectral radius",
        "CPU tick p50/p95 (sequential step_observation) and parameter memory",
    ],
    "no_change_after_results": True,
}


def build(graph: str, seed: int):
    arm, sub = GRAPHS[graph]
    net, extra = s5._make_v2_model(arm, seed=seed, subgraph_name=sub)
    return net, extra


def readout_gain_profile(dyn: td.Dyn, fw: dict, nodes: np.ndarray, read: np.ndarray, T: int) -> List[float]:
    """RMS of dh_readout at the decision for a unit-energy drive impulse into `nodes` at capture k."""
    out = []
    B = fw["h"][0].shape[1]
    for k in range(T):
        de = np.zeros((dyn.n, B))
        de[nodes, :] = 1.0 / np.sqrt(len(nodes))
        tang = dyn.jvp(fw, {k: de}, only_step=T - 1)
        out.append(float(np.sqrt(np.mean(tang[read, :] ** 2))))
    return out


def channel_gain(dyn: td.Dyn, fw: dict, idx: np.ndarray, read: np.ndarray, T: int, rng) -> Dict[int, float]:
    """Hutchinson estimate of per-channel RMS ||d h_readout(T-1) / d o_k[idx]||_F."""
    B = fw["h"][0].shape[1]
    res = {}
    for k in HUTCH_CAPTURES:
        acc = 0.0
        for _ in range(HUTCH_PROBES):
            v = rng.choice([-1.0, 1.0], size=(len(idx), B))
            de = np.zeros((dyn.n, B))
            de[dyn.sens, :] = (dyn.b_eff[idx, :].T @ v)
            tang = dyn.jvp(fw, {k: de}, only_step=T - 1)
            acc += float(np.mean(np.sum(tang[read, :] ** 2, axis=0)))
        res[k] = float(np.sqrt(acc / HUTCH_PROBES / len(idx)))
    return res


def spectral_radius(dyn: td.Dyn, fw: dict, s: int, iters: int = 30, n_hist: int = 8) -> float:
    """Power-iteration estimate of the local recurrent Jacobian's spectral radius at step s."""
    a = fw["a"]
    z = fw["z"][s][:, :n_hist]
    rng = np.random.default_rng(0)
    v = rng.normal(size=z.shape)
    v /= np.linalg.norm(v, axis=0, keepdims=True)
    lam = np.zeros(n_hist)
    for _ in range(iters):
        w = (1 - a) * v + a * (1 - z * z) * (dyn.W @ v)
        lam = np.linalg.norm(w, axis=0)
        v = w / np.maximum(lam, 1e-30)
    return float(np.mean(lam))


def ridge_lopo(X: np.ndarray, y: np.ndarray, groups: np.ndarray, lam: float) -> float:
    """Leave-one-pair-out ridge classification accuracy (targets +-1, standardized on training folds)."""
    correct = 0
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        A = Xtr.T @ Xtr + lam * np.eye(X.shape[1]) if X.shape[1] <= Xtr.shape[0] else None
        if A is not None:
            w = np.linalg.solve(A, Xtr.T @ (y[tr] - y[tr].mean()))
        else:  # dual form
            K = Xtr @ Xtr.T
            alpha = np.linalg.solve(K + lam * np.eye(len(K)), y[tr] - y[tr].mean())
            w = Xtr.T @ alpha
        pred = np.sign(Xte @ w + y[tr].mean())
        correct += int(np.sum(pred == y[te]))
    return correct / len(y)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cache_sha = {nm: s5._sha256_file(s5.DEFAULT_CACHE_DIR / f"{nm}.npz") for nm in
                 ("mode3_realtime_sub", "mode3_motion_relay_v1", "mode3_size_ctrl_v1")}
    pre_path = out / "PREREGISTRATION.json"
    if pre_path.exists():
        # Never rewrite the preregistration; verify the gate and graphs are unchanged.
        old = json.loads(pre_path.read_text(encoding="utf-8"))
        assert all(old[k] == PREREG[k] for k in PREREG), "preregistered gate text changed"
        assert old["graph_cache_sha256"] == cache_sha, "graph caches changed since preregistration"
    else:
        prereg = {**PREREG, "written_at": datetime.now().isoformat(timespec="seconds"),
                  "script_sha256": s5._sha256_file(Path(__file__)), "graph_cache_sha256": cache_sha}
        pre_path.write_text(json.dumps(prereg, indent=2), encoding="utf-8")
    run_dir = out / "per_run"
    run_dir.mkdir(exist_ok=True)
    t0 = perf_counter()

    with np.load(e6.DEFAULT_STAGE5_DIR / "e5_stage5_sequences.npz", allow_pickle=False) as d:
        arr = {k: d[k] for k in d.files}
    # Data-derived normalisation from Stage 5 (identical for all non-ablated arms; verified)
    norms = []
    for arm in ("MaleCNS_V2_Full", "MaleCNS_V2_Rewired", "MLP_V2_Matched"):
        with np.load(e6.DEFAULT_STAGE5_DIR / "ckpts" / f"{arm}__s71203" / "weights_v2.npz") as d:
            norms.append({k: d[k].astype(np.float32) for k in ("s_mean", "s_std", "c_mean", "c_std")})
    norm_identical = all(np.array_equal(norms[0][k], n[k]) for n in norms[1:] for k in norms[0])
    norm = norms[0]

    o_eval, c_eval = e6.normalize(arr["eval_all_o_seq"], arr["eval_all_c_pair"], norm, False)
    o_eval, c_eval = o_eval.astype(np.float64), c_eval.astype(np.float64)
    B, T, D = o_eval.shape
    cg = td.split_channel_groups(D)

    # Directional discriminability inputs: dev_all + eval_all, only EMD channels differ within a pair
    o_dir, pid_dir, dy = [], [], []
    for split, off in (("dev_all", 0), ("eval_all", 100000)):
        o_s, _ = e6.normalize(arr[f"{split}_o_seq"], arr[f"{split}_c_pair"], norm, False)
        part = e6.partner_index(arr[f"{split}_pair_idx"])
        avg = 0.5 * (o_s + o_s[part])
        o_c = avg.copy()
        o_c[:, :, cg["emd_motion"]] = o_s[:, :, cg["emd_motion"]]
        o_dir.append(o_c)
        pid_dir.append(arr[f"{split}_pair_idx"].astype(np.int64) + off)
        dy.append(arr[f"{split}_y_motion"][:, 0])
    o_dir = np.concatenate(o_dir).astype(np.float32)
    pid_dir = np.concatenate(pid_dir)
    dy = np.concatenate(dy)
    keep_dir = np.abs(dy) > 1e-4
    y_dir = np.sign(dy[keep_dir])
    ceil_X = o_dir[keep_dir][:, -1, :][:, cg["emd_motion"]]
    dir_ceiling = ridge_lopo(ceil_X.astype(np.float64), y_dir, pid_dir[keep_dir], RIDGE_LAMBDA)

    results: dict = {"norm_identical_across_stage5_arms": bool(norm_identical), "directional_ceiling_raw_emd": round(dir_ceiling, 4),
                     "directional_n": int(keep_dir.sum()), "directional_pairs": int(len(np.unique(pid_dir[keep_dir]))), "runs": {}}
    results["run_history_note"] = (
        "First attempt (same preregistration, written before any measurement) crashed with a system out-of-memory "
        "error after completing Mode3__s71203 and Variant__s71203; their headline values had been printed. "
        "The gate and all settings are unchanged; the analysis was made resumable and rerun in full.")
    init_match = {}
    rng = np.random.default_rng(12345)

    import gc

    for seed in INIT_SEEDS:
        ref_params = None
        for graph in GRAPHS:
            tg = perf_counter()
            rpath = run_dir / f"{graph}__s{seed}.json"
            net, extra = build(graph, seed)
            if rpath.exists():  # resume: reuse a completed run, still re-check matched init
                nonedge = {k: np.asarray(v) for k, v in net.params.items() if k != "theta"}
                if graph == "Mode3":
                    ref_params = nonedge
                else:
                    init_match[f"{graph}__s{seed}"] = all(np.array_equal(nonedge[k], ref_params[k]) for k in ref_params)
                results["runs"][f"{graph}__s{seed}"] = json.loads(rpath.read_text(encoding="utf-8"))
                del net, extra
                gc.collect()
                continue
            # matched-initialisation check (all non-edge params identical to Mode3, same seed)
            nonedge = {k: np.asarray(v) for k, v in net.params.items() if k != "theta"}
            if graph == "Mode3":
                ref_params = nonedge
            else:
                init_match[f"{graph}__s{seed}"] = all(np.array_equal(nonedge[k], ref_params[k]) for k in ref_params)
            theta_const = bool(np.all(np.asarray(net.params["theta"]) == np.float32(net.theta_init)))

            rep = e6.BatchedReplay(net)
            dyn = td.Dyn(rep)
            dec = td.Decoder64(net)
            cols = td.node_cols(extra)
            nodes = {g: dyn.sens[cols[g]] for g in GROUPS}
            read = rep.read
            r: dict = {"n_nodes": int(net.n_nodes), "n_edges": int(net.nnz), "theta_all_init": theta_const}

            # Decision path gain (decoder-based, matched decoder across graphs)
            fw = dyn.forward(o_eval, 1, 0)
            sF = dyn.decision_substep(fw)
            g_final = dec.grad_h(fw["h"][sF], c_eval)
            sens_ext = dyn.vjp_to_ext(fw, g_final, sF)
            r["decision_path_gain_by_capture"] = {
                g: [float(np.mean(np.sqrt(np.sum(sens_ext[k][nodes[g], :] ** 2, axis=0) / len(nodes[g])))) for k in range(T)]
                for g in GROUPS}
            r["G"] = {g: float(np.mean(v)) for g, v in r["decision_path_gain_by_capture"].items()}
            # Decoder-free readout gain
            r["readout_gain_by_capture"] = {g: readout_gain_profile(dyn, fw, nodes[g], read, T) for g in GROUPS}
            r["G_readout"] = {g: float(np.mean(v)) for g, v in r["readout_gain_by_capture"].items()}
            # Channel-group input gain to the readout (decoder-free)
            r["channel_readout_gain"] = {ch: channel_gain(dyn, fw, cg[ch], read, T, rng) for ch in CHANNELS}
            # Stability
            sat = {}
            for g, nd in list(nodes.items()) + [("readout", read)]:
                zz = np.stack([fw["z"][k][nd, :] for k in range(T)])
                sat[g] = {"mean_slope": round(float(np.mean(1 - zz ** 2)), 4), "frac_sat": round(float(np.mean(np.abs(zz) > 0.95)), 4)}
            r["saturation"] = sat
            fwx = dyn.forward(o_eval, 1, EXTRA_HOLD)
            r["max_abs_h_after_hold"] = float(np.max(np.abs(fwx["h"][-1])))
            r["spectral_radius_final_step"] = spectral_radius(dyn, fw, sF)
            # Directional discriminability
            def zero_t4(t, drive, c=cols["T4T5"]):
                drive = drive.copy()
                drive[:, c] = 0.0
                return drive
            hd = rep.run(o_dir, np.zeros((len(o_dir), 2, c_eval.shape[2]), np.float32), keep_h=True)["h"][:, -1, :][:, read]
            hf = rep.run(o_dir, np.zeros((len(o_dir), 2, c_eval.shape[2]), np.float32), drive_hook=zero_t4, keep_h=True)["h"][:, -1, :][:, read]
            r["directional_accuracy"] = round(ridge_lopo(hd[keep_dir].astype(np.float64), y_dir, pid_dir[keep_dir], RIDGE_LAMBDA), 4)
            r["directional_accuracy_T4T5_drive_zeroed"] = round(ridge_lopo(hf[keep_dir].astype(np.float64), y_dir, pid_dir[keep_dir], RIDGE_LAMBDA), 4)
            part_all = np.concatenate([e6.partner_index(arr["dev_all_pair_idx"]), 116 + e6.partner_index(arr["eval_all_pair_idx"])])
            r["emd_only_readout_pair_diff_rms"] = float(np.sqrt(np.mean((hd - hd[part_all]) ** 2)))
            r["readout_state_rms"] = float(np.sqrt(np.mean(hd ** 2)))
            # Runtime (sequential, as deployed)
            lat = []
            for i in range(min(B, 20)):
                net.reset_online_state()
                for t in range(T):
                    tt = perf_counter()
                    z = net.step_observation(o_eval[i, t].astype(np.float32))
                    lat.append((perf_counter() - tt) * 1000.0)
                tt = perf_counter()
                net.decode_candidates(z, c_eval[i].astype(np.float32))
                lat[-1] += (perf_counter() - tt) * 1000.0
            r["tick_ms_p50"] = round(float(np.percentile(lat, 50)), 3)
            r["tick_ms_p95"] = round(float(np.percentile(lat, 95)), 3)
            r["param_bytes"] = int(sum(np.asarray(v).nbytes for v in net.params.values()))
            r["edge_struct_bytes"] = int(net.indices_cpu.nbytes + net.indptr_cpu.nbytes + np.asarray(net.prior_cpu).nbytes + np.asarray(net.signs_cpu).nbytes)
            results["runs"][f"{graph}__s{seed}"] = r
            rpath.write_text(json.dumps(r), encoding="utf-8")
            del net, extra, rep, dyn, dec, fw, fwx, g_final, sens_ext, hd, hf
            gc.collect()
            print(f"[E6 variant] {graph} s{seed}: G_T4T5={r['G']['T4T5']:.3e} G_LC4={r['G']['LC4_LPLC2']:.3e} "
                  f"dir={r['directional_accuracy']:.3f} ({perf_counter() - tg:.1f}s)", flush=True)
    results["matched_init_nonedge_params_identical"] = init_match

    # Gate (exactly as preregistered)
    def ratio(graph: str, g: str, key: str = "G") -> float:
        rs = [results["runs"][f"{graph}__s{s}"][key][g] / results["runs"][f"Mode3__s{s}"][key][g] for s in INIT_SEEDS]
        return float(np.exp(np.mean(np.log(rs))))
    ratios = {gr: {g: {"decision": ratio(gr, g), "readout": ratio(gr, g, "G_readout")} for g in GROUPS} for gr in GRAPHS if gr != "Mode3"}
    R_t4, R_lc = ratios["Variant"]["T4T5"]["decision"], ratios["Variant"]["LC4_LPLC2"]["decision"]
    gate = {"R_T4T5": R_t4, "R_LC4_LPLC2": R_lc, "pass": bool(R_t4 >= 5.0 and 0.5 <= R_lc <= 1.5)}
    results["ratios_vs_Mode3"] = ratios
    results["gate"] = gate
    results["elapsed_s"] = round(perf_counter() - t0, 1)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(out, results)
    import hashlib
    h = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256.json"}
    (out / "SHA256.json").write_text(json.dumps(h, indent=2), encoding="utf-8")
    print(f"[E6 variant] GATE {'PASS' if gate['pass'] else 'FAIL'}: R_T4T5={R_t4:.2f} R_LC4={R_lc:.2f} ({results['elapsed_s']}s)")
    return 0


def _m(res: dict, graph: str, getter) -> np.ndarray:
    return np.mean([np.asarray(getter(res["runs"][f"{graph}__s{s}"]), dtype=float) for s in INIT_SEEDS], axis=0)


def write_report(out: Path, res: dict) -> None:
    L: List[str] = []
    g = res["gate"]
    L.append("# E.6 Pathway-Preserving Variant: Frozen-Weight Transmission Test\n")
    L.append(f"**Untrained networks, matched initialisation, 3 declared seeds {list(INIT_SEEDS)}, eval_all histories (68). Gate preregistered in `PREREGISTRATION.json` before measurement.**\n")
    L.append(f"## Gate: **{'PASS' if g['pass'] else 'FAIL'}**\n")
    L.append(f"- R(T4/T5) = **{g['R_T4T5']:.2f}×** (required ≥ 5)")
    L.append(f"- R(LC4/LPLC2) = **{g['R_LC4_LPLC2']:.2f}×** (required 0.5–1.5)\n")
    L.append(f"Matched initialisation verified (all non-edge parameters identical to Mode 3 at the same seed): {all(res['matched_init_nonedge_params_identical'].values())}. Stage 5 input normalisation identical across arms: {res['norm_identical_across_stage5_arms']}.\n")

    L.append("## 1. Absolute and relative transmission\n")
    L.append("G = mean over captures of decision path gain (RMS per sensory node of ∂Δ/∂drive); G_readout = decoder-free RMS readout response per unit-energy impulse. Mean over seeds; ratios are geometric means of per-seed ratios to Mode 3.\n")
    L.append("| Graph | Nodes | Edges | G T4/T5 | G LC4/LPLC2 | G heading/belief | T4/T5 ÷ LC4 | R T4/T5 (decision / readout) | R LC4 (decision / readout) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for gr in GRAPHS:
        G = {k: _m(res, gr, lambda r: r["G"][k]) for k in GROUPS}
        r0 = res["runs"][f"{gr}__s{INIT_SEEDS[0]}"]
        if gr == "Mode3":
            rt, rl = "1", "1"
        else:
            rr = res["ratios_vs_Mode3"][gr]
            rt = f"{rr['T4T5']['decision']:.2f}× / {rr['T4T5']['readout']:.2f}×"
            rl = f"{rr['LC4_LPLC2']['decision']:.2f}× / {rr['LC4_LPLC2']['readout']:.2f}×"
        L.append(f"| {gr} | {r0['n_nodes']:,} | {r0['n_edges']:,} | {float(G['T4T5']):.2e} | {float(G['LC4_LPLC2']):.2e} | {float(G['heading_belief_shared']):.2e} | {float(G['T4T5'] / G['LC4_LPLC2']):.3f} | {rt} | {rl} |")
    L.append("")
    L.append("Reference (trained Stage 5 intact Mode 3, from `runs/e6-transmission-dynamics-v1`): T4/T5 ≈ 2×10⁻⁴, LC4/LPLC2 ≈ 7×10⁻³, ratio ≈ 0.03.\n")

    L.append("## 2. Temporal propagation across camera captures (decoder-free readout gain, impulse at capture k)\n")
    L.append("| Graph | Group | " + " | ".join(f"k={k}" for k in range(9)) + " |")
    L.append("|---|---|" + "---:|" * 9)
    for gr in GRAPHS:
        for gp in ("T4T5", "LC4_LPLC2"):
            v = _m(res, gr, lambda r: r["readout_gain_by_capture"][gp])
            L.append(f"| {gr} | {gp} | " + " | ".join(f"{x:.1e}" for x in v) + " |")
    L.append("")

    L.append("## 3. Directional discriminability\n")
    L.append(f"Leave-one-pair-out ridge decoding of the actor's lateral motion sign from the final readout state, with all channels except EMD motion averaged within each pair ({res['directional_n']} histories, {res['directional_pairs']} pairs). Chance = 0.50; ceiling from raw final-capture EMD channels = **{res['directional_ceiling_raw_emd']:.3f}**.\n")
    L.append("| Graph | Accuracy | With T4/T5 drive zeroed | EMD-only within-pair readout difference (RMS) | Readout RMS |")
    L.append("|---|---:|---:|---:|---:|")
    for gr in GRAPHS:
        a = _m(res, gr, lambda r: r["directional_accuracy"])
        f = _m(res, gr, lambda r: r["directional_accuracy_T4T5_drive_zeroed"])
        dd = _m(res, gr, lambda r: r["emd_only_readout_pair_diff_rms"])
        rr = _m(res, gr, lambda r: r["readout_state_rms"])
        L.append(f"| {gr} | {float(a):.3f} | {float(f):.3f} | {float(dd):.2e} | {float(rr):.2e} |")
    L.append("\nUntrained networks: this tests whether direction is *available* at the readout, not whether it is used appropriately. Appropriateness can only be judged after training.\n")

    L.append("## 4. Channel attribution (decoder-free, per-channel RMS readout gain, impulse at capture k)\n")
    L.append("| Graph | Channel group | k=0 | k=3 | k=6 |")
    L.append("|---|---|---:|---:|---:|")
    for gr in ("Mode3", "Variant", "SizeCtrl"):
        for ch in CHANNELS:
            v = [float(_m(res, gr, lambda r: r["channel_readout_gain"][ch][k])) for k in HUTCH_CAPTURES]
            L.append(f"| {gr} | {ch} | " + " | ".join(f"{x:.2e}" for x in v) + " |")
    L.append("\nLC4/LPLC2 nodes also receive IPM and brightness/contrast channels, so the `looming` row is the only genuine looming measure.\n")

    L.append("## 5. Stability and cost\n")
    L.append("| Graph | sat. T4/T5 | sat. LC4 | sat. readout | max |h| after 12 held steps | spectral radius (final step) | tick p50 ms | tick p95 ms | params MB |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for gr in GRAPHS:
        s1 = _m(res, gr, lambda r: r["saturation"]["T4T5"]["frac_sat"])
        s2 = _m(res, gr, lambda r: r["saturation"]["LC4_LPLC2"]["frac_sat"])
        s3 = _m(res, gr, lambda r: r["saturation"]["readout"]["frac_sat"])
        mh = _m(res, gr, lambda r: r["max_abs_h_after_hold"])
        sr = _m(res, gr, lambda r: r["spectral_radius_final_step"])
        p50 = _m(res, gr, lambda r: r["tick_ms_p50"])
        p95 = _m(res, gr, lambda r: r["tick_ms_p95"])
        pb = _m(res, gr, lambda r: r["param_bytes"] + r["edge_struct_bytes"])
        L.append(f"| {gr} | {float(s1):.3f} | {float(s2):.3f} | {float(s3):.3f} | {float(mh):.3f} | {float(sr):.3f} | {float(p50):.2f} | {float(p95):.2f} | {float(pb) / 1e6:.2f} |")
    L.append("\nTick = one `step_observation` (plus `decode_candidates` on the last step) on this CPU, untrained weights, single thread.\n")
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
