#!/usr/bin/env python3
"""E.6 RelayDN: frozen-weight (untrained) transmission test of readout placement.

Arms (same protocol, code paths and matched initialisation as e6_variant_transmission.py):
  A Mode3     mode3_realtime_sub        original reduced graph, original readout
  B Variant   mode3_motion_relay_v1     relay restoration (failed 5x gate, unchanged)
  C DNexp     mode3_relay_dnexp_v1      B + 156 relay-fed DNs, ORIGINAL readout   (graph effect)
  D RelayDN   mode3_relaydn_v1          C with 156 ANs swapped out of the readout (readout effect)
  E CtrlDN    mode3_ctrldn_v1           B + 156 matched non-relay DNs, same swap  (specificity)

All arms: 743 sensory, 731 readout, identical non-edge parameters per seed (verified), edge weights by
the existing rule. No training. The gate is written to PREREGISTRATION.json before any measurement and
never rewritten. Runtime is instrumented per tick (wall, process CPU, page faults) with system counters
sampled by an external typeperf log when available.

Run:  python -B VIGIL_NEURO_FINAL/e6_relaydn_transmission.py   (OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1)
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from time import perf_counter, process_time
from typing import List, Optional, Sequence

import numpy as np
import psutil

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e5_stage5_experiment as s5  # noqa: E402
import e6_motion_transmission as e6  # noqa: E402
import e6_transmission_dynamics as td  # noqa: E402
import e6_variant_transmission as vt  # noqa: E402

ROOT = PKG.parent
DEFAULT_OUT = ROOT / "runs" / "e6-relaydn-transmission-v1"
BUILD_JSON = ROOT / "runs" / "e6-relaydn-build-v1" / "build.json"
V1_RUNS = ROOT / "runs" / "e6-variant-transmission-v1" / "per_run"
INIT_SEEDS = (71203, 71204, 71205)
GRAPHS = {
    "Mode3": "mode3_realtime_sub",
    "Variant": "mode3_motion_relay_v1",
    "DNexp": "mode3_relay_dnexp_v1",
    "RelayDN": "mode3_relaydn_v1",
    "CtrlDN": "mode3_ctrldn_v1",
}
GROUPS = vt.GROUPS
CHANNELS = vt.CHANNELS
SPIKE_FACTOR = 5.0

PREREG = {
    "experiment": "E.6 RelayDN readout placement, frozen-weight transmission (untrained networks)",
    "arms": {k: v for k, v in GRAPHS.items()},
    "per_run_statistics": {
        "G_T4T5": "mean over captures k=0..8 of decision path gain for the T4/T5 sensory node group: per history b, "
                  "sqrt(sum over T4/T5 nodes of (dDelta/d ext_k)^2 / n_nodes), averaged over the 68 eval_all histories; "
                  "Delta = J_go - J_wait at capture 8 through the seed-matched decoder (identical to e6-variant-transmission-v1 'G')",
        "G_looming_channel": "genuine looming input channel, decision level: mean over k=0..8 of the history-mean L2 norm of "
                             "dDelta/do_k restricted to the looming channel indices, with dDelta/do_k = b_eff @ dDelta/d ext_k[sensory] "
                             "(same definition as e6-transmission-dynamics-v1 input gain)",
    },
    "ratio_semantics": "R(stat, X vs Y) = exp(mean over seeds s in {71203, 71204, 71205} of log(stat_X,s / stat_Y,s)); "
                       "numerator and denominator always use the same seed; no pooling across seeds before the ratio",
    "experiment_gate_pass_if_all": [
        "R(G_T4T5, RelayDN vs Variant) >= 1.5",
        "R(G_T4T5, RelayDN vs CtrlDN) >= 1.5",
        "0.5 <= R(G_looming_channel, RelayDN vs Variant) <= 1.5",
        "integrity: every edge verified against the raw feather (build.json saved=true, exact_match for all three graphs), "
        "zero artificial edges, matched non-edge initialisation in every run, no NaN/Inf, readout saturation fraction "
        "(|tanh| > 0.95) <= 0.10 in every run",
    ],
    "progression_gate": "R(G_T4T5, RelayDN vs Mode3) >= 5.0, measured in this run with this protocol. Required in addition to the "
                        "experiment gate before a controlled training specification is proposed. It does not re-adjudicate the "
                        "failed 5x gate of mode3_motion_relay_v1 (runs/e6-variant-transmission-v1), which stays FAIL.",
    "reported_not_gating": [
        "factorial decomposition: DNexp vs Variant (graph effect), RelayDN vs DNexp (readout effect), CtrlDN vs Variant",
        "LC4/LPLC2 node-group decision gain ratios; all six input-channel decision gains",
        "decoder-free readout gain (node groups, per capture) and per-channel Hutchinson readout gain",
        "T4/T5 / LC4 within-graph ratio; directional decoding accuracy with and without T4/T5 drive (as v1)",
        "saturation, held-input boundedness, local Jacobian spectral radius (linear diagnostic only)",
        "structural flow prediction vs measured ratio",
        "runtime per tick: wall p50/p95/p99/max, process CPU time, page faults, wall-minus-CPU gap, system available memory; "
        "spike = tick wall > 5x run median",
        "reproduction of v1 Mode3 and Variant G values under the current Python environment",
    ],
    "no_change_after_results": True,
}


def machine_info() -> dict:
    vm = psutil.virtual_memory()
    info = {"platform": platform.platform(), "processor": platform.processor(), "python": sys.version.split()[0],
            "python_executable": sys.executable, "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(logical=True), "ram_total_gb": round(vm.total / 2**30, 2),
            "ram_available_gb_at_start": round(vm.available / 2**30, 2),
            "env_threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    try:
        import scipy
        info["packages"] = {"numpy": np.__version__, "scipy": scipy.__version__, "psutil": psutil.__version__}
    except Exception:  # pragma: no cover
        pass
    try:
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_ComputerSystem).Manufacturer; (Get-CimInstance Win32_ComputerSystem).Model"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        info["cpu_name"], info["manufacturer"], info["model"] = (cpu + ["", "", ""])[:3]
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        info["gpu"] = g.stdout.strip()
    except Exception as ex:  # pragma: no cover
        info["probe_error"] = str(ex)
    info["note"] = "All measurements run on CPU (numpy float64 dynamics; float32 sequential step_observation for timing). GPU unused."
    return info


def timed_ticks(net, o_eval: np.ndarray, c_eval: np.ndarray) -> dict:
    """Sequential deployed-path timing over all eval histories (1 warm-up history excluded)."""
    proc = psutil.Process()
    B, T, _ = o_eval.shape
    wall, cpu, pf, ts = [], [], [], []
    avail = []
    net.reset_online_state()
    for t in range(T):  # warm-up
        z = net.step_observation(o_eval[0, t].astype(np.float32))
    for i in range(B):
        avail.append(psutil.virtual_memory().available)
        net.reset_online_state()
        for t in range(T):
            x = o_eval[i, t].astype(np.float32)
            p0 = proc.memory_info().num_page_faults
            c0, w0 = process_time(), perf_counter()
            z = net.step_observation(x)
            if t == T - 1:
                net.decode_candidates(z, c_eval[i].astype(np.float32))
            w1, c1 = perf_counter(), process_time()
            p1 = proc.memory_info().num_page_faults
            wall.append((w1 - w0) * 1e3)
            cpu.append((c1 - c0) * 1e3)
            pf.append(p1 - p0)
            ts.append(time.time())
    wall, cpu, pf = np.array(wall), np.array(cpu), np.array(pf)
    med = float(np.median(wall))
    spike = wall > SPIKE_FACTOR * med
    gap = wall - cpu
    q = lambda a, p: round(float(np.percentile(a, p)), 3)  # noqa: E731
    return {
        "n_ticks": int(len(wall)),
        "cpu_timer_resolution_ms": round(time.get_clock_info("process_time").resolution * 1e3, 3),
        "total_cpu_over_total_wall": round(float(cpu.sum() / max(wall.sum(), 1e-9)), 3),
        "note": "per-tick CPU and wall-minus-CPU values are limited by the CPU timer resolution; use page faults, "
                "total CPU/wall and the external system counter log for spike attribution",
        "wall_ms": {"p50": q(wall, 50), "p95": q(wall, 95), "p99": q(wall, 99), "max": round(float(wall.max()), 3), "mean": round(float(wall.mean()), 3)},
        "cpu_ms": {"p50": q(cpu, 50), "p99": q(cpu, 99), "max": round(float(cpu.max()), 3)},
        "page_faults_per_tick": {"mean": round(float(pf.mean()), 2), "p99": q(pf, 99), "max": int(pf.max())},
        "spikes": {"definition": f"wall > {SPIKE_FACTOR} x median", "n": int(spike.sum()),
                   "with_page_faults_frac": round(float(np.mean(pf[spike] > 0)), 3) if spike.any() else None,
                   "mean_page_faults_spike_vs_normal": [round(float(pf[spike].mean()), 2) if spike.any() else None, round(float(pf[~spike].mean()), 2)],
                   "mean_wall_minus_cpu_ms_spike_vs_normal": [round(float(gap[spike].mean()), 3) if spike.any() else None, round(float(gap[~spike].mean()), 3)],
                   "mean_cpu_ms_spike_vs_normal": [round(float(cpu[spike].mean()), 3) if spike.any() else None, round(float(cpu[~spike].mean()), 3)],
                   "unix_times": [round(float(x), 3) for x in np.array(ts)[spike]][:200],
                   "wall_ms": [round(float(x), 2) for x in wall[spike]][:200]},
        "system_available_gb": {"min": round(min(avail) / 2**30, 2), "max": round(max(avail) / 2**30, 2)},
        "process_rss_mb_after": round(proc.memory_info().rss / 2**20, 1),
        "process_peak_wset_mb": round(getattr(proc.memory_info(), "peak_wset", 0) / 2**20, 1),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    build = json.loads(BUILD_JSON.read_text(encoding="utf-8"))
    cache_sha = {nm: s5._sha256_file(s5.DEFAULT_CACHE_DIR / f"{nm}.npz") for nm in GRAPHS.values()}
    pre_path = out / "PREREGISTRATION.json"
    if pre_path.exists():
        old = json.loads(pre_path.read_text(encoding="utf-8"))
        assert all(old[k] == PREREG[k] for k in PREREG), "preregistered gate text changed"
        assert old["graph_cache_sha256"] == cache_sha, "graph caches changed since preregistration"
    else:
        pre = {**PREREG, "written_at": datetime.now().isoformat(timespec="seconds"), "script_sha256": s5._sha256_file(Path(__file__)),
               "graph_cache_sha256": cache_sha, "build_json_sha256": s5._sha256_file(BUILD_JSON)}
        pre_path.write_text(json.dumps(pre, indent=2), encoding="utf-8")
    run_dir = out / "per_run"
    run_dir.mkdir(exist_ok=True)
    t0 = perf_counter()
    results: dict = {"machine": machine_info(), "runs": {}}

    with np.load(e6.DEFAULT_STAGE5_DIR / "e5_stage5_sequences.npz", allow_pickle=False) as d:
        arr = {k: d[k] for k in d.files}
    norms = []
    for arm in ("MaleCNS_V2_Full", "MaleCNS_V2_Rewired", "MLP_V2_Matched"):
        with np.load(e6.DEFAULT_STAGE5_DIR / "ckpts" / f"{arm}__s71203" / "weights_v2.npz") as d:
            norms.append({k: d[k].astype(np.float32) for k in ("s_mean", "s_std", "c_mean", "c_std")})
    results["norm_identical_across_stage5_arms"] = bool(all(np.array_equal(norms[0][k], n[k]) for n in norms[1:] for k in norms[0]))
    norm = norms[0]
    o_eval, c_eval = e6.normalize(arr["eval_all_o_seq"], arr["eval_all_c_pair"], norm, False)
    o_eval, c_eval = o_eval.astype(np.float64), c_eval.astype(np.float64)
    B, T, D = o_eval.shape
    cg = td.split_channel_groups(D)

    o_dir, pid_dir, dy = [], [], []
    for split, off in (("dev_all", 0), ("eval_all", 100000)):
        o_s, _ = e6.normalize(arr[f"{split}_o_seq"], arr[f"{split}_c_pair"], norm, False)
        part = e6.partner_index(arr[f"{split}_pair_idx"])
        o_c = 0.5 * (o_s + o_s[part])
        o_c[:, :, cg["emd_motion"]] = o_s[:, :, cg["emd_motion"]]
        o_dir.append(o_c)
        pid_dir.append(arr[f"{split}_pair_idx"].astype(np.int64) + off)
        dy.append(arr[f"{split}_y_motion"][:, 0])
    o_dir = np.concatenate(o_dir).astype(np.float32)
    pid_dir = np.concatenate(pid_dir)
    dy = np.concatenate(dy)
    keep_dir = np.abs(dy) > 1e-4
    y_dir = np.sign(dy[keep_dir])
    part_all = np.concatenate([e6.partner_index(arr["dev_all_pair_idx"]), 116 + e6.partner_index(arr["eval_all_pair_idx"])])
    results["directional_ceiling_raw_emd"] = round(vt.ridge_lopo(o_dir[keep_dir][:, -1, :][:, cg["emd_motion"]].astype(np.float64), y_dir, pid_dir[keep_dir], vt.RIDGE_LAMBDA), 4)

    init_match = {}
    for seed in INIT_SEEDS:
        ref = None
        for gi, (graph, sub) in enumerate(GRAPHS.items()):
            tg = perf_counter()
            rpath = run_dir / f"{graph}__s{seed}.json"
            net, extra = s5._make_v2_model("MaleCNS_V2_Full", seed=seed, subgraph_name=sub)
            nonedge = {k: np.asarray(v) for k, v in net.params.items() if k != "theta"}
            if graph == "Mode3":
                ref = nonedge
            else:
                init_match[f"{graph}__s{seed}"] = all(np.array_equal(nonedge[k], ref[k]) for k in ref)
            if rpath.exists():
                results["runs"][f"{graph}__s{seed}"] = json.loads(rpath.read_text(encoding="utf-8"))
                del net, extra
                gc.collect()
                continue
            rep = e6.BatchedReplay(net)
            dyn = td.Dyn(rep)
            dec = td.Decoder64(net)
            cols = td.node_cols(extra)
            nodes = {g: dyn.sens[cols[g]] for g in GROUPS}
            read = rep.read
            r: dict = {"n_nodes": int(net.n_nodes), "n_edges": int(net.nnz), "n_readout": int(len(read)),
                       "theta_all_init": bool(np.all(np.asarray(net.params["theta"]) == np.float32(net.theta_init)))}
            fw = dyn.forward(o_eval, 1, 0)
            sF = dyn.decision_substep(fw)
            g_final = dec.grad_h(fw["h"][sF], c_eval)
            se = dyn.vjp_to_ext(fw, g_final, sF)
            r["finite"] = bool(np.all(np.isfinite(g_final)) and all(np.all(np.isfinite(x)) for x in se) and all(np.all(np.isfinite(h)) for h in fw["h"]))
            r["decision_path_gain_by_capture"] = {
                g: [float(np.mean(np.sqrt(np.sum(se[k][nodes[g], :] ** 2, axis=0) / len(nodes[g])))) for k in range(T)] for g in GROUPS}
            r["G"] = {g: float(np.mean(v)) for g, v in r["decision_path_gain_by_capture"].items()}
            ch_cap = {ch: [] for ch in CHANNELS}
            for k in range(T):
                d_o = (dyn.b_eff @ se[k][dyn.sens, :]).T  # [B, D] dDelta/d o_k
                for ch in CHANNELS:
                    ch_cap[ch].append(float(np.mean(np.linalg.norm(d_o[:, cg[ch]], axis=1))))
            r["channel_decision_gain_by_capture"] = ch_cap
            r["G_channel"] = {ch: float(np.mean(v)) for ch, v in ch_cap.items()}
            r["readout_gain_by_capture"] = {g: vt.readout_gain_profile(dyn, fw, nodes[g], read, T) for g in GROUPS}
            r["G_readout"] = {g: float(np.mean(v)) for g, v in r["readout_gain_by_capture"].items()}
            rng = np.random.default_rng(12345 + 1000 * gi + seed)
            r["channel_readout_gain"] = {ch: vt.channel_gain(dyn, fw, cg[ch], read, T, rng) for ch in CHANNELS}
            sat = {}
            for g, nd in list(nodes.items()) + [("readout", read)]:
                zz = np.stack([fw["z"][k][nd, :] for k in range(T)])
                sat[g] = {"mean_slope": round(float(np.mean(1 - zz ** 2)), 4), "frac_sat": round(float(np.mean(np.abs(zz) > 0.95)), 4)}
            r["saturation"] = sat
            fwx = dyn.forward(o_eval, 1, vt.EXTRA_HOLD)
            r["max_abs_h_after_hold"] = float(np.max(np.abs(fwx["h"][-1])))
            r["spectral_radius_final_step"] = vt.spectral_radius(dyn, fw, sF)

            def zero_t4(t, drive, c=cols["T4T5"]):
                drive = drive.copy()
                drive[:, c] = 0.0
                return drive
            cz = np.zeros((len(o_dir), 2, c_eval.shape[2]), np.float32)
            hd = rep.run(o_dir, cz, keep_h=True)["h"][:, -1, :][:, read]
            hf = rep.run(o_dir, cz, drive_hook=zero_t4, keep_h=True)["h"][:, -1, :][:, read]
            r["directional_accuracy"] = round(vt.ridge_lopo(hd[keep_dir].astype(np.float64), y_dir, pid_dir[keep_dir], vt.RIDGE_LAMBDA), 4)
            r["directional_accuracy_T4T5_drive_zeroed"] = round(vt.ridge_lopo(hf[keep_dir].astype(np.float64), y_dir, pid_dir[keep_dir], vt.RIDGE_LAMBDA), 4)
            r["emd_only_readout_pair_diff_rms"] = float(np.sqrt(np.mean((hd - hd[part_all]) ** 2)))
            r["readout_state_rms"] = float(np.sqrt(np.mean(hd ** 2)))
            del rep, dyn, dec, fw, fwx, g_final, se, hd, hf
            gc.collect()
            r["runtime"] = timed_ticks(net, o_eval, c_eval)
            r["param_bytes"] = int(sum(np.asarray(v).nbytes for v in net.params.values()))
            r["elapsed_s"] = round(perf_counter() - tg, 1)
            results["runs"][f"{graph}__s{seed}"] = r
            rpath.write_text(json.dumps(r), encoding="utf-8")
            del net, extra
            gc.collect()
            print(f"[RelayDN] {graph} s{seed}: G_T4T5={r['G']['T4T5']:.3e} G_loom_ch={r['G_channel']['looming']:.3e} "
                  f"dir={r['directional_accuracy']:.3f} tick p50/p99/max={r['runtime']['wall_ms']['p50']}/{r['runtime']['wall_ms']['p99']}/{r['runtime']['wall_ms']['max']} ms "
                  f"({r['elapsed_s']}s)", flush=True)
    results["matched_init_nonedge_params_identical"] = init_match

    def R(x: str, y: str, getter) -> float:
        v = [getter(results["runs"][f"{x}__s{s}"]) / getter(results["runs"][f"{y}__s{s}"]) for s in INIT_SEEDS]
        return float(np.exp(np.mean(np.log(v))))

    def per_seed(x: str, y: str, getter) -> List[float]:
        return [round(getter(results["runs"][f"{x}__s{s}"]) / getter(results["runs"][f"{y}__s{s}"]), 4) for s in INIT_SEEDS]

    gT = lambda r: r["G"]["T4T5"]  # noqa: E731
    gL = lambda r: r["G_channel"]["looming"]  # noqa: E731
    integrity = {
        "build_saved_and_exact": bool(build["saved"] and all(v["exact_match"] for v in build["raw_feather_verification"].values())),
        "matched_init_all": bool(all(init_match.values())),
        "all_finite": bool(all(r.get("finite", False) for r in results["runs"].values())),
        "readout_saturation_le_0.10": bool(all(r["saturation"]["readout"]["frac_sat"] <= 0.10 for r in results["runs"].values())),
        "graph_caches_match_prereg": True,
    }
    g1 = R("RelayDN", "Variant", gT)
    g2 = R("RelayDN", "CtrlDN", gT)
    g3 = R("RelayDN", "Variant", gL)
    pg = R("RelayDN", "Mode3", gT)
    gate = {
        "R_T4T5_RelayDN_vs_Variant": g1, "R_T4T5_RelayDN_vs_CtrlDN": g2, "R_looming_channel_RelayDN_vs_Variant": g3,
        "per_seed": {"RelayDN/Variant": per_seed("RelayDN", "Variant", gT), "RelayDN/CtrlDN": per_seed("RelayDN", "CtrlDN", gT),
                     "loom RelayDN/Variant": per_seed("RelayDN", "Variant", gL), "RelayDN/Mode3": per_seed("RelayDN", "Mode3", gT)},
        "integrity": integrity,
        "checks": {"G1": g1 >= 1.5, "G2": g2 >= 1.5, "G3": 0.5 <= g3 <= 1.5, "integrity": all(integrity.values())},
    }
    gate["experiment_pass"] = bool(all(gate["checks"].values()))
    gate["R_T4T5_RelayDN_vs_Mode3"] = pg
    gate["progression_pass"] = bool(gate["experiment_pass"] and pg >= 5.0)
    results["gate"] = gate

    stats = {"G_T4T5": gT, "G_LC4_group": lambda r: r["G"]["LC4_LPLC2"], "G_looming_channel": gL,
             "G_emd_channel": lambda r: r["G_channel"]["emd_motion"],
             "G_readout_T4T5": lambda r: r["G_readout"]["T4T5"], "G_readout_LC4": lambda r: r["G_readout"]["LC4_LPLC2"]}
    pairs = [("Variant", "Mode3"), ("DNexp", "Mode3"), ("RelayDN", "Mode3"), ("CtrlDN", "Mode3"),
             ("DNexp", "Variant"), ("RelayDN", "DNexp"), ("RelayDN", "Variant"), ("CtrlDN", "Variant"), ("RelayDN", "CtrlDN")]
    results["ratios"] = {f"{x}/{y}": {k: round(R(x, y, f), 4) for k, f in stats.items()} for x, y in pairs}
    results["structural_vs_measured"] = {g: {"structural_T4T5_vs_Mode3": build["structural_flow_prediction"][g]["T4T5_vs_Mode3"],
                                             "measured_G_T4T5_vs_Mode3": 1.0 if g == "Mode3" else round(R(g, "Mode3", gT), 3)} for g in GRAPHS}
    repro = {}
    for g in ("Mode3", "Variant"):
        for s in INIT_SEEDS:
            p = V1_RUNS / f"{g}__s{s}.json"
            if p.exists():
                old = json.loads(p.read_text(encoding="utf-8"))
                new = results["runs"][f"{g}__s{s}"]
                repro[f"{g}__s{s}"] = max(abs(new["G"][k] / old["G"][k] - 1) for k in GROUPS)
    results["v1_reproduction_max_rel_diff_G"] = repro
    results["elapsed_s"] = round(perf_counter() - t0, 1)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    h = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256.json"}
    (out / "SHA256.json").write_text(json.dumps(h, indent=2), encoding="utf-8")
    print(json.dumps(gate, indent=1))
    print(f"[RelayDN] EXPERIMENT {'PASS' if gate['experiment_pass'] else 'FAIL'}; progression {'PASS' if gate['progression_pass'] else 'FAIL'} ({results['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
