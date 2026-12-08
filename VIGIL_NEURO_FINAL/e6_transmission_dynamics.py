#!/usr/bin/env python3
"""E.6 Task 2 + channel split: functional transmission on frozen Stage 5 checkpoints (no training).

Part A  Channel split. A<->B swaps of polar-memory (occupancy / knownness), looming, IPM and
        brightness/contrast channels separately, and a channel-group x node-group drive swap
        (MaleCNS only) that isolates which input channels reach the decision through which nodes.
Part B  Linearized transmission on the actual recurrent dynamics
          h_s = (1 - a) h_{s-1} + a tanh(W h_{s-1} + ext_s),   a = 0.45 per capture
        * exact backward Jacobian products v_{s-1} = J_s^T v_s from the decision score
          Delta = J_go - J_wait, giving dDelta/d(drive) per node group and dDelta/d(input) per
          channel group at every capture (path gain vs input-weight magnitude);
        * validation: linear prediction of each single-capture A<->B swap vs the nonlinear swap;
        * activation saturation per node group;
        * excitation/inhibition cancellation index for a T4/T5 (and LC4) impulse;
        * extended-horizon impulse response (late vs weak);
        * multirate diagnostic: m substeps per capture with a/m (same time constant), impulse
          arrival in physical time. Frozen weights were trained at m = 1, so only signal
          propagation is interpreted, never decisions.

Run with the rover runtime:  .\\rover-python.ps1 VIGIL_NEURO_FINAL\\e6_transmission_dynamics.py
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

ROOT = PKG.parent
DEFAULT_OUT = ROOT / "runs" / "e6-transmission-dynamics-v1"
DYN_ARMS = ("MaleCNS_V2_Full", "MaleCNS_V2_Rewired", "MaleCNS_V2_T4T5_Ablated")
SPLIT_ARMS = ("MaleCNS_V2_Full", "MaleCNS_V2_Rewired", "MLP_V2_Matched", "MaleCNS_V2_T4T5_Ablated")
NODE_GROUPS = ("T4T5", "LC4_LPLC2", "heading_belief_shared")
EXTRA_HOLD = 12
SUBSTEPS = (1, 2, 5)


def split_channel_groups(D: int = 171) -> Dict[str, np.ndarray]:
    g = e6.channel_groups(D)
    pm = g["polar_memory"]
    return {
        "ipm": np.arange(0, 2),
        "brightness_contrast": np.arange(2, 4),
        "looming": np.arange(4, 7),
        "polar_memory": pm,
        "polar_occupancy": pm[:20],
        "polar_knownness": pm[20:],
        "polar_memory+looming": np.union1d(pm, np.arange(4, 7)),
        "non_motion": g["non_motion"],
        "emd_motion": g["emd_motion"],
        "tracker": g["tracker"],
    }


# --------------------------------------------------------------------------------------
# float64 decoder and its gradient w.r.t. the readout state
# --------------------------------------------------------------------------------------


class Decoder64:
    def __init__(self, net):
        self.p = {k: np.asarray(v, dtype=np.float64) for k, v in net.params.items() if k not in ("theta",)}
        self.n_h = int(net.n_horizons)
        self.read = net.readout_idx_cpu

    def delta(self, zl: np.ndarray, c_n: np.ndarray) -> np.ndarray:
        """zl [B, L], c_n [B, 2, C] -> J_go - J_wait [B]."""
        p = self.p
        e = np.tanh(c_n @ p["w_a"] + p["b_a"])
        zr = zl[:, None, :]
        u = np.tanh(zr @ p["w_hz"] + e @ p["w_ae"] + ((zr @ p["p_bil"]) * (e @ p["q_bil"])) @ p["u_bil"])
        raw = u @ p["w_out"] + p["b_out"]
        q = np.clip(1.0 / (1.0 + np.exp(-np.clip(raw[..., : self.n_h], -25, 25))), 1e-5, 1 - 1e-5)
        r = 1.0 - np.prod(1.0 - q, axis=-1)
        J = raw[..., self.n_h + 1] + 0.5 * raw[..., self.n_h + 2] - 1.5 * r
        return J[:, 0] - J[:, 1]

    def grad_h(self, h: np.ndarray, c_n: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """dDelta/dh for h [n, B] -> [n, B] (nonzero only on readout nodes)."""
        hr = h[self.read, :].T  # [B, n_read]
        zl = np.tanh(hr @ self.p["w_z"])
        L = zl.shape[1]
        gz = np.zeros_like(zl)
        for j in range(L):
            zp, zm = zl.copy(), zl.copy()
            zp[:, j] += eps
            zm[:, j] -= eps
            gz[:, j] = (self.delta(zp, c_n) - self.delta(zm, c_n)) / (2 * eps)
        g_read = ((1.0 - zl * zl) * gz) @ self.p["w_z"].T  # [B, n_read]
        g = np.zeros_like(h)
        g[self.read, :] = g_read.T
        return g


# --------------------------------------------------------------------------------------
# Forward with stored activations, substeps and hold-extension; JVP / VJP
# --------------------------------------------------------------------------------------


class Dyn:
    def __init__(self, rep: e6.BatchedReplay):
        self.rep = rep
        self.net = rep.net
        self.W = rep.W.astype(np.float64).tocsr()
        self.WT = self.W.T.tocsr()
        self.b_eff = rep.b_eff.astype(np.float64)
        self.h_bias = np.asarray(rep.params["h_bias"], dtype=np.float64)
        self.sens = rep.sens
        self.n = int(self.net.n_nodes)
        self.alpha = float(self.net.alpha)

    def ext_of(self, drive: np.ndarray) -> np.ndarray:
        """drive [B, n_sens] -> ext [n, B]."""
        ext = np.zeros((self.n, drive.shape[0]))
        ext[self.sens, :] += (drive + self.h_bias[None, :]).T
        return ext

    def forward(self, o_n: np.ndarray, m: int = 1, hold: int = 0) -> dict:
        """Substeps s = 0..S-1; capture k occupies substeps [k*m, (k+1)*m). Hold repeats last capture."""
        B, T, _ = o_n.shape
        a = self.alpha / m
        caps = list(range(T)) + [T - 1] * hold
        h = np.zeros((self.n, B))
        hs, zs, cap_of = [], [], []
        for ci, k in enumerate(caps):
            ext = self.ext_of(o_n[:, k, :].astype(np.float64) @ self.b_eff)
            for _ in range(m):
                z = np.tanh(self.W @ h + ext)
                h = (1.0 - a) * h + a * z
                hs.append(h)
                zs.append(z)
                cap_of.append(ci)
        return {"h": hs, "z": zs, "cap_of": np.asarray(cap_of), "a": a, "m": m, "T": T}

    def decision_substep(self, fw: dict) -> int:
        return fw["m"] * fw["T"] - 1

    def jvp(self, fw: dict, d_ext_by_cap: Dict[int, np.ndarray], only_step: Optional[int] = None):
        """Forward tangent: d_ext_by_cap[ci] = [n, B] added to ext during capture interval ci.

        Returns the list of tangents for every substep, or only the tangent at `only_step`.
        """
        a = fw["a"]
        dh = np.zeros_like(fw["h"][0])
        out = []
        for s, (z, ci) in enumerate(zip(fw["z"], fw["cap_of"])):
            pre = self.W @ dh
            if int(ci) in d_ext_by_cap:
                pre = pre + d_ext_by_cap[int(ci)]
            dh = (1.0 - a) * dh + a * (1.0 - z * z) * pre
            if only_step is None:
                out.append(dh)
            elif s == only_step:
                return dh
        return out

    def vjp_to_ext(self, fw: dict, g_final: np.ndarray, s_final: int) -> List[np.ndarray]:
        """dDelta/d(ext_s) for s = 0..s_final, given g_final = dDelta/dh_{s_final}."""
        a = fw["a"]
        v = g_final
        sens_ext = [None] * (s_final + 1)
        for s in range(s_final, -1, -1):
            z = fw["z"][s]
            gpre = a * (1.0 - z * z) * v  # dDelta/d(pre-activation at s) = dDelta/d(ext_s)
            sens_ext[s] = gpre
            v = (1.0 - a) * v + self.WT @ gpre
        return sens_ext


# --------------------------------------------------------------------------------------


def node_cols(extra: dict) -> Dict[str, np.ndarray]:
    return {k: v for k, v in e6.node_group_columns(extra).items() if k in NODE_GROUPS}


def part_a(arr: dict, models: dict, extras: dict) -> dict:
    o_raw, c_raw = arr["eval_all_o_seq"], arr["eval_all_c_pair"]
    gp = arr["eval_all_goal_pair"]
    part = e6.partner_index(arr["eval_all_pair_idx"])
    B, T, D = o_raw.shape
    cg = split_channel_groups(D)
    out = {}
    for arm in SPLIT_ARMS:
        for seed in e6.SEEDS:
            rep, norm, dir_ab = models[(arm, seed)]
            o_n, c_n = e6.normalize(o_raw, c_raw, norm, dir_ab)
            o_np = o_n[part]
            base = rep.run(o_n, c_n)
            prt = rep.run(o_np, c_n[part])
            d0, dp_ = base["delta"][:, -1], prt["delta"][:, -1]
            res = {"channel_swaps": {}, "channel_x_node_swaps": {}}
            for gname, idx in cg.items():
                o2 = o_n.copy()
                o2[:, :, idx] = o_np[:, :, idx]
                pr = rep.run(o2, c_n)
                tf, _ = e6._transfer(pr["delta"][:, -1], d0, dp_)
                res["channel_swaps"][gname] = {
                    "transfer": round(tf, 4),
                    "flips": int(np.sum(pr["choice"] != base["choice"])),
                    "goal_rate": round(float(gp[np.arange(B), pr["choice"]].mean()), 4),
                }
            if rep.is_malecns:
                cols_by = node_cols(extras[(arm, seed)])
                b_eff = rep.b_eff
                for gname in ("polar_memory", "looming", "ipm", "brightness_contrast", "emd_motion", "tracker"):
                    idx = cg[gname]
                    d_drive = (o_np[:, :, idx] - o_n[:, :, idx]) @ b_eff[idx, :]  # [B, T, n_sens]
                    for ng, cols in cols_by.items():
                        def hook(t, drive, cols=cols, d_drive=d_drive):
                            drive = drive.copy()
                            drive[:, cols] += d_drive[:, t][:, cols]
                            return drive
                        pr = rep.run(o_n, c_n, drive_hook=hook)
                        tf, _ = e6._transfer(pr["delta"][:, -1], d0, dp_)
                        res["channel_x_node_swaps"][f"{gname} -> {ng}"] = {
                            "transfer": round(tf, 4),
                            "flips": int(np.sum(pr["choice"] != base["choice"])),
                            "routed_weight_fro": round(float(np.linalg.norm(b_eff[np.ix_(idx, cols)])), 4),
                        }
            out[f"{arm}__s{seed}"] = res
    return out


def part_b(arr: dict, models: dict, extras: dict) -> dict:
    o_raw, c_raw = arr["eval_all_o_seq"], arr["eval_all_c_pair"]
    part = e6.partner_index(arr["eval_all_pair_idx"])
    B, T, D = o_raw.shape
    cg = split_channel_groups(D)
    out = {}
    for arm in DYN_ARMS:
        for seed in e6.SEEDS:
            t0 = perf_counter()
            rep, norm, dir_ab = models[(arm, seed)]
            dyn = Dyn(rep)
            dec = Decoder64(rep.net)
            o_n, c_n = e6.normalize(o_raw, c_raw, norm, dir_ab)
            o_n = o_n.astype(np.float64)
            c_n = c_n.astype(np.float64)
            o_np = o_n[part]
            cols_by = node_cols(extras[(arm, seed)])
            sens = dyn.sens
            groups_nodes = {k: sens[v] for k, v in cols_by.items()}
            read = rep.read
            res: dict = {}

            fw = dyn.forward(o_n, 1, 0)
            # parity with the float32 replay
            ref = rep.run(o_n.astype(np.float32), c_n.astype(np.float32))["delta"][:, -1]
            zl = np.tanh(fw["h"][-1][read, :].T @ dec.p["w_z"])
            res["float64_vs_float32_delta_maxdiff"] = float(np.max(np.abs(dec.delta(zl, c_n) - ref)))

            # --- 1. backward Jacobian products: dDelta/d(drive) per node group, dDelta/d(o) per channel group
            sF = dyn.decision_substep(fw)
            g_final = dec.grad_h(fw["h"][sF], c_n)
            sens_ext = dyn.vjp_to_ext(fw, g_final, sF)
            path_gain = {ng: [] for ng in groups_nodes}
            in_gain = {gname: [] for gname in ("polar_memory", "looming", "emd_motion", "tracker", "ipm", "brightness_contrast")}
            lin_swap_pred = {gname: np.zeros(B) for gname in in_gain}
            for k in range(T):
                se = sens_ext[k]  # [n, B]
                for ng, nodes in groups_nodes.items():
                    path_gain[ng].append(float(np.mean(np.sqrt(np.sum(se[nodes, :] ** 2, axis=0) / len(nodes)))))
                d_o = (dyn.b_eff @ se[sens, :]).T  # [B, D]  dDelta/d o_k
                for gname in in_gain:
                    idx = cg[gname]
                    in_gain[gname].append(float(np.mean(np.linalg.norm(d_o[:, idx], axis=1))))
                    lin_swap_pred[gname] += np.sum(d_o[:, idx] * (o_np[:, k, idx] - o_n[:, k, idx]), axis=1)
            res["path_gain_rms_per_node_by_capture"] = {k: [round(x, 6) for x in v] for k, v in path_gain.items()}
            res["input_gain_by_capture"] = {k: [round(x, 6) for x in v] for k, v in in_gain.items()}
            res["input_weight_fro_by_channel_x_node_group"] = {
                f"{gname} -> {ng}": round(float(np.linalg.norm(dyn.b_eff[np.ix_(cg[gname], cols)])), 4)
                for gname in ("polar_memory", "looming", "emd_motion", "tracker") for ng, cols in cols_by.items()
            }
            # natural drive magnitude per node group (std across histories of observation drive)
            drive = np.einsum("btd,dn->btn", o_n, dyn.b_eff)
            res["drive_std_by_node_group"] = {ng: round(float(drive[:, :, cols].std()), 4) for ng, cols in cols_by.items()}
            res["drive_AminusB_rms_by_node_group"] = {
                ng: round(float(np.sqrt(np.mean((drive[part][:, :, cols] - drive[:, :, cols]) ** 2))), 4) for ng, cols in cols_by.items()
            }

            # --- 2. validation: linear prediction vs nonlinear sustained channel swap
            d0 = rep.run(o_n.astype(np.float32), c_n.astype(np.float32))["delta"][:, -1]
            val = {}
            for gname in ("polar_memory", "emd_motion", "looming", "tracker"):
                o2 = o_n.copy()
                o2[:, :, cg[gname]] = o_np[:, :, cg[gname]]
                dnl = rep.run(o2.astype(np.float32), c_n.astype(np.float32))["delta"][:, -1] - d0
                lp = lin_swap_pred[gname]
                cc = float(np.corrcoef(lp, dnl)[0, 1]) if np.std(lp) > 1e-12 and np.std(dnl) > 1e-12 else float("nan")
                val[gname] = {"corr_linear_vs_actual": round(cc, 4), "mean_abs_linear": round(float(np.mean(np.abs(lp))), 5),
                              "mean_abs_actual": round(float(np.mean(np.abs(dnl))), 5)}
            res["linearization_check_sustained_swap"] = val

            # --- 3. saturation
            sat = {}
            for ng, nodes in list(groups_nodes.items()) + [("readout", read)]:
                zz = np.stack([fw["z"][k][nodes, :] for k in range(T)])
                sat[ng] = {"mean_slope_1_minus_z2": round(float(np.mean(1 - zz ** 2)), 4),
                           "frac_abs_z_gt_0.95": round(float(np.mean(np.abs(zz) > 0.95)), 4)}
            res["saturation"] = sat

            # --- 4. impulse responses (unit-energy over group's sensory nodes), cancellation, late vs weak
            fwx = dyn.forward(o_n, 1, EXTRA_HOLD)
            S = len(fwx["h"])
            g_by_s = [dec.grad_h(fwx["h"][s], c_n) for s in range(S)]
            imp = {}
            Wabs = abs(dyn.W)
            for ng, nodes in groups_nodes.items():
                for k in (0, 4, 8):
                    de = np.zeros((dyn.n, B))
                    de[nodes, :] = 1.0 / np.sqrt(len(nodes))
                    tang = dyn.jvp(fwx, {k: de})
                    read_rms = [float(np.sqrt(np.mean(tang[s][read, :] ** 2))) for s in range(S)]
                    ddelta = [float(np.mean(np.abs(np.sum(g_by_s[s] * tang[s], axis=0)))) for s in range(S)]
                    # cancellation index at the first two downstream steps
                    ci = []
                    for s in (k + 1, k + 2):
                        if s >= S:
                            break
                        dh = tang[s - 1]
                        net = np.abs(dyn.W @ dh)
                        gross = Wabs @ np.abs(dh)
                        mask = ~np.isin(np.arange(dyn.n), nodes)
                        ci.append(round(float(net[mask].sum() / max(gross[mask].sum(), 1e-30)), 4))
                    imp[f"{ng}@k{k}"] = {
                        "readout_rms_by_substep": [float(f"{x:.4g}") for x in read_rms],
                        "abs_ddelta_by_substep": [float(f"{x:.4g}") for x in ddelta],
                        "abs_ddelta_at_decision": float(f"{ddelta[T - 1]:.4g}"),
                        "abs_ddelta_peak_extended": float(f"{max(ddelta):.4g}"),
                        "peak_substep_extended": int(np.argmax(ddelta)),
                        "cancellation_index_next_2_steps": ci,
                    }
            res["impulse_unit_energy"] = imp

            # --- 5. multirate diagnostic (physical-time propagation only)
            mr = {}
            for m in SUBSTEPS:
                fwm = dyn.forward(o_n, m, 0)
                sFm = dyn.decision_substep(fwm)
                gm = dec.grad_h(fwm["h"][sFm], c_n)
                for ng, nodes in groups_nodes.items():
                    row = []
                    for k in range(T):
                        de = np.zeros((dyn.n, B))
                        de[nodes, :] = 1.0 / np.sqrt(len(nodes))
                        tang = dyn.jvp(fwm, {k: de})
                        row.append(float(f"{np.mean(np.abs(np.sum(gm * tang[sFm], axis=0))):.4g}"))
                    mr[f"m{m}/{ng}"] = row
                zl = np.tanh(fwm["h"][sFm][read, :].T @ dec.p["w_z"])
                mr[f"m{m}/decisions_unchanged_vs_m1_frac"] = round(float(np.mean(np.sign(dec.delta(zl, c_n)) == np.sign(ref))), 4)
            res["multirate_abs_ddelta_at_decision_by_impulse_capture"] = mr
            out[f"{arm}__s{seed}"] = res
            print(f"[E6 dynamics] {arm}__s{seed} ({perf_counter() - t0:.1f}s)", flush=True)
    return out


# --------------------------------------------------------------------------------------


def _mean_over_seeds(d: dict, arm: str, getter) -> Optional[np.ndarray]:
    vals = [np.asarray(getter(v), dtype=float) for k, v in d.items() if k.startswith(arm + "__")]
    vals = [v for v in vals if v is not None]
    return np.mean(vals, axis=0) if vals else None


def write_report(out_dir: Path, A: dict, Bd: dict, meta: dict) -> None:
    L: List[str] = []
    L.append("# E.6 Transmission Dynamics and Channel Split (frozen Stage 5 checkpoints)\n")
    L.append(f"**Run:** `runs/{out_dir.name}` · **Created:** {meta['created_at']} · CPU, no training · eval_all, 68 histories, 3 seeds per arm\n")

    L.append("## A. Which non-motion channels carry the intact model's decision\n")
    L.append("Transfer of the within-pair decision gap when only that channel group is swapped A↔B at every capture (0 = none, 1 = all), median over histories then mean over seeds; flips of 68 in brackets.\n")
    arms = SPLIT_ARMS
    names = list(next(iter(A.values()))["channel_swaps"].keys())
    L.append("| Channel group | " + " | ".join(f"`{a}`" for a in arms) + " |")
    L.append("|---|" + "---:|" * len(arms))
    for nm in names:
        cells = []
        for a in arms:
            tf = _mean_over_seeds(A, a, lambda r: r["channel_swaps"][nm]["transfer"])
            fl = _mean_over_seeds(A, a, lambda r: r["channel_swaps"][nm]["flips"])
            cells.append(f"{float(tf):+.2f} ({float(fl):.0f})")
        L.append(f"| `{nm}` | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Channel group × node group: swap only the part of the drive that a channel group sends into one node group (MaleCNS). Transfer (flips); `—` = no routed weights.\n")
    keys = list(next(v for k, v in A.items() if k.startswith("MaleCNS_V2_Full"))["channel_x_node_swaps"].keys())
    marms = [a for a in arms if a.startswith("MaleCNS")]
    L.append("| Channel → node group | " + " | ".join(f"`{a}`" for a in marms) + " |")
    L.append("|---|" + "---:|" * len(marms))
    for kk in keys:
        cells = []
        for a in marms:
            w = _mean_over_seeds(A, a, lambda r: r["channel_x_node_swaps"][kk]["routed_weight_fro"])
            if w is None or float(w) == 0.0:
                cells.append("—")
                continue
            tf = _mean_over_seeds(A, a, lambda r: r["channel_x_node_swaps"][kk]["transfer"])
            fl = _mean_over_seeds(A, a, lambda r: r["channel_x_node_swaps"][kk]["flips"])
            cells.append(f"{float(tf):+.2f} ({float(fl):.0f})")
        L.append(f"| `{kk}` | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## B. Transmission on the actual recurrent dynamics\n")
    L.append("### B.1 Path gain vs input weights\n")
    L.append("**Path gain**: RMS per node of ∂Δ/∂(drive) for drive injected into a node group at capture k (Δ = J_go − J_wait at the decision). It depends only on the recurrent graph, its trained gains and the network state, not on input weights. Mean over seeds.\n")
    T = len(next(iter(Bd.values()))["path_gain_rms_per_node_by_capture"]["T4T5"])
    L.append("| Arm | Node group | " + " | ".join(f"k={k}" for k in range(T)) + " |")
    L.append("|---|---|" + "---:|" * T)
    for a in DYN_ARMS:
        for ng in NODE_GROUPS:
            v = _mean_over_seeds(Bd, a, lambda r: r["path_gain_rms_per_node_by_capture"][ng])
            L.append(f"| `{a}` | {ng} | " + " | ".join(f"{x:.2e}" for x in v) + " |")
    L.append("")
    L.append("Input-weight size and natural drive, mean over seeds:\n")
    L.append("| Arm | " + " | ".join(f"‖B‖ {k}" for k in ("emd→T4T5", "memory→heading/belief", "looming→LC4")) + " | drive A−B RMS: T4T5 | heading/belief | LC4 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for a in DYN_ARMS:
        w1 = _mean_over_seeds(Bd, a, lambda r: r["input_weight_fro_by_channel_x_node_group"]["emd_motion -> T4T5"])
        w2 = _mean_over_seeds(Bd, a, lambda r: r["input_weight_fro_by_channel_x_node_group"]["polar_memory -> heading_belief_shared"])
        w3 = _mean_over_seeds(Bd, a, lambda r: r["input_weight_fro_by_channel_x_node_group"]["looming -> LC4_LPLC2"])
        d1 = _mean_over_seeds(Bd, a, lambda r: r["drive_AminusB_rms_by_node_group"]["T4T5"])
        d2 = _mean_over_seeds(Bd, a, lambda r: r["drive_AminusB_rms_by_node_group"]["heading_belief_shared"])
        d3 = _mean_over_seeds(Bd, a, lambda r: r["drive_AminusB_rms_by_node_group"]["LC4_LPLC2"])
        L.append(f"| `{a}` | {float(w1):.3f} | {float(w2):.3f} | {float(w3):.3f} | {float(d1):.4f} | {float(d2):.4f} | {float(d3):.4f} |")
    L.append("")
    L.append("Input gain ‖∂Δ/∂o_k‖ per channel group (normalized input units), mean over seeds:\n")
    L.append("| Arm | Channel group | " + " | ".join(f"k={k}" for k in range(T)) + " |")
    L.append("|---|---|" + "---:|" * T)
    for a in DYN_ARMS:
        for gname in ("emd_motion", "polar_memory", "looming", "tracker"):
            v = _mean_over_seeds(Bd, a, lambda r: r["input_gain_by_capture"][gname])
            L.append(f"| `{a}` | {gname} | " + " | ".join(f"{x:.2e}" for x in v) + " |")
    L.append("")
    L.append("Linearization check (sustained A↔B swap, linear prediction from the Jacobian products vs the actual nonlinear effect), seed 0:\n")
    for a in DYN_ARMS:
        r = Bd[f"{a}__s{e6.SEEDS[0]}"]["linearization_check_sustained_swap"]
        L.append(f"- `{a}`: " + "; ".join(f"{g} corr {v['corr_linear_vs_actual']:+.2f} (|lin| {v['mean_abs_linear']:.3g} vs |actual| {v['mean_abs_actual']:.3g})" for g, v in r.items()))
    L.append("")

    L.append("### B.2 Saturation\n")
    L.append("| Arm | Group | mean (1 − z²) | frac |z| > 0.95 |")
    L.append("|---|---|---:|---:|")
    for a in DYN_ARMS:
        for ng in list(NODE_GROUPS) + ["readout"]:
            s1 = _mean_over_seeds(Bd, a, lambda r: r["saturation"][ng]["mean_slope_1_minus_z2"])
            s2 = _mean_over_seeds(Bd, a, lambda r: r["saturation"][ng]["frac_abs_z_gt_0.95"])
            L.append(f"| `{a}` | {ng} | {float(s1):.3f} | {float(s2):.3f} |")
    L.append("")

    L.append("### B.3 Late or weak? Unit-energy impulse, extended horizon\n")
    L.append(f"A unit-energy drive impulse into a node group at capture k; the last observation is then held for {EXTRA_HOLD} extra steps. |δΔ| at the decision (capture {T - 1}) vs the peak over the extended horizon. Cancellation index = |Σ w·δh| / Σ|w·δh| over downstream nodes for the next two steps (1 = no cancellation, 0 = complete). Mean over seeds.\n")
    L.append("| Arm | Impulse | |δΔ| at decision | peak |δΔ| (extended) | peak step | cancellation index |")
    L.append("|---|---|---:|---:|---:|---|")
    for a in DYN_ARMS:
        for ng in NODE_GROUPS:
            for k in (0, 4, 8):
                key = f"{ng}@k{k}"
                v1 = _mean_over_seeds(Bd, a, lambda r: r["impulse_unit_energy"][key]["abs_ddelta_at_decision"])
                v2 = _mean_over_seeds(Bd, a, lambda r: r["impulse_unit_energy"][key]["abs_ddelta_peak_extended"])
                pk = _mean_over_seeds(Bd, a, lambda r: r["impulse_unit_energy"][key]["peak_substep_extended"])
                ci = Bd[f"{a}__s{e6.SEEDS[0]}"]["impulse_unit_energy"][key]["cancellation_index_next_2_steps"]
                L.append(f"| `{a}` | {ng} @ k={k} | {float(v1):.2e} | {float(v2):.2e} | {float(pk):.1f} | {ci} |")
    L.append("")

    L.append("### B.4 Multirate diagnostic (frozen weights, same time constant)\n")
    L.append("m substeps per capture with a/m per substep (Euler discretisation of the same leaky dynamics; a = 0.45 per 0.1 s capture, τ ≈ 0.22 s). Entry = |δΔ| at the decision for a unit-energy impulse held over capture k. **Only propagation is interpreted:** the weights were trained at m = 1, so decisions under m > 1 are out of distribution (agreement with m = 1 shown).\n")
    L.append("| Arm | m | Group | " + " | ".join(f"k={k}" for k in range(T)) + " | decisions = m1 |")
    L.append("|---|---:|---|" + "---:|" * T + "---:|")
    for a in DYN_ARMS:
        for m in SUBSTEPS:
            agree = _mean_over_seeds(Bd, a, lambda r: r["multirate_abs_ddelta_at_decision_by_impulse_capture"][f"m{m}/decisions_unchanged_vs_m1_frac"])
            for ng in ("T4T5", "LC4_LPLC2"):
                v = _mean_over_seeds(Bd, a, lambda r: r["multirate_abs_ddelta_at_decision_by_impulse_capture"][f"m{m}/{ng}"])
                L.append(f"| `{a}` | {m} | {ng} | " + " | ".join(f"{x:.1e}" for x in v) + f" | {float(agree):.2f} |")
    L.append("")
    par = max(v["float64_vs_float32_delta_maxdiff"] for v in Bd.values())
    L.append(f"float64 analysis path vs float32 replay, max |ΔΔ| = `{par:.2e}`.\n")
    (out_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage5-dir", type=Path, default=e6.DEFAULT_STAGE5_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    t0 = perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.stage5_dir / "e5_stage5_sequences.npz", allow_pickle=False) as d:
        arr = {k: d[k] for k in d.files}
    models, extras = {}, {}
    for arm in set(SPLIT_ARMS) | set(DYN_ARMS):
        for seed in e6.SEEDS:
            net, norm, extra = e6.load_checkpoint(arm, seed, args.stage5_dir)
            models[(arm, seed)] = (e6.BatchedReplay(net), norm, arm == "MaleCNS_V2_T4T5_Ablated")
            extras[(arm, seed)] = extra
    A = part_a(arr, models, extras)
    (out_dir / "channel_split.json").write_text(json.dumps(A, indent=2), encoding="utf-8")
    print(f"[E6 dynamics] part A done ({perf_counter() - t0:.1f}s)", flush=True)
    Bd = part_b(arr, models, extras)
    (out_dir / "dynamics.json").write_text(json.dumps(Bd, indent=2), encoding="utf-8")
    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(perf_counter() - t0, 1),
        "inputs_sha256": {"e5_stage5_sequences.npz": s5._sha256_file(args.stage5_dir / "e5_stage5_sequences.npz"),
                          "script": s5._sha256_file(Path(__file__)), "e6_module": s5._sha256_file(PKG / "e6_motion_transmission.py")},
    }
    write_report(out_dir, A, Bd, meta)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[E6 dynamics] done in {perf_counter() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
