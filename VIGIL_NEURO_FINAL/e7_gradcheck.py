#!/usr/bin/env python3
"""E.7 Stage A gradient validation for RelayDN (and Mode 3 for comparison). No training.

1. Central finite differences vs analytic BPTT gradients of the Stage 5 training loss for the largest-
   gradient element in each pathway group: theta on T4/T5->relay, relay->relay, relay->relay-fed-DN and
   other edges; b_in on EMD rows of the newest and oldest history slot; h_bias; w_z; w_out.
2. Gradient-flow audit: per-group theta gradient norms and nonzero fractions on a 32-row training batch.
3. Float64 decision gradient (used for information age) vs finite differences of Delta w.r.t. EMD input
   at captures 0, 4 and 6.
The analytic backward pass loops over all T captures (no truncation); check 1 on b_in (shared across
time) would disagree with finite differences if any capture were dropped.

Run:  python -B VIGIL_NEURO_FINAL/e7_gradcheck.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e5_stage5_experiment as s5  # noqa: E402
import e6_motion_transmission as e6  # noqa: E402
import e6_transmission_dynamics as td  # noqa: E402
import e7_stageA as e7  # noqa: E402

OUT = PKG.parent / "runs" / "e7-stageA-v1" / "gradient_validation.json"
LAM = (0.45, 0.20, 1.00, 0.50, 1.40)


def batch(arr: dict, n: int = 32):
    o, c = arr["dev_all_o_seq"], arr["dev_all_c_pair"]
    sm, ss = o.mean(axis=(0, 1)), np.maximum(o.std(axis=(0, 1)), 1e-3)
    cf = c.reshape(-1, c.shape[-1])
    cm, cs = cf.mean(0), np.maximum(cf.std(0), 1e-3)
    ym, yn = arr["dev_all_y_motion"], arr["dev_all_y_next"]
    idx = np.arange(n // 2)
    o_n = np.repeat(((o[idx] - sm) / ss).astype(np.float32), 2, axis=0)
    c_n = ((c[idx] - cm) / cs).astype(np.float32).reshape(-1, c.shape[-1])
    rep = lambda a: np.repeat(a[idx], 2, axis=0) if a.ndim == 1 else a[idx].reshape(-1, *a.shape[2:])  # noqa: E731
    kw = dict(y_surv_q=rep(arr["dev_all_q_pair"]), y_surv_m=rep(arr["dev_all_m_pair"]), y_prog=rep(arr["dev_all_prog_pair"]).ravel(),
              y_util=rep(arr["dev_all_util_pair"]).ravel(), y_viab=rep(arr["dev_all_viab_pair"]).ravel(),
              y_motion=np.repeat(((ym[idx] - ym.mean(0)) / np.maximum(ym.std(0), 1e-3)).astype(np.float32), 2, axis=0),
              y_next_obs=np.repeat(((yn[idx] - yn.mean(0)) / np.maximum(yn.std(0), 1e-3)).astype(np.float32), 2, axis=0), lambdas=LAM)
    return o_n, c_n, kw, (sm, ss, cm, cs)


def edge_groups(net, sub) -> dict:
    g = sub["groups"]
    post = np.repeat(np.arange(net.n_nodes), np.diff(net.indptr_cpu))
    pre = net.indices_cpu
    t4 = g["t4t5_directional_motion"].astype(bool)
    rel = g.get("lobula_plate_relay", np.zeros(net.n_nodes, bool)).astype(bool)
    rdn = g.get("relay_fed_dn", np.zeros(net.n_nodes, bool)).astype(bool)
    ro = np.zeros(net.n_nodes, bool)
    ro[net.readout_idx_cpu] = True
    cats = {"T4T5->relay": t4[pre] & rel[post], "relay->relay": rel[pre] & rel[post], "relay->relayDN": rel[pre] & rdn[post],
            "relay->other_readout": rel[pre] & ro[post] & ~rdn[post]}
    used = np.zeros(len(pre), bool)
    for v in cats.values():
        used |= v
    cats["other"] = ~used
    return cats


def fd_check(net, o_n, c_n, kw, name, flat_index, eps) -> dict:
    loss0, grads, _ = net.forward_sequence_and_grads(o_n, c_n, **kw)
    ga = float(np.asarray(grads[name]).ravel()[flat_index])
    p = net.params[name]
    orig = float(p.ravel()[flat_index])
    p.ravel()[flat_index] = orig + eps
    lp = net.forward_sequence_and_grads(o_n, c_n, **kw)[0]
    p.ravel()[flat_index] = orig - eps
    lm = net.forward_sequence_and_grads(o_n, c_n, **kw)[0]
    p.ravel()[flat_index] = orig
    gn = (lp - lm) / (2 * eps)
    return {"param": name, "index": int(flat_index), "analytic": ga, "finite_diff": gn,
            "rel_err": abs(ga - gn) / max(abs(ga), abs(gn), 1e-12)}


def main() -> int:
    data = s5.build_or_load_stage5_dataset(e7.BENCH, cache_npz=e7.STAGE5_DIR / "e5_stage5_sequences.npz", workers=1)
    arr = data["arrays"]
    o_n, c_n, kw, (sm, ss, cm, cs) = batch(arr)
    report = {"tolerance_rel_err": 0.05, "backward_truncation": "none: backward loop runs t = T-1..0 over all 9 captures (malecns_v2_arch.py)", "arms": {}}
    ok_all = True
    for arm in ("A_RelayDN", "G_Mode3"):
        net, extra = e7.make_model(arm, 71203, 0)
        _, grads, _ = net.forward_sequence_and_grads(o_n, c_n, **kw)
        gth = np.asarray(grads["theta"])
        cats = edge_groups(net, extra["sub"])
        flow = {k: {"n_edges": int(m.sum()), "grad_l2": float(np.linalg.norm(gth[m])), "frac_nonzero": round(float(np.mean(gth[m] != 0)), 4) if m.any() else None}
                for k, m in cats.items()}
        gb = np.asarray(grads["b_in"])
        slots = e7.EMD.reshape(e7.N_SLOTS, -1)
        flow["b_in_EMD_rows_l2_by_slot"] = [float(np.linalg.norm(gb[sl])) for sl in slots]
        checks = []
        for k, m in cats.items():
            if m.any() and np.any(gth[m] != 0):
                i = np.flatnonzero(m)[np.argmax(np.abs(gth[m]))]
                checks.append({"group": f"theta {k}", **fd_check(net, o_n, c_n, kw, "theta", i, 2e-2)})
        mask = np.asarray(net.m_sens_dev)
        for s in (0, len(slots) - 1):
            rows = slots[s]
            sub_g = np.abs(gb[rows]) * (mask[rows] > 0)
            r, cidx = np.unravel_index(np.argmax(sub_g), sub_g.shape)
            checks.append({"group": f"b_in EMD slot {s}", **fd_check(net, o_n, c_n, kw, "b_in", int(rows[r] * gb.shape[1] + cidx), 2e-2)})
        for nm in ("h_bias", "w_z", "w_out"):
            g = np.abs(np.asarray(grads[nm])).ravel()
            checks.append({"group": nm, **fd_check(net, o_n, c_n, kw, nm, int(np.argmax(g)), 1e-2)})
        for ch in checks:
            ch["pass"] = bool(ch["rel_err"] <= report["tolerance_rel_err"])
            ok_all &= ch["pass"]
        # decision gradient (float64 Dyn) vs finite differences of Delta w.r.t. one EMD input
        rep = e6.BatchedReplay(net)
        dyn = td.Dyn(rep)
        dec = td.Decoder64(net)
        oe = ((arr["eval_all_o_seq"][:8] - sm) / ss).astype(np.float64)
        ce = ((arr["eval_all_c_pair"][:8] - cm) / cs).astype(np.float64)
        fw = dyn.forward(oe, 1, 0)
        sF = dyn.decision_substep(fw)
        se = dyn.vjp_to_ext(fw, dec.grad_h(fw["h"][sF], ce), sF)

        def delta(o):
            f = dyn.forward(o, 1, 0)
            zl = np.tanh(f["h"][sF][dec.read, :].T @ dec.p["w_z"])
            return dec.delta(zl, ce)
        dchecks = []
        for k in (0, 4, 6):
            d_o = (dyn.b_eff @ se[k][dyn.sens, :]).T
            ch = int(e7.EMD[np.argmax(np.abs(d_o[0, e7.EMD]))])
            op, om = oe.copy(), oe.copy()
            op[0, k, ch] += 1e-4
            om[0, k, ch] -= 1e-4
            fd = float((delta(op)[0] - delta(om)[0]) / 2e-4)
            an = float(d_o[0, ch])
            rel = abs(an - fd) / max(abs(an), abs(fd), 1e-15)
            dchecks.append({"capture": k, "channel": ch, "analytic": an, "finite_diff": fd, "rel_err": rel, "pass": bool(rel <= 1e-3 or max(abs(an), abs(fd)) < 1e-12)})
            ok_all &= dchecks[-1]["pass"]
        report["arms"][arm] = {"flow_audit": flow, "loss_gradient_checks": checks, "decision_gradient_checks_float64": dchecks}
    report["all_pass"] = bool(ok_all)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for arm, r in report["arms"].items():
        print(arm, json.dumps(r["flow_audit"]))
        for ch in r["loss_gradient_checks"] + r["decision_gradient_checks_float64"]:
            print("  ", ch.get("group", f"dDelta/do cap{ch.get('capture')}"), f"an={ch['analytic']:.4e} fd={ch['finite_diff']:.4e} rel={ch['rel_err']:.2e}", "PASS" if ch["pass"] else "FAIL")
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
