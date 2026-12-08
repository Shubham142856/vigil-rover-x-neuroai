#!/usr/bin/env python3
"""E.7 looming test analysis: frozen rules from runs/e7-looming-v1/PREREGISTRATION.json -> results.json, REPORT.md, SHA256.json.

Run:  python -B VIGIL_NEURO_FINAL/e7_looming_analyze.py
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e5_stage5_experiment as s5  # noqa: E402
import e7_analyze as an  # noqa: E402
import e7_looming_experiment as lx  # noqa: E402

ROOT = PKG.parent


def main() -> int:
    rd = lx.DEFAULT_OUT
    pre = json.loads((rd / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    arr = lx.load_arrays()
    runs = {a: {} for a in lx.ARMS_L}
    for p in sorted((rd / "per_run").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        runs[r["arm"]][int(r["seed"])] = r
    complete = all(len(v) == len(pre["seeds"]) for v in runs.values())
    pid_l, pid_e = arr["loom_eval_pair_idx"].astype(int), arr["eval_all_pair_idx"].astype(int)

    def G(a, c, key="per_history_goal"):
        return np.array([runs[a][s]["cond"][c][key] for s in sorted(runs[a])], float)

    def D(a, split, cond):
        return (G(a, f"{split}/intact") - G(a, f"{split}/{cond}")).mean(0)

    res: dict = {"analysed_at": datetime.now().isoformat(timespec="seconds"), "preregistration_written_at": pre["written_at"],
                 "n_runs": {a: len(v) for a, v in runs.items()}}
    tab = {}
    for a in lx.ARMS_L:
        if not runs[a]:
            continue
        t = {c: round(float(G(a, c).mean()), 4) for c in runs[a][sorted(runs[a])[0]]["cond"]}
        t["loom_eval/intact_per_seed"] = [round(float(x), 4) for x in G(a, "loom_eval/intact").mean(1)]
        t["Dloom_loom_eval"] = an.pair_boot(D(a, "loom_eval", "loom_mean"), pid_l)
        t["Demd_loom_eval"] = an.pair_boot(D(a, "loom_eval", "emd_mean"), pid_l)
        t["Dboth_loom_eval"] = an.pair_boot(D(a, "loom_eval", "loom_emd_mean"), pid_l)
        t["Demd_eval_all"] = an.pair_boot(D(a, "eval_all", "emd_mean"), pid_e)
        t["Dloom_eval_all"] = an.pair_boot(D(a, "eval_all", "loom_mean"), pid_e)
        ci = G(a, "loom_eval/intact", "per_history_choice")
        t["loom_swap_flip_rate"] = round(float(np.mean(ci != G(a, "loom_eval/loom_swap", "per_history_choice"))), 4)
        t["emd_swap_flip_rate_loom_eval"] = round(float(np.mean(ci != G(a, "loom_eval/emd_swap", "per_history_choice"))), 4)
        t["best_epoch"] = [runs[a][s]["best_epoch"] for s in sorted(runs[a])]
        t["train_s_mean"] = round(float(np.mean([runs[a][s]["train_seconds"] for s in runs[a]])), 1)
        gi = [runs[a][s].get("gains_loom_eval") for s in sorted(runs[a])]
        if gi[0]:
            t["G_looming_decision_per_seed"] = [x["G_looming_channel"] for x in gi]
            t["G_looming_readout_per_seed"] = [x["G_readout_looming"] for x in gi]
        tab[a] = t
    res["arms"] = tab
    if complete:
        A, Gm = "A_RelayDN", "G_Mode3"
        p1 = tab[A]["Dloom_loom_eval"]
        p2 = an.pair_boot(D(A, "loom_eval", "loom_mean") - D(Gm, "loom_eval", "loom_mean"), pid_l)
        p3 = tab[A]["Demd_eval_all"]
        prim = {"P1_looming_use": {**p1, "pass": bool(p1["estimate"] >= 0.05 and p1["ci95"][0] > 0)},
                "P2_noninferior_to_mode3": {**p2, "pass": bool(p2["ci95"][0] > -0.05)},
                "P3_motion_retained": {**p3, "pass": bool(p3["estimate"] >= 0.05 and p3["ci95"][0] > 0)}}
        res["primary"] = prim
        sec = {"A_minus_C_Dloom": an.pair_boot(D(A, "loom_eval", "loom_mean") - D("C_CtrlDN", "loom_eval", "loom_mean"), pid_l),
               "A_minus_NoLoom_intact_loom_eval": an.pair_boot(G(A, "loom_eval/intact").mean(0) - G("A_RelayDN_NoLoom", "loom_eval/intact").mean(0), pid_l),
               "A_intact_minus_G_intact_loom_eval": an.pair_boot(G(A, "loom_eval/intact").mean(0) - G(Gm, "loom_eval/intact").mean(0), pid_l)}
        dec = [a_ / g_ for a_, g_ in zip(tab[A]["G_looming_decision_per_seed"], tab[Gm]["G_looming_decision_per_seed"])]
        rdo = [a_ / g_ for a_, g_ in zip(tab[A]["G_looming_readout_per_seed"], tab[Gm]["G_looming_readout_per_seed"])]
        sec["gain_ratio_A_over_G"] = {"decision": round(an.gmean(dec), 4), "decision_per_seed": [round(x, 3) for x in dec],
                                      "readout": round(an.gmean(rdo), 4), "readout_per_seed": [round(x, 3) for x in rdo]}
        res["secondary"] = sec
        integ = {"complete": complete, "finite": all(r["params_finite"] for v in runs.values() for r in v.values()),
                 "inputs_unchanged": all(s5._sha256_file(ROOT / f) == h for f, h in pre["input_sha256"].items()),
                 "dev_eval_disjoint": pre["dev_eval_pair_overlap"] == 0}
        integ["pass"] = all(integ.values())
        res["integrity"] = integ
        v = "FAIL" if p1["estimate"] < 0.05 else ("PASS" if all(x["pass"] for x in prim.values()) and integ["pass"] else "HOLD")
        res["verdict"] = v
    else:
        res["verdict"] = "INCOMPLETE"
    res["analysis_script_sha256"] = s5._sha256_file(Path(__file__))
    (rd / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    f = an.fmt_ci
    L = [f"# E.7 looming test — {res['verdict']}", "", f"Preregistered {pre['written_at']} before training; analysed {res['analysed_at']}. "
         "Task: radial_rail pairs (44 eval pairs) where an approaching cart makes wait correct and a receding cart makes go correct; "
         "the final frame is identical within each pair.", ""]
    if "primary" in res:
        L += ["## Primary endpoints", ""] + [f"- **{k}**: {f(x)} → **{'pass' if x['pass'] else 'FAIL'}**" for k, x in res["primary"].items()]
        L += ["", f"**Verdict: {res['verdict']}**", "", "## Secondary", ""]
        L += [f"- {k}: {f(x)}" for k, x in res["secondary"].items() if "ci95" in x]
        gr = res["secondary"]["gain_ratio_A_over_G"]
        L += [f"- looming gain A/G on loom_eval: decision {gr['decision']} {gr['decision_per_seed']}, readout {gr['readout']} {gr['readout_per_seed']}"]
        L += [f"- integrity: {res['integrity']}"]
    L += ["", "## Arms (mean over 5 seeds)", "",
          "| Arm | loom_eval intact | − loom | − EMD | − both | loom-swap flip | EMD-swap flip | Δloom (CI) | Stage 5 eval intact | Δemd Stage 5 (CI) | train s |",
          "|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|"]
    for a, t in tab.items():
        L.append(f"| {a} | {t['loom_eval/intact']:.3f} | {t['loom_eval/loom_mean']:.3f} | {t['loom_eval/emd_mean']:.3f} | {t['loom_eval/loom_emd_mean']:.3f} | "
                 f"{t['loom_swap_flip_rate']:.3f} | {t['emd_swap_flip_rate_loom_eval']:.3f} | {f(t['Dloom_loom_eval'])} | {t['eval_all/intact']:.3f} | "
                 f"{f(t['Demd_eval_all'])} | {t['train_s_mean']} |")
    L += ["", "Per-seed loom_eval intact:", ""] + [f"- {a}: {t['loom_eval/intact_per_seed']}" for a, t in tab.items()]
    (rd / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    files = sorted(p for p in rd.rglob("*") if p.is_file() and p.name != "SHA256.json")
    (rd / "SHA256.json").write_text(json.dumps({str(p.relative_to(rd)).replace("\\", "/"): s5._sha256_file(p) for p in files}, indent=1), encoding="utf-8")
    print(f"[E7L analyze] verdict {res['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
