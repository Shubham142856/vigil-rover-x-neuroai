#!/usr/bin/env python3
"""E.7 Stage A analysis: applies the frozen rules in runs/e7-stageA-v1/PREREGISTRATION.json to per_run/*.json.

Every statistic, population and verdict rule comes from the preregistration. Nothing here is tuned on outcomes.
Writes results.json, REPORT.md and SHA256.json into the run directory.

Run:  python -B VIGIL_NEURO_FINAL/e7_analyze.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e5_stage5_experiment as s5  # noqa: E402
import e7_stageA as e7  # noqa: E402

BOOT_N, BOOT_SEED = 10000, 20261209
STAGE5_REF = {"G_Mode3": "MaleCNS_V2_Full", "H_MLP64": "MLP_V2_Matched"}


# ----------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------
def pair_means(x_h: np.ndarray, pid: np.ndarray, keep: Optional[set] = None):
    ups = [int(p) for p in dict.fromkeys(pid.tolist()) if keep is None or int(p) in keep]
    return np.array([x_h[pid == p].mean() for p in ups]), ups


def pair_boot(x_h: np.ndarray, pid: np.ndarray, keep: Optional[set] = None, n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """x_h: per-history value already averaged over seeds. Pair-cluster percentile bootstrap + one-sided sign-flip test."""
    v, ups = pair_means(x_h, pid, keep)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    bs = v[idx].mean(axis=1)
    flips = rng.choice([-1.0, 1.0], size=(n, len(v)))
    perm = (flips * v).mean(axis=1)
    est = float(v.mean())
    return {"estimate": round(est, 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
            "p_signflip_one_sided": round(float((np.sum(perm >= est) + 1) / (n + 1)), 5), "n_pairs": len(v)}


def gmean(x: List[float]) -> float:
    x = np.asarray(x, float)
    return float(np.exp(np.mean(np.log(x)))) if np.all(x > 0) else float("nan")


# ----------------------------------------------------------------------------------------------
def load_runs(run_dir: Path) -> Dict[str, Dict[int, dict]]:
    runs: Dict[str, Dict[int, dict]] = {a: {} for a in e7.ARMS}
    for p in sorted((run_dir / "per_run").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        runs[r["arm"]][int(r["seed"])] = r
    return runs


def G(runs, arm, cond, key="per_history_goal") -> np.ndarray:
    """[seeds, histories] matrix for an arm/condition."""
    return np.array([runs[arm][s]["cond"][cond][key] for s in sorted(runs[arm])], dtype=float)


def analyze(run_dir: Path) -> dict:
    pre = json.loads((run_dir / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    with np.load(e7.STAGE5_DIR / "e5_stage5_sequences.npz") as d:
        arr = {k: d[k] for k in d.files}
    runs = load_runs(run_dir)
    seeds = pre["seeds"]
    pid_e, pid_u = arr["eval_all_pair_idx"].astype(int), arr["unfiltered_pair_idx"].astype(int)
    prim = set(man["motion_sensitive_eval_pairs"])
    res: dict = {"analysed_at": datetime.now().isoformat(timespec="seconds"), "preregistration_written_at": pre["written_at"],
                 "n_runs": {a: len(v) for a, v in runs.items()}}
    complete = all(len(runs[a]) == len(seeds) for a in e7.ARMS)

    def delta(arm, split="eval_all", cond="emd_mean"):
        return (G(runs, arm, f"{split}/intact") - G(runs, arm, f"{split}/{cond}")).mean(0)

    # ---------------- per-arm descriptive table ----------------
    table = {}
    for a in e7.ARMS:
        if not runs[a]:
            continue
        row = {}
        for split in ("eval_all", "unfiltered"):
            for c in ("intact", "emd_mean", "emd_swap", "emd_time_shuffle", "loom_mean", "nonmotion_swap"):
                g = G(runs, a, f"{split}/{c}")
                row[f"{split}/{c}"] = {"mean": round(float(g.mean()), 4), "per_seed": [round(float(x), 4) for x in g.mean(1)]}
        row["dev_all/intact"] = round(float(G(runs, a, "dev_all/intact").mean()), 4)
        row["eval_balanced"] = [runs[a][s]["cond"]["eval_all/intact"]["balanced_goal_rate"] for s in sorted(runs[a])]
        ge = G(runs, a, "eval_all/intact")
        both = [float(np.mean([ge[i][pid_e == p].min() for p in dict.fromkeys(pid_e.tolist())])) for i in range(len(ge))]
        row["eval_both_pair_rate_per_seed"] = [round(x, 4) for x in both]
        ch_i, ch_s = G(runs, a, "eval_all/intact", "per_history_choice"), G(runs, a, "eval_all/emd_swap", "per_history_choice")
        ch_n = G(runs, a, "eval_all/nonmotion_swap", "per_history_choice")
        row["emd_swap_flip_rate"] = round(float(np.mean(ch_i != ch_s)), 4)
        row["nonmotion_swap_flip_rate"] = round(float(np.mean(ch_i != ch_n)), 4)
        row["best_epoch"] = [runs[a][s]["best_epoch"] for s in sorted(runs[a])]
        row["trainable_params"] = runs[a][sorted(runs[a])[0]]["trainable_params"]
        table[a] = row
    res["arm_table"] = table

    # ---------------- primary ----------------
    if runs["A_RelayDN"]:
        dA = delta("A_RelayDN")
        p1 = pair_boot(dA, pid_e, prim)
        p1["per_seed"] = [round(float(x), 4) for x in (G(runs, "A_RelayDN", "eval_all/intact") - G(runs, "A_RelayDN", "eval_all/emd_mean")).mean(1)]
        p1["pass"] = bool(p1["estimate"] >= 0.05 and p1["ci95"][0] > 0)
        res["P1_primary"] = p1
        u = pair_boot(delta("A_RelayDN", "unfiltered"), pid_u)
        u["per_seed"] = [round(float(x), 4) for x in (G(runs, "A_RelayDN", "unfiltered/intact") - G(runs, "A_RelayDN", "unfiltered/emd_mean")).mean(1)]
        res["P1_unfiltered_reported"] = u
        res["Delta_emd_mean_by_arm"] = {a: pair_boot(delta(a), pid_e, prim) for a in e7.ARMS if runs[a]}

    # ---------------- secondary ----------------
    sec: dict = {}

    def contrast(x_h):
        return pair_boot(x_h, pid_e, prim)

    def have(*arms):
        return all(runs[a] for a in arms)
    if have("A_RelayDN", "C_CtrlDN", "D_RelayDN_Rewired"):
        sec["S1_Delta_A_minus_C"] = contrast(delta("A_RelayDN") - delta("C_CtrlDN"))
        sec["S1_Delta_A_minus_D"] = contrast(delta("A_RelayDN") - delta("D_RelayDN_Rewired"))
        sec["S1_intact_A_minus_C"] = contrast(G(runs, "A_RelayDN", "eval_all/intact").mean(0) - G(runs, "C_CtrlDN", "eval_all/intact").mean(0))
        sec["S1_intact_A_minus_D"] = contrast(G(runs, "A_RelayDN", "eval_all/intact").mean(0) - G(runs, "D_RelayDN_Rewired", "eval_all/intact").mean(0))
    if have("A_RelayDN", "G_Mode3", "F_Variant"):
        sec["S2_Delta_A_minus_G"] = contrast(delta("A_RelayDN") - delta("G_Mode3"))
        sec["S2_Delta_A_minus_F"] = contrast(delta("A_RelayDN") - delta("F_Variant"))
    if have("A_RelayDN", "B_RelayDN_FrozenGains"):
        sec["S3_Delta_A_minus_B"] = contrast(delta("A_RelayDN") - delta("B_RelayDN_FrozenGains"))
        sec["S3_intact_A_minus_B"] = contrast(G(runs, "A_RelayDN", "eval_all/intact").mean(0) - G(runs, "B_RelayDN_FrozenGains", "eval_all/intact").mean(0))
    if have("A_RelayDN", "E_RelayDN_NoEMD"):
        sec["S4_intact_A_minus_E"] = contrast(G(runs, "A_RelayDN", "eval_all/intact").mean(0) - G(runs, "E_RelayDN_NoEMD", "eval_all/intact").mean(0))
    if have("A_RelayDN"):
        sec["S5_swap"] = {a: {"emd_swap_flip_rate": table[a]["emd_swap_flip_rate"], "nonmotion_swap_flip_rate": table[a]["nonmotion_swap_flip_rate"],
                              "goal_under_emd_swap": table[a]["eval_all/emd_swap"]["mean"]} for a in table}
        sec["S5_A_intact_minus_emd_swap"] = contrast(delta("A_RelayDN", cond="emd_swap"))
        sec["S6_A_intact_minus_time_shuffle"] = contrast(delta("A_RelayDN", cond="emd_time_shuffle"))
        sec["S6_time_shuffle_by_arm"] = {a: round(float(delta(a, cond="emd_time_shuffle").mean()), 4) for a in table}
    for other in ("H_MLP64", "I_DenseRec_ParamMatched", "G_Mode3", "F_Variant"):
        if have("A_RelayDN", other):
            sec[f"S7_intact_A_minus_{other}"] = contrast(G(runs, "A_RelayDN", "eval_all/intact").mean(0) - G(runs, other, "eval_all/intact").mean(0))
    # S8 unnecessary waits on unfiltered (go succeeds)
    gu = arr["unfiltered_goal_pair"]
    go_ok = gu[:, 0] > 0.5
    sec["S8_unnecessary_wait"] = {"n_histories_go_succeeds": int(go_ok.sum()),
                                  **{a: round(float(np.mean(G(runs, a, "unfiltered/intact", "per_history_choice")[:, go_ok] == 1)), 4) for a in table}}
    # S9 calibration
    sec["S9_calibration"] = {a: {k: round(float(np.mean([runs[a][s]["calibration_eval_all"][k] for s in runs[a]])), 4) for k in ("brier", "brier_skill", "ece10")}
                             | {"brier_skill_per_seed": [runs[a][s]["calibration_eval_all"]["brier_skill"] for s in sorted(runs[a])]} for a in table}
    # S10 information age
    ia = {}
    for a in table:
        xs = [runs[a][s]["info_age_eval_all"] for s in sorted(runs[a]) if runs[a][s].get("info_age_eval_all")]
        if xs:
            ia[a] = {"emd_grad_by_capture": np.mean([x["emd_decision_grad_by_capture"] for x in xs], 0).round(8).tolist(),
                     "emd_grad_by_history_slot": np.mean([x["emd_decision_grad_by_history_slot"] for x in xs], 0).round(8).tolist(),
                     "capture_age_ms_per_seed": [x["emd_mass_weighted_capture_age_ms"] for x in xs],
                     "G_emd_channel_per_seed": [x["G_emd_channel"] for x in xs], "G_readout_emd_per_seed": [x["G_readout_emd"] for x in xs]}
    sec["S10_information_age"] = ia
    # S11 looming
    loom: dict = {}
    lab = e7.collision_labels(arr["eval_all_q_pair"], arr["eval_all_m_pair"])[:, 0]  # go action
    threat, safe = lab == 1, lab == 0
    for a in table:
        ri = np.array([runs[a][s]["cond"]["eval_all/intact"]["risk4s"] for s in sorted(runs[a])])[:, :, 0]
        rl = np.array([runs[a][s]["cond"]["eval_all/loom_mean"]["risk4s"] for s in sorted(runs[a])])[:, :, 0]
        d = ri - rl
        loom[a] = {"behaviour_intact_minus_loom_mean": round(float(delta(a, cond="loom_mean").mean()), 4),
                   "risk_drop_threat": round(float(d[:, threat].mean()), 4) if threat.any() else None,
                   "risk_drop_nonthreat": round(float(d[:, safe].mean()), 4) if safe.any() else None,
                   "risk_drop_threat_per_seed": [round(float(x), 4) for x in d[:, threat].mean(1)] if threat.any() else None,
                   "risk_drop_nonthreat_per_seed": [round(float(x), 4) for x in d[:, safe].mean(1)] if safe.any() else None}
        if a in ia:
            xs = [runs[a][s]["info_age_eval_all"] for s in sorted(runs[a])]
            loom[a]["G_looming_channel_per_seed"] = [x["G_looming_channel"] for x in xs]
            loom[a]["G_readout_looming_per_seed"] = [x["G_readout_looming"] for x in xs]
    loom["n_threat_histories"], loom["n_nonthreat_histories"] = int(threat.sum()), int(safe.sum())
    if have("A_RelayDN", "G_Mode3"):
        sa = sorted(set(runs["A_RelayDN"]) & set(runs["G_Mode3"]))
        dec = [runs["A_RelayDN"][s]["info_age_eval_all"]["G_looming_channel"] / runs["G_Mode3"][s]["info_age_eval_all"]["G_looming_channel"] for s in sa]
        rdo = [runs["A_RelayDN"][s]["info_age_eval_all"]["G_readout_looming"] / runs["G_Mode3"][s]["info_age_eval_all"]["G_readout_looming"] for s in sa]
        loom["L1"] = {"decision_ratio_A_over_G": round(gmean(dec), 4), "decision_ratio_per_seed": [round(x, 4) for x in dec],
                      "readout_ratio_A_over_G": round(gmean(rdo), 4), "readout_ratio_per_seed": [round(x, 4) for x in rdo]}
        loom["L1"]["pass"] = bool(loom["L1"]["decision_ratio_A_over_G"] >= 0.5 and loom["L1"]["readout_ratio_A_over_G"] >= 0.5)
    sec["S11_looming"] = loom
    # S12 resources
    sec["S12_resources"] = {a: {"train_s_mean": round(float(np.mean([runs[a][s]["train_seconds"] for s in runs[a]])), 1),
                                "job_s_mean": round(float(np.mean([runs[a][s]["elapsed_s"] for s in runs[a]])), 1),
                                "tick_ms_eval_all_p50_p95_p99_max": [round(float(np.median([runs[a][s]["cond"]["eval_all/intact"]["tick_ms"][q] for s in runs[a]])), 3)
                                                                     for q in ("p50", "p95", "p99")] + [round(float(max(runs[a][s]["cond"]["eval_all/intact"]["tick_ms"]["max"] for s in runs[a])), 3)],
                                "peak_working_set_mb_max": max((runs[a][s].get("peak_rss_mb") or 0) for s in runs[a])} for a in table}
    res["secondary"] = sec

    # ---------------- integrity ----------------
    rep = {}
    for a, ref in STAGE5_REF.items():
        for s in (71203, 71204, 71205):
            p = e7.STAGE5_DIR / "arm_results" / f"{ref}__s{s}.json"
            if s not in runs[a] or not p.exists():
                continue
            h = json.loads(p.read_text(encoding="utf-8"))
            mine = runs[a][s]
            g_mine = int(sum(mine["cond"]["eval_all/intact"]["per_history_goal"]))
            rep[f"{a}__s{s}"] = {"best_epoch": [mine["best_epoch"], h["best_epoch"]], "eval_goals": [g_mine, h["eval_all"]["goals"]],
                                 "dev_goals": [int(sum(mine["cond"]["dev_all/intact"]["per_history_goal"])), h["dev_all"]["goals"]],
                                 "pass": bool(mine["best_epoch"] == h["best_epoch"] and abs(g_mine - h["eval_all"]["goals"]) <= 1)}
    integ = {"I1_reproduction": {"runs": rep, "pass": bool(len(rep) == 6 and all(v["pass"] for v in rep.values()))},
             "I2_complete_finite": {"complete": complete, "params_finite": all(r.get("params_finite", False) for v in runs.values() for r in v.values()),
                                    "info_age_finite": all((r.get("info_age_eval_all") or {"finite": True})["finite"] for v in runs.values() for r in v.values())},
             "I3_hashes": {"graph_caches": all(s5._sha256_file(e7.DEFAULT_CACHE_DIR / f"{g}.npz") == h for g, h in pre["graph_cache_sha256"].items()),
                           "dataset": s5._sha256_file(e7.STAGE5_DIR / "e5_stage5_sequences.npz") == pre["dataset_sha256"]},
             "I4_no_leakage": all(v == 0 for k, v in man["leakage_checks"].items() if k.endswith("overlap")) and man["leakage_checks"]["selection_pairs_subset_of_dev"]}
    integ["I2_complete_finite"]["pass"] = bool(all(integ["I2_complete_finite"].values()))
    integ["I3_hashes"]["pass"] = bool(integ["I3_hashes"]["graph_caches"] and integ["I3_hashes"]["dataset"])
    integ["all_pass"] = bool(integ["I1_reproduction"]["pass"] and integ["I2_complete_finite"]["pass"] and integ["I3_hashes"]["pass"] and integ["I4_no_leakage"])
    res["integrity"] = integ

    # ---------------- verdict (frozen rules) ----------------
    if "P1_primary" in res and complete:
        p1, l1 = res["P1_primary"], sec["S11_looming"].get("L1", {"pass": False})
        if p1["estimate"] < 0.05:
            v = "FAIL"
        elif p1["pass"] and integ["all_pass"] and l1["pass"]:
            v = "PASS"
        else:
            v = "HOLD"
        claims = {"relaydn_uses_motion": v == "PASS",
                  "anatomically_specific": bool(sec["S1_Delta_A_minus_C"]["ci95"][0] > 0 and sec["S1_Delta_A_minus_D"]["ci95"][0] > 0),
                  "improves_on_mode3_motion_use": bool(sec["S2_Delta_A_minus_G"]["ci95"][0] > 0)}
        res["verdict"] = {"verdict": v, "claims_permitted": claims, "stage_B_authorised_by_rule": v == "PASS"}
    else:
        res["verdict"] = {"verdict": "INCOMPLETE", "note": "not all 45 runs present"}
    return res


# ----------------------------------------------------------------------------------------------
def fmt_ci(b: dict) -> str:
    return f"{b['estimate']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] (p={b['p_signflip_one_sided']:.4f})"


def write_report(run_dir: Path, r: dict, pre: dict) -> None:
    v = r["verdict"]
    L = [f"# E.7 Stage A: controlled RelayDN training — {v['verdict']}", "",
         f"Protocol frozen {pre['written_at']} (`PREREGISTRATION.json`, `TRAINING_SPEC.md`) before any training; analysed {r['analysed_at']}. "
         "All numbers below are produced by `e7_analyze.py` from the frozen rules.", ""]
    if "P1_primary" in r:
        p = r["P1_primary"]
        L += ["## Primary endpoint", "",
              f"**P1 (arm A, eval_all, {p['n_pairs']} pairs): goal(intact) − goal(EMD mean-ablated) = {fmt_ci(p)}**. "
              f"Required: ≥ +0.05 and CI lower bound > 0 → **{'met' if p['pass'] else 'not met'}**.", "",
              f"Per seed: {p['per_seed']}. Unfiltered panel (reported, not gating): {fmt_ci(r['P1_unfiltered_reported'])}.", ""]
    L += ["## Verdict", "", f"**{v['verdict']}**", ""]
    if "claims_permitted" in v:
        L += [f"- {k}: {'permitted' if x else 'NOT permitted'}" for k, x in v["claims_permitted"].items()] + [""]
    L += ["## Arms (eval_all goal rate, mean over 5 seeds)", "",
          "| Arm | params | intact | EMD-mean | EMD-swap | time-shuffle | loom-mean | Δ motion (CI) | unfiltered intact | dev | best epochs |", "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for a, t in r["arm_table"].items():
        d = r.get("Delta_emd_mean_by_arm", {}).get(a)
        L.append(f"| {a} | {t['trainable_params']:,} | {t['eval_all/intact']['mean']:.3f} | {t['eval_all/emd_mean']['mean']:.3f} | {t['eval_all/emd_swap']['mean']:.3f} | "
                 f"{t['eval_all/emd_time_shuffle']['mean']:.3f} | {t['eval_all/loom_mean']['mean']:.3f} | {fmt_ci(d) if d else ''} | {t['unfiltered/intact']['mean']:.3f} | "
                 f"{t['dev_all/intact']:.3f} | {t['best_epoch']} |")
    L += ["", "Per-seed intact eval_all:", ""] + [f"- {a}: {t['eval_all/intact']['per_seed']}" for a, t in r["arm_table"].items()]
    s = r["secondary"]
    L += ["", "## Secondary contrasts (pair-cluster bootstrap 95% CI, one-sided sign-flip p)", ""]
    L += [f"- {k}: {fmt_ci(b)}" for k, b in s.items() if isinstance(b, dict) and "ci95" in b]
    L += ["", "## Swap and temporal tests", "", "| Arm | EMD-swap flip rate | non-motion swap flip rate | goal under EMD swap | intact − time shuffle |", "|---|---:|---:|---:|---:|"]
    for a, x in s.get("S5_swap", {}).items():
        L.append(f"| {a} | {x['emd_swap_flip_rate']:.3f} | {x['nonmotion_swap_flip_rate']:.3f} | {x['goal_under_emd_swap']:.3f} | {s['S6_time_shuffle_by_arm'][a]:+.3f} |")
    lo = s["S11_looming"]
    L += ["", "## Looming monitor", "", f"Threat histories (go collides within 4 s): {lo['n_threat_histories']}; non-threat: {lo['n_nonthreat_histories']}.", "",
          "| Arm | intact − loom-mean (goal) | risk drop, threat | risk drop, non-threat | G loom decision (per seed) | G loom readout (per seed) |", "|---|---:|---:|---:|---|---|"]
    for a in r["arm_table"]:
        x = lo[a]
        L.append(f"| {a} | {x['behaviour_intact_minus_loom_mean']:+.3f} | {x['risk_drop_threat']} | {x['risk_drop_nonthreat']} | "
                 f"{[float(f'{y:.3g}') for y in x.get('G_looming_channel_per_seed', [])]} | {[float(f'{y:.3g}') for y in x.get('G_readout_looming_per_seed', [])]} |")
    if "L1" in lo:
        l1 = lo["L1"]
        L += ["", f"**L1** A/G looming ratio: decision {l1['decision_ratio_A_over_G']:.3f} (per seed {l1['decision_ratio_per_seed']}), "
                  f"readout {l1['readout_ratio_A_over_G']:.3f} (per seed {l1['readout_ratio_per_seed']}); required ≥ 0.5 both → **{'pass' if l1['pass'] else 'FAIL'}**."]
    L += ["", "## Calibration (4 s collision risk, eval_all, both actions)", "", "| Arm | Brier | Brier skill | ECE10 | skill per seed |", "|---|---:|---:|---:|---|"]
    for a, x in s["S9_calibration"].items():
        L.append(f"| {a} | {x['brier']:.4f} | {x['brier_skill']:+.4f} | {x['ece10']:.4f} | {x['brier_skill_per_seed']} |")
    L += ["", f"## Unnecessary waits (unfiltered histories where go succeeds, n={s['S8_unnecessary_wait']['n_histories_go_succeeds']})", ""]
    L += [f"- {a}: {x:.3f}" for a, x in s["S8_unnecessary_wait"].items() if a != "n_histories_go_succeeds"]
    L += ["", "## Information age (EMD decision-gradient mass, eval_all)", "", "| Arm | mass-weighted capture age (ms, per seed) | by capture k=0..8 | by history slot 0..5 |", "|---|---|---|---|"]
    for a, x in s["S10_information_age"].items():
        tot = sum(x["emd_grad_by_capture"]) or 1.0
        tots = sum(x["emd_grad_by_history_slot"]) or 1.0
        L.append(f"| {a} | {x['capture_age_ms_per_seed']} | {[round(y / tot, 3) for y in x['emd_grad_by_capture']]} | {[round(y / tots, 3) for y in x['emd_grad_by_history_slot']]} |")
    i = r["integrity"]
    L += ["", "## Integrity", "", f"- I1 reproduction of Stage 5 (G_Mode3, H_MLP64): **{'pass' if i['I1_reproduction']['pass'] else 'FAIL'}**"]
    L += [f"  - {k}: best_epoch {x['best_epoch']} eval goals {x['eval_goals']} dev goals {x['dev_goals']} ({'ok' if x['pass'] else 'MISMATCH'})" for k, x in i["I1_reproduction"]["runs"].items()]
    L += [f"- I2 complete and finite: {i['I2_complete_finite']}", f"- I3 hashes unchanged: {i['I3_hashes']}", f"- I4 no leakage: {i['I4_no_leakage']}"]
    L += ["", "## Resources (CPU, 12 workers x 1 BLAS thread)", "", "| Arm | train s | job s | tick p50/p95/p99/max ms | peak MB |", "|---|---:|---:|---|---:|"]
    for a, x in s["S12_resources"].items():
        L.append(f"| {a} | {x['train_s_mean']} | {x['job_s_mean']} | {x['tick_ms_eval_all_p50_p95_p99_max']} | {x['peak_working_set_mb_max']} |")
    L += ["", "Ticks were measured while 12 jobs shared the CPU; they are contention-inflated and are not a deployment latency estimate.", ""]
    (run_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, default=e7.DEFAULT_OUT)
    args = ap.parse_args(argv)
    rd = args.run_dir
    pre = json.loads((rd / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    r = analyze(rd)
    r["analysis_script_sha256"] = s5._sha256_file(Path(__file__))
    (rd / "results.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    write_report(rd, r, pre)
    files = sorted(p for p in rd.rglob("*") if p.is_file() and p.name != "SHA256.json")
    (rd / "SHA256.json").write_text(json.dumps({str(p.relative_to(rd)).replace("\\", "/"): s5._sha256_file(p) for p in files}, indent=1), encoding="utf-8")
    print(f"[E7 analyze] verdict {r['verdict']['verdict']}" + (f"; P1 {fmt_ci(r['P1_primary'])}" if "P1_primary" in r else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
