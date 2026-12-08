#!/usr/bin/env python3
"""Write-once preregistration for the E.7 looming test (runs/e7-looming-v1/PREREGISTRATION.json + TRAINING_SPEC.md).

Run:  python -B VIGIL_NEURO_FINAL/e7_looming_prereg.py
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
import e6_motion_transmission as e6  # noqa: E402
import e7_looming_experiment as lx  # noqa: E402
import e7_stageA as e7  # noqa: E402

ROOT = PKG.parent
OUT = lx.DEFAULT_OUT
INPUTS = ["runs/e7-looming-benchmark-v1/looming_sequences.npz", "runs/e7-looming-benchmark-v1/looming_pairs.json",
          "runs/e5-stage5-full-v1/e5_stage5_sequences.npz"] + [f"data/male-cns-v1.0/cache/{g}.npz" for g in
                                                                ("mode3_relaydn_v1", "mode3_ctrldn_v1", "mode3_motion_relay_v1", "mode3_realtime_sub")]
CODE = ["e7_looming_benchmark.py", "e7_looming_experiment.py", "e7_looming_prereg.py", "e7_stageA.py", "e5_stage5_experiment.py",
        "e5_crossing_benchmark_builder.py", "malecns_v2_arch.py"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "PREREGISTRATION.json"
    if p.exists():
        print("[E7L prereg] exists; not rewriting")
        return 0
    if any((OUT / "per_run").glob("*.json")):
        raise SystemExit("results exist; cannot preregister after results")
    arr = lx.load_arrays()
    pid_l, pid_d = set(arr["loom_eval_pair_idx"].tolist()), set(arr["dev_all_pair_idx"].tolist())
    o, g = arr["loom_eval_o_seq"], arr["loom_eval_goal_pair"]
    part = e6.partner_index(arr["loom_eval_pair_idx"])
    wait = g[:, 1] > 0.5
    fit, sel, sel_pids = e7.dev_fit_sel(arr)
    stage_a = json.loads((e7.DEFAULT_OUT / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    pre = {
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "experiment": "E.7 looming test: does trained RelayDN use looming when looming decides go/wait?",
        "motivation": "E.7 Stage A verdict HOLD: looming gate L1 failed (A/Mode3 0.21 decision, 0.47 readout). The Stage 5 task never "
                      "required looming. This test supplies a task where it does.",
        "status_rules": stage_a["status_rules"] + ["Stage A verdict (HOLD) is not re-adjudicated by this experiment",
                                                   "GPU not used: the training loop is CPU/NumPy only (CuPy path supports inference only; "
                                                   "a 2-epoch GPU attempt raised on implicit host conversion)"],
        "benchmark": {"family": "radial_rail: cart patrols along the rover's line of sight; final frame identical within a pair; "
                                "approaching history -> wait-only, receding -> go-only (determined physically, E5 audit rules)",
                      "dev_pairs": len({int(x) for x in arr["loom_eval_pair_idx"]}) and int(len(pid_d) - 58),
                      "eval_pairs": len(pid_l), "polarity": "all 102 decisive pairs: receding = go-only (A=approach is wait-only)",
                      "input_check": {"looming_dims_mean_wait_correct": o[wait][:, :, e7.LOOM].mean(axis=(0, 1)).round(4).tolist(),
                                      "looming_dims_mean_go_correct": o[~wait][:, :, e7.LOOM].mean(axis=(0, 1)).round(4).tolist(),
                                      "emd_mean_abs_pair_diff": round(float(np.abs(o[:, :, e7.EMD] - o[part][:, :, e7.EMD]).mean()), 4),
                                      "loom_mean_abs_pair_diff": round(float(np.abs(o[:, :, e7.LOOM] - o[part][:, :, e7.LOOM]).mean()), 4)},
                      "note": "approach also produces EMD (edge expansion) differences, so looming-specific use is tested by ablation and swap"},
        "arms": {a: e7.ARMS[a] for a in lx.ARMS_L}, "I_n_hidden": stage_a["arms"]["I_DenseRec_ParamMatched"]["n_hidden"],
        "seeds": list(e7.SEEDS),
        "training": {**{k: v for k, v in stage_a["training"].items() if k not in ("fit_pairs", "selection_pairs", "dataset", "budget")},
                     "dataset": "Stage 5 dev_all (58 pairs) + radial_rail dev (58 pairs), family id 3 for radial_rail",
                     "selection_pairs": sel_pids, "n_fit_histories": int(fit.sum()), "n_selection_histories": int(sel.sum()),
                     "budget": f"{len(lx.ARMS_L)} arms x 5 seeds = {5 * len(lx.ARMS_L)} runs x 30 epochs, CPU 12 workers; no extra runs"},
        "evaluation": {"loom_eval (44 radial pairs)": ["intact", "loom_mean", "emd_mean", "loom_emd_mean", "loom_swap", "emd_swap"],
                       "eval_all (Stage 5, 34 pairs)": ["intact", "emd_mean", "loom_mean"],
                       "definitions": "standardised channels set to 0 (= fit mean) or swapped with the pair partner at every capture; "
                                      "LOOM = obs dims 4-6, EMD = 78 history EMD dims (as Stage A)"},
        "statistics": stage_a["statistics"],
        "primary_endpoints": {
            "P1_looming_use": "Dloom_A = goal(intact) - goal(loom_mean) on loom_eval, arm A; pass if >= 0.05 and 95% CI lower > 0",
            "P2_noninferior_to_mode3": "Dloom_A - Dloom_G on loom_eval; pass if 95% CI lower bound > -0.05",
            "P3_motion_retained": "Demd_A = goal(intact) - goal(emd_mean) on Stage 5 eval_all, arm A; pass if >= 0.05 and CI lower > 0"},
        "secondary": ["loom_emd_mean and emd_mean on loom_eval (redundancy of motion and looming)", "loom_swap flip rate vs emd_swap",
                      "A_RelayDN_NoLoom (looming removed in training): intact loom_eval and A - NoLoom",
                      "Dloom for C, F, H, I; A - C (specificity)", "decision/readout looming gains on loom_eval (A/G ratio, seed level)",
                      "intact accuracies on both panels; resources"],
        "integrity": ["all runs complete and finite", "inputs unchanged (hashes)", "dev and eval pair ids disjoint",
                      "selection uses dev pairs only; loom_eval and eval_all never read in training"],
        "verdict_rules": {"PASS": "P1 and P2 and P3 pass and integrity passes", "FAIL": "Dloom_A < 0.05",
                          "HOLD": "otherwise (e.g. Dloom_A >= 0.05 but CI includes 0, or P2/P3/integrity fails)",
                          "consequence": "a PASS here lifts the looming concern behind the Stage A HOLD only as evidence; it does not "
                                         "convert Stage A to PASS or authorise Stage B without explicit approval"},
        "dev_eval_pair_overlap": len(pid_l & pid_d),
        "input_sha256": {f: s5._sha256_file(ROOT / f) for f in INPUTS},
        "code_sha256": {f: s5._sha256_file(PKG / f) for f in CODE},
    }
    pre["benchmark"]["dev_pairs"] = 58
    assert pre["dev_eval_pair_overlap"] == 0
    p.write_text(json.dumps(pre, indent=2), encoding="utf-8")
    L = [f"# E.7 looming test specification (frozen {pre['written_at']})", "", pre["motivation"], "", "## Primary endpoints", ""]
    L += [f"- **{k}**: {v}" for k, v in pre["primary_endpoints"].items()]
    L += ["", "## Verdict", ""] + [f"- **{k}**: {v}" for k, v in pre["verdict_rules"].items()]
    L += ["", "## Arms", ""] + [f"- {a}: {s}" for a, s in pre["arms"].items()] + ["", "## Benchmark", ""] + [f"- {k}: {v}" for k, v in pre["benchmark"].items()]
    L += ["", "## Secondary (not gating)", ""] + [f"- {s}" for s in pre["secondary"]] + ["", "## Rules", ""] + [f"- {s}" for s in pre["status_rules"]]
    (OUT / "TRAINING_SPEC.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[E7L prereg] written {pre['written_at']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
