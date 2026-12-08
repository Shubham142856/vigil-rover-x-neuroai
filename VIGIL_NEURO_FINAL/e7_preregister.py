#!/usr/bin/env python3
"""E.7 Stage A: foundation verification and write-once preregistration (run BEFORE any training).

Writes into runs/e7-stageA-v1/:
  foundation_verification.json  graph membership, readout identities, edge integrity vs the whole-CNS cache,
                                sign (Dale) constraints, shared initialisation, decoder dimensions, parameter counts,
                                fresh reproduction of the E.6 frozen-weight transmission result, environment
  dataset_manifest.json         split sizes, pair ids, fit/selection pairs, motion-sensitive pair list, leakage checks
  PREREGISTRATION.json          frozen protocol, endpoints, statistics, verdict rules, hashes
  TRAINING_SPEC.md              human-readable copy of the same protocol

PREREGISTRATION.json is write-once: if it exists, this script only re-verifies hashes and the frozen fields.

Run:  python -B VIGIL_NEURO_FINAL/e7_preregister.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from typing import Dict, Optional, Sequence

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e5_stage5_experiment as s5  # noqa: E402
import e6_motion_transmission as e6  # noqa: E402
import e6_relaydn_transmission as rt  # noqa: E402
import e7_stageA as e7  # noqa: E402
from malecns_batch_learn import DEFAULT_CACHE_DIR, load_cached_connectome_subgraph  # noqa: E402

ROOT = PKG.parent
OUT = e7.DEFAULT_OUT
GRAPHS = sorted({spec["sub"] for spec in e7.ARMS.values() if spec["kind"] == "malecns"})
CODE_FILES = ["e7_stageA.py", "e7_preregister.py", "e7_gradcheck.py", "e5_stage5_experiment.py", "malecns_v2_arch.py",
              "malecns_batch_learn.py", "e6_motion_transmission.py", "e6_transmission_dynamics.py", "e6_variant_transmission.py",
              "e6_relaydn_transmission.py", "predictive_belief_interface.py"]
BOOT_N, BOOT_SEED = 10000, 20261209


# ----------------------------------------------------------------------------------------------
# Foundation checks
# ----------------------------------------------------------------------------------------------
def edge_integrity(name: str, whole, node_signs: np.ndarray, bid_to_row: Dict[int, int]) -> dict:
    sub = load_cached_connectome_subgraph(DEFAULT_CACHE_DIR, name)
    with np.load(DEFAULT_CACHE_DIR / f"{name}.npz") as z:
        bids = z["body_ids"].astype(np.int64)
    rows = np.array([bid_to_row.get(int(b), -1) for b in bids])
    post = np.repeat(np.arange(sub["n_nodes"]), np.diff(sub["indptr"]))
    pre = sub["indices"]
    wp, wq = rows[post], rows[pre]
    ok_nodes = bool(np.all(rows >= 0))
    w = np.asarray(whole[wp, wq]).ravel() if ok_nodes else np.zeros(len(pre))
    syn = sub["syn_counts"].astype(np.float64)
    signs = sub["edge_signs"].astype(np.float64)
    return {"n_nodes": int(sub["n_nodes"]), "n_edges": int(len(pre)), "all_nodes_in_whole_cns": ok_nodes,
            "edges_absent_from_whole_cns": int(np.sum(w == 0)), "synapse_count_mismatches": int(np.sum(np.abs(w - syn) > 0.5)),
            "min_synapses": float(syn.min()), "edge_sign_values": sorted(set(signs.tolist())),
            "edge_sign_equals_presynaptic_node_sign": bool(np.all(signs == node_signs[wq])) if ok_nodes else False,
            "self_loops": int(np.sum(post == pre)), "n_sensory": int(len(sub["sensory_idx"])), "n_readout": int(len(sub["readout_idx"])),
            "body_ids": bids}


def readout_identity(bodies: Dict[str, np.ndarray]) -> dict:
    op = json.loads((ROOT / "runs" / "e6-output-placement-v1" / "output_placement.json").read_text(encoding="utf-8"))
    fd = op["followup_design"]
    new, ctrl, drop = (set(map(int, fd[k])) for k in ("new_dn_body_ids", "ctrl_dn_body_ids", "dropped_AN_body_ids"))
    ro = {}
    for nm in ("mode3_motion_relay_v1", "mode3_relaydn_v1", "mode3_ctrldn_v1", "mode3_realtime_sub"):
        sub = load_cached_connectome_subgraph(DEFAULT_CACHE_DIR, nm)
        ro[nm] = set(bodies[nm][sub["readout_idx"]].tolist())
    var = ro["mode3_motion_relay_v1"]
    rel = load_cached_connectome_subgraph(DEFAULT_CACHE_DIR, "mode3_relaydn_v1")
    rfd = set(bodies["mode3_relaydn_v1"][np.flatnonzero(rel["groups"]["relay_fed_dn"])].tolist())
    return {"relaydn_readout_equals_variant_minus_ANs_plus_new_DNs": ro["mode3_relaydn_v1"] == (var - drop) | new,
            "ctrldn_readout_equals_variant_minus_ANs_plus_ctrl_DNs": ro["mode3_ctrldn_v1"] == (var - drop) | ctrl,
            "mode3_and_variant_readout_identical": ro["mode3_realtime_sub"] == var,
            "relay_fed_dn_group_equals_new_DNs": rfd == new, "n_new": len(new), "n_ctrl": len(ctrl), "n_dropped_AN": len(drop),
            "dropped_ANs_still_nodes_in_relaydn": drop <= set(bodies["mode3_relaydn_v1"].tolist()),
            "new_ctrl_disjoint": not (new & ctrl)}


def init_and_dims(seed: int = e7.SEEDS[0]) -> dict:
    nets = {a: e7.make_model(a, seed, 64)[0] for a in e7.ARMS if e7.ARMS[a]["kind"] == "malecns"}
    ref = nets["A_RelayDN"]

    def same(a, keys):
        return all(np.array_equal(np.asarray(nets[a].params[k]), np.asarray(ref.params[k])) for k in keys)
    nonedge = [k for k in ref.params if k != "theta"]
    out = {"seed": seed,
           "A_B_E_all_params_identical": all(same(a, list(ref.params)) for a in ("B_RelayDN_FrozenGains", "E_RelayDN_NoEMD")),
           "nonedge_params_identical_to_A": {a: same(a, nonedge) for a in nets if a != "A_RelayDN"},
           "theta_all_at_init": {a: bool(np.all(np.asarray(n.params["theta"]) == np.float32(n.theta_init))) for a, n in nets.items()},
           "softplus_gain_positive_so_sign_fixed": {a: bool(np.all(np.logaddexp(0, np.asarray(n.params["theta"])) > 0)) for a, n in nets.items()},
           "latent_dim": {a: int(np.asarray(n.params["w_z"]).shape[1]) for a, n in nets.items()},
           "w_z_shape": {a: list(np.asarray(n.params["w_z"]).shape) for a, n in nets.items()},
           "direct_bypass_disabled": {a: not bool(getattr(n, "allow_direct_bypass", False)) for a, n in nets.items()},
           "param_shapes_A": {k: list(np.asarray(v).shape) for k, v in ref.params.items()}}
    for dense in ("H_MLP64",):
        d = e7.make_model(dense, seed, 64)[0]
        out["latent_dim"][dense] = int(np.asarray(d.params["w_z"]).shape[1]) if "w_z" in d.params else None
    return out


def param_counts() -> dict:
    counts = {a: e7.trainable_param_count(a, e7.make_model(a, e7.SEEDS[0], 64)[0]) for a in e7.ARMS if a != "I_DenseRec_ParamMatched"}
    target = counts["A_RelayDN"]
    table = {nh: e7.trainable_param_count("H_MLP64", s5.DenseRecurrentV2Baseline(n_hidden=nh, latent_dim=32, seed=1)) for nh in range(200, 340)}
    nh = min(table, key=lambda k: (abs(table[k] - target), k))
    counts["I_DenseRec_ParamMatched"] = table[nh]
    return {"trainable": counts, "I_n_hidden": int(nh), "I_vs_A_param_ratio": round(table[nh] / target, 4),
            "note": "b_in counted only on anatomically permitted sensory entries (m_sens_dev); frozen theta excluded for arm B"}


def transmission_reproduction() -> dict:
    orig = json.loads((rt.DEFAULT_OUT / "results.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td_:
        t0 = perf_counter()
        rt.main(["--out-dir", td_])
        new = json.loads((Path(td_) / "results.json").read_text(encoding="utf-8"))
        el = perf_counter() - t0
    keys = sorted(orig["runs"])
    diffs = {k: abs(new["runs"][k]["G"]["T4T5"] - orig["runs"][k]["G"]["T4T5"]) / orig["runs"][k]["G"]["T4T5"] for k in keys}
    per_seed = [orig["runs"][f"RelayDN__s{s}"]["G"]["T4T5"] / orig["runs"][f"Mode3__s{s}"]["G"]["T4T5"] for s in rt.INIT_SEEDS]
    per_seed_v = [orig["runs"][f"RelayDN__s{s}"]["G"]["T4T5"] / orig["runs"][f"Variant__s{s}"]["G"]["T4T5"] for s in rt.INIT_SEEDS]
    loom = [orig["runs"][f"RelayDN__s{s}"]["G_channel"]["looming"] / orig["runs"][f"Variant__s{s}"]["G_channel"]["looming"] for s in rt.INIT_SEEDS]
    return {"rerun_seconds": round(el, 1), "max_rel_diff_G_T4T5": max(diffs.values()), "identical_within_1e-9": max(diffs.values()) < 1e-9,
            "gate_orig": orig["gate"], "gate_rerun": new["gate"], "gates_identical": orig["gate"] == new["gate"],
            "aggregate_RelayDN_vs_Mode3": round(float(np.exp(np.mean(np.log(per_seed)))), 3),
            "per_seed_RelayDN_vs_Mode3": dict(zip(map(str, rt.INIT_SEEDS), [round(x, 3) for x in per_seed])),
            "per_seed_RelayDN_vs_Variant": dict(zip(map(str, rt.INIT_SEEDS), [round(x, 3) for x in per_seed_v])),
            "per_seed_looming_channel_RelayDN_vs_Variant": dict(zip(map(str, rt.INIT_SEEDS), [round(x, 3) for x in loom])),
            "caveats": ["seed 71204 individually fails G1 (RelayDN/Variant 1.47 < 1.5) and the progression gate (4.52 < 5); "
                        "the 7.05x pass rests on the preregistered geometric mean of three seeds",
                        "looming channel ratio varies by seed (seed 71205 at 2.26x, above the 0.5-1.5 band); decoder-free LC4 "
                        "readout gain is unchanged (1.006x), so the variation is attributed to random decoder weights",
                        "frozen-weight transmission shows motion is accessible at the readout, not that a trained network uses it"]}


def dataset_manifest(arr: dict, data: dict) -> dict:
    m: dict = {"source_npz": str((e7.STAGE5_DIR / "e5_stage5_sequences.npz").relative_to(ROOT)), "splits": {}}
    pids = {}
    for sp in ("dev_all", "eval_all", "unfiltered", "uncertainty"):
        pid = arr[f"{sp}_pair_idx"].astype(int)
        pids[sp] = set(pid.tolist())
        part = e6.partner_index(arr[f"{sp}_pair_idx"])
        o = arr[f"{sp}_o_seq"]
        emd_diff = np.sqrt(np.mean((o[:, :, e7.EMD] - o[part][:, :, e7.EMD]) ** 2, axis=(1, 2)))
        g = arr[f"{sp}_goal_pair"]
        m["splits"][sp] = {"n_histories": int(len(pid)), "n_pairs": len(pids[sp]), "family_counts": np.bincount(arr[f"{sp}_fam_id"]).tolist(),
                           "pair_ids": sorted(pids[sp]), "goal_pattern_counts": {
                               "go_only": int(np.sum((g[:, 0] > 0.5) & (g[:, 1] <= 0.5))), "wait_only": int(np.sum((g[:, 0] <= 0.5) & (g[:, 1] > 0.5))),
                               "both": int(np.sum((g[:, 0] > 0.5) & (g[:, 1] > 0.5))), "neither": int(np.sum((g[:, 0] <= 0.5) & (g[:, 1] <= 0.5)))},
                           "pairs_with_emd_difference": sorted({int(p) for p, d in zip(pid, emd_diff) if d > 1e-6}),
                           "pairs_without_emd_difference": sorted({int(p) for p, d in zip(pid, emd_diff) if d <= 1e-6})}
    fit, sel, sel_pids = e7.dev_fit_sel(arr)
    m["dev_fit_pairs"] = sorted(set(arr["dev_all_pair_idx"][fit].astype(int).tolist()))
    m["dev_selection_pairs"] = sel_pids
    m["eval_balanced_pairs"] = sorted({int(p["pair_idx"]) for p in data["dp"]["eval_balanced_manifest"]})
    m["leakage_checks"] = {"dev_eval_pair_overlap": len(pids["dev_all"] & pids["eval_all"]), "dev_unfiltered_overlap": len(pids["dev_all"] & pids["unfiltered"]),
                           "eval_unfiltered_overlap": len(pids["eval_all"] & pids["unfiltered"]),
                           "dev_uncertainty_overlap": len(pids["dev_all"] & pids["uncertainty"]),
                           "selection_pairs_subset_of_dev": set(sel_pids) <= pids["dev_all"],
                           "normalisation_fit_pairs_only": "s_mean/s_std/c_mean/c_std computed on dev fit pairs only (train_arm)",
                           "checkpoint_selection_split": "dev selection pairs only; eval_all, unfiltered and uncertainty never read during training"}
    m["motion_sensitive_eval_pairs"] = m["splits"]["eval_all"]["pairs_with_emd_difference"]
    m["motion_sensitive_unfiltered_pairs"] = m["splits"]["unfiltered"]["pairs_with_emd_difference"]
    return m


# ----------------------------------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------------------------------
def protocol(pc: dict, man: dict) -> dict:
    n_ms = len(man["motion_sensitive_eval_pairs"])
    return {
        "experiment": "E.7 Stage A: controlled RelayDN training on the Stage 5 motion-history go/wait task",
        "status_rules": ["no unrestricted reinforcement learning", "trained controllers are not promoted; P7.10 remains the frozen operational baseline",
                         "the failed relay-variant experiment and all historical thresholds are preserved unchanged",
                         "criteria are not altered after any confirmation result is inspected",
                         "no direct T4/T5-to-decision shortcut (allow_direct_bypass=False); learning changes only gains on existing anatomical edges",
                         "no reward or loss term for using T4/T5 beyond the historical Stage 5 auxiliary motion head (kept for comparability)",
                         "no architecture, checkpoint or threshold is selected on eval_all, unfiltered or uncertainty outcomes",
                         "no tuning toward known failure seeds; seeds fixed in advance",
                         "successful motion transmission or use is not claimed as learned intelligence"],
        "arms": {a: {**{k: v for k, v in spec.items()}, "trainable_params": pc["trainable"][a],
                     **({"n_hidden": pc["I_n_hidden"]} if a == "I_DenseRec_ParamMatched" else {})} for a, spec in e7.ARMS.items()},
        "arm_notes": {"B_RelayDN_FrozenGains": "theta (edge gains) frozen at init; b_in, h_bias, w_z, decoder and heads trained",
                      "D_RelayDN_Rewired": "apply_circuit_ablation(rewired_seed=42), the historical Stage 5 rewiring; it does not preserve Dale's law per neuron",
                      "E_RelayDN_NoEMD": "raw EMD channels (78 = 6 slots x 13 dims) set to 0 before standardisation in training and evaluation",
                      "I_DenseRec_ParamMatched": f"s5.DenseRecurrentV2Baseline, n_hidden={pc['I_n_hidden']} chosen to match arm A trainable parameters; "
                                                 "it receives the same 171-dim observation (information-matched)"},
        "seeds": list(e7.SEEDS),
        "emd_channel_definition": "e6.channel_groups()['emd_motion']: 78 dims = 6 history slots x 13 (slot dims 0-11 routed to T4/T5 only; "
                                  "slot dim 12 routed to T4/T5 and LPLC). History dims 13-16 (routed to CX and T4/T5) and tracker dims "
                                  "155-170 are NOT part of the EMD set, so other history information remains available under EMD ablation.",
        "looming_channel_definition": "observation dims 4-6 (raw/residual LPLC2, LC4), routed only to LC4/LPLC2 nodes",
        "training": {"protocol": "verbatim copy of e5_stage5_experiment._train_and_eval_arm (validated by the reproduction gate I1)",
                     "dataset": man["source_npz"], "fit_pairs": len(man["dev_fit_pairs"]), "selection_pairs": len(man["dev_selection_pairs"]),
                     "standardisation": "fit pairs only", "augmentation": "left/right mirror of fit rows (s5.mirror_sequence_sample_batch)",
                     "loss_lambdas": [0.45, 0.20, 1.00, 0.50, 1.40], "optimizer": "Adam(0.9, 0.999, 1e-8)", "lr": 2.5e-3,
                     "lr_schedule": "lr*(0.15+0.85*0.5*(1+cos(pi*(ep-1)/30)))", "epochs": e7.EPOCHS, "batch_size": 32, "grad_clip_per_tensor": 5.0,
                     "weight_decay": 1e-4, "theta_pull_to_init": 1e-5, "bptt": "full, all 9 captures (no truncation; verified in gradient_validation.json)",
                     "hyperparameter_selection": "none: all hyperparameters inherited unchanged from Stage 5",
                     "checkpoint_selection": "best epoch by (dev-selection both-pair rate, dev-selection goal rate, -train loss); ties keep the earlier epoch",
                     "device": "CPU, 12 worker processes x 1 BLAS thread; GPU not used (no parity-verified speed benefit at this scale)",
                     "budget": f"{len(e7.ARMS)} arms x {len(e7.SEEDS)} seeds = {len(e7.ARMS) * len(e7.SEEDS)} runs x {e7.EPOCHS} epochs; no additional runs, seeds or epochs"},
        "evaluation": {"path": "sequential deployed path: reset_online_state, step_observation per capture, decode_candidates; decision = argmax s5._score_decision",
                       "scoring": "archived counterfactual goal lookup (goal_pair), not live navigation",
                       "interventions": {"emd_mean": "standardised EMD channels set to 0 (= fit-split mean) at every capture (acute inference ablation)",
                                         "emd_swap": "EMD channels replaced by the pair partner's (same final frame, opposite correct action)",
                                         "emd_time_shuffle": "EMD channels permuted across the 9 captures (non-identity permutation, rng seed+7)",
                                         "loom_mean": "looming dims 4-6 set to fit mean (acute looming ablation)",
                                         "nonmotion_swap": "non-motion channels swapped with the pair partner (control for emd_swap)"},
                       "splits": ["eval_all (34 pairs / 68 histories)", "unfiltered (24 pairs / 48)", "dev_all (intact only)"]},
        "populations": {"primary": f"motion-sensitive eval_all pairs: eval_all pairs whose two histories differ in the EMD channels "
                                   f"({n_ms} of {man['splits']['eval_all']['n_pairs']} pairs, listed in dataset_manifest.json, defined from inputs before training)",
                        "unfiltered": "all unfiltered pairs (reported alongside, not gating)"},
        "statistics": {"unit": "pair (both histories of a pair resampled together)",
                       "seed_handling": "per-history outcomes averaged over the 5 seeds, then averaged within pair",
                       "ci": f"95% percentile pair-cluster bootstrap, {BOOT_N} resamples, numpy default_rng({BOOT_SEED})",
                       "permutation": f"sign-flip permutation on per-pair seed-averaged differences, {BOOT_N} flips, one-sided (reported)",
                       "seed_level": "every endpoint also reported per seed; no seed is excluded",
                       "ratios": "geometric mean over seeds of same-seed ratios"},
        "primary_endpoint": {"id": "P1", "name": "motion dependence of trained RelayDN",
                             "statistic": "Delta_A = mean over seeds and primary-population histories of goal(intact) - goal(emd_mean), arm A",
                             "pass_if": "Delta_A >= 0.05 AND 95% CI lower bound > 0"},
        "secondary_endpoints": {
            "S1_specificity": "Delta_A - Delta_C and Delta_A - Delta_D (pair-cluster CI); also intact A - C and A - D",
            "S2_progression": "Delta_A - Delta_G (Mode 3) and Delta_A - Delta_F (Variant)",
            "S3_frozen_gains": "Delta_A - Delta_B and intact A - B",
            "S4_retrained_ablation": "intact A - intact E (E trained and evaluated without EMD)",
            "S5_swap": "choice flip rate under emd_swap vs intact; goal rate under emd_swap (follows partner = drops toward 0); nonmotion_swap flip rate as control",
            "S6_temporal": "intact - emd_time_shuffle",
            "S7_performance": "intact eval_all goal rate, both-pair rate, eval_balanced; A vs H (MLP64) and A vs I (param-matched)",
            "S8_unnecessary_wait": "unfiltered histories where go succeeds: fraction choosing wait",
            "S9_calibration": "4 s collision risk (r_cum[-1]) on eval_all both actions: Brier, Brier skill vs dev base rate, ECE (10 bins); censored excluded",
            "S10_information_age": "EMD decision-gradient mass by capture and by history slot; mass-weighted capture age (ms)",
            "S11_looming": "decision-level (G_looming_channel) and decoder-free readout-level (G_readout_looming) looming gains, seed-level; "
                           "behavioural loom_mean effect; decoder-level risk drop under loom_mean on threat (go collides within 4 s) vs non-threat histories",
            "S12_resources": "train/eval seconds, tick p50/p95/p99/max, peak working set per run"},
        "integrity_gates": {
            "I1_reproduction": "G_Mode3 and H_MLP64 seeds 71203-71205 reproduce Stage 5 MaleCNS_V2_Full / MLP_V2_Matched: identical best_epoch "
                               "and eval_all goals within +/-1 history per seed",
            "I2_complete_finite": "all 45 runs complete with finite parameters and gradients-derived measures",
            "I3_hashes": "graph caches and dataset unchanged (asserted at launch)",
            "I4_no_leakage": "pair splits disjoint; normalisation and checkpoint selection use dev pairs only"},
        "looming_gate": {"L1": "arm A / arm G same-seed ratio (geometric mean over seeds) >= 0.5 for BOTH the decision-level looming channel "
                               "gain and the decoder-free readout looming gain",
                         "note": "the historical 0.5-1.5 band applied to untrained networks; for trained networks only a drop below 0.5 counts "
                                 "as looming loss. Values above 1.5 are reported, not failed."},
        "verdict_rules": {"PASS": "P1 passes AND I1-I4 pass AND L1 passes",
                          "HOLD": "(Delta_A >= 0.05 but CI lower bound <= 0) OR (P1 passes but any integrity or looming gate fails)",
                          "FAIL": "Delta_A < 0.05",
                          "claims": ["'RelayDN uses motion' only under PASS",
                                     "'anatomically specific' only if Delta_A - Delta_C and Delta_A - Delta_D both have CI lower bound > 0",
                                     "'improves on Mode 3' only if Delta_A - Delta_G has CI lower bound > 0",
                                     "high intact accuracy alone is never evidence of biological benefit (MLP and rewired reached ~100% in Stage 5)"]},
        "stopping": ["no additional seeds, epochs or arms after launch", "a crashed run is resumed with identical configuration only",
                     "non-finite runs count as completed failures and are not rerun", "Stage B (maneuver prediction) only after a Stage A PASS"],
        "known_limits": ["end-to-end perception-to-action latency is not measurable offline; deferred to live evaluation",
                         "eval_all was used in earlier descriptive analyses (Stage 5, E.6) but never for selection",
                         "unfiltered has only ~25 resolvable histories in Stage 5; it has low power",
                         "Windows process_time resolution is 15.6 ms; tick CPU time is reported only in aggregate"],
    }


def env_info() -> dict:
    mi = rt.machine_info()
    mi["workers"] = 12
    return mi


def write_spec_md(pre: dict, path: Path) -> None:
    L = [f"# E.7 Stage A training specification (frozen {pre['written_at']})", "",
         "Generated from `PREREGISTRATION.json` by `VIGIL_NEURO_FINAL/e7_preregister.py` before any training. It does not change after results.", "",
         "## Rules", ""] + [f"- {r}" for r in pre["status_rules"]] + ["", "## Arms", "", "| Arm | Spec | Trainable params |", "|---|---|---:|"]
    for a, s in pre["arms"].items():
        L.append(f"| {a} | {', '.join(f'{k}={v}' for k, v in s.items() if k != 'trainable_params')} | {s['trainable_params']:,} |")
    L += [""] + [f"- **{a}**: {t}" for a, t in pre["arm_notes"].items()]
    L += ["", f"Seeds: {pre['seeds']}", "", "## Channels", "", f"- EMD: {pre['emd_channel_definition']}", f"- Looming: {pre['looming_channel_definition']}",
          "", "## Training", ""] + [f"- {k}: {v}" for k, v in pre["training"].items()]
    L += ["", "## Evaluation", "", f"- Path: {pre['evaluation']['path']}", f"- Scoring: {pre['evaluation']['scoring']}"]
    L += [f"- `{k}`: {v}" for k, v in pre["evaluation"]["interventions"].items()]
    L += ["", "## Populations", ""] + [f"- {k}: {v}" for k, v in pre["populations"].items()]
    L += ["", "## Statistics", ""] + [f"- {k}: {v}" for k, v in pre["statistics"].items()]
    p = pre["primary_endpoint"]
    L += ["", "## Primary endpoint", "", f"**{p['id']} {p['name']}.** {p['statistic']}. Pass if {p['pass_if']}.", "", "## Secondary endpoints (not gating)", ""]
    L += [f"- {k}: {v}" for k, v in pre["secondary_endpoints"].items()]
    L += ["", "## Integrity and looming gates", ""] + [f"- {k}: {v}" for k, v in {**pre["integrity_gates"], **pre["looming_gate"]}.items()]
    L += ["", "## Verdict", ""] + [f"- **{k}**: {v}" for k, v in pre["verdict_rules"].items() if k != "claims"]
    L += ["", "Claims:"] + [f"- {c}" for c in pre["verdict_rules"]["claims"]]
    L += ["", "## Stopping", ""] + [f"- {s}" for s in pre["stopping"]] + ["", "## Known limits", ""] + [f"- {s}" for s in pre["known_limits"]]
    L += ["", "## Hashes", "", "| File | SHA-256 |", "|---|---|"] + [f"| {k} | `{v[:16]}…` |" for k, v in {**pre["graph_cache_sha256"], "dataset": pre["dataset_sha256"], **pre["code_sha256"]}.items()]
    L += ["", "## Commands", "", "```", "python -B VIGIL_NEURO_FINAL/e7_gradcheck.py", "python -B VIGIL_NEURO_FINAL/e7_preregister.py",
          "python -B VIGIL_NEURO_FINAL/e7_stageA.py --workers 12", "python -B VIGIL_NEURO_FINAL/e7_analyze.py", "```",
          "(runtime `.tools/rover-env-20261209`, `Library/bin` on PATH, OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1)", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--skip-transmission-rerun", action="store_true")
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    pre_path = out / "PREREGISTRATION.json"
    graph_sha = {g: s5._sha256_file(DEFAULT_CACHE_DIR / f"{g}.npz") for g in GRAPHS}
    data_sha = s5._sha256_file(e7.STAGE5_DIR / "e5_stage5_sequences.npz")
    if pre_path.exists():
        old = json.loads(pre_path.read_text(encoding="utf-8"))
        assert old["graph_cache_sha256"] == graph_sha and old["dataset_sha256"] == data_sha, "inputs changed since preregistration"
        print(f"[E7 prereg] PREREGISTRATION.json exists (written {old['written_at']}); inputs verified unchanged. Not rewriting.")
        return 0
    if any((out / "per_run").glob("*.json")):
        raise SystemExit("training results already exist; a preregistration cannot be written after results")

    t0 = perf_counter()
    data = s5.build_or_load_stage5_dataset(e7.BENCH, cache_npz=e7.STAGE5_DIR / "e5_stage5_sequences.npz", workers=1)
    arr = data["arrays"]
    with np.load(DEFAULT_CACHE_DIR / "mode1_whole_cns_nodes.npz") as z:
        whole_bids, node_signs = z["body_ids"].astype(np.int64), z["node_signs"].astype(np.float64)
    import scipy.sparse as sp
    with np.load(DEFAULT_CACHE_DIR / "mode1_whole_cns_min5.npz") as z:
        whole = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    bid_to_row = {int(b): i for i, b in enumerate(whole_bids)}
    edges, bodies = {}, {}
    for g in GRAPHS:
        r = edge_integrity(g, whole, node_signs, bid_to_row)
        bodies[g] = r.pop("body_ids")
        edges[g] = r
    del whole
    print("[E7 prereg] edge integrity done", flush=True)
    found = {"edge_integrity_vs_whole_cns": edges, "readout_identity": readout_identity(bodies), "initialisation_and_dims": init_and_dims()}
    pc = param_counts()
    found["param_counts"] = pc
    print(f"[E7 prereg] params {pc['trainable']}  I n_hidden={pc['I_n_hidden']}", flush=True)
    found["gradient_validation"] = json.loads((out / "gradient_validation.json").read_text(encoding="utf-8"))["all_pass"]
    if not args.skip_transmission_rerun:
        found["transmission_reproduction"] = transmission_reproduction()
        print(f"[E7 prereg] transmission rerun identical={found['transmission_reproduction']['identical_within_1e-9']}", flush=True)
    ok = (all(e["all_nodes_in_whole_cns"] and e["edges_absent_from_whole_cns"] == 0 and e["synapse_count_mismatches"] == 0
              and e["edge_sign_equals_presynaptic_node_sign"] and e["min_synapses"] >= 5 for e in edges.values())
          and all(v for k, v in found["readout_identity"].items() if not k.startswith("n_"))
          and found["initialisation_and_dims"]["A_B_E_all_params_identical"]
          and all(found["initialisation_and_dims"]["nonedge_params_identical_to_A"].values())
          and all(found["initialisation_and_dims"]["theta_all_at_init"].values())
          and set(found["initialisation_and_dims"]["latent_dim"].values()) == {32}
          and found["gradient_validation"]
          and found.get("transmission_reproduction", {"identical_within_1e-9": True, "gates_identical": True})["identical_within_1e-9"]
          and found.get("transmission_reproduction", {"gates_identical": True})["gates_identical"])
    found["all_pass"] = bool(ok)
    found["environment"] = env_info()
    found["elapsed_s"] = round(perf_counter() - t0, 1)
    (out / "foundation_verification.json").write_text(json.dumps(found, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    man = dataset_manifest(arr, data)
    (out / "dataset_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    if not ok:
        raise SystemExit("[E7 prereg] FOUNDATION VERIFICATION FAILED: see foundation_verification.json; no preregistration written")

    pre = {"written_at": datetime.now().isoformat(timespec="seconds"), **protocol(pc, man),
           "graph_cache_sha256": graph_sha, "dataset_sha256": data_sha,
           "code_sha256": {f: s5._sha256_file(PKG / f) for f in CODE_FILES},
           "foundation_verification_sha256": s5._sha256_file(out / "foundation_verification.json"),
           "dataset_manifest_sha256": s5._sha256_file(out / "dataset_manifest.json"),
           "gradient_validation_sha256": s5._sha256_file(out / "gradient_validation.json")}
    pre_path.write_text(json.dumps(pre, indent=2), encoding="utf-8")
    write_spec_md(pre, out / "TRAINING_SPEC.md")
    print(f"[E7 prereg] foundation PASS; PREREGISTRATION.json written {pre['written_at']} ({found['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
