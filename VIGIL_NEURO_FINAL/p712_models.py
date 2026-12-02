"""Hour 3 offline baselines, episode-grouped CV, and protocol-compliant metrics for P7.12."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from p69_matched_eval import _load_ensemble_for_config, load_replay_assets
from p710_collect_bio_dataset import ACTIONS
from p712_dataset import write_arrays, write_json
from p712_learning_gate import sha256_file


def load_split_dict(npz_path: Path) -> Dict[str, np.ndarray]:
    """Load compressed split archive into memory as plain NumPy arrays."""
    with np.load(npz_path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _safe_div(num: float, den: float) -> Optional[float] | str:
    return (float(num) / float(den)) if den > 0 else "undefined"


def compute_row_metrics(y_true: np.ndarray, y_prob: np.ndarray, train_prevalence: float) -> dict:
    """Compute protocol-frozen row metrics, explicitly marking zero-denominator metrics undefined."""
    y = np.asarray(y_true, dtype=bool)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n = int(len(y))
    pos = int(y.sum())
    neg = int(n - pos)

    brier = float(np.mean((p - y.astype(np.float64)) ** 2)) if n > 0 else "undefined"
    brier_prev = float(np.mean((float(train_prevalence) - y.astype(np.float64)) ** 2)) if n > 0 else "undefined"
    bss = (
        float(1.0 - brier / brier_prev)
        if (isinstance(brier, float) and isinstance(brier_prev, float) and brier_prev > 1e-12)
        else "undefined"
    )

    def _at_thresh(th: float) -> dict:
        pred = p >= th
        tp = int((pred & y).sum())
        fp = int((pred & ~y).sum())
        fn = int((~pred & y).sum())
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "recall": _safe_div(tp, pos),
            "precision": _safe_div(tp, tp + fp),
        }

    if pos == 0:
        ap: float | str = "undefined"
    else:
        order = np.argsort(-p, kind="mergesort")
        y_sorted = y[order].astype(np.float64)
        tp_cum = np.cumsum(y_sorted)
        precisions = tp_cum / np.arange(1, n + 1, dtype=np.float64)
        ap = float(np.sum(precisions * y_sorted) / float(pos))

    return {
        "n": n,
        "positives": pos,
        "negatives": neg,
        "brier": round(brier, 6) if isinstance(brier, float) else brier,
        "brier_train_prevalence": round(brier_prev, 6) if isinstance(brier_prev, float) else brier_prev,
        "bss_vs_train_prevalence": round(bss, 6) if isinstance(bss, float) else bss,
        "average_precision": round(ap, 6) if isinstance(ap, float) else ap,
        "thresh_0_50": _at_thresh(0.50),
        "thresh_0_20": _at_thresh(0.20),
    }


def _episode_bootstrap_ci(ep_ids: np.ndarray, successes: np.ndarray, seed: int = 712, n_boot: int = 2000) -> dict | str:
    """Cluster bootstrap 95% CI over distinct episodes when at least 6 episodes are present."""
    uniq = np.unique(ep_ids)
    if len(uniq) < 6:
        return "insufficient_episodes"
    per_ep_num = np.array([successes[ep_ids == e].sum() for e in uniq], dtype=np.float64)
    per_ep_den = np.array([(ep_ids == e).sum() for e in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    rates = per_ep_num[idx].sum(axis=1) / np.maximum(per_ep_den[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return {"ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4), "distinct_episodes": int(len(uniq))}


def evaluate_predictions(data: Dict[str, np.ndarray], y_prob: np.ndarray, train_prevalence: float) -> dict:
    """Score row-level and decision-level metrics per frozen protocol.md rules."""
    n_actions = len(ACTIONS)
    order = np.lexsort((data["action"], data["tick"], data["episode_id"]))
    groups = order.reshape(-1, n_actions)
    y_true = data["protected_body_contact"].astype(bool)
    p_arr = np.asarray(y_prob, dtype=np.float64)

    mixed_eps, mixed_ok_primary, mixed_ok_brake = [], [], []
    mixed_ties = 0
    free_probs, free_fp50, free_fp20 = [], 0, 0
    all_hit_probs, all_hit_eps = [], set()
    brake_idx = ACTIONS.index("brake")

    for ix in groups:
        ep_id = int(data["episode_id"][ix[0]])
        hits = y_true[ix]
        probs = p_arr[ix]
        if hits.all():
            all_hit_probs.extend(probs.tolist())
            all_hit_eps.add(ep_id)
        elif hits.any():
            rounded = [round(float(pr), 12) for pr in probs]
            if len(set(rounded)) < n_actions and rounded.count(min(rounded)) > 1:
                mixed_ties += 1
            # Primary protocol tie-break: canonical ACTIONS index order.
            pick_prim = min(range(n_actions), key=lambda k: (rounded[k], k))
            # Diagnostic brake-first tie-break for constant/tied models.
            pick_brake = min(range(n_actions), key=lambda k: (rounded[k], 0 if k == brake_idx else k + 1))
            mixed_eps.append(ep_id)
            mixed_ok_primary.append(int(not hits[pick_prim]))
            mixed_ok_brake.append(int(not hits[pick_brake]))
        else:
            free_probs.extend(probs.tolist())
            free_fp50 += int(np.sum(probs >= 0.50))
            free_fp20 += int(np.sum(probs >= 0.20))

    n_mixed = len(mixed_ok_primary)
    ok_prim = int(sum(mixed_ok_primary))
    ok_brk = int(sum(mixed_ok_brake))
    mixed_ep_arr = np.asarray(mixed_eps, dtype=np.int64)
    return {
        "row_metrics": compute_row_metrics(y_true, p_arr, train_prevalence),
        "mixed_decisions": {
            "denominator": n_mixed,
            "distinct_episodes": len(set(mixed_eps)),
            "primary_contact_free_numerator": ok_prim,
            "primary_contact_free_rate": _safe_div(ok_prim, n_mixed),
            "primary_episode_ci95": _episode_bootstrap_ci(mixed_ep_arr, np.asarray(mixed_ok_primary, dtype=np.float64)),
            "brake_tiebreak_numerator": ok_brk,
            "brake_tiebreak_rate": _safe_div(ok_brk, n_mixed),
            "decisions_with_min_prob_ties": mixed_ties,
        },
        "all_contact_free_decisions": {
            "count": int(len(free_probs) // n_actions),
            "rows": int(len(free_probs)),
            "mean_pred_prob": round(float(np.mean(free_probs)), 6) if free_probs else "undefined",
            "false_positives_0_50": free_fp50,
            "false_positives_0_20": free_fp20,
        },
        "all_contact_decisions": {
            "count": int(len(all_hit_probs) // n_actions),
            "distinct_episodes": len(all_hit_eps),
            "rows": int(len(all_hit_probs)),
            "mean_pred_prob": round(float(np.mean(all_hit_probs)), 6) if all_hit_probs else "undefined",
        },
    }


def _tabular_action_features(X: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Build sensor-only action-conditioned features: last frame (24) + 1-step delta (24) + action one-hot (5)."""
    last_f = X[:, -1, :].astype(np.float64)
    prev_f = X[:, -2, :].astype(np.float64)
    delta_f = last_f - prev_f
    # Mask slot 14 defensively so time_s can never enter linear weights.
    last_f[:, 14] = 0.0
    delta_f[:, 14] = 0.0
    onehot = np.eye(len(ACTIONS), dtype=np.float64)[action]
    return np.concatenate([last_f, delta_f, onehot], axis=1)


def fit_logistic_action_baseline(X_tr: np.ndarray, act_tr: np.ndarray, y_tr: np.ndarray, l2: float = 1e-2) -> dict:
    """Fit L2-regularized logistic regression strictly on training rows."""
    feats = _tabular_action_features(X_tr, act_tr)
    mean = feats.mean(axis=0)
    std = np.maximum(feats.std(axis=0), 1e-4)
    z = (feats - mean) / std
    y = y_tr.astype(np.float64)
    n, d = z.shape

    def _loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        logits = np.clip(z @ w[:-1] + w[-1], -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        loss = float(-np.mean(y * np.log(prob + 1e-9) + (1.0 - y) * np.log(1.0 - prob + 1e-9)))
        loss += 0.5 * l2 * float(np.sum(w[:-1] ** 2))
        diff = (prob - y) / float(n)
        gw = z.T @ diff + l2 * w[:-1]
        gb = float(np.sum(diff))
        return loss, np.append(gw, gb)

    res = minimize(_loss_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    return {"w": res.x[:-1], "b": float(res.x[-1]), "mean": mean, "std": std, "converged": bool(res.success)}


def predict_logistic_action_baseline(model: dict, X: np.ndarray, action: np.ndarray) -> np.ndarray:
    z = (_tabular_action_features(X, action) - model["mean"]) / model["std"]
    logits = np.clip(z @ model["w"] + model["b"], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def predict_portable_checkpoint(weights_npz: Path, data: Dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate an exported _EnsembleP69Policy checkpoint on decision groups."""
    _, _, arr = load_replay_assets(weights_npz)
    ens, _, _ = _load_ensemble_for_config(arr, "P69_Full_Bio_Modular", (7, 17, 27))
    if ens is None:
        raise RuntimeError(f"Could not load P69_Full_Bio_Modular from {weights_npz}")
    preds = np.zeros(len(data["X"]), dtype=np.float64)
    # Cache per unique (episode_id, tick) observation history so each decision encodes once.
    cache: Dict[bytes, Dict[str, dict]] = {}
    for i in range(len(data["X"])):
        key = data["X"][i].tobytes()
        if key not in cache:
            cache[key] = ens.predict_actions(data["X"][i])
        act_name = ACTIONS[int(data["action"][i])]
        preds[i] = float(cache[key][act_name]["r_prot"])
    return preds


def episode_folds(episode_ids: np.ndarray, y_prot: np.ndarray, k: int = 5) -> List[np.ndarray]:
    """Assign whole episodes deterministically to k folds, balancing positive episodes."""
    uniq = sorted({int(e) for e in episode_ids.tolist()})
    # Sort episodes by positive count descending so mixed/contact episodes distribute evenly.
    uniq.sort(key=lambda e: (-int(y_prot[episode_ids == e].sum()), e))
    folds: List[List[int]] = [[] for _ in range(k)]
    for idx, ep in enumerate(uniq):
        folds[idx % k].append(ep)
    return [np.isin(episode_ids, f) for f in folds]


def run_baselines(out_dir: Path) -> dict:
    """Run all Hour 3 cheap baselines and historical P7.10 checkpoint on OOF train + val + cal."""
    t0 = time.perf_counter()
    train_d = load_split_dict(Path("runs/p712-fallback/train.npz"))
    val_d = load_split_dict(Path("runs/p712-learning-gate/partitions/val.npz"))
    cal_d = load_split_dict(Path("runs/p712-learning-gate/partitions/cal.npz"))
    p710_weights = Path("runs/p710-gpu/p710_weights.npz")

    y_tr = train_d["protected_body_contact"].astype(bool)
    train_prev = float(np.mean(y_tr))
    folds = episode_folds(train_d["episode_id"], y_tr, k=5)

    # 1. Episode-grouped OOF predictions on train (zero leakage).
    oof_prev = np.zeros(len(y_tr), dtype=np.float64)
    oof_log = np.zeros(len(y_tr), dtype=np.float64)
    for mask_val in folds:
        mask_tr = ~mask_val
        oof_prev[mask_val] = float(np.mean(y_tr[mask_tr]))
        m_fold = fit_logistic_action_baseline(train_d["X"][mask_tr], train_d["action"][mask_tr], y_tr[mask_tr])
        oof_log[mask_val] = predict_logistic_action_baseline(m_fold, train_d["X"][mask_val], train_d["action"][mask_val])

    # 2. Full-train fits evaluated on unseen validation and calibration splits.
    m_full = fit_logistic_action_baseline(train_d["X"], train_d["action"], y_tr)
    p_p710_tr = predict_portable_checkpoint(p710_weights, train_d)
    p_p710_val = predict_portable_checkpoint(p710_weights, val_d)
    p_p710_cal = predict_portable_checkpoint(p710_weights, cal_d)

    models = {
        "train_prevalence": {
            "train_oof": oof_prev,
            "validation": np.full(len(val_d["X"]), train_prev),
            "calibration": np.full(len(cal_d["X"]), train_prev),
        },
        "planner_proxy_risk": {
            "train_oof": train_d["planner_y_risk_protected"].astype(np.float64),
            "validation": val_d["planner_y_risk_protected"].astype(np.float64),
            "calibration": cal_d["planner_y_risk_protected"].astype(np.float64),
        },
        "logistic_action_l2": {
            "train_oof": oof_log,
            "validation": predict_logistic_action_baseline(m_full, val_d["X"], val_d["action"]),
            "calibration": predict_logistic_action_baseline(m_full, cal_d["X"], cal_d["action"]),
        },
        "historical_p710_bio": {
            "train_oof": p_p710_tr,
            "validation": p_p710_val,
            "calibration": p_p710_cal,
        },
    }

    split_data = {"train_oof": train_d, "validation": val_d, "calibration": cal_d}
    results = {}
    for m_name, preds_by_split in models.items():
        results[m_name] = {
            sp: evaluate_predictions(split_data[sp], preds_by_split[sp], train_prev)
            for sp in ("train_oof", "validation", "calibration")
        }

    # Save OOF predictions so Hour 3/4 can compare directly without re-running.
    write_arrays(
        out_dir / "baseline_predictions.npz",
        {
            "train_oof_prevalence": oof_prev,
            "train_oof_logistic": oof_log,
            "train_p710": p_p710_tr,
            "val_logistic": models["logistic_action_l2"]["validation"],
            "val_p710": p_p710_val,
            "cal_logistic": models["logistic_action_l2"]["calibration"],
            "cal_p710": p_p710_cal,
        },
    )
    report = {
        "train_prevalence": train_prev,
        "folds": 5,
        "p710_weights_sha256": sha256_file(p710_weights),
        "logistic_full_converged": m_full["converged"],
        "models": results,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "baselines.json", report)
    return report


def export_untrained_checkpoint(base_weights_npz: Path, train_npz: Path, out_npz: Path, seed: int = 999) -> str:
    """Create a fixed untrained BioModular checkpoint sharing connectome adjacency/sign & train-fit norm."""
    train_d = load_split_dict(train_npz)
    flat = train_d["X"].astype(np.float32).reshape(-1, train_d["X"].shape[-1])
    mean = flat.mean(axis=0)
    std = np.maximum(flat.std(axis=0), 1e-4)
    mean[14] = 0.0
    std[14] = 1.0
    rng = np.random.default_rng(seed)
    with np.load(base_weights_npz, allow_pickle=True) as arr:
        out = {"feat_mean": mean, "feat_std": std}
        for s in (7, 17, 27):
            kp = f"Full_Bio_Modular__s{s}__"
            adj = arr[f"{kp}adj"]
            n = adj.shape[0]
            ro_in = n + int(arr[f"{kp}belief_skip_dim"].item()) + 16
            out[f"{kp}core_type"] = arr[f"{kp}core_type"]
            out[f"{kp}adj"] = adj
            out[f"{kp}sign"] = arr[f"{kp}sign"]
            out[f"{kp}belief_skip_dim"] = arr[f"{kp}belief_skip_dim"]
            out[f"{kp}theta"] = np.full((n, n), -1.0, dtype=np.float32)
            out[f"{kp}tau_logit"] = np.full(n, -1.54, dtype=np.float32)
            out[f"{kp}enc_w"] = rng.normal(0.0, 1.0 / np.sqrt(24), (n, 24)).astype(np.float32)
            out[f"{kp}enc_b"] = np.zeros(n, dtype=np.float32)
            out[f"{kp}act_emb"] = rng.normal(0.0, 0.25, (len(ACTIONS), 16)).astype(np.float32)
            out[f"{kp}hr0_w"] = rng.normal(0.0, np.sqrt(2.0 / ro_in), (48, ro_in)).astype(np.float32)
            out[f"{kp}hr0_b"] = np.zeros(48, dtype=np.float32)
            out[f"{kp}hr2_w"] = rng.normal(0.0, np.sqrt(1.0 / 48.0), (6, 48)).astype(np.float32)
            out[f"{kp}hr2_b"] = np.zeros(6, dtype=np.float32)
            out[f"{kp}hu0_w"] = rng.normal(0.0, np.sqrt(2.0 / ro_in), (48, ro_in)).astype(np.float32)
            out[f"{kp}hu0_b"] = np.zeros(48, dtype=np.float32)
            out[f"{kp}hu2_w"] = rng.normal(0.0, np.sqrt(1.0 / 48.0), (2, 48)).astype(np.float32)
            out[f"{kp}hu2_b"] = np.zeros(2, dtype=np.float32)
    write_arrays(out_npz, out)
    return sha256_file(out_npz)


def evaluate_neuro_candidate(out_dir: Path) -> dict:
    """Evaluate trained P7.12 BioModular checkpoint (OOF train + val + cal) under protocol rules."""
    t0 = time.perf_counter()
    train_d = load_split_dict(Path("runs/p712-fallback/train.npz"))
    val_d = load_split_dict(Path("runs/p712-learning-gate/partitions/val.npz"))
    cal_d = load_split_dict(Path("runs/p712-learning-gate/partitions/cal.npz"))
    train_prev = float(np.mean(train_d["protected_body_contact"].astype(bool)))

    ckpt = out_dir / "train_run" / "p712_weights.npz"
    oof_npz = out_dir / "train_run" / "train_oof_neuro.npz"
    with np.load(oof_npz, allow_pickle=False) as d:
        p_oof = d["oof_probs"].astype(np.float64)
    p_val = predict_portable_checkpoint(ckpt, val_d)
    p_cal = predict_portable_checkpoint(ckpt, cal_d)

    untrained_ckpt = out_dir / "train_run" / "untrained_weights.npz"
    untrained_sha = export_untrained_checkpoint(Path("runs/p710-gpu/p710_weights.npz"), Path("runs/p712-fallback/train.npz"), untrained_ckpt)
    p_unt_tr = predict_portable_checkpoint(untrained_ckpt, train_d)
    p_unt_val = predict_portable_checkpoint(untrained_ckpt, val_d)
    p_unt_cal = predict_portable_checkpoint(untrained_ckpt, cal_d)

    report = {
        "p712_weights_sha256": sha256_file(ckpt),
        "untrained_weights_sha256": untrained_sha,
        "models": {
            "p712_bio_modular": {
                "train_oof": evaluate_predictions(train_d, p_oof, train_prev),
                "validation": evaluate_predictions(val_d, p_val, train_prev),
                "calibration": evaluate_predictions(cal_d, p_cal, train_prev),
            },
            "untrained_bio_modular": {
                "train_oof": evaluate_predictions(train_d, p_unt_tr, train_prev),
                "validation": evaluate_predictions(val_d, p_unt_val, train_prev),
                "calibration": evaluate_predictions(cal_d, p_unt_cal, train_prev),
            },
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    write_json(out_dir / "neuro_eval.json", report)
    return report


def _compact_summary(rep: dict) -> dict:
    return {
        name: {
            sp: {
                "mixed_rate": rep["models"][name][sp]["mixed_decisions"]["primary_contact_free_rate"],
                "mixed_num_den": f"{rep['models'][name][sp]['mixed_decisions']['primary_contact_free_numerator']}/{rep['models'][name][sp]['mixed_decisions']['denominator']}",
                "brier": rep["models"][name][sp]["row_metrics"]["brier"],
                "bss": rep["models"][name][sp]["row_metrics"]["bss_vs_train_prevalence"],
                "ap": rep["models"][name][sp]["row_metrics"]["average_precision"],
                "rec50": rep["models"][name][sp]["row_metrics"]["thresh_0_50"]["recall"],
                "fp50": rep["models"][name][sp]["row_metrics"]["thresh_0_50"]["fp"],
            }
            for sp in ("train_oof", "validation", "calibration")
        }
        for name in rep["models"]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("baselines", "evaluate-neuro"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/p712-learning-gate"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "baselines":
        rep = run_baselines(args.out_dir)
        out_file = args.out_dir / "baselines.json"
    else:
        rep = evaluate_neuro_candidate(args.out_dir)
        out_file = args.out_dir / "neuro_eval.json"
    print(json.dumps({"out": str(out_file), "summary": _compact_summary(rep), "elapsed_s": rep["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
