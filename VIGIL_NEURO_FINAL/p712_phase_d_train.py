"""Phase D (Task 4): Controlled 4-Way Representation Ablation (A, B, C, D) on RTX 4050 CUDA.

Holds maneuver encoding (27d), discrete-time survival targets, female FlyWire masks,
training episodes (train_d.npz), and optimization budget (45 epochs) fixed while comparing:
  - Cond_A: Frozen Phase C 24x24 baseline
  - Cond_B: A + Spatial T4/T5 biological directional responses (37 dims)
  - Cond_C: A + Probabilistic sensor-derived dynamic obstacle tracks (40 dims)
  - Cond_D: A + Spatial T4/T5 + Dynamic tracks (53 dims)
  - Conv_D: Matched conventional MLP baseline on Cond_D (53 dims)
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from typing import Dict

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
sys.path.insert(0, str(_HERE))

from p712_phase_c_train import (  # noqa: E402
    BASE_BIO_NPZ,
    SEEDS,
    _fit_norm_stats,
    _sha256_file,
    _train_one_maneuver_model,
    evaluate_maneuver_offline,
)


def _assemble_feature_tensor(d: dict, cond: str) -> np.ndarray:
    x24 = d["X"].astype(np.float32)
    if cond == "A":
        return x24
    if cond == "B":
        return np.concatenate([x24, d["X_sp13"].astype(np.float32)], axis=-1)
    if cond == "C":
        return np.concatenate([x24, d["X_tk16"].astype(np.float32)], axis=-1)
    if cond == "D":
        return np.concatenate([x24, d["X_sp13"].astype(np.float32), d["X_tk16"].astype(np.float32)], axis=-1)
    raise ValueError(f"Unknown condition: {cond}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "runs/p712-phase-d")
    parser.add_argument("--phase-c-dir", type=Path, default=REPO_ROOT / "runs/p712-phase-c")
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(args.data_dir / "train_d.npz", allow_pickle=False) as d:
        raw_tr = {k: d[k] for k in d.files}
    with np.load(args.data_dir / "val_d.npz", allow_pickle=False) as d:
        raw_va = {k: d[k] for k in d.files}
    base = dict(np.load(BASE_BIO_NPZ, allow_pickle=False))

    # Disjoint validation hash check matches frozen train_c X_24x24
    train_hashes = {sha256(x.tobytes()).digest() for x in raw_tr["X"]}

    offline_summary: Dict[str, dict] = {}
    weights_meta: Dict[str, dict] = {}

    # Condition A: evaluate frozen Phase C weights directly on identical disjoint val_d
    phase_c_w = args.phase_c_dir / "phase_c_weights.npz"
    offline_summary["Cond_A_Bio_24"] = evaluate_maneuver_offline(phase_c_w, raw_va, "BioManeuverC", train_x_hashes=train_hashes)
    offline_summary["Cond_A_Conv_24"] = evaluate_maneuver_offline(phase_c_w, raw_va, "ConvManeuverMLP", train_x_hashes=train_hashes)

    # Train B (37d), C (40d), D (53d) + matched Conv_D (53d) under identical hyperparameters
    for cond in ("B", "C", "D"):
        X_tr = _assemble_feature_tensor(raw_tr, cond)
        X_va = _assemble_feature_tensor(raw_va, cond)
        d_tr = dict(raw_tr, X=X_tr)
        d_va = dict(raw_va, X=X_va)

        norm_stats = _fit_norm_stats(X_tr, raw_tr["M"])
        x_mean, x_std, m_mean, m_std = norm_stats
        exported = {"x_mean": x_mean, "x_std": x_std, "m_mean": m_mean, "m_std": m_std}
        # Val hash exclusion must still key on raw 24-dim observation equivalence for fair apple-to-apple comparison
        va_keep_mask = np.asarray([sha256(x.tobytes()).digest() not in train_hashes for x in raw_va["X"]], dtype=bool)
        d_va_masked = {k: (v[va_keep_mask] if hasattr(v, "__len__") and len(v) == len(va_keep_mask) else v) for k, v in d_va.items()}

        archs = ("bio", "conv") if cond == "D" else ("bio",)
        for arch in archs:
            for s in SEEDS:
                exp_w, _log = _train_one_maneuver_model(arch, s, base, d_tr, norm_stats, args.epochs, device)
                exported.update(exp_w)

        w_path = args.data_dir / f"weights_cond_{cond}.npz"
        np.savez_compressed(w_path, **exported)
        weights_meta[cond] = {"path": str(w_path.relative_to(REPO_ROOT)), "sha256": _sha256_file(w_path), "x_dim": int(X_tr.shape[-1])}

        offline_summary[f"Cond_{cond}_Bio_{X_tr.shape[-1]}"] = evaluate_maneuver_offline(w_path, d_va_masked, "BioManeuverC", train_x_hashes=None)
        if cond == "D":
            offline_summary[f"Cond_{cond}_Conv_{X_tr.shape[-1]}"] = evaluate_maneuver_offline(w_path, d_va_masked, "ConvManeuverMLP", train_x_hashes=None)

    report = {
        "device": str(device),
        "epochs": args.epochs,
        "weights": weights_meta,
        "offline_ablation_val_disjoint": offline_summary,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    (args.data_dir / "phase_d_ablation_train.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
