"""Hour 3 audited Neuro-COVER-L (BioModularCUDA) trainer for P7.12 physical targets.

Reuses BioModularCUDA from kaggle-p710-lattice/train_p710.py, fixes train-only
feature normalization, maps strictly to PyBullet-measured targets, audits
trainable parameters & structural connectome masks, and exports portable NPZ
checkpoints compatible with _PortableP69Policy / _EnsembleP69Policy.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Allow importing BioModularCUDA from kaggle-p710-lattice without modifying it.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "kaggle-p710-lattice"))

from train_p710 import BioModularCUDA  # noqa: E402


SEEDS = (7, 17, 27)


def _sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _episode_folds(episode_ids: np.ndarray, y_prot: np.ndarray, k: int = 5) -> List[np.ndarray]:
    uniq = sorted({int(e) for e in episode_ids.tolist()})
    uniq.sort(key=lambda e: (-int(y_prot[episode_ids == e].sum()), e))
    folds: List[List[int]] = [[] for _ in range(k)]
    for idx, ep in enumerate(uniq):
        folds[idx % k].append(ep)
    return [np.isin(episode_ids, f) for f in folds]


def _fit_norm_stats(X_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-feature mean/std strictly on training rows while preserving slot-14 mask."""
    flat = X_tr.astype(np.float32).reshape(-1, X_tr.shape[-1])
    mean = flat.mean(axis=0)
    std = np.maximum(flat.std(axis=0), 1e-4)
    mean[14] = 0.0
    std[14] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def _audit_model_parameters(mod: BioModularCUDA, sample_x: torch.Tensor, sample_act: torch.Tensor, sample_y: dict) -> dict:
    """Verify trainable parameters, frozen buffers, and zero gradient on absent connectome edges."""
    mod.zero_grad()
    out_r, out_u = mod(sample_x, sample_act)
    q = torch.sigmoid(out_r[:, :5])
    r_cum = torch.clamp(1.0 - torch.cumprod(1.0 - q, dim=1), 1e-5, 1.0 - 1e-5)
    loss = (
        F.binary_cross_entropy(r_cum, sample_y["cont"])
        + 1.2 * F.binary_cross_entropy_with_logits(out_r[:, 5], sample_y["prot"])
        + 1.5 * F.smooth_l1_loss(out_u[:, 0], sample_y["prog"], beta=0.05)
        + 0.8 * F.smooth_l1_loss(out_u[:, 1], sample_y["du"], beta=0.05)
    )
    loss.backward()

    # Check connectome mask integrity BEFORE masking theta.grad, and AFTER masking.
    raw_nonedge_grad = float((mod.theta.grad * (1.0 - mod.adj)).abs().max().item())
    mod.theta.grad *= mod.adj
    masked_nonedge_grad = float((mod.theta.grad * (1.0 - mod.adj)).abs().max().item())

    param_info = {}
    total_trainable = 0
    for name, p in mod.named_parameters():
        g_norm = float(p.grad.norm().item()) if p.grad is not None else 0.0
        param_info[name] = {"shape": list(p.shape), "numel": int(p.numel()), "grad_norm": round(g_norm, 6)}
        if p.requires_grad:
            total_trainable += int(p.numel())

    buffers = {name: {"shape": list(b.shape), "numel": int(b.numel())} for name, b in mod.named_buffers()}
    return {
        "total_trainable_params": total_trainable,
        "trainable_params": param_info,
        "buffers": buffers,
        "raw_nonedge_theta_grad_max": round(raw_nonedge_grad, 6),
        "masked_nonedge_theta_grad_max": masked_nonedge_grad,
        "target_mapping": {
            "out_r[:, :5]": "continue_risk_bins (48-tick continuation hazards)",
            "out_r[:, 5]": "protected_body_contact (6+42 tick protected brake contact)",
            "out_u[:, 0]": "protected_progress_m",
            "out_u[:, 1]": "signed_info_gain",
            "future_maneuver_availability": "pending (no multi-step subsequent-branch labels in train.npz)",
        },
    }


def _train_single_seed(
    base: dict,
    seed: int,
    X_tr: np.ndarray,
    act_tr: np.ndarray,
    targets_tr: dict,
    X_es: np.ndarray,
    act_es: np.ndarray,
    targets_es: dict,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    epochs: int,
    device: torch.device,
) -> Tuple[BioModularCUDA, dict]:
    """Train one BioModularCUDA seed using train-only normalization and early stopping on internal train fold."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    kp = f"Full_Bio_Modular__s{seed}"
    mod = BioModularCUDA(base, kp).to(device)
    opt = torch.optim.AdamW([
        {"params": [mod.theta, mod.tau_logit, mod.enc_w, mod.enc_b, mod.act_emb], "lr": 3e-4},
        {"params": [mod.hr0_w, mod.hr0_b, mod.hr2_w, mod.hr2_b, mod.hu0_w, mod.hu0_b, mod.hu2_w, mod.hu2_b], "lr": 1.5e-3},
    ], weight_decay=1e-4)

    def _norm(x: np.ndarray) -> torch.Tensor:
        arr = (x.astype(np.float32) - feat_mean[None, None, :]) / feat_std[None, None, :]
        arr[:, :, 14] = 0.0
        return torch.tensor(arr, dtype=torch.float32)

    x_tr_t = _norm(X_tr)
    loader = DataLoader(
        TensorDataset(
            x_tr_t,
            torch.tensor(act_tr, dtype=torch.long),
            torch.tensor(targets_tr["cont"], dtype=torch.float32),
            torch.tensor(targets_tr["prot"], dtype=torch.float32),
            torch.tensor(targets_tr["prog"], dtype=torch.float32),
            torch.tensor(targets_tr["du"], dtype=torch.float32),
        ),
        batch_size=128,
        shuffle=True,
    )

    x_es_t = _norm(X_es).to(device)
    a_es_t = torch.tensor(act_es, dtype=torch.long, device=device)
    c_es_t = torch.tensor(targets_es["cont"], dtype=torch.float32, device=device)
    p_es_t = torch.tensor(targets_es["prot"], dtype=torch.float32, device=device)
    g_es_t = torch.tensor(targets_es["prog"], dtype=torch.float32, device=device)
    d_es_t = torch.tensor(targets_es["du"], dtype=torch.float32, device=device)

    best_es = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, epochs + 1):
        mod.train()
        for xb, ab, cb, pb_, gb, db in loader:
            xb, ab, cb, pb_, gb, db = [t.to(device) for t in (xb, ab, cb, pb_, gb, db)]
            out_r, out_u = mod(xb, ab)
            q = torch.sigmoid(out_r[:, :5])
            r_cum = torch.clamp(1.0 - torch.cumprod(1.0 - q, dim=1), 1e-5, 1.0 - 1e-5)
            loss = (
                F.binary_cross_entropy(r_cum, cb)
                + 1.2 * F.binary_cross_entropy_with_logits(out_r[:, 5], pb_)
                + 1.5 * F.smooth_l1_loss(out_u[:, 0], gb, beta=0.05)
                + 0.8 * F.smooth_l1_loss(out_u[:, 1], db, beta=0.05)
            )
            opt.zero_grad()
            loss.backward()
            if mod.theta.grad is not None:
                mod.theta.grad *= mod.adj
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
            opt.step()

        mod.eval()
        with torch.no_grad():
            vr, vu = mod(x_es_t, a_es_t)
            vq = torch.sigmoid(vr[:, :5])
            vr_cum = torch.clamp(1.0 - torch.cumprod(1.0 - vq, dim=1), 1e-5, 1.0 - 1e-5)
            es_loss = float(
                F.binary_cross_entropy(vr_cum, c_es_t)
                + 1.2 * F.binary_cross_entropy_with_logits(vr[:, 5], p_es_t)
                + 1.5 * F.smooth_l1_loss(vu[:, 0], g_es_t, beta=0.05)
                + 0.8 * F.smooth_l1_loss(vu[:, 1], d_es_t, beta=0.05)
            )
        if es_loss < best_es:
            best_es = es_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    if best_state is not None:
        mod.load_state_dict(best_state)
    mod.eval()
    return mod, {"best_internal_dev_loss": round(best_es, 5), "best_epoch": best_epoch, "epochs": epochs}


@torch.no_grad()
def _predict_probs(mods: List[BioModularCUDA], X: np.ndarray, act: np.ndarray, feat_mean: np.ndarray, feat_std: np.ndarray, device: torch.device) -> np.ndarray:
    arr = (X.astype(np.float32) - feat_mean[None, None, :]) / feat_std[None, None, :]
    arr[:, :, 14] = 0.0
    xt = torch.tensor(arr, dtype=torch.float32, device=device)
    at = torch.tensor(act, dtype=torch.long, device=device)
    probs = [torch.sigmoid(m(xt, at)[0][:, 5]).cpu().numpy() for m in mods]
    return np.mean(probs, axis=0).astype(np.float64)


def run_training(out_dir: Path, epochs: int, smoke: bool, train_path: Path = Path("runs/p712-fallback/train.npz"), skip_cv: bool = False) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_path = _HERE.parent / "runs/p710-gpu/p710_weights.npz"
    with np.load(train_path, allow_pickle=False) as d:
        tr_data = {k: d[k] for k in d.files}
    base = dict(np.load(base_path, allow_pickle=True))

    y_prot = tr_data["protected_body_contact"].astype(np.float32)
    targets_all = {
        "cont": tr_data["continue_risk_bins"].astype(np.float32),
        "prot": y_prot,
        "prog": tr_data["protected_progress_m"].astype(np.float32),
        "du": tr_data["signed_info_gain"].astype(np.float32),
    }

    # Audit parameter trainability on a 16-row slice.
    audit_mean, audit_std = _fit_norm_stats(tr_data["X"])
    audit_mod = BioModularCUDA(base, "Full_Bio_Modular__s7").to(device)
    ax = torch.tensor(((tr_data["X"][:16] - audit_mean[None, None, :]) / audit_std[None, None, :]), dtype=torch.float32, device=device)
    aa = torch.tensor(tr_data["action"][:16], dtype=torch.long, device=device)
    ay = {k: torch.tensor(v[:16], dtype=torch.float32, device=device) for k, v in targets_all.items()}
    param_audit = _audit_model_parameters(audit_mod, ax, aa, ay)

    folds = _episode_folds(tr_data["episode_id"], y_prot > 0.5, k=5)
    seeds_use = (7,) if smoke else SEEDS

    # 1. Episode-grouped OOF CV on train (each fold fits its own normalization & model).
    oof_probs = np.zeros(len(y_prot), dtype=np.float64)
    fold_reports = []
    for f_idx, val_mask in enumerate(folds):
        if skip_cv or (smoke and f_idx > 0):
            break
        tr_mask = ~val_mask
        f_mean, f_std = _fit_norm_stats(tr_data["X"][tr_mask])
        t_tr = {k: v[tr_mask] for k, v in targets_all.items()}
        t_va = {k: v[val_mask] for k, v in targets_all.items()}
        # Use internal 20% episode slice of tr_mask for early stopping so val_mask remains strictly unseen.
        sub_folds = _episode_folds(tr_data["episode_id"][tr_mask], y_prot[tr_mask] > 0.5, k=5)
        es_mask = sub_folds[0]
        fit_mask = ~es_mask
        f_mods = []
        for s in seeds_use:
            m, m_info = _train_single_seed(
                base, s,
                tr_data["X"][tr_mask][fit_mask], tr_data["action"][tr_mask][fit_mask], {k: v[fit_mask] for k, v in t_tr.items()},
                tr_data["X"][tr_mask][es_mask], tr_data["action"][tr_mask][es_mask], {k: v[es_mask] for k, v in t_tr.items()},
                f_mean, f_std, epochs, device,
            )
            f_mods.append(m)
        oof_probs[val_mask] = _predict_probs(f_mods, tr_data["X"][val_mask], tr_data["action"][val_mask], f_mean, f_std, device)
        fold_reports.append({"fold": f_idx, "n_val": int(val_mask.sum()), "pos_val": int((y_prot[val_mask] > 0.5).sum()), "last_seed_info": m_info})

    # 2. Final checkpoint trained on train (internal episode-split early stop on fold 0; validation/cal/final untouched).
    full_mean, full_std = _fit_norm_stats(tr_data["X"])
    es_mask = folds[0]
    fit_mask = ~es_mask
    exported = {"feat_mean": full_mean, "feat_std": full_std}
    final_seed_info = {}
    final_mods = []
    for s in seeds_use:
        m, s_info = _train_single_seed(
            base, s,
            tr_data["X"][fit_mask], tr_data["action"][fit_mask], {k: v[fit_mask] for k, v in targets_all.items()},
            tr_data["X"][es_mask], tr_data["action"][es_mask], {k: v[es_mask] for k, v in targets_all.items()},
            full_mean, full_std, epochs, device,
        )
        exported.update(m.export(f"Full_Bio_Modular__s{s}"))
        final_seed_info[f"s{s}"] = s_info
        final_mods.append(m)

    ckpt_name = "smoke_weights.npz" if smoke else "p712_weights.npz"
    ckpt_path = out_dir / ckpt_name
    np.savez_compressed(ckpt_path, **exported)

    oof_path = out_dir / ("smoke_oof.npz" if smoke else "train_oof_neuro.npz")
    np.savez_compressed(oof_path, oof_probs=oof_probs)

    summary = {
        "mode": "smoke" if smoke else "formal_local_cuda",
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "epochs": epochs,
        "seeds": list(seeds_use),
        "optimizer": {"name": "AdamW", "core_lr": 3e-4, "head_lr": 1.5e-3, "weight_decay": 1e-4, "batch_size": 128},
        "checkpoint_selection_rule": "Minimum internal episode-disjoint train-dev loss (validation, calibration, final strictly untouched)",
        "inputs_sha256": {str(train_path): _sha256(train_path), str(base_path): _sha256(base_path)},
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": _sha256(ckpt_path),
        "oof_predictions_path": str(oof_path),
        "parameter_audit": param_audit,
        "cv_folds": fold_reports,
        "final_seed_metrics": final_seed_info,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    metrics_path = out_dir / ("smoke_metrics.json" if smoke else "metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-npz", type=Path, default=_HERE.parent / "runs/p712-fallback/train.npz")
    parser.add_argument("--out-dir", type=Path, default=_HERE.parent / "runs/p712-learning-gate/train_run")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()
    epochs = 3 if args.smoke else args.epochs
    res = run_training(args.out_dir, epochs=epochs, smoke=args.smoke, train_path=args.train_npz, skip_cv=args.skip_cv)
    print(json.dumps({
        "mode": res["mode"],
        "device": res["device"],
        "cuda_device_name": res["cuda_device_name"],
        "checkpoint_path": res["checkpoint_path"],
        "checkpoint_sha256": res["checkpoint_sha256"],
        "total_trainable_params": res["parameter_audit"]["total_trainable_params"],
        "masked_nonedge_theta_grad_max": res["parameter_audit"]["masked_nonedge_theta_grad_max"],
        "final_seed_metrics": res["final_seed_metrics"],
        "elapsed_s": res["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
