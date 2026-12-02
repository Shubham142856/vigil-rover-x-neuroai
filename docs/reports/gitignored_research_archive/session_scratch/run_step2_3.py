import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\rover\VIGIL_NEURO_FINAL")
from e4_bio_crossing_dataset import build_and_save_datasets
from e4_bio_crossing_features import CAND_DIM, STATE_DIM
from e4_bio_crossing_train import _init_params, forward_and_grads, train_all_replicates


def check_finite_diff():
    rng = np.random.default_rng(123)
    params = _init_params(rng)
    sn = rng.normal(0.0, 1.0, size=(12, STATE_DIM))
    cn = rng.normal(0.0, 1.0, size=(12, CAND_DIM))
    yr = (rng.random(12) > 0.5).astype(np.float64)
    yp = rng.normal(0.1, 0.2, size=12)
    yu = yp - 0.85 * yr
    y = np.stack([yr, yp, yu], axis=1)
    _, grads, _ = forward_and_grads(params, sn, cn, y, pos_weight=1.7)
    eps = 1e-6
    max_rel_err = 0.0
    for k in params:
        it = np.nditer(params[k], flags=["multi_index"])
        checked = 0
        while not it.finished and checked < 10:
            idx = it.multi_index
            orig = params[k][idx]
            params[k][idx] = orig + eps
            lp, _, _ = forward_and_grads(params, sn, cn, y, pos_weight=1.7)
            params[k][idx] = orig - eps
            lm, _, _ = forward_and_grads(params, sn, cn, y, pos_weight=1.7)
            params[k][idx] = orig
            num = (lp - lm) / (2.0 * eps)
            ana = grads[k][idx]
            err = abs(num - ana) / max(1.0, abs(num), abs(ana))
            max_rel_err = max(max_rel_err, err)
            checked += 1
            it.iternext()
    assert max_rel_err < 1e-5, f"Gradient mismatch: {max_rel_err}"
    print(f"FINITE_DIFF_CHECK_PASS max_rel_err={max_rel_err:.2e}")


if __name__ == "__main__":
    check_finite_diff()
    run_dir = Path(r"D:\rover\runs\e4-bio-crossing-20261203-020200")
    ds_rep = build_and_save_datasets(run_dir / "data", workers=12)
    print("DATASET:", json.dumps(ds_rep))
    tr_rep = train_all_replicates(Path(ds_rep["dataset_npz"]), run_dir / "checkpoints")
    print("TRAIN_BY_MODE:", json.dumps(tr_rep["by_mode_mean"], indent=2))
