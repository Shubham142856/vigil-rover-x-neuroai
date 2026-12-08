#!/usr/bin/env python3
"""E.7 looming test: does a trained RelayDN use looming when looming decides the action?

Follow-up to E.7 Stage A (verdict HOLD: looming gate L1 failed). Trains each arm with the verbatim Stage A /
Stage 5 loop on the union of the Stage 5 dev pairs and the radial_rail dev pairs (e7_looming_benchmark.py),
then evaluates on held-out radial_rail eval pairs (looming-decisive) and on Stage 5 eval_all (motion-decisive).

e7_stageA.py is imported unchanged. Two import-time patches are applied in every process:
  * e7.dev_fit_sel: checkpoint-selection pairs taken per family over all families present (0-3), with the
    Stage 5 rule max(2, n//4); for families 0-2 this is identical to Stage A;
  * e7.ARMS / e7.TRAIN_ABLATIONS: adds A_RelayDN_NoLoom (looming dims 4-6 zeroed in training and evaluation).

Run:  python -B VIGIL_NEURO_FINAL/e7_looming_experiment.py --build-dataset
      python -B VIGIL_NEURO_FINAL/e7_looming_experiment.py --workers 12   (after PREREGISTRATION.json exists)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Dict, Optional, Sequence

import numpy as np

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e5_stage5_experiment as s5  # noqa: E402
import e6_motion_transmission as e6  # noqa: E402
import e7_stageA as e7  # noqa: E402

ROOT = PKG.parent
BENCH_DIR = ROOT / "runs" / "e7-looming-benchmark-v1"
LOOM_NPZ = BENCH_DIR / "looming_sequences.npz"
DEFAULT_OUT = ROOT / "runs" / "e7-looming-v1"
LOOM_FAM = 3
ARMS_L = ("A_RelayDN", "A_RelayDN_NoLoom", "C_CtrlDN", "F_Variant", "G_Mode3", "H_MLP64", "I_DenseRec_ParamMatched")


# ----------------------------------------------------------------------------------------------
# import-time patches (no edits to e7_stageA.py)
# ----------------------------------------------------------------------------------------------
def dev_fit_sel_all_families(arr: dict):
    fam_dev, pid_dev = arr["dev_all_fam_id"], arr["dev_all_pair_idx"]
    unique_pids = list(dict.fromkeys(int(p) for p in pid_dev))
    sel_pids = set()
    for fid in sorted(set(int(f) for f in fam_dev)):
        f_pids = [pid for pid in unique_pids if int(fam_dev[np.flatnonzero(pid_dev == pid)[0]]) == fid]
        sel_pids.update(f_pids[-max(2, len(f_pids) // 4):])
    fit = np.array([int(p) not in sel_pids for p in pid_dev], dtype=bool)
    return fit, ~fit, sorted(sel_pids)


def loom_zero_raw(o: np.ndarray) -> np.ndarray:
    o = np.array(o, dtype=np.float32, copy=True)
    o[..., e7.LOOM] = 0.0
    return o


e7.dev_fit_sel = dev_fit_sel_all_families
e7.ARMS["A_RelayDN_NoLoom"] = {"kind": "malecns", "sub": "mode3_relaydn_v1", "train_ablate": "loom"}
e7.TRAIN_ABLATIONS["loom"] = loom_zero_raw


# ----------------------------------------------------------------------------------------------
def build_dataset() -> Path:
    import e7_looming_benchmark as lb
    lb.install_radial_hook()
    d = s5.build_or_load_stage5_dataset(BENCH_DIR, cache_npz=LOOM_NPZ, workers=1, force_rebuild=True)
    return LOOM_NPZ


def load_arrays() -> dict:
    with np.load(e7.STAGE5_DIR / "e5_stage5_sequences.npz") as d:
        s5a = {k: d[k] for k in d.files}
    with np.load(LOOM_NPZ) as d:
        la = {k: d[k] for k in d.files}
    arr = dict(s5a)
    for k in [k for k in s5a if k.startswith("dev_all_")]:
        suf = k[len("dev_all_"):]
        add = la[k].copy()
        if suf == "fam_id":
            add[:] = LOOM_FAM
        arr[k] = np.concatenate([s5a[k], add.astype(s5a[k].dtype)])
    for k in [k for k in la if k.startswith("eval_all_")]:
        v = la[k].copy()
        if k.endswith("fam_id"):
            v[:] = LOOM_FAM
        arr["loom_eval_" + k[len("eval_all_"):]] = v
    return arr


def interventions_loom(pid: np.ndarray) -> dict:
    part = e6.partner_index(pid)
    EMD, LOOM = e7.EMD, e7.LOOM

    def f(idx, swap=False):
        def g(o):
            o2 = o.copy()
            o2[:, :, idx] = o[part][:, :, idx] if swap else 0.0
            return o2
        return g
    both = np.concatenate([EMD, LOOM])
    return {"loom_mean": f(LOOM), "emd_mean": f(EMD), "loom_emd_mean": f(both), "loom_swap": f(LOOM, True), "emd_swap": f(EMD, True)}


def run_job(arm: str, seed: int, out_dir: str, i_hidden: int) -> dict:
    import psutil
    out = Path(out_dir)
    rpath = out / "per_run" / f"{arm}__s{seed}.json"
    if rpath.exists():
        return json.loads(rpath.read_text(encoding="utf-8"))
    arr = load_arrays()
    t0 = perf_counter()
    tr = e7.train_arm(arm, seed, arr, out, i_hidden)
    net, norm, abl = tr["net"], tr["norm"], tr["abl"]
    res: dict = {"arm": arm, "seed": seed, "train_seconds": tr["train_seconds"], "best_epoch": tr["best_epoch"], "curve": tr["curve"],
                 "init_sha256": tr["init_sha256"], "ckpt_sha256": tr["ckpt_sha256"], "trainable_params": tr["trainable_params"], "cond": {}}
    splits = {"loom_eval": {"intact": None, **interventions_loom(arr["loom_eval_pair_idx"])},
              "eval_all": {"intact": None, "emd_mean": interventions_loom(arr["eval_all_pair_idx"])["emd_mean"],
                           "loom_mean": interventions_loom(arr["eval_all_pair_idx"])["loom_mean"]},
              "dev_all": {"intact": None}}
    for split, conds in splits.items():
        o, c, gp = (arr[f"{split}_{k}"] for k in ("o_seq", "c_pair", "goal_pair"))
        for cname, tf in conds.items():
            ev = e7.evaluate(net, o, c, gp, norm, abl, tf)
            res["cond"][f"{split}/{cname}"] = {"goal_rate": round(float(ev["goal"].mean()), 4), "per_history_goal": ev["goal"].astype(int).tolist(),
                                               "per_history_choice": ev["choice"].tolist(), "risk4s": ev["risk4s"].round(5).tolist()}
    ia = e7.info_age(net, norm, arr["loom_eval_o_seq"], arr["loom_eval_c_pair"], abl, seed)
    res["gains_loom_eval"] = ia
    res["params_finite"] = bool(all(np.all(np.isfinite(np.asarray(v))) for v in net.params.values()))
    res["elapsed_s"] = round(perf_counter() - t0, 1)
    res["peak_rss_mb"] = round(psutil.Process(os.getpid()).memory_info().peak_wset / 2**20, 1)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(res), encoding="utf-8")
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--build-dataset", action="store_true")
    ap.add_argument("--arms", nargs="*", default=list(ARMS_L))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(e7.SEEDS))
    args = ap.parse_args(argv)
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    if args.build_dataset:
        t0 = perf_counter()
        p = build_dataset()
        print(f"[E7L] dataset {p} built in {perf_counter() - t0:.0f}s")
        return 0
    out = args.out_dir
    pre = json.loads((out / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    for f, h in pre["input_sha256"].items():
        assert s5._sha256_file(ROOT / f) == h, f"{f} changed since preregistration"
    i_hidden = int(pre["I_n_hidden"])
    jobs = sorted(((a, s) for s in args.seeds for a in args.arms), key=lambda j: e7.ARMS[j[0]]["kind"] != "malecns")
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_job, a, s, str(out), i_hidden): (a, s) for a, s in jobs}
        for fu in as_completed(futs):
            a, s = futs[fu]
            r = fu.result()
            c = r["cond"]
            print(f"[E7L] {a} s{s}: loom_eval={c['loom_eval/intact']['goal_rate']:.3f} loom_mean={c['loom_eval/loom_mean']['goal_rate']:.3f} "
                  f"emd_mean={c['loom_eval/emd_mean']['goal_rate']:.3f} | s5 eval={c['eval_all/intact']['goal_rate']:.3f} "
                  f"emd_mean={c['eval_all/emd_mean']['goal_rate']:.3f} best_ep={r['best_epoch']} train={r['train_seconds']}s", flush=True)
    print(f"[E7L] all jobs done in {perf_counter() - t0:.0f}s ({datetime.now().isoformat(timespec='seconds')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
