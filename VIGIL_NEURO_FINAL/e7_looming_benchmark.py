#!/usr/bin/env python3
"""E.7 looming benchmark: a radial (line-of-sight) patrol family where the correct go/wait action depends
on whether the actor is approaching (looming) or receding.

Design (patrol-reversal logic rotated 90 degrees; frozen E5 builder and Stage 5 code are NOT modified):
  * one cart patrols along the rover's own forward axis (world x, y ~ 0) between x_min and x_max;
  * both histories end the 0.80 s warmup with the cart at the identical position (byte-identical final frame);
  * history A: cart moving TOWARD the rover (expanding image -> LPLC2/LC4)  -> go collides, wait succeeds
    (the cart reverses at x_min and recedes ahead of the rover);
    history B: cart moving AWAY (contracting image)                           -> go succeeds, wait collides
    (the cart reaches x_max, returns and meets the advancing rover).
  Which history is go-only vs wait-only is determined physically by simulation, exactly as in E5.
  * side rails (as in patrol_reversal_rail) bound the corridor.

The radial cart is attached through a wrapper around e5_crossing_benchmark_builder._attach_extra_actors
(installed with install_radial_hook()), so simulate_branch and the Stage 5 warmup replay run unchanged.

Run:  python -B VIGIL_NEURO_FINAL/e7_looming_benchmark.py --workers 12
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Dict, List, Optional, Sequence

import numpy as np

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e5_crossing_benchmark_builder as eb  # noqa: E402
import pybullet as pb  # noqa: E402
from real_world_env import _MovingCart  # noqa: E402

ROOT = PKG.parent
DEFAULT_OUT = ROOT / "runs" / "e7-looming-benchmark-v1"
FAMILY = "radial_rail"
CART_HALF_X = 0.3  # _MovingCart axis='x' half extents (0.3, 0.2, 0.4)
X_MIN_RANGE = tuple(float(v) for v in __import__("os").environ.get("E7L_XMIN", "0.55,0.85").split(","))

_ORIG_ATTACH = eb._attach_extra_actors


def _attach_with_radial(sim, spec: dict):
    actors = _ORIG_ATTACH(sim, spec)
    rad = spec.get("radial")
    if not rad:
        return actors
    obj = _MovingCart(sim.client, x0=float(rad["x_center"]), y0=float(rad["y"]), speed_m_s=float(rad["speed"]),
                      axis="x", span=float(rad["span"]))
    obj.set_state((float(rad["init_x"]), float(rad["y"]), float(rad["init_dir"])))
    rgba = tuple(eb.APPEARANCES.get(rad.get("appearance", "gray"), (0.45, 0.48, 0.52, 1.0)))
    pb.changeVisualShape(obj.body_id, -1, rgbaColor=list(rgba), physicsClientId=sim.client)
    sim._dynamic_objs.append(obj)
    sim._static_bodies.append(obj.body_id)
    sim.solids.append(obj.body_id)
    actors.append(("actor_0", obj))
    sim._packet = None
    sim._queue.clear()
    sim._last_center = 0.0
    sim._growth = 0.0
    sim._update_camera()
    return actors


def install_radial_hook() -> None:
    """Route the builder's (and Stage 5 replay's) actor attachment through the radial wrapper."""
    eb._attach_extra_actors = _attach_with_radial
    import e5_stage5_experiment as s5
    s5._attach_extra_actors = _attach_with_radial


def make_spec(*, pair_idx: int, seed: int, split_tag: str, hist_sign: int, params: dict) -> dict:
    """hist_sign +1 = approaching (moving toward rover, -x); -1 = receding (+x). Final x identical."""
    speed, span, xc = float(params["speed"]), float(params["span"]), float(params["x_center"])
    end_x = float(params["end_x"])
    direction = -float(hist_sign)
    init_x = end_x - direction * speed * eb._WARMUP_SUM
    lo, hi = xc - span, xc + span
    if not (lo + 1e-4 < init_x < hi - 1e-4 and lo + 1e-4 < end_x < hi - 1e-4):
        raise ValueError(f"warmup leaves rail: init_x={init_x:.3f} end_x={end_x:.3f} rail=[{lo:.3f},{hi:.3f}]")
    rail_y = float(params.get("rail_y", 0.52))
    statics = [{"pos": [3.90, sy * rail_y, 0.28], "half": [3.65, 0.06, 0.28], "rgba": list(params.get("rail_rgba", [0.22, 0.24, 0.28, 1.0]))}
               for sy in (-1.0, 1.0)]
    return {
        "seed": int(seed), "name": f"{split_tag}_{FAMILY}_p{pair_idx}_{'A' if hist_sign > 0 else 'B'}", "split": split_tag,
        "layout_family": FAMILY, "pair_idx": int(pair_idx), "hist_label": "A" if hist_sign > 0 else "B", "hist_sign": int(hist_sign),
        "side_sign": 1, "mirror_dir": "left", "appearance": params["app_0"], "custom_layout": True, "base_scene": "open",
        "goal_xy": [float(params["goal_x"]), 0.0], "goal_tol_m": eb.GOAL_TOL_M, "horizon": eb.WARMUP_TICKS + eb.DECISION_HORIZON,
        "statics": statics, "dynamic": None, "extra_dynamics": [],
        "radial": {"x_center": xc, "y": float(params.get("y", 0.0)), "speed": speed, "span": span, "init_x": init_x,
                   "init_dir": direction, "appearance": params["app_0"]},
        "reversal_expected": False, "reversal_bound_y": None, "visible_rails": True,
    }


def evaluate_pair(bundle: dict) -> dict:
    install_radial_hook()
    kw = dict(pair_idx=bundle["pair_idx"], seed=bundle["seed"], split_tag=bundle["split_tag"], params=bundle["params"])
    sa, sb = make_spec(hist_sign=1, **kw), make_spec(hist_sign=-1, **kw)
    a_go, a_wt = eb.simulate_branch(sa, 0), eb.simulate_branch(sa, eb.WAIT_TICKS)
    b_go, b_wt = eb.simulate_branch(sb, 0), eb.simulate_branch(sb, eb.WAIT_TICKS)
    bundle = {**bundle, "family": FAMILY, "side_sign": 1}
    return eb.audit_pair_outcomes(bundle, sa, sb, a_go, a_wt, b_go, b_wt)


def candidate_pool(split: str, n: int, rng_seed: int, seed0: int, idx0: int, apps, goal_x: float, rail_rgba) -> List[dict]:
    rng = np.random.default_rng(rng_seed)
    out = []
    for i in range(n):
        speed = float(rng.uniform(0.24, 0.32))
        span = float(rng.uniform(0.50, 0.62))
        x_min = float(rng.uniform(X_MIN_RANGE[0], X_MIN_RANGE[1]))   # cart's near reversal point (centre)
        xc = x_min + span
        # end position: somewhere in the near half of the rail, leaving room for the 0.8 s warmup either way
        lo, hi = x_min + speed * eb._WARMUP_SUM + 0.02, xc + 0.1
        end_x = float(rng.uniform(lo, max(lo + 0.01, hi)))
        out.append({"pair_idx": idx0 + i, "seed": seed0 + i, "split_tag": split,
                    "params": {"speed": round(speed, 4), "span": round(span, 4), "x_center": round(xc, 4), "end_x": round(end_x, 4),
                               "y": round(float(rng.uniform(-0.04, 0.04)), 4), "goal_x": goal_x, "app_0": apps[i % len(apps)],
                               "rail_rgba": rail_rgba, "rail_y": 0.52}})
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-dev", type=int, default=160)
    ap.add_argument("--n-eval", type=int, default=120)
    ap.add_argument("--probe", type=int, default=0, help="only simulate this many dev candidates and print outcomes")
    args = ap.parse_args(argv)
    dev = candidate_pool("dev", args.n_dev, 7101, 966000, 5000, ("gray", "slate_blue", "amber"), 1.00, [0.22, 0.24, 0.28, 1.0])
    ev = candidate_pool("eval", args.n_eval, 7202, 968000, 6000, ("charcoal", "high_vis_red"), 1.00, [0.30, 0.26, 0.24, 1.0])
    jobs = dev[: args.probe] if args.probe else dev + ev
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        res = list(pool.map(evaluate_pair, jobs))
    el = perf_counter() - t0
    if args.probe:
        for r in res:
            o = r["outcomes"]
            print(r["pair_idx"], r["params"], "A(go,wait)=", (o["A_go"]["goal"], o["A_wait"]["goal"]), "B=", (o["B_go"]["goal"], o["B_wait"]["goal"]),
                  "decisive", r["raw_decisive"], r["observable_decisive"], r["flags"], "go_hist", r["go_only_history"],
                  "fail", [(o[k]["failure_reason"], o[k]["ticks"], o[k]["first_contact"]) for k in ("A_go", "A_wait", "B_go", "B_wait")])
        print(f"probe {len(res)} pairs in {el:.1f}s")
        return 0
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    summ: Dict[str, dict] = {}
    for split in ("dev", "eval"):
        rs = [r for r in res if r["split_tag"] == split]
        obs = [r for r in rs if r["observable_decisive"]]
        summ[split] = {"tested": len(rs), "raw_decisive": sum(r["raw_decisive"] for r in rs), "observable_decisive": len(obs),
                       "go_only_history_counts": {h: sum(r["go_only_history"] == h for r in obs) for h in ("A", "B")},
                       "flags": {f: sum(f in r["flags"] for r in rs) for f in sorted({f for r in rs for f in r["flags"]})}}
    payload = {"created_at": datetime.now().isoformat(timespec="seconds"), "family": FAMILY, "generator": "VIGIL_NEURO_FINAL/e7_looming_benchmark.py",
               "summary": summ, "elapsed_s": round(el, 1),
               "dev_all_observable": [r for r in res if r["split_tag"] == "dev" and r["observable_decisive"]],
               "eval_all_observable": [r for r in res if r["split_tag"] == "eval" and r["observable_decisive"]],
               "all_candidates": [{k: r[k] for k in ("pair_idx", "seed", "split_tag", "params", "raw_decisive", "observable_decisive", "flags", "go_only_history")} for r in res]}
    (out / "looming_pairs.json").write_text(json.dumps(payload), encoding="utf-8")
    # Stage 5 loader layout (s5.build_or_load_stage5_dataset): decisive / unfiltered / uncertainty files
    non_dec = [r for r in res if r["split_tag"] == "eval" and not r["observable_decisive"]]
    (out / "decisive_pairs.json").write_text(json.dumps({
        "dev_all_observable": payload["dev_all_observable"], "eval_all_observable": payload["eval_all_observable"],
        "eval_balanced_manifest": [{"pair_idx": r["pair_idx"]} for r in payload["eval_all_observable"]]}), encoding="utf-8")
    (out / "unfiltered_panel.json").write_text(json.dumps({"pairs": non_dec[:12]}), encoding="utf-8")
    (out / "uncertainty_flagged.json").write_text(json.dumps({"probes": non_dec[12:16]}), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    print(f"[looming bench] {len(res)} pairs in {el:.1f}s -> {out / 'looming_pairs.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
