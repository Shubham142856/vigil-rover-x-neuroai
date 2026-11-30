"""Label the states the deployed controller visits (DAgger-style) with simulator branch outcomes.

Only training-family worlds are used; chicane_slalom and blind_alcove_emergence stay unseen.
Each sampled state branches all five actions with rollout_multi_horizon_branches (6-tick action, brake to 2.4 s).
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from p700_threat_loop_trial import _assets

ROOT = Path("runs/p700-threat-loop/labels")
FAMILIES = ("close_static", "close_occluded_hazard", "post_sweep", "shelf_hazard", "shelf_clear", "open_rover")
SPLITS = {"train": (78000, 8), "val": (78500, 2)}  # seed start, worlds per family
MAX_STATES = 24


def collect(task):
    split, family, seed, limit = task
    from footprint_turn_checker import FootprintTurnChecker
    from p69_matched_eval import ACTIONS, run_p69_episode
    from p69_targeted_dataset import build_p69_world
    from pilot_dataset_v3 import rollout_multi_horizon_branches
    from safety_arbitrator_v2 import ArbitrationConfig
    s = _assets()
    ens = s["ensemble"]
    last = {}
    original = ens.predict_actions

    def capture(seq):
        last["seq"] = np.array(seq, dtype=np.float32)
        return original(seq)

    rows = []

    def observe(sim, belief, step, action, reason, raw_preds):
        if raw_preds is None or len(rows) >= MAX_STATES * len(ACTIONS) or sim.evaluator()["body_contact"]:
            return
        near = any(k in reason for k in ("threat_loop", "detour", "protected_brake"))
        if not (near or step % 4 == 0):
            return
        br = rollout_multi_horizon_branches(sim, list(ACTIONS), belief)
        for i, a in enumerate(ACTIONS):
            rows.append(dict(X=last["seq"], action=i, progress=br[a]["protected_progress_m"],
                             du=br[a]["signed_info_gain"], risk=float(br[a]["protected_body_contact"]),
                             pred_progress=float(raw_preds[a]["progress"]), step=step, chosen=action, reason=reason))

    ens.predict_actions = capture
    try:
        summary = run_p69_episode(family, s["config"], seed, s["assets"], s["compass"], "untouched", ens, s["variant"],
                                  s["recovery"], split, decision_observer=observe,
                                  turn_checker=FootprintTurnChecker(check_approach=True, refresh_visible=True),
                                  arbitration_config=replace(ArbitrationConfig(), threat_turn_limit=limit),
                                  world_factory=lambda sc, sd: build_p69_world(sc, sd, "none"))
    finally:
        ens.predict_actions = original
    return dict(split=split, family=family, seed=seed, rows=rows,
                summary={k: summary[k] for k in ("body_collisions", "goal_completion", "permanent_stall", "dist_m")})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-family", type=int, default=None, help="override worlds per family (smoke test)")
    a = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = dict(families=FAMILIES, threat_turn_limit=a.limit, checkpoint="runs/p699-pilot/gpu/pilot_weights.npz",
                    held_out_families=["chicane_slalom", "blind_alcove_emergence"], splits={})
    for split, (start, n) in SPLITS.items():
        n = a.per_family or n
        tasks = [(split, f, start + 10 * j + i, a.limit) for j, f in enumerate(FAMILIES) for i in range(n)]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            worlds = list(ex.map(collect, tasks))
        rows = [r for w in worlds for r in w["rows"]]
        X = np.stack([r["X"] for r in rows])
        arrays = dict(X=X, action=np.array([r["action"] for r in rows], dtype=np.int64),
                      y_progress_protected=np.array([r["progress"] for r in rows], dtype=np.float32),
                      y_signed_delta_u=np.array([r["du"] for r in rows], dtype=np.float32),
                      y_risk_protected=np.array([r["risk"] for r in rows], dtype=np.float32),
                      pred_progress=np.array([r["pred_progress"] for r in rows], dtype=np.float32))
        path = ROOT / f"{split}.npz"
        np.savez_compressed(path, **arrays)
        err = arrays["pred_progress"] - arrays["y_progress_protected"]
        manifest["splits"][split] = dict(
            worlds=[{k: w[k] for k in ("family", "seed", "summary")} | {"states": len(w["rows"]) // 5} for w in worlds],
            rows=len(rows), states=len(rows) // 5, contact_rows=int(arrays["y_risk_protected"].sum()),
            frozen_progress_mae_m=float(np.abs(err).mean()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(split, manifest["splits"][split]["rows"], "rows; frozen progress MAE", round(float(np.abs(err).mean()), 4), flush=True)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
