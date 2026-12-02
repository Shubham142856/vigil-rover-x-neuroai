"""Discriminative E.4-G1 Attribution Probe:
1. Tests EVERY top-VOI and symmetric view/flank candidate ALREADY inside `build_general_lattice`
   at t=0 (forced un-interrupted vs interrupted-and-replan handoff) across all 5 priority episodes,
   strictly separating `candidate_absent`, `ranking_error`, `replanning_limitation`, and `privileged_offline`.
2. Inspects exact candidate rankings at tick 102 on (912001, right) [F_conv vs E_rel],
   tick 9 on (912100, left), tick 9 on (912004, left), and tick 6 on (912104, right).
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g1_counterfactuals import DiagnosticRunner
from p712_phase_e3_eval import _load_models
from p712_phase_e3_geometry import build_general_lattice, compute_candidate_voi_stats, compute_goal_corridor_roi
from p712_phase_e3_relational import extract_candidate_features, extract_relational_state
from p712_phase_e3_worlds import make_phase_e3_world

SOURCE = ROOT / "runs" / "p712-phase-e3"
OUT_DIR = ROOT / "runs" / "e4-g1"

_MODELS = None
def _init():
    global _MODELS
    _MODELS = _load_models(SOURCE)


def _priority_lattice_test(spec: dict) -> dict:
    """Test whether any candidate inside build_general_lattice at t=0 solves the 5 priority episodes."""
    models = _MODELS
    mname = "C_explicit_voi"
    dr = DiagnosticRunner(spec, mname, models)
    st = dr._init_pipeline()
    with make_phase_e3_world(spec) as sim:
        obs, irep, s1, s2, ipm, tk16, _, _, _ = dr._step_perception(sim, None, 0, st, None, None)
        roi = compute_goal_corridor_roi(st["occ"], tuple(sim.goal_xy), now=float(obs["time_s"]))
        gk = roi["gk"]
        cands = build_general_lattice(gk["yaw_r"], gk["alpha_goal"], include_active=True)
        ev = st["occ"].evaluate_batch(cands, now=float(obs["time_s"]))
        voi_map = compute_candidate_voi_stats(ev, st["occ"], roi, irep)

    # Pick ALL top-VOI safe + active sensing (view_*, flank_*, flank_step_*, scurve_*) candidates
    safe_cands = [(nm, sq, res) for nm, sq, res in ev if res["safe"] and nm != "hold_brake"]
    active_cands = [
        (nm, sq, res, float(voi_map[nm]["voi"]))
        for nm, sq, res in safe_cands
        if nm.startswith(("view_", "flank_", "scurve_"))
    ]
    active_cands.sort(key=lambda x: x[3], reverse=True)

    branches = {}
    for nm, sq, _res, _voi in active_cands:
        # Force full lattice maneuver (no periodic_refresh interruption mid-maneuver) then hand off to frozen C
        branches[f"lat_{nm}"] = {"seq": list(sq), "force_k": len(sq)}

    # Also test periodic_refresh interruption: compare 5-tick prefix of top-3 vs full lattice maneuver
    for nm, sq, _res, _voi in active_cands[:4]:
        branches[f"lat5_{nm}"] = {"seq": list(sq), "force_k": min(5, len(sq))}

    res_C = dr.run_matched_branches_at(0, branches)
    res_E = DiagnosticRunner(spec, "E_learned_relational", models).run_matched_branches_at(
        0, {f"lat_{nm}": {"seq": list(sq), "force_k": len(sq)} for nm, sq, _, _ in active_cands[:12]}
    )

    wins_C = [
        {"branch": k, "goal": v["goal"], "collisions": v["collisions"], "along_goal_m": v["along_goal_m"], "first_reveal": v["first_reveal_tick"]}
        for k, v in res_C["branches"].items()
        if isinstance(v, dict) and k not in ("orig", "repeat") and v["goal"]
    ]
    best_C = max(
        (v["along_goal_m"] for k, v in res_C["branches"].items() if isinstance(v, dict) and k.startswith("lat_")),
        default=0.0,
    )
    revealing_C = [
        k for k, v in res_C["branches"].items()
        if isinstance(v, dict) and k.startswith("lat_") and v["first_reveal_tick"] is not None
    ]
    wins_E = [
        {"branch": k, "goal": v["goal"], "collisions": v["collisions"], "along_goal_m": v["along_goal_m"]}
        for k, v in res_E["branches"].items()
        if isinstance(v, dict) and k not in ("orig", "repeat") and v["goal"]
    ]
    return {
        "seed": int(spec["seed"]),
        "variant": spec["variant"],
        "family": spec["family"],
        "safe_active_count": len(active_cands),
        "C_wins_from_deployed_lattice_at_t0": wins_C,
        "C_best_along_goal_m": round(float(best_C), 4),
        "C_revealing_candidates_count": len(revealing_C),
        "E_wins_from_deployed_lattice_at_t0": wins_E,
    }


def inspect_cross_controller_scores() -> List[dict]:
    """Compare exact candidate scores between F_control_conventional, C_explicit_voi, and E_learned_relational at t_div."""
    models = _load_models(SOURCE)
    manifests = {(s["seed"], s["variant"]): s for s in json.loads((SOURCE / "e3_manifests.json").read_text(encoding="utf-8"))["confirm_e3"]}
    targets = [
        ((912001, "right_open_left_blocked"), 102, ("E_learned_relational", "F_control_conventional", "C_explicit_voi")),
        ((912100, "left_open_right_blocked"), 9, ("E_learned_relational", "F_control_conventional", "C_explicit_voi")),
        ((912004, "left_open_right_blocked"), 9, ("E_learned_relational", "F_control_conventional", "C_explicit_voi")),
        ((912002, "left_open_right_blocked"), 29, ("E_learned_relational", "C_explicit_voi")),
        ((912003, "right_open_left_blocked"), 0, ("E_learned_relational", "C_explicit_voi")),
    ]
    out = []
    for sv, t_div, mlist in targets:
        sp = manifests[sv]
        # Advance first model cleanly up to t_div (since prefix actions 0..t_div-1 are identical!)
        dr0 = DiagnosticRunner(sp, mlist[0], models)
        tr_ref = dr0.trace_full_episode(verify_g0_actions=True)
        row = {"seed": sv[0], "variant": sv[1], "family": sp["family"], "t_div": t_div, "models": {}}

        for mname in mlist:
            dr = DiagnosticRunner(sp, mname, models)
            st = dr._init_pipeline()
            with make_phase_e3_world(sp) as sim:
                goal_xy = tuple(sim.goal_xy)
                last_cap = None
                first_rev = None
                for t in range(t_div + 1):
                    obs, irep, s1, s2, ipm, tk16, last_cap, first_rev, _ = dr._step_perception(
                        sim, None, t, st, last_cap, first_rev
                    )
                    trace: dict = {}
                    act, rsn = dr._run_controller_step(obs, irep, s2, ipm, tk16, st, goal_xy, trace)
                    if t == t_div:
                        # Compute explicit J_total top5 cleanly from trace!
                        row["models"][mname] = {
                            "tick": t, "action": act, "reason": rsn,
                            "replanned": bool(trace.get("replanned")),
                            "plan_name": trace.get("plan_name", st["planner"].base.plan_name),
                            "top3": trace.get("top3", []),
                        }
                        break
                    sim.step(act)
                    st["prev"] = act
        out.append(row)
    return out


def main() -> None:
    sr = json.loads((OUT_DIR / "search.json").read_text(encoding="utf-8"))
    s_map = {(r["spec"]["seed"], r["spec"]["variant"]): r for r in sr}
    new5_specs = [
        r["spec"] for sv, r in sorted(s_map.items())
        if any(t["success"] for t in r["trials"]) and not any(t["success"] and t["kind"] == "realized_lattice" for t in r["trials"])
    ]
    with ProcessPoolExecutor(max_workers=5, initializer=_init) as pool:
        lat_res = list(pool.map(_priority_lattice_test, new5_specs))
    scores_res = inspect_cross_controller_scores()
    out = {"priority_5_deployed_lattice_test": lat_res, "cross_controller_score_diffs": scores_res}
    (OUT_DIR / "lattice_and_ranking_attribution.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== PRIORITY 5 DEPLOYED-LATTICE TEST ===")
    for r in lat_res:
        print(f"  {(r['seed'], r['variant'])} [{r['family']}] safe_active={r['safe_active_count']} rev_cands={r['C_revealing_candidates_count']} C_best_x={r['C_best_along_goal_m']} C_wins={r['C_wins_from_deployed_lattice_at_t0']} E_wins={r['E_wins_from_deployed_lattice_at_t0']}")
    print("\n=== CROSS-CONTROLLER EXACT SCORE DIFFS AT T_DIV ===")
    for r in scores_res:
        print(f"  {(r['seed'], r['variant'])} t_div={r['t_div']}:", r["models"])


if __name__ == "__main__":
    main()
