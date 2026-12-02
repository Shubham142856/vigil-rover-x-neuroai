"""E.4-G1 Operational Serial Timing (1-Worker, 50 ms Budget), Visual Replays & Reproducibility CLI.

Strictly separates operational timing (1 worker, uncontended serial execution with
real 50.0 ms per-step deadline) from multi-worker behavioral panels. Also provides
single-command reproduction `--reproduce <seed> <variant> <model> <t_star> <branch>`
for every diagnosed mechanism in E4_G1_PLANNING_DIAGNOSIS_REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from e4_g1_counterfactuals import DiagnosticRunner
from p712_phase_e3_eval import _load_models
from p712_phase_e3_worlds import make_phase_e3_world

SOURCE = ROOT / "runs" / "p712-phase-e3"
OUT_DIR = ROOT / "runs" / "e4-g1"


def run_single_worker_50ms_timing(models: dict, specs: List[dict], controller_names: tuple = ("C_explicit_voi", "E_learned_relational", "A_frozen_e2")) -> dict:
    """Measure uncontended 1-worker timing with real 50 ms budget across all 30 confirm_e3 episodes."""
    results = {}
    for mname in controller_names:
        ep_rows = []
        for sp in specs:
            dr = DiagnosticRunner(sp, mname, models)
            st = dr._init_pipeline()
            # Warm up compiled SciPy EDT and NumPy/encoder paths cleanly before timing episode ticks
            _ = models["ens_d"].encode_once(st["buf"])
            st["occ"].evaluate_batch([("hold_brake", ("brake",) * 4)], now=0.0)

            lat_ms: List[float] = []
            fb_ticks = 0
            acts: List[str] = []
            last_obs_cap = None
            first_rev = None

            with ExitStack() as stack:
                sim = stack.enter_context(make_phase_e3_world(sp))
                goal_xy = tuple(sim.goal_xy)
                for t in range(int(sp.get("horizon", 200))):
                    t0 = perf_counter()
                    obs, irep, s1, s2, ipm, tk16, last_obs_cap, first_rev, _ = dr._step_perception(
                        sim, None, t, st, last_obs_cap, first_rev
                    )
                    trace: dict = {}
                    # Pass real 50.0 ms step deadline explicitly
                    occ = st["occ"]
                    if mname == "A_frozen_e2":
                        def _ms_e2(evaluated):
                            embs = models["ens_d"].encode_once(st["buf"])
                            st["emb_cache"]["mean"] = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                            mv = dr._encode_seqs(st["seq_cache"], [tuple(sq) for _n, sq, _r in evaluated])
                            dec = models["ens_d"].decode_batch(embs, mv)
                            return {nm: {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])} for i, (nm, _s, _r) in enumerate(evaluated)}

                        act, rsn = st["planner"].step(
                            obs, occ, s2, irep, st["vo"], prev_action=st["prev"], ipm_out=ipm,
                            maneuver_scorer=_ms_e2, emb_provider=lambda: st["emb_cache"]["mean"],
                            seq_encoder=lambda sqs: dr._encode_seqs(st["seq_cache"], sqs),
                            deadline_ms=50.0, trace_out=trace,
                        )
                    else:
                        learned_eval = None
                        if mname == "E_learned_relational":
                            from p712_phase_e3_relational import extract_candidate_features, extract_relational_state
                            rmod = models["E_learned_relational"]
                            def _eval_rel(evaluated, o_m, r_m, v_m):
                                s_v = extract_relational_state(obs, o_m, r_m, st["vo"], ipm, tk16, irep)
                                c_m = extract_candidate_features(evaluated, o_m, r_m, v_m)
                                z_s = rmod.encode_state(s_v)
                                pr = rmod.predict_candidates(z_s, c_m)
                                return {nm: {"p_risk": float(pr["p_risk"][i]), "pred_prog": float(pr["pred_prog"][i]),
                                             "pred_gain": float(pr["pred_gain"][i]), "pred_util": float(pr["pred_util"][i])}
                                        for i, (nm, _s, _r) in enumerate(evaluated)}
                            learned_eval = _eval_rel
                        act, rsn = st["planner"].step(
                            obs, occ, s2, irep, st["vo"], goal_xy, prev_action=st["prev"], ipm_out=ipm,
                            learned_evaluator=learned_eval, deadline_ms=50.0, trace_out=trace,
                        )
                    dt_ms = (perf_counter() - t0) * 1000.0
                    lat_ms.append(dt_ms)
                    if "deadline_fallback" in rsn:
                        fb_ticks += 1
                    acts.append(act)
                    sim.step(act)
                    st["prev"] = act
                    if sim.evaluator()["goal_reached"]:
                        break
                ev = sim.evaluator()

            ep_rows.append({
                "seed": int(sp["seed"]),
                "variant": sp["variant"],
                "family": sp["family"],
                "ticks": len(acts),
                "goal": bool(ev["goal_reached"]),
                "collisions": int(ev["body_contact_events"]),
                "p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
                "mean_ms": round(float(np.mean(lat_ms)), 3),
                "max_ms": round(float(np.max(lat_ms)), 3),
                "missed_50ms": int(sum(1 for x in lat_ms if x > 50.0)),
                "deadline_fallback_ticks": fb_ticks,
            })

        tot_ticks = sum(r["ticks"] for r in ep_rows)
        results[mname] = {
            "episodes": len(ep_rows),
            "total_ticks": tot_ticks,
            "goals": sum(1 for r in ep_rows if r["goal"]),
            "collisions": sum(r["collisions"] for r in ep_rows),
            "worst_episode_p95_ms": max(r["p95_ms"] for r in ep_rows),
            "max_tick_ms": max(r["max_ms"] for r in ep_rows),
            "missed_50ms_total": sum(r["missed_50ms"] for r in ep_rows),
            "deadline_fallback_ticks_total": sum(r["deadline_fallback_ticks"] for r in ep_rows),
            "per_episode": ep_rows,
        }
    return results


def save_representative_replays(models: dict, specs: List[dict]) -> List[dict]:
    """Save synchronized PyBullet RGB frames and per-tick trajectories for representative E.4-G1 cases."""
    rep_dir = OUT_DIR / "replays"
    rep_dir.mkdir(parents=True, exist_ok=True)
    specs_map = {(int(s["seed"]), s["variant"]): s for s in specs}
    cases = [
        ((912104, "left_open_right_blocked"), "C_explicit_voi", 0, ["left"] * 10 + ["forward"] * 30, 40, "priority_912104_C_spin_vs_prefix"),
        ((912001, "right_open_left_blocked"), "E_learned_relational", 102, None, 1, "cross_ctrl_912001_E_vs_F_conv"),
        ((912104, "right_open_left_blocked"), "C_explicit_voi", 0, None, 28, "cross_ctrl_912104_C_vs_A_frozen"),
    ]
    saved = []
    for sv, fail_m, t_star, alt_seq, force_k, tag in cases:
        sp = specs_map[sv]
        dr = DiagnosticRunner(sp, fail_m, models)
        if alt_seq is None:
            win_m = "F_control_conventional" if "F_conv" in tag else "A_frozen_e2"
            tr_w = DiagnosticRunner(sp, win_m, models).trace_full_episode(verify_g0_actions=True)
            alt_seq = tr_w["actions"][t_star:]
        mb = dr.run_matched_branches_at(t_star, {"counterfactual_handoff": {"seq": alt_seq, "force_k": force_k}}, record_frames=True)
        for arm in ("orig", "counterfactual_handoff"):
            b = mb["branches"][arm]
            frames = b.pop("frames")
            b.pop("native_hashes", None)
            b.pop("captures", None)
            np.savez_compressed(rep_dir / f"{tag}_{arm}_frames.npz", rgb=frames)
            (rep_dir / f"{tag}_{arm}_trace.json").write_text(json.dumps(b, indent=2), encoding="utf-8")
            saved.append({"tag": f"{tag}_{arm}", "seed": sv[0], "variant": sv[1], "model": fail_m, "goal": b["goal"], "collisions": b["collisions"], "ticks": b["ticks_used"]})
    return saved


def reproduce_case(seed: int, variant: str, model: str, t_star: int, force_seq_kind: str, force_k: int) -> None:
    """Single-command reproducibility CLI printing original failure vs matched counterfactual."""
    manifests = {(s["seed"], s["variant"]): s for s in json.loads((SOURCE / "e3_manifests.json").read_text(encoding="utf-8"))["confirm_e3"]}
    spec = manifests[(seed, variant)]
    models = _load_models(SOURCE)
    dr = DiagnosticRunner(spec, model, models)

    if force_seq_kind in ("expanded", "grid_astar"):
        sr = {(r["spec"]["seed"], r["spec"]["variant"]): r for r in json.loads((OUT_DIR / "search.json").read_text(encoding="utf-8"))}
        tr = next(t for t in sr[(seed, variant)]["trials"] if t["success"] and t["kind"] == force_seq_kind)
        seq = tr["actions"]
    elif force_seq_kind.startswith("ctrl:"):
        win_m = force_seq_kind.split(":", 1)[1]
        tr_w = DiagnosticRunner(spec, win_m, models).trace_full_episode(verify_g0_actions=True)
        seq = tr_w["actions"][t_star:]
    else:
        raise ValueError(f"Unknown force_seq_kind={force_seq_kind}")

    k_val = None if force_k <= 0 else force_k
    res = dr.run_matched_branches_at(t_star, {"counterfactual": {"seq": seq, "force_k": k_val}})
    orig = res["branches"]["orig"]
    rep = res["branches"]["repeat"]
    cf = res["branches"]["counterfactual"]
    out = {
        "seed": seed, "variant": variant, "model": model, "t_star": t_star, "force_seq_kind": force_seq_kind, "force_k": k_val,
        "repeat_exact_parity": res["branches"]["repeat_exact_parity"],
        "orig": {"goal": orig["goal"], "collisions": orig["collisions"], "along_goal_m": orig["along_goal_m"], "ticks": orig["ticks_used"]},
        "repeat": {"goal": rep["goal"], "collisions": rep["collisions"], "along_goal_m": rep["along_goal_m"], "ticks": rep["ticks_used"]},
        "counterfactual": {"goal": cf["goal"], "collisions": cf["collisions"], "along_goal_m": cf["along_goal_m"], "ticks": cf["ticks_used"], "first_div": cf["first_divergence_vs_orig"]},
    }
    print(json.dumps(out, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reproduce", nargs=6, metavar=("SEED", "VARIANT", "MODEL", "T_STAR", "SEQ_KIND", "FORCE_K"))
    p.add_argument("--replays-only", action="store_true")
    args = p.parse_args()
    if args.reproduce:
        sd, var, mod, ts, sk, fk = args.reproduce
        reproduce_case(int(sd), var, mod, int(ts), sk, int(fk))
        return

    models = _load_models(SOURCE)
    specs = json.loads((SOURCE / "e3_manifests.json").read_text(encoding="utf-8"))["confirm_e3"]
    if not args.replays_only:
        timing = run_single_worker_50ms_timing(models, specs)
        (OUT_DIR / "timing_50ms_serial.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_episode"} for k, v in timing.items()}, indent=2))
    replays = save_representative_replays(models, specs)
    (OUT_DIR / "replays_manifest.json").write_text(json.dumps(replays, indent=2), encoding="utf-8")
    print("Saved replays:", json.dumps(replays, indent=2))


if __name__ == "__main__":
    main()
