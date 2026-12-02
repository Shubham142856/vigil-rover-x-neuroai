"""Phase E.3 Task 1: Neural Causal Pathway Investigation on Seed 897102.

Reproduces the frozen Phase E.2 controller (`E1_Context_Gated_Learned` and comparison
with `E1_Context_Gated_VOI`) on seed 897102 (`left_open_right_blocked`, `gate_x=1.16`),
logs synchronized internal activations across ticks 12..19, identifies the earliest
divergence per subsystem, and runs controlled activation/state substitutions between
`actual` and `withheld` (plus `sham` transplant localization) to establish which neural
and memory pathways carry the tick-12 visual signal to the tick-19 decision divergence.
"""
from __future__ import annotations

import json
import sys
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

from motion_lattice_planner import LatticePlannerConfig, MotionLatticePlanner
from p712_phase_c_collect import encode_maneuver_batch
from p712_phase_d_belief import (
    DualPathwayT4T5Vision,
    FactorizedSpatialBelief,
    ObservationIntegrityMonitor,
    ProbabilisticDynamicTracker,
    SectorBelief,
    SensorLocalOccupancyMap,
    estimate_ground_contact_clearance,
    extract_features_v3,
)
from p712_phase_e1_arbitrator import ContextGatedActivePlanner
from p712_phase_e1_worlds import make_discriminative_gate_world
from p712_phase_e2 import Experiment, obs_digest
import p712_phase_e1_eval as eval1


def _init_e2_models():
    """Load frozen Phase D maneuver ensemble and Phase E recoverability head."""
    wd = str(ROOT / "runs" / "p712-phase-d" / "weights_cond_D.npz")
    we = str(ROOT / "runs" / "p712-phase-e" / "weights_phase_e_rec.npz")
    eval1._init_worker(wd, we)
    return eval1._WORKER["ens"], eval1._WORKER["rec"]


def _diff_occ_cells(occ_a: np.ndarray, occ_b: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> List[dict]:
    """Return compact coordinate summaries where occupancy log-odds differ."""
    diff = np.abs(occ_a - occ_b)
    mask = diff > 1e-6
    if not np.any(mask):
        return []
    ix, iy = np.nonzero(mask)
    rows = []
    for i, j in zip(ix, iy):
        rows.append({
            "x": round(float(gx[i, j]), 3),
            "y": round(float(gy[i, j]), 3),
            "a": round(float(occ_a[i, j]), 4),
            "b": round(float(occ_b[i, j]), 4),
            "abs_diff": round(float(diff[i, j]), 4),
        })
    rows.sort(key=lambda r: r["abs_diff"], reverse=True)
    return rows


def run_trace_and_interventions(seed: int = 897102, variant: str = "left_open_right_blocked", gate_x: float = 1.16) -> dict:
    """Capture per-tick internal states on seed 897102 and run activation substitutions."""
    ens, rec_pred = _init_e2_models()

    with ExitStack() as stack:
        sim, neutral = [stack.enter_context(make_discriminative_gate_world(variant, seed, gate_x=gate_x)) for _ in range(2)]
        pb.removeBody(neutral.solids.pop(), physicsClientId=neutral.client)
        exp = Experiment(sim, neutral, "learned", recording=True)
        stack.callback(exp.close)

        def _make_runtime():
            base = MotionLatticePlanner(LatticePlannerConfig(mode="bio_maneuver_c", bio_symmetric_excess_risk=True))
            ctx = ContextGatedActivePlanner(
                base, use_expanded_lattice=True, use_causal_scoring=True,
                use_learned_head=True, context_gated=True, rec_predictor=rec_pred,
            )
            vis = DualPathwayT4T5Vision()
            sb1 = SectorBelief(max_age_s=0.6)
            sb2 = FactorizedSpatialBelief(max_age_s=0.6)
            mon = ObservationIntegrityMonitor()
            occ = SensorLocalOccupancyMap()
            tracker = ProbabilisticDynamicTracker()
            buf = np.zeros((24, 53), dtype=np.float32)
            prev = "brake"
            last_cap = None
            vo = {
                "raw_lplc2": 0.0, "residual_lplc2": 0.0, "residual_lc4": 0.0,
                "lateral_imbalance": 0.0, "spatial_bio_13": np.zeros(13, dtype=np.float32),
            }
            lstate = None
            seq_vec_cache: Dict[Tuple[str, ...], np.ndarray] = {}
            return [base, ctx, vis, sb1, sb2, mon, occ, tracker, buf, prev, last_cap, vo, lstate, seq_vec_cache]

        def _encode_seqs(cache, seqs_list):
            miss = [sq for sq in seqs_list if sq not in cache]
            if miss:
                for sq, vec in zip(miss, encode_maneuver_batch(miss).astype(np.float32)):
                    cache[sq] = vec
            return np.stack([cache[sq] for sq in seqs_list], axis=0)

        def _run_arm(
            arm: str,
            horizon: int = 200,
            stop_after: Optional[int] = None,
            ref_states: Optional[Dict[int, dict]] = None,
            intervention: Optional[str] = None,
        ) -> Tuple[dict, Dict[int, dict], dict]:
            exp.arm = arm
            if exp.checkpoint is not None:
                start_tick, state = exp.restore()
                (base, ctx, vis, sb1, sb2, mon, occ, tracker, buf, prev, last_cap, vo, lstate, seq_vec_cache) = state
            else:
                start_tick = 0
                (base, ctx, vis, sb1, sb2, mon, occ, tracker, buf, prev, last_cap, vo, lstate, seq_vec_cache) = _make_runtime()

            ticks_data: Dict[int, dict] = {}
            acts: List[str] = []
            max_tick = horizon if stop_after is None else min(horizon, stop_after + 1)

            for t in range(start_tick, max_tick):
                obs = sim.observe()
                if exp.prepare(t, obs):
                    exp.save(t, (base, ctx, vis, sb1, sb2, mon, occ, tracker, buf, prev, last_cap, vo, lstate, seq_vec_cache))
                    # Record exact reveal mask pixel coordinates and sham destination coordinates
                raw_rgb = obs["rgb"].copy()
                obs = exp.deliver(t, obs)

                irep = mon.step(obs, imu_enabled=True)
                cap = obs.get("capture_s")
                if irep.camera_healthy and cap is not None and cap != last_cap:
                    vo = vis.step(obs["rgb"], dt=0.10, gyro_z_rad_s=irep.imu_gyro_z, gyro_y_rad_s=irep.imu_gyro_y)
                    last_cap = cap
                s1 = sb1.update(obs)
                s2 = sb2.update(
                    obs, delta_yaw_rad=irep.delta_yaw_rad,
                    heading_unc_delta_rad=irep.heading_uncertainty_delta_rad,
                    res_motion_cols=vo.get("col_flow"), action_cmd=prev,
                )
                occ.update(obs, prev, s2, irep, compute_metrics=False)
                ipm = estimate_ground_contact_clearance(obs["rgb"], pitch_rad=occ.pitch_rad) if irep.camera_healthy else {
                    "obstacle_detected": False, "ipm_reliable": False, "estimated_clearance_m": 4.0,
                }
                f24, lstate = extract_features_v3(obs, s1, s2, vo, ipm, lstate, 0.05)
                tk16 = tracker.step(obs, occ, irep, 0.05)

                # --- Causal State Interventions (pre-encoding / pre-planning at ticks 12..19) ---
                ref = ref_states.get(t) if (ref_states is not None and 12 <= t <= 19) else None
                if ref is not None and intervention is not None:
                    if intervention in ("swap_occ", "swap_occ_and_emb"):
                        occ.log_odds = ref["occ_log_odds"].copy()
                        occ.last_obs_s = ref["occ_last_obs_s"].copy()
                    if intervention in ("swap_occ_replan15_only",) and t <= 15:
                        occ.log_odds = ref["occ_log_odds"].copy()
                        occ.last_obs_s = ref["occ_last_obs_s"].copy()
                    if intervention == "swap_bio13_f24_buf":
                        vo = deepcopy(ref["vo"])
                        f24 = ref["f24"].copy()
                        tk16 = ref["tk16"].copy()

                buf = np.roll(buf, shift=-1, axis=0)
                buf[-1] = np.concatenate([
                    np.asarray(f24, dtype=np.float32),
                    np.asarray(vo.get("spatial_bio_13", np.zeros(13)), dtype=np.float32),
                    np.asarray(tk16, dtype=np.float32),
                ])
                if ref is not None and intervention == "swap_bio13_f24_buf":
                    buf = ref["buf"].copy()

                embs = ens.encode_once(buf)
                if ref is not None and intervention in ("swap_emb340_only", "swap_occ_and_emb"):
                    embs = [e.copy() for e in ref["embs"]]

                emb_mean = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)

                # Inspect what maneuver_scorer and rec_predictor produce on actual evaluated lattice
                man_eval_log: Dict[str, dict] = {}
                rec_eval_log: Dict[str, dict] = {}

                def _ms(evaluated):
                    m_vecs = _encode_seqs(seq_vec_cache, [tuple(sq) for _nm, sq, _r in evaluated])
                    dec = ens.decode_batch(embs, m_vecs)
                    preds = {}
                    for i, (nm, _sq, _r) in enumerate(evaluated):
                        preds[nm] = {"r24": float(dec["r24_mean"][i]), "prog": float(dec["prog_mean"][i])}
                    # Allow isolating maneuver decoder outputs independently of recoverability head
                    if ref is not None and intervention == "swap_man_preds_only":
                        for nm in list(preds.keys()):
                            if nm in ref["man_preds"]:
                                preds[nm] = deepcopy(ref["man_preds"][nm])
                    man_eval_log.update(preds)
                    return preds

                trace: dict = {}
                # Wrap rec_predictor if isolating recoverability head output ONLY
                orig_pred_fn = rec_pred.predict_batch
                if ref is not None and intervention == "swap_rec_head_only" and ref["rec_pred_map"]:
                    def _swapped_rec(feats, _ref_map=ref["rec_pred_map"]):
                        p_r, du_r = orig_pred_fn(feats)
                        # Cannot index by name directly inside predict_batch unless matching current order;
                        # keep original lengths if called on ev_all:
                        if len(p_r) == len(_ref_map["names"]):
                            return np.array(_ref_map["p_rec"], dtype=np.float32), np.array(_ref_map["du_pred"], dtype=np.float32)
                        return p_r, du_r
                    rec_pred.predict_batch = _swapped_rec

                try:
                    act, reason = ctx.step(
                        obs, occ, s2, irep, vo, prev_action=prev, ipm_out=ipm,
                        maneuver_scorer=_ms,
                        emb_provider=lambda: emb_mean,
                        seq_encoder=lambda seqs_l: _encode_seqs(seq_vec_cache, seqs_l),
                        deadline_ms=float("inf"),
                        trace_out=trace,
                    )
                finally:
                    rec_pred.predict_batch = orig_pred_fn

                rec_trace = trace.get("recovery", [])
                for item in rec_trace:
                    # item: (nm, ok, j_v, s_rsn, man_d, cau_d)
                    rec_eval_log[item[0]] = item[5] if isinstance(item[5], dict) else {}

                if 11 <= t <= 22:
                    ticks_data[t] = {
                        "tick": t,
                        "pose": sim.pose(),
                        "occ_pose": [float(v) for v in occ.pose],
                        "raw_rgb": raw_rgb,
                        "delivered_rgb": obs["rgb"].copy(),
                        "mask": exp.mask.copy(),
                        "vo": deepcopy(vo),
                        "f24": np.asarray(f24, dtype=np.float32).copy(),
                        "tk16": np.asarray(tk16, dtype=np.float32).copy(),
                        "buf": buf.copy(),
                        "embs": [e.copy() for e in embs],
                        "emb_mean": emb_mean.copy(),
                        "s2": deepcopy(s2),
                        "occ_heading_unc_rad": float(occ.heading_unc_rad),
                        "occ_log_odds": occ.log_odds.copy(),
                        "occ_last_obs_s": occ.last_obs_s.copy(),
                        "man_preds": deepcopy(man_eval_log),
                        "rec_pred_map": {
                            "names": [it[0] for it in rec_trace],
                            "p_rec": [float((it[5] or {}).get("p_rec", 0.0)) for it in rec_trace],
                            "du_pred": [float((it[5] or {}).get("du_pred", 0.0)) for it in rec_trace],
                        },
                        "trace_recovery": [
                            (it[0], bool(it[1]), float(it[2]), it[3],
                             {k: round(float(v), 4) for k, v in it[4].items()} if isinstance(it[4], dict) else {},
                             {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating, bool)) else v) for k, v in it[5].items()} if isinstance(it[5], dict) else {})
                            for it in rec_trace
                        ],
                        "trace_ordinary": [
                            (it[0], bool(it[1]), float(it[2]), it[3],
                             {k: round(float(v), 4) for k, v in it[4].items()} if isinstance(it[4], dict) else {})
                            for it in trace.get("ordinary", [])
                        ],
                        "last_gate": deepcopy(ctx.last_gate.__dict__) if ctx.last_gate else None,
                        "plan": list(base.plan),
                        "plan_name": base.plan_name,
                        "act": act,
                        "reason": reason,
                    }

                acts.append(act)
                sim.step(act)
                prev = act

            ev = sim.evaluator()
            pos, _ = sim.pose()
            outcome = {
                "x_m": round(float(ev["x_m"]), 4),
                "y_m": round(float(ev["y_m"]), 4),
                "body_collisions": int(ev.get("body_contact_events", ev.get("body_collisions", 0))),
                "goal": bool(float(ev["x_m"]) >= 1.12 and int(ev.get("body_contact_events", ev.get("body_collisions", 0))) == 0),
                "act_t15": ticks_data[15]["act"] if 15 in ticks_data else None,
                "reason_t15": ticks_data[15]["reason"] if 15 in ticks_data else None,
                "act_t19": ticks_data[19]["act"] if 19 in ticks_data else None,
                "reason_t19": ticks_data[19]["reason"] if 19 in ticks_data else None,
                "first_diff_vs_actual": None,
            }
            return outcome, ticks_data, {i: a for i, a in enumerate(acts)}

        # 1. Run primary branches
        out_actual, td_actual, acts_actual = _run_arm("actual", horizon=200)
        out_withheld, td_withheld, acts_withheld = _run_arm("withheld", horizon=200)
        out_sham, td_sham, acts_sham = _run_arm("sham", horizon=200)
        out_delayed, td_delayed, acts_delayed = _run_arm("delayed", horizon=200)

        # 2. Quantify tick-by-tick divergence (actual vs withheld, actual vs sham)
        gx, gy = SensorLocalOccupancyMap().grid_x, SensorLocalOccupancyMap().grid_y
        per_tick_diffs = []
        for t in range(12, 22):
            ta = td_actual[t]
            tw = td_withheld[t]
            ts = td_sham[t]
            aw_cells = _diff_occ_cells(ta["occ_log_odds"], tw["occ_log_odds"], gx, gy)
            as_cells = _diff_occ_cells(ta["occ_log_odds"], ts["occ_log_odds"], gx, gy)

            rgb_aw = float(np.max(np.abs(ta["delivered_rgb"].astype(np.int32) - tw["delivered_rgb"].astype(np.int32))))
            rgb_as = float(np.max(np.abs(ta["delivered_rgb"].astype(np.int32) - ts["delivered_rgb"].astype(np.int32))))
            bio_aw = float(np.linalg.norm(np.asarray(ta["vo"]["spatial_bio_13"]) - np.asarray(tw["vo"]["spatial_bio_13"])))
            bio_as = float(np.linalg.norm(np.asarray(ta["vo"]["spatial_bio_13"]) - np.asarray(ts["vo"]["spatial_bio_13"])))
            f24_aw = float(np.linalg.norm(ta["f24"] - tw["f24"]))
            f24_as = float(np.linalg.norm(ta["f24"] - ts["f24"]))
            tk16_aw = float(np.linalg.norm(ta["tk16"] - tw["tk16"]))
            tk16_as = float(np.linalg.norm(ta["tk16"] - ts["tk16"]))
            emb_aw = [round(float(np.linalg.norm(ea - ew)), 5) for ea, ew in zip(ta["embs"], tw["embs"])]
            emb_as = [round(float(np.linalg.norm(ea - es)), 5) for ea, es in zip(ta["embs"], ts["embs"])]
            occ_aw = float(np.linalg.norm(ta["occ_log_odds"] - tw["occ_log_odds"]))
            occ_as = float(np.linalg.norm(ta["occ_log_odds"] - ts["occ_log_odds"]))

            entry = {
                "tick": t,
                "actual_act": ta["act"],
                "actual_reason": ta["reason"],
                "withheld_act": tw["act"],
                "withheld_reason": tw["reason"],
                "sham_act": ts["act"],
                "rgb_linf_aw": rgb_aw,
                "rgb_linf_as": rgb_as,
                "bio13_l2_aw": round(bio_aw, 5),
                "bio13_l2_as": round(bio_as, 5),
                "f24_l2_aw": round(f24_aw, 5),
                "f24_l2_as": round(f24_as, 5),
                "tk16_l2_aw": round(tk16_aw, 5),
                "tk16_l2_as": round(tk16_as, 5),
                "emb340_l2_aw": emb_aw,
                "emb340_l2_as": emb_as,
                "occ_l2_aw": round(occ_aw, 5),
                "occ_l2_as": round(occ_as, 5),
                "occ_diff_cells_aw": aw_cells[:12],
                "occ_diff_count_aw": len(aw_cells),
                "occ_diff_count_as": len(as_cells),
                "heading_unc_aw": [round(ta["occ_heading_unc_rad"], 5), round(tw["occ_heading_unc_rad"], 5)],
                "s2_heading_conf_aw": [round(float(ta["s2"].get("heading_uncertainty_rad", 0.0)), 5), round(float(tw["s2"].get("heading_uncertainty_rad", 0.0)), 5)],
                "gate_actual": ta["last_gate"],
                "gate_withheld": tw["last_gate"],
            }
            if t in (15, 19):
                ord_a = sorted([x for x in ta["trace_ordinary"] if x[1]], key=lambda x: x[2], reverse=True)[:4]
                ord_w = sorted([x for x in tw["trace_ordinary"] if x[1]], key=lambda x: x[2], reverse=True)[:4]
                rec_a = sorted([x for x in ta["trace_recovery"] if x[1]], key=lambda x: x[2], reverse=True)[:5]
                rec_w = sorted([x for x in tw["trace_recovery"] if x[1]], key=lambda x: x[2], reverse=True)[:5]
                entry["replan_detail"] = {
                    "ordinary_top4_actual": ord_a,
                    "ordinary_top4_withheld": ord_w,
                    "recovery_top5_actual": rec_a,
                    "recovery_top5_withheld": rec_w,
                }
            per_tick_diffs.append(entry)

        # 3. Inspect exact pixels of tick-12 gate mask vs sham transplant region
        t12_a, t12_s = td_actual[12], td_sham[12]
        mask12 = t12_a["mask"]
        my, mx = np.nonzero(mask12)
        sy, sx = np.nonzero(np.any(t12_s["delivered_rgb"] != t12_a["delivered_rgb"], axis=-1))
        sham_geometry = {
            "mask_pixel_count": int(mask12.sum()),
            "mask_y_range": [int(my.min()), int(my.max())],
            "mask_x_range": [int(mx.min()), int(mx.max())],
            "sham_changed_pixels": int(len(sy)),
            "sham_y_range": [int(sy.min()), int(sy.max())] if len(sy) else [],
            "sham_x_range": [int(sx.min()), int(sx.max())] if len(sx) else [],
            "sham_y_below_ground_horizon": bool(int(sy.max()) < 48) if len(sy) else None,
        }

        # 4. Controlled Activation & State Substitution Interventions
        # Sufficiency tests inject actual subsystems into withheld; Necessity tests inject withheld into actual.
        interventions_spec = [
            # Sufficiency into withheld
            ("withheld", td_actual, "swap_occ", "SUFF: withheld + actual occ_map (ticks 12..19)"),
            ("withheld", td_actual, "swap_occ_replan15_only", "SUFF: withheld + actual occ_map ONLY ticks 12..15"),
            ("withheld", td_actual, "swap_bio13_f24_buf", "SUFF: withheld + actual visual/f24/buf (real embeddings, withheld occ)"),
            ("withheld", td_actual, "swap_emb340_only", "SUFF: withheld + actual 340d bio embeddings ONLY"),
            ("withheld", td_actual, "swap_man_preds_only", "SUFF: withheld + actual maneuver decoder (r24/prog) ONLY"),
            ("withheld", td_actual, "swap_rec_head_only", "SUFF: withheld + actual rec head (p_rec, du) ONLY"),
            ("withheld", td_actual, "swap_occ_and_emb", "SUFF: withheld + actual occ_map + actual 340d embeddings"),
            # Necessity into actual
            ("actual", td_withheld, "swap_occ", "NEC: actual - occ_map replaced by withheld (ticks 12..19)"),
            ("actual", td_withheld, "swap_bio13_f24_buf", "NEC: actual - visual/f24/buf replaced by withheld (keeps actual occ)"),
            ("actual", td_withheld, "swap_emb340_only", "NEC: actual - 340d bio embeddings replaced by withheld (keeps actual occ)"),
            ("actual", td_withheld, "swap_man_preds_only", "NEC: actual - maneuver decoder replaced by withheld (keeps actual occ)"),
            ("actual", td_withheld, "swap_rec_head_only", "NEC: actual - rec head replaced by withheld (keeps actual occ)"),
        ]

        intervention_results = []
        for base_arm, ref_td, mode_name, desc in interventions_spec:
            out_i, td_i, acts_i = _run_arm(base_arm, horizon=200, ref_states=ref_td, intervention=mode_name)
            first_div = next(
                (t for t in range(12, 23) if t in td_i and td_i[t]["act"] != td_actual[t]["act"]),
                None,
            )
            intervention_results.append({
                "base_arm": base_arm,
                "intervention": mode_name,
                "description": desc,
                "first_act_diff_vs_actual_12_22": first_div,
                "act_t15": out_i["act_t15"],
                "reason_t15": out_i["reason_t15"],
                "act_t19": out_i["act_t19"],
                "reason_t19": out_i["reason_t19"],
                "matches_actual_t19": out_i["reason_t19"] == td_actual[19]["reason"],
                "goal": out_i["goal"],
                "collisions": out_i["body_collisions"],
                "x_m": out_i["x_m"],
                "y_m": out_i["y_m"],
            })

    return {
        "seed": seed,
        "variant": variant,
        "gate_x": gate_x,
        "first_reveal_tick": exp.first,
        "branches": {
            "actual": out_actual,
            "withheld": out_withheld,
            "sham": out_sham,
            "delayed": out_delayed,
        },
        "sham_geometry": sham_geometry,
        "per_tick_diffs_12_to_21": per_tick_diffs,
        "interventions": intervention_results,
    }


def main() -> None:
    out_dir = ROOT / "runs" / "p712-phase-e3"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_trace_and_interventions(seed=897102, variant="left_open_right_blocked", gate_x=1.16)
    out_path = out_dir / "seed897102_causal_probe.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("Branches:", json.dumps(res["branches"], indent=2))
    print("Sham geometry:", json.dumps(res["sham_geometry"]))
    print("\nEarliest diffs (ticks 12..20):")
    for row in res["per_tick_diffs_12_to_21"][:9]:
        print(
            f"t={row['tick']:2d} | rgb_aw={row['rgb_linf_aw']:5.1f} bio_aw={row['bio13_l2_aw']:.4f} "
            f"f24_aw={row['f24_l2_aw']:.4f} emb_aw={row['emb340_l2_aw']} occ_aw={row['occ_l2_aw']:.4f} ({row['occ_diff_count_aw']} cells) "
            f"| sham_occ={row['occ_l2_as']:.5f} sham_bio={row['bio13_l2_as']:.5f} | act_a={row['actual_act']:7s} act_w={row['withheld_act']:7s}"
        )
    print("\nControlled Interventions:")
    for iv in res["interventions"]:
        print(f"  [{iv['base_arm']:8s}] {iv['intervention']:24s} -> t19={iv['reason_t19']:68s} | match={iv['matches_actual_t19']} | goal={iv['goal']} x={iv['x_m']}")


if __name__ == "__main__":
    main()
