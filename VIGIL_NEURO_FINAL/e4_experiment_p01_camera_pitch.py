"""Experiment P0-1: Isolated Camera-True Pitch Matching Ablation (Zero Retraining).

Tests the single isolated change recommended by the P0 occupancy-write provenance audit:
align detect_column_ground_points pitch_rad=0.0 inside SensorLocalOccupancyMap.update()
with RealWorldEnv.render() and RoverSim.camera_image() (which render a strictly flat
horizontal camera at z=0.14 -> z=0.10, zero chassis pitch tilt).

Preserves persistence, log-odds saturation/clamping, clipped_refresh, free_cols[::3],
n_clip < 35, glare thresholds, planner, frozen checkpoints, and sealed seeds untouched.

Evaluates paired Baseline vs P0-1 across:
  1. Moving-actor funnel vetoes (16 clearance-replay cases + physical_rollout safety check)
  2. All 32 BIO-1 validation crossing episodes (Planner_Only and Full_T4T5_rep0)
  3. Matched real-static-wall controls:
     - 16 held-out P7.10 static chicanes (80t, lattice_sensor_only)
     - 12 BIO-1 static controls (Planner_Only and Full_T4T5_rep0)
     - Real static wall cell [36, 52] retention check in approach_mid__gray__mR
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np

PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

import e4_bio_crossing_eval as ev
from e4_bio_crossing_worlds import SEALED_SEEDS
from e4_crossing_capture_pose_replay import CKPT_PATH
from e4_crossing_clearance_replay import SCORED, SOURCE, physical_rollout
from e4_g41_evidence import archive_source
from p700_threat_loop_trial import chicane_layout
from p710_audit_observability import detect_column_ground_points as _ORIG_DETECT
import p710_matched_eval as pm
import sensor_occupancy_map as som

CLR_RUN = ev.ROOT / "runs" / "clearance-replay-20261203-180753-817063"
P710_WEIGHTS = ev.ROOT / "runs" / "p700-threat-loop" / "gpu" / "p700_weights.npz"


def _detect_flat_cam_pitch(
    obs: dict,
    pose_xyy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    pitch_rad: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Pass camera-true flat pitch=0.0 matching PyBullet computeViewMatrix extrinsics."""
    del pitch_rad
    return _ORIG_DETECT(obs, pose_xyy=pose_xyy, pitch_rad=0.0)


def _worker_holdout_static(args: Tuple[int, bool]) -> dict:
    """Run one P7.10 held-out static chicane (80t) under Baseline or P0-1."""
    idx, use_p01 = args
    layout = chicane_layout(idx)
    if use_p01:
        with patch.object(som, "detect_column_ground_points", _detect_flat_cam_pitch):
            rec = pm.run_matched_episode(
                "chicane_slalom",
                "lattice_sensor_only",
                77000 + idx,
                P710_WEIGHTS,
                "untouched",
                "holdout",
                80,
                layout,
            )
    else:
        rec = pm.run_matched_episode(
            "chicane_slalom",
            "lattice_sensor_only",
            77000 + idx,
            P710_WEIGHTS,
            "untouched",
            "holdout",
            80,
            layout,
        )
    rec["p01"] = use_p01
    rec["idx"] = idx
    return rec


def _worker_bio_episode(args: Tuple[dict, str, bool]) -> dict:
    """Run one BIO-1 val or control episode under Baseline or P0-1."""
    spec, arm, use_p01 = args
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError("Sealed seed forbidden")
    mode = "Full_T4T5" if arm == "Full_T4T5" else None
    ckpt = CKPT_PATH if arm == "Full_T4T5" else None
    if use_p01:
        with patch.object(som, "detect_column_ground_points", _detect_flat_cam_pitch):
            res = ev.run_bio_crossing_episode(spec, arm, mode=mode, ckpt_path=ckpt, deadline_ms=float("inf"))
    else:
        res = ev.run_bio_crossing_episode(spec, arm, mode=mode, ckpt_path=ckpt, deadline_ms=float("inf"))
    return {
        "name": spec["name"],
        "split": spec["split"],
        "layout_family": spec.get("layout_family"),
        "regime": spec.get("regime"),
        "arm": arm,
        "p01": use_p01,
        "cf_goal": bool(res["goal_reached"] and res["contacts"] == 0),
        "goal_reached": bool(res["goal_reached"]),
        "contacts": int(res["contacts"]),
        "contact_episode": bool(res["contact_episode"]),
        "contact_partners": list(res.get("contact_partners") or []),
        "final_dist_to_goal_m": float(res["final_dist_to_goal_m"]),
        "needless_stops": int(res["needless_stops"]),
        "delay_after_clearance_ticks": int(res["delay_after_clearance_ticks"]),
        "time_to_goal_ticks": res["time_to_goal_ticks"],
        "first_action": res["actions"][0] if res["actions"] else None,
        "actions_digest": len(res["actions"]),
    }


def _eval_veto_replay_case(spec: dict, archived_report: dict, use_p01: bool) -> dict:
    """Replay up to the archived funnel veto tick under Baseline or P0-1 and inspect map + physical safety."""
    if int(spec["seed"]) in SEALED_SEEDS:
        raise RuntimeError("Sealed seed forbidden")
    target = int(archived_report["baseline"]["target"])
    decisions = archived_report["baseline"]["decisions"]
    history = [d["action"] for d in decisions[:target]]

    occ = ev.SensorLocalOccupancyMap(x_min=-0.45, x_max=2.05, y_min=-1.15, y_max=1.15, res_m=0.03)
    sb = ev.FactorizedSpatialBelief(max_age_s=0.6)
    mon = ev.ObservationIntegrityMonitor()

    patch_ctx = patch.object(som, "detect_column_ground_points", _detect_flat_cam_pitch) if use_p01 else patch.object(
        som, "detect_column_ground_points", _ORIG_DETECT
    )
    with patch_ctx, ev.build_crossing_env(spec) as sim:
        prev = "brake"
        for t in range(target + 1):
            obs = sim.observe()
            ir = mon.step(obs, imu_enabled=True)
            bs = sb.update(
                obs,
                delta_yaw_rad=ir.delta_yaw_rad,
                heading_unc_delta_rad=ir.heading_uncertainty_delta_rad,
                action_cmd=prev,
            )
            occ.update(obs, prev, bs, ir, compute_metrics=False)
            if t < target:
                prev = history[t]
                sim.step(prev)
        now_val = float(obs["time_s"])
        res_fwd8 = occ.evaluate_batch([("fwd_8", SCORED)], now=now_val)[0][2]
        st_mat = occ.cell_states(now_val)
        wall_cell_36_52_state = int(st_mat[36, 52]) if spec["name"] == "va_funnel_cross__approach_mid__gray__mR" else None
        # Also verify specific named corridor cells in Baseline vs P0-1
        cell_31_48_state = int(st_mat[31, 48]) if spec["name"] == "va_funnel_cross__depart_clear__high_vis_red__mL" else None
        cell_36_50_state = int(st_mat[36, 50]) if spec["name"] == "va_funnel_cross__approach_mid__gray__mL" else None
        state_at_target = sim.evaluator()

    phys = physical_rollout(spec, history, state_at_target)
    return {
        "name": spec["name"],
        "target_tick": target,
        "p01": use_p01,
        "fwd8_safe": bool(res_fwd8["safe"]),
        "occupied_hits": int(res_fwd8["occupied_hits"]),
        "phys_end_contacts": int(phys["end_contacts"]),
        "phys_prefix_contacts": int(phys["prefix"]["contacts"]),
        "wall_36_52_state": wall_cell_36_52_state,
        "cell_31_48_state": cell_31_48_state,
        "cell_36_50_state": cell_36_50_state,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    out = ev.ROOT / "runs" / ("p01-camera-pitch-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=True)
    archive_source(out)
    (out / "command.txt").write_text(
        f"Set-Location D:\\rover\n.\\rover-python.ps1 VIGIL_NEURO_FINAL\\e4_experiment_p01_camera_pitch.py --workers {args.workers}\n",
        encoding="utf-8",
    )

    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    val_specs = manifest["val"]
    ctrl_specs = manifest["controls"]
    by_name = {s["name"]: s for s in val_specs}

    # 1. Replay the 16 funnel veto cases at their target ticks (Baseline parity + P0-1 check)
    veto_pixels = json.loads((CLR_RUN / "veto_pixels.json").read_text(encoding="utf-8"))
    veto_results = []
    for row in veto_pixels:
        nm = row["name"]
        spec = by_name[nm]
        archived = json.loads((CLR_RUN / f"{nm}.json").read_text(encoding="utf-8"))
        b_v = _eval_veto_replay_case(spec, archived, use_p01=False)
        p_v = _eval_veto_replay_case(spec, archived, use_p01=True)
        assert not b_v["fwd8_safe"], f"Baseline veto failed to reproduce on {nm}"
        veto_results.append({
            "name": nm,
            "target_tick": b_v["target_tick"],
            "base_safe": b_v["fwd8_safe"],
            "base_occ_hits": b_v["occupied_hits"],
            "p01_safe": p_v["fwd8_safe"],
            "p01_occ_hits": p_v["occupied_hits"],
            "veto_cleared": bool((not b_v["fwd8_safe"]) and p_v["fwd8_safe"]),
            "newly_unsafe_approval": bool(p_v["fwd8_safe"] and p_v["phys_end_contacts"] > 0),
            "phys_end_contacts": p_v["phys_end_contacts"],
            "wall_36_52_state": (b_v["wall_36_52_state"], p_v["wall_36_52_state"]),
            "cell_31_48_state": (b_v["cell_31_48_state"], p_v["cell_31_48_state"]),
            "cell_36_50_state": (b_v["cell_36_50_state"], p_v["cell_36_50_state"]),
        })

    # 2. Matched static-chicane holdout 16 (80t, lattice_sensor_only) & BIO-1 val 32 + controls 12
    chic_jobs = [(i, p01) for p01 in (False, True) for i in range(16)]
    bio_jobs = []
    for arm in ("Planner_Only", "Full_T4T5"):
        for p01 in (False, True):
            for sp in val_specs + ctrl_specs:
                bio_jobs.append((sp, arm, p01))

    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        chic_rows = list(pool.map(_worker_holdout_static, chic_jobs))
        bio_rows = list(pool.map(_worker_bio_episode, bio_jobs))

    def _agg_chic(p01_flag: bool) -> dict:
        sub = [r for r in chic_rows if r["p01"] == p01_flag]
        return {
            "n": len(sub),
            "cf_goals": sum(1 for r in sub if r["collision_free_goal_completion"]),
            "b1_clear": sum(1 for r in sub if r.get("cleared_b1")),
            "b2_clear": sum(1 for r in sub if r.get("cleared_b2")),
            "contacts": sum(int(r["body_collisions"]) for r in sub),
            "stalls": sum(1 for r in sub if r.get("permanent_stall")),
        }

    def _agg_bio(arm: str, split: str, p01_flag: bool) -> dict:
        sub = [r for r in bio_rows if r["arm"] == arm and r["split"] == split and r["p01"] == p01_flag]
        return {
            "n": len(sub),
            "cf_goals": sum(1 for r in sub if r["cf_goal"]),
            "contact_episodes": sum(1 for r in sub if r["contact_episode"]),
            "total_contacts": sum(r["contacts"] for r in sub),
            "moving_contact_eps": sum(1 for r in sub if "moving" in r["contact_partners"]),
            "static_contact_eps": sum(1 for r in sub if "static" in r["contact_partners"]),
            "mean_delay_after_clear_t": round(float(np.mean([r["delay_after_clearance_ticks"] for r in sub])), 2),
            "mean_needless_stops": round(float(np.mean([r["needless_stops"] for r in sub])), 2),
            "mean_final_dist_m": round(float(np.mean([r["final_dist_to_goal_m"] for r in sub])), 3),
        }

    n_clr = sum(1 for r in veto_results if r["veto_cleared"])
    n_unsafe = sum(1 for r in veto_results if r["newly_unsafe_approval"])
    hit_deltas = [r["p01_occ_hits"] - r["base_occ_hits"] for r in veto_results]

    summary_payload = {
        "run_dir": out.relative_to(ev.ROOT).as_posix(),
        "funnel_veto_replay_16": {
            "baseline_vetoes_reproduced": len(veto_results),
            "vetoes_cleared": n_clr,
            "newly_unsafe_approvals": n_unsafe,
            "mean_occupied_hit_delta": round(float(np.mean(hit_deltas)), 2),
            "cases": veto_results,
        },
        "static_chicane_holdout16_80t": {
            "Baseline": _agg_chic(False),
            "P0_1": _agg_chic(True),
        },
        "bio_val32_and_controls12": {
            "Planner_Only": {
                "val32_Baseline": _agg_bio("Planner_Only", "val", False),
                "val32_P0_1": _agg_bio("Planner_Only", "val", True),
                "controls12_Baseline": _agg_bio("Planner_Only", "controls", False),
                "controls12_P0_1": _agg_bio("Planner_Only", "controls", True),
            },
            "Full_T4T5_rep0": {
                "val32_Baseline": _agg_bio("Full_T4T5", "val", False),
                "val32_P0_1": _agg_bio("Full_T4T5", "val", True),
                "controls12_Baseline": _agg_bio("Full_T4T5", "controls", False),
                "controls12_P0_1": _agg_bio("Full_T4T5", "controls", True),
            },
        },
    }

    lines = [
        f"run_dir={summary_payload['run_dir']}",
        f"funnel_veto_16: cleared={n_clr}/16, newly_unsafe={n_unsafe}, mean_occ_hit_delta={summary_payload['funnel_veto_replay_16']['mean_occupied_hit_delta']}",
    ]
    for r in veto_results:
        extra = ""
        if r["wall_36_52_state"] != (None, None):
            extra += f" wall[36,52]={r['wall_36_52_state']}"
        if r["cell_31_48_state"] != (None, None):
            extra += f" cell[31,48]={r['cell_31_48_state']}"
        if r["cell_36_50_state"] != (None, None):
            extra += f" cell[36,50]={r['cell_36_50_state']}"
        lines.append(
            f"  veto {r['name']}@{r['target_tick']}: occ_hits {r['base_occ_hits']}->{r['p01_occ_hits']} "
            f"safe {r['base_safe']}->{r['p01_safe']} cleared={r['veto_cleared']}{extra}"
        )
    lines.append(f"static_chicane_16 (80t): Baseline={summary_payload['static_chicane_holdout16_80t']['Baseline']} | P0_1={summary_payload['static_chicane_holdout16_80t']['P0_1']}")
    for arm in ("Planner_Only", "Full_T4T5_rep0"):
        d = summary_payload["bio_val32_and_controls12"][arm]
        lines.append(f"{arm} val32: Baseline={d['val32_Baseline']} | P0_1={d['val32_P0_1']}")
        lines.append(f"{arm} controls12: Baseline={d['controls12_Baseline']} | P0_1={d['controls12_P0_1']}")

    (out / "results.json").write_text(json.dumps({"summary": summary_payload, "chicane_rows": chic_rows, "bio_rows": bio_rows}, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    hashes = {p.relative_to(ev.ROOT).as_posix(): ev._sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256.json"}
    (out / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
