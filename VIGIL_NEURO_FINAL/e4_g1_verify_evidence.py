"""E.4-G1 Stage 1 & 2 Evidence Verification, Offline Observability Audit, and Full 201-Failure Ledger.

Recomputes every count from raw G0 and search.json records, replays every distinct winning
offline action sequence with full sensor-observability tracking (checking whether hidden
obstacles were visible BEFORE decision commitment), builds the complete 201-row unsuccessful
(controller, episode) ledger, and extracts cross-controller disagreement controls on the 18
frozen-union episodes.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as pb

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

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
from p712_phase_e3_geometry import (
    GeneralizedNavigationPlanner,
    build_general_lattice,
    compute_candidate_voi_stats,
    compute_goal_corridor_roi,
    goal_kinematics,
)
from p712_phase_e3_relational import extract_candidate_features, extract_relational_state
from p712_phase_e3_worlds import make_phase_e3_world
from p712_phase_e3_eval import MODELS, _load_models


SOURCE = ROOT / "runs" / "p712-phase-e3"
G0_DIR = ROOT / "runs" / "e4-g0-corrected"
OUT_DIR = ROOT / "runs" / "e4-g1"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replay_offline_sequence_with_visibility(job: Tuple[dict, str, str, List[str], dict]) -> dict:
    """Replay one winning offline action sequence cleanly and log camera visibility of hidden box."""
    spec, kind, name, actions, recorded = job
    horizon = int(spec.get("horizon", 200))
    first_reveal_tick: Optional[int] = None
    first_turn_tick = next((i for i, a in enumerate(actions) if a in ("left", "right")), None)
    turns_before_reveal = 0

    with make_phase_e3_world(spec) as sim, make_phase_e3_world(spec) as neutral:
        hidden_body = neutral.solids.pop()
        pb.removeBody(hidden_body, physicsClientId=neutral.client)
        neutral.dynamic_actors.clear()

        last_cap = None
        last_hidden_px = 0
        replay_acts: List[str] = []
        reveal_log: List[Tuple[int, int]] = []
        ev = None

        for t in range(horizon):
            obs = sim.observe()
            if obs["frame_valid"] and obs["capture_s"] != last_cap:
                pos_r, quat_r = pb.getBasePositionAndOrientation(sim.rover, physicsClientId=sim.client)
                pb.resetBasePositionAndOrientation(neutral.rover, pos_r, quat_r, physicsClientId=neutral.client)
                neutral.tick = sim.tick
                bg_rgb = neutral.render()
                image_s = sim.camera_image()
                ids = np.asarray(image_s[4]).reshape(96, 128)
                mask = (ids == sim.solids[-1]) & np.any(obs["rgb"] != bg_rgb, axis=-1)
                last_hidden_px = int(mask.sum())
                if last_hidden_px > 0:
                    reveal_log.append((t, last_hidden_px))
                    if first_reveal_tick is None:
                        first_reveal_tick = t
                last_cap = obs["capture_s"]

            if t >= len(actions):
                break
            act = actions[t]
            if act in ("left", "right") and first_reveal_tick is None:
                turns_before_reveal += 1
            replay_acts.append(act)
            sim.step(act)
            ev = sim.evaluator()
            if ev["goal_reached"] or ev["body_contact_events"]:
                break

    verified_goal = bool(ev["goal_reached"] and not ev["body_contact_events"])
    verified_contacts = int(ev["body_contact_events"])
    verified_progress = float(ev["along_goal_m"])
    seq_match = (replay_acts == actions)
    stat_match = (
        verified_goal == bool(recorded["success"])
        and verified_contacts == int(recorded["contacts"])
        and abs(verified_progress - float(recorded["progress"])) < 1e-6
        and seq_match
    )
    if not stat_match:
        raise RuntimeError(f"Offline sequence verification failed: {(spec['seed'], spec['variant'], kind, name)}")

    blind_commitment_before_reveal = (
        first_turn_tick is not None
        and (first_reveal_tick is None or first_turn_tick < first_reveal_tick)
    )
    return {
        "seed": int(spec["seed"]),
        "variant": str(spec["variant"]),
        "family": str(spec["family"]),
        "kind": kind,
        "name": name,
        "verified": True,
        "goal": verified_goal,
        "collisions": verified_contacts,
        "along_goal_m": round(verified_progress, 6),
        "ticks_used": len(replay_acts),
        "first_turn_tick": first_turn_tick,
        "first_reveal_tick": first_reveal_tick,
        "blind_commitment_before_reveal": bool(blind_commitment_before_reveal),
        "turns_before_reveal": turns_before_reveal,
        "reveal_pixels_sample": reveal_log[:5],
    }


def _classify_g0_failure(
    row: dict,
    spec: dict,
    trace_data: dict,
    search_entry: dict,
    winning_peers: List[dict],
) -> dict:
    """Inspect archived G0 trace + search evidence for one unsuccessful (controller, episode) pair."""
    ordinary = trace_data["ordinary"]
    acts = ordinary["actions"]
    cnt = Counter(acts)
    n_acts = max(len(acts), 1)
    brake_frac = round(cnt.get("brake", 0) / n_acts, 4)
    turn_frac = round((cnt.get("left", 0) + cnt.get("right", 0)) / n_acts, 4)
    fwd_frac = round((cnt.get("forward", 0) + cnt.get("slow", 0)) / n_acts, 4)

    # Compute late-episode turn spinning vs braking stall signature
    tail = acts[max(0, len(acts) - 60):]
    tail_cnt = Counter(tail)
    tail_dominant = tail_cnt.most_common(1)[0] if tail_cnt else ("none", 0)

    wins_all = [t for t in search_entry["trials"] if t["success"]]
    has_realized = any(t["kind"] == "realized_lattice" for t in wins_all)
    has_expanded = any(t["kind"] == "expanded" for t in wins_all)
    has_astar = any(t["kind"] == "grid_astar" for t in wins_all)

    if not wins_all:
        cat = "unsolved_7"
        preliminary_rule = "no_solution_within_search_budget"
    elif has_realized:
        cat = "frozen_union_18"
        if row["model"] == "Blind_Fixed_Right":
            preliminary_rule = "blind_open_loop_baseline"
        elif row["model"] == "B_geom_no_info":
            preliminary_rule = "passive_no_active_sensing"
        else:
            preliminary_rule = "cross_controller_frozen_disagreement"
    else:
        cat = "priority_5"
        if row["model"] == "Blind_Fixed_Right":
            preliminary_rule = "blind_open_loop_baseline"
        elif has_astar and not has_expanded:
            preliminary_rule = "priority_candidate_or_observability_pending_intervention"
        else:
            preliminary_rule = "priority_candidate_absent_or_ranking_pending_intervention"

    return {
        "controller": row["model"],
        "seed": int(row["seed"]),
        "variant": row["variant"],
        "family": row["family"],
        "episode_category": cat,
        "goal": bool(row["goal"]),
        "collisions": int(row["collisions"]),
        "along_goal_m": round(float(row["progress"]), 4),
        "ticks_used": len(acts),
        "first_reveal_tick": ordinary["first_reveal"],
        "action_counts": dict(cnt),
        "brake_frac": brake_frac,
        "turn_frac": turn_frac,
        "fwd_frac": fwd_frac,
        "tail60_dominant": [tail_dominant[0], tail_dominant[1]],
        "search_realized_solved": has_realized,
        "search_expanded_solved": has_expanded,
        "search_grid_astar_solved": has_astar,
        "successful_frozen_peers": [p["model"] for p in winning_peers],
        "preliminary_classification": preliminary_rule,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lb = json.loads((G0_DIR / "leaderboard.json").read_text(encoding="utf-8"))
    g0_inputs = json.loads((G0_DIR / "inputs.json").read_text(encoding="utf-8"))
    sr = json.loads((OUT_DIR / "search.json").read_text(encoding="utf-8"))
    scfg = json.loads((OUT_DIR / "search-config.json").read_text(encoding="utf-8"))
    manifests = json.loads((SOURCE / "e3_manifests.json").read_text(encoding="utf-8"))

    # 1. Verify frozen inputs hashes against G0 audit
    hash_mismatches = []
    for rel, expected_h in g0_inputs.items():
        actual_h = _sha256_file(ROOT / rel)
        if actual_h != expected_h:
            hash_mismatches.append({"file": rel, "expected": expected_h, "actual": actual_h})
    if hash_mismatches:
        raise RuntimeError(f"Frozen input hash mismatch: {hash_mismatches}")

    # 2. Verify raw G0 summary & join by (seed, variant)
    eps = lb["episodes"]
    assert len(eps) == 240, f"Expected 240 rows, got {len(eps)}"
    recomputed_g0 = {}
    for m in MODELS:
        sub = [r for r in eps if r["model"] == m]
        assert len(sub) == 30
        s_g0 = lb["summary"][m]
        new_goals = sum(int(r["goal"]) for r in sub)
        contacts = sum(int(r["collisions"]) for r in sub)
        assert new_goals == s_g0["new"] and contacts == s_g0["contacts"]
        recomputed_g0[m] = s_g0

    # Join search records and G0 episodes strictly by (seed, variant)
    s_map = {(r["spec"]["seed"], r["spec"]["variant"]): r for r in sr}
    confirm_specs = {(s["seed"], s["variant"]): s for s in manifests["confirm_e3"]}
    assert set(s_map.keys()) == set(confirm_specs.keys()) and len(s_map) == 30

    by_sv: Dict[Tuple[int, str], List[dict]] = {}
    for r in eps:
        by_sv.setdefault((int(r["seed"]), r["variant"]), []).append(r)

    counts = {k: sum(any(t["success"] and t["kind"] == k for t in r["trials"]) for r in sr) for k in ("realized_lattice", "expanded", "grid_astar")}
    union_keys = sorted(sv for sv, r in s_map.items() if any(t["success"] for t in r["trials"]))
    new5_keys = sorted(sv for sv in union_keys if not any(t["success"] and t["kind"] == "realized_lattice" for t in s_map[sv]["trials"]))
    frozen18_keys = sorted(sv for sv in union_keys if sv not in new5_keys)
    unsolved7_keys = sorted(sv for sv in s_map if sv not in union_keys)
    assert counts == {"realized_lattice": 18, "expanded": 14, "grid_astar": 12}
    assert len(union_keys) == 23 and len(new5_keys) == 5 and len(frozen18_keys) == 18 and len(unsolved7_keys) == 7

    # 3. Replay EVERY distinct winning offline action sequence across the 23 solved episodes
    replay_jobs = []
    seen_action_seqs = {}
    for sv in union_keys:
        entry = s_map[sv]
        spec = entry["spec"]
        for tr in entry["trials"]:
            if not tr["success"]:
                continue
            seq_key = (sv, tuple(tr["actions"]))
            # Deduplicate identical sequences per episode while recording all matching labels
            if seq_key in seen_action_seqs:
                seen_action_seqs[seq_key]["aliases"].append(f"{tr['kind']}:{tr['name']}")
                continue
            seen_action_seqs[seq_key] = {"aliases": [f"{tr['kind']}:{tr['name']}"]}
            replay_jobs.append((spec, tr["kind"], tr["name"], tr["actions"], tr))

    with ProcessPoolExecutor(max_workers=8) as pool:
        replay_results = list(pool.map(_replay_offline_sequence_with_visibility, replay_jobs))

    for rr in replay_results:
        # Attach aliases cleanly
        s_ent = s_map[(rr["seed"], rr["variant"])]
        match_tr = next(t for t in s_ent["trials"] if t["kind"] == rr["kind"] and t["name"] == rr["name"])
        seq_key = ((rr["seed"], rr["variant"]), tuple(match_tr["actions"]))
        rr["matching_trials"] = seen_action_seqs[seq_key]["aliases"]

    # 4. Build full 201-case unsuccessful (controller, episode) ledger
    unsuccessful_ledger = []
    for r in eps:
        if r["goal"] and int(r["collisions"]) == 0:
            continue
        sv = (int(r["seed"]), r["variant"])
        peers = [p for p in by_sv[sv] if p["goal"] and int(p["collisions"]) == 0]
        trace_data = json.loads(gzip.open(G0_DIR / r["trace"], "rt", encoding="utf-8").read())
        unsuccessful_ledger.append(_classify_g0_failure(r, confirm_specs[sv], trace_data, s_map[sv], peers))

    assert len(unsuccessful_ledger) == 201, f"Expected 201 failures, got {len(unsuccessful_ledger)}"

    # 5. Physical constraint spec + summary outputs
    constraint_spec = {
        "environment": "PhaseE3Sim (RoverSim 20 Hz control, 6x 1/120s PyBullet substeps/tick, horizon=200)",
        "confirm_e3_episodes": 30,
        "families": ["variable_baffle_gate", "alcove_junction", "moving_occluded_hazard"],
        "action_set": ["forward", "slow", "brake", "left", "right"],
        "speed_targets_m_s": {"forward": 0.35, "slow": 0.12, "brake": 0.0},
        "turn_rates_rad_s": {"left": 1.0, "right": -1.0},
        "turn_per_tick_rad": 0.05,
        "goal_criterion": "along_goal_m >= target_along_m - 0.08 and cross_track_err_m <= 0.34 and body_contact_events == 0",
        "search_config": scfg,
        "rover_half_extents_m": [0.10, 0.08, 0.05],
        "planner_footprint_padding_m": [0.118, 0.094],
        "camera_fov_deg": 66.0,
        "camera_resolution": [128, 96],
        "camera_capture_hz": 10.0,
    }

    evidence_summary = {
        "g0_hash_verification": "ok (0 mismatches)",
        "g0_controller_summary": recomputed_g0,
        "search_counts": counts,
        "union_solved_count": len(union_keys),
        "priority_new5": [{"seed": sv[0], "variant": sv[1], "family": s_map[sv]["spec"]["family"]} for sv in new5_keys],
        "frozen_union_18_count": len(frozen18_keys),
        "unsolved_7": [{"seed": sv[0], "variant": sv[1], "family": s_map[sv]["spec"]["family"]} for sv in unsolved7_keys],
        "distinct_winning_sequences_verified": len(replay_results),
        "unsuccessful_ledger_rows": len(unsuccessful_ledger),
    }

    (OUT_DIR / "physical_constraint_spec.json").write_text(json.dumps(constraint_spec, indent=2), encoding="utf-8")
    (OUT_DIR / "evidence_summary.json").write_text(json.dumps(evidence_summary, indent=2), encoding="utf-8")
    (OUT_DIR / "offline_replay_verification.json").write_text(json.dumps(replay_results, indent=2), encoding="utf-8")
    (OUT_DIR / "unsuccessful_ledger.json").write_text(json.dumps(unsuccessful_ledger, indent=2), encoding="utf-8")

    print(json.dumps(evidence_summary, indent=2))
    print("\n--- Offline Winning Sequence Observability (Priority 5) ---")
    for rr in replay_results:
        if (rr["seed"], rr["variant"]) in set(new5_keys):
            print(
                f"  {(rr['seed'], rr['variant'])} [{rr['family']}] {rr['kind']}:{rr['name']} "
                f"ticks={rr['ticks_used']} prog={rr['along_goal_m']:.3f} "
                f"t_turn={rr['first_turn_tick']} t_rev={rr['first_reveal_tick']} "
                f"blind_commit={rr['blind_commitment_before_reveal']}"
            )


if __name__ == "__main__":
    main()
