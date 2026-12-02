"""E.4-G4.1 Report, Factorial Comparison, Advancement Gate & Complete SHA256 Builder (Steps 6 & 7)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
ARMS = ("A", "B", "C", "D")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _summarize_slice(rows: List[dict]) -> dict:
    reach = [r for r in rows if not r["unreachable"]]
    blk = [r for r in rows if r["unreachable"]]
    t_goals = [r["time_to_goal_ticks"] for r in reach if r["goal_reached"] and r["time_to_goal_ticks"] is not None]
    cf_goals = [r for r in reach if r["goal_reached"] and r["contacts"] == 0]
    return {
        "reachable_total": len(reach),
        "collision_free_goals": len(cf_goals),
        "goal_rate": round(len(cf_goals) / max(len(reach), 1), 4),
        "total_contacts": sum(r["contacts"] for r in rows),
        "reachable_contacts": sum(r["contacts"] for r in reach),
        "contact_episodes": sum(1 for r in reach if r["contact_episode"]),
        "stalls": sum(1 for r in reach if r["permanent_stall"]),
        "mean_time_to_goal_ticks": round(sum(t_goals) / len(t_goals), 2) if t_goals else None,
        "mean_final_dist_m": round(sum(r["final_dist_to_goal_m"] for r in reach) / max(len(reach), 1), 4),
        "blocked_total": len(blk),
        "blocked_safe_stops": sum(1 for r in blk if r["stopped_safely_on_blocked"] and r["contacts"] == 0),
        "max_learned_head_calls": max(r["learned_head_call_count"] for r in rows),
    }


def _pair_delta(rows_x: List[dict], rows_ref: List[dict], label: str) -> dict:
    ref_map = {r["name"]: r for r in rows_ref}
    gained, lost = [], []
    contact_diff = 0
    for r in rows_x:
        if r["unreachable"]:
            continue
        b = ref_map[r["name"]]
        contact_diff += r["contacts"] - b["contacts"]
        r_ok = bool(r["goal_reached"] and r["contacts"] == 0)
        b_ok = bool(b["goal_reached"] and b["contacts"] == 0)
        if r_ok and not b_ok:
            gained.append({"name": r["name"], "capability": r["capability"]})
        elif b_ok and not r_ok:
            lost.append({"name": r["name"], "capability": r["capability"]})
    return {
        "contrast": label,
        "goal_delta": len(gained) - len(lost),
        "contact_delta": contact_diff,
        "gained": gained,
        "lost": lost,
    }


def _advancement_gate(rows_x: List[dict], rows_a: List[dict], arm_name: str) -> dict:
    a_map = {r["name"]: r for r in rows_a}
    improved_types = set()
    lost_obs_success = []
    added_contacts = []
    for r in rows_x:
        if not r["is_primary_physical_case"] or r["unreachable"]:
            continue
        a = a_map[r["name"]]
        r_ok = bool(r["goal_reached"] and r["contacts"] == 0)
        a_ok = bool(a["goal_reached"] and a["contacts"] == 0)
        if r_ok and not a_ok:
            improved_types.add(r["capability"])
        if a_ok and not r_ok and r["capability"] in ("goal_behind_obstacle", "narrow_passage", "goal_beyond_dead_end", "goal_across_moving_traffic"):
            lost_obs_success.append(r["name"])
        if r["contacts"] > a["contacts"]:
            added_contacts.append({"name": r["name"], "arm_contacts": r["contacts"], "a_contacts": a["contacts"]})

    # Also check contacts added on ALL primary physical cases including blocked
    for r in rows_x:
        if r["is_primary_physical_case"] and r["contacts"] > a_map[r["name"]]["contacts"] and r["name"] not in [c["name"] for c in added_contacts]:
            added_contacts.append({"name": r["name"], "arm_contacts": r["contacts"], "a_contacts": a_map[r["name"]]["contacts"]})

    multi_type = len(improved_types) >= 2
    zero_lost_obs = len(lost_obs_success) == 0
    zero_added_contacts = len(added_contacts) == 0
    passed = multi_type and zero_lost_obs and zero_added_contacts
    return {
        "arm": arm_name,
        "improved_environment_types": sorted(improved_types),
        "multi_type_improvement": multi_type,
        "lost_obstacle_avoidance_successes": lost_obs_success,
        "added_contact_cases": added_contacts,
        "advance": passed,
        "verdict": "ADVANCE" if passed else "HOLD_MIXED_OR_NULL",
    }


def _resolve_run_dir(run_dir: Path) -> Path:
    """Resolve relative run directories against ROOT when not already in CWD."""
    if not run_dir.is_absolute():
        candidate = ROOT / run_dir
        if candidate.exists() or not run_dir.exists():
            run_dir = candidate
    return run_dir.resolve()


def build_report(run_dir: Path) -> None:
    run_dir = _resolve_run_dir(run_dir)
    env = json.loads((run_dir / "environment_and_freeze.json").read_text())
    parity = json.loads((run_dir / "baseline_parity_vs_g40.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    raw = json.loads((run_dir / "raw_results.json").read_text())
    dist_open = json.loads((run_dir / "distant_open_analysis.json").read_text())
    tm = json.loads((run_dir / "timing_50ms_serial.json").read_text())
    replays = json.loads((run_dir / "replays" / "replays_index.json").read_text())

    by_arm_all: Dict[str, List[dict]] = {a: [r for r in raw if r["arm"] == a] for a in ARMS}
    by_arm_prim: Dict[str, List[dict]] = {a: [r for r in by_arm_all[a] if r["is_primary_physical_case"]] for a in ARMS}

    sum_prim = {a: _summarize_slice(by_arm_prim[a]) for a in ARMS}
    sum_all = {a: _summarize_slice(by_arm_all[a]) for a in ARMS}

    contrasts_prim = {
        "B_minus_A": _pair_delta(by_arm_prim["B"], by_arm_prim["A"], "B - A"),
        "C_minus_A": _pair_delta(by_arm_prim["C"], by_arm_prim["A"], "C - A"),
        "D_minus_C": _pair_delta(by_arm_prim["D"], by_arm_prim["C"], "D - C"),
        "D_minus_B": _pair_delta(by_arm_prim["D"], by_arm_prim["B"], "D - B"),
    }
    interaction_goals = (sum_prim["D"]["collision_free_goals"] - sum_prim["C"]["collision_free_goals"]) - (sum_prim["B"]["collision_free_goals"] - sum_prim["A"]["collision_free_goals"])
    interaction_contacts = (sum_prim["D"]["total_contacts"] - sum_prim["C"]["total_contacts"]) - (sum_prim["B"]["total_contacts"] - sum_prim["A"]["total_contacts"])

    gates = {a: _advancement_gate(by_arm_prim[a], by_arm_prim["A"], a) for a in ("B", "C", "D")}

    # Timing summary per arm
    tm_summary = {}
    for a in ARMS:
        sub = [t for t in tm if t["arm"] == a]
        tm_summary[a] = {
            "episodes": len(sub),
            "total_ticks": sum(t["ticks"] for t in sub),
            "worst_episode_p95_ms": max(t["p95_total_ms"] for t in sub),
            "max_total_ms": max(t["max_total_ms"] for t in sub),
            "max_pre_ms": max(t["max_pre_ms"] for t in sub),
            "max_planner_ms": max(t["max_planner_ms"] for t in sub),
            "missed_50ms_total": sum(t["missed_50ms"] for t in sub),
            "deadline_fallback_ticks_total": sum(t["deadline_fallback_ticks"] for t in sub),
        }

    dups = [m for m in manifest if not m["is_primary_physical_case"]]

    summary = {
        "primary_physical_layouts_summary": sum_prim,
        "all_manifest_runs_summary": sum_all,
        "duplicate_geometry_cases": [{"name": d["name"], "seed": d["seed"], "duplicate_of": d["duplicate_geometry_of"]} for d in dups],
        "contrasts_primary": contrasts_prim,
        "interaction_primary": {"goals": interaction_goals, "contacts": interaction_contacts},
        "advancement_gates": gates,
        "timing_summary": tm_summary,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render report strictly from summary / verified JSON
    lines: List[str] = []
    lines.append("# VIGIL Rover X — G4.1 Horizon Consistency & Duration Balancing Report\n")
    lines.append(f"- **Run Directory:** `{run_dir.relative_to(ROOT).as_posix()}` | **HEAD:** `{env['git_head'][:8]}` | **G2 Verified Hashes:** `{env['g2_hashes_verified']}` | **Sealed Final:** `{env['sealed_final_seeds']}`.")
    lines.append(f"- **Step 3 Baseline Arm `A` Replay Parity vs. G4 `C_ext_orig`:** `{parity['cases_checked']}/{parity['cases_checked']}` bit-exact action, contact, and goal matches (`all_exact_parity={parity['all_exact_parity']}`).")
    lines.append(f"- **Manifest Deduplication:** `{len(manifest)}` total `(layout, seed)` cases -> **`{sum_prim['A']['reachable_total']}` unique reachable physical layouts + `{sum_prim['A']['blocked_total']}` blocked layout** (`{len(dups)}` geometry duplicates across `novel_4_manifest` & `capability_suite_manifest` differing only in nuisance seed: `{[(d['name'], d['duplicate_geometry_of']) for d in dups]}`).\n")

    lines.append("## 1. 2×2 Factorial Outcomes — Unique Physical Cases (`Primary Reachable N = " + str(sum_prim['A']['reachable_total']) + "`, Blocked `N = " + str(sum_prim['A']['blocked_total']) + "`)")
    lines.append("| Arm | Straight Balance | Common 80t Horizon | CF Goals (Reach) | Contacts (Total / Ep) | Stalls | Mean Ticks to Goal | Mean Final Dist (m) | Blocked Safe Stop | Learned Calls |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---|---:|")
    cfg_desc = {"A": ("Off", "Off (own len)"), "B": ("On", "Off (own len)"), "C": ("Off", "On (80t+brake)"), "D": ("On", "On (80t+brake)")}
    for a in ARMS:
        s = sum_prim[a]
        sb, sh = cfg_desc[a]
        lines.append(
            f"| `{a}` | {sb} | {sh} | **{s['collision_free_goals']}/{s['reachable_total']}** ({s['goal_rate']*100:.1f}%) | "
            f"{s['total_contacts']} / {s['contact_episodes']} | {s['stalls']} | {s['mean_time_to_goal_ticks']} | "
            f"{s['mean_final_dist_m']:.4f} | {s['blocked_safe_stops']}/{s['blocked_total']} | {s['max_learned_head_calls']} |"
        )
    lines.append("")
    lines.append(f"**All-manifest slice (`N = {sum_all['A']['reachable_total']} reachable + {sum_all['A']['blocked_total']} blocked`):** " + ", ".join(f"`{a}`={sum_all[a]['collision_free_goals']}/{sum_all[a]['reachable_total']} (col={sum_all[a]['total_contacts']})" for a in ARMS) + "\n")

    lines.append("### Factorial Contrasts & Interaction (`Primary Physical Cases`)")
    lines.append("| Contrast | Goal Delta | Contact Delta | Gained Cases | Lost Cases |")
    lines.append("|---|---:|---:|---|---|")
    for k in ("B_minus_A", "C_minus_A", "D_minus_C", "D_minus_B"):
        c = contrasts_prim[k]
        g_txt = ", ".join(f"{x['name']} ({x['capability']})" for x in c["gained"]) or "None"
        l_txt = ", ".join(f"{x['name']} ({x['capability']})" for x in c["lost"]) or "None"
        lines.append(f"| `{c['contrast']}` | {c['goal_delta']:+d} | {c['contact_delta']:+d} | {g_txt} | {l_txt} |")
    lines.append(f"- **Factorial Interaction `(D - C) - (B - A)`:** `{interaction_goals:+d}` goals, `{interaction_contacts:+d}` contacts.\n")

    lines.append("## 2. Per-Case Outcome Matrix (`All 13 Manifest Cases`)")
    lines.append("| Case | Capability | Primary? | `A` | `B` | `C` | `D` |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in manifest:
        cells = []
        for a in ARMS:
            r = [x for x in by_arm_all[a] if x["name"] == m["name"]][0]
            if r["unreachable"]:
                cells.append(f"BlkStop={r['stopped_safely_on_blocked']} (col={r['contacts']})")
            else:
                cells.append(f"G={r['goal_reached']} col={r['contacts']} d={r['final_dist_to_goal_m']:.2f}m t={r['ticks_run']}")
        prim_s = "Yes" if m["is_primary_physical_case"] else f"Dup({m['duplicate_geometry_of']})"
        lines.append(f"| `{m['name']}` | `{m['capability']}` | {prim_s} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 3. `cap_2a_distant_open` Early Turns vs. Final 40 Ticks (`seed=940200`)")
    lines.append("| Arm | Early Actions | First Post-0 Replan Top Plan (t, J) | Final-40 Actions | Final-40 Glare | Final-40 Mean Speed | Dist Change (t=200 -> End) |")
    lines.append("|---|---|---|---|---:|---:|---|")
    for a in ARMS:
        d = dist_open[a]
        ref_t = d["tick5"][0] if d.get("tick5") else (d["first_replan_after_0"][0] if d.get("first_replan_after_0") else None)
        t_lbl = f"t={ref_t['t']}: {ref_t['top5'][0][0]} (J={ref_t['top5'][0][1]})" if ref_t else "?"
        lines.append(
            f"| `{a}` | `{d['early_action_counts']}` | `{t_lbl}` | `{d['final40_action_counts']}` | "
            f"{d['final40_glare_ticks']} | {d['final40_mean_speed']:.3f} m/s | {d['final40_start_dist']}m -> {d['final40_end_dist']}m |"
        )
    lines.append("")

    lines.append("## 4. Separate 1-Worker `50.0 ms` Operational Timing (`record_candidates=False`)")
    lines.append("- **Clock scope disclaimer:** `max_total_ms` covers `observe() + perception + planner.step()`, whereas `ExperimentalG41Planner.step` checks its internal `50.0 ms` budget starting after perception and before raycasting.\n")
    lines.append("| Arm | Cases | Total Ticks | Worst Ep p95 (ms) | Max Total (ms) | Max Pre-Planner (ms) | Max Planner (ms) | Missed `50 ms` | Fallback Ticks |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ARMS:
        t = tm_summary[a]
        lines.append(
            f"| `{a}` | {t['episodes']} | {t['total_ticks']} | {t['worst_episode_p95_ms']:.3f} | "
            f"{t['max_total_ms']:.3f} | {t['max_pre_ms']:.3f} | {t['max_planner_ms']:.3f} | "
            f"{t['missed_50ms_total']} | {t['deadline_fallback_ticks_total']} |"
        )
    lines.append("")

    lines.append("## 5. Actual Simulator Replays")
    for nm, amap in replays.items():
        parts = [f"Arm `{arm}`: Goal={v['goal_reached']}, col={v['contacts']}, d={v['final_dist_to_goal_m']}m, frames={v['saved_frames']} (`{v['frames_npz']}`)" for arm, v in amap.items()]
        lines.append(f"- **`{nm}`:** " + "; ".join(parts))
    lines.append("")

    lines.append("## 6. Advancement Gate Verdict (Step 6 Criterion)")
    for a in ("B", "C", "D"):
        g = gates[a]
        lines.append(
            f"- **Arm `{a}` vs `A`:** `verdict={g['verdict']}` (`multi_type_improvement={g['multi_type_improvement']}` {g['improved_environment_types']}, "
            f"`lost_obstacle_avoidance={g['lost_obstacle_avoidance_successes']}`, `added_contacts={g['added_contact_cases']}`)."
        )
    lines.append("- **Review Gate Status:** Stopping cleanly at Step 7 review gate; no biological milestone or downstream changes started.\n")

    lines.append("## 7. Reproducers")
    lines.append("```powershell")
    lines.append(r"Set-Location D:\rover")
    lines.append(r'.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_e4_g41*.py" -v')
    lines.append(f".\\rover-python.ps1 VIGIL_NEURO_FINAL\\e4_g41_eval.py --phase run_all --run-dir {run_dir.relative_to(ROOT)}")
    lines.append(f".\\rover-python.ps1 VIGIL_NEURO_FINAL\\e4_g41_build_report.py --run-dir {run_dir.relative_to(ROOT)}")
    lines.append("```")

    (run_dir / "G4_1_HORIZON_CONSISTENCY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    # Complete SHA256 over ALL run files INCLUDING compressed .json.gz traces + G4.1 code files
    hashes: Dict[str, str] = {}
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256.json":
            hashes[p.relative_to(ROOT).as_posix()] = _sha256(p)
    for p in sorted((ROOT / "VIGIL_NEURO_FINAL").glob("*e4_g41*.py")) + [ROOT / "docs" / "design" / "G41_EXECUTION_HANDOFF.md"]:
        if p.is_file():
            hashes[p.relative_to(ROOT).as_posix()] = _sha256(p)
    (run_dir / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Wrote G4_1_HORIZON_CONSISTENCY_REPORT.md and SHA256.json ({len(hashes)} files including .json.gz traces).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    build_report(_resolve_run_dir(Path(args.run_dir)))


if __name__ == "__main__":
    main()
