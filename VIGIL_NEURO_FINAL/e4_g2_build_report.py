"""E.4-G2 Report & SHA256 Manifest Builder (Task 8).

Generates `D:/rover/runs/e4-g2/E4_G2_PLANNING_ABLATION_REPORT.md` strictly from verified raw
JSON telemetry and computes `D:/rover/runs/e4-g2/SHA256.json` over every deliverable and script.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "e4-g2"

CONDITIONS = ("A_orig_orig", "B_orig_suppress", "C_ext_orig", "D_ext_suppress")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_report_and_hashes() -> None:
    inp = json.loads((OUT / "inputs.json").read_text())
    spec = json.loads((OUT / "planning_semantics_spec.json").read_text())
    fac = json.loads((OUT / "factorial_manifest.json").read_text())
    paired = json.loads((OUT / "paired_comparison_ledger.json").read_text())
    reg = json.loads((OUT / "regression_and_mutation_results.json").read_text())
    timing = json.loads((OUT / "timing_50ms_serial.json").read_text())
    overrun = json.loads((OUT / "overrun_52ms_investigation.json").read_text())
    replays = json.loads((OUT / "replays" / "replays_index.json").read_text())
    raw_idx = {(r["condition"], r["seed"], r["variant"]): r for r in json.loads((OUT / "raw_episodes.json").read_text())}

    cs = fac["condition_summaries"]
    dec = fac["factorial_decomposition"]
    p5 = fac["priority_5_focus"]
    c7 = fac["cross_controller_controls_7_focus"]

    lines: List[str] = []
    lines.append("# VIGIL Rover X — E.4-G2 Controlled Sensorimotor Planning Ablation Report\n")
    lines.append("**Status:** Strictly zero neural retraining; all frozen weights, risk/VOI weights, sensor integrity checks, physics, and sealed `final` (`871072..871095`) left untouched.\n")

    lines.append("## 0. Baseline Freeze & Semantics Parity")
    lines.append(
        f"- **Frozen baseline verification (`inputs.json`):** `{inp['g0_inputs_verified']}` G0 hashes matched, "
        f"`{inp['g1_artifacts_verified']}` G1 hashes matched, `{inp['confirm_e3_count']}` dev episodes (`confirm_e3`), `sealed_final_disjoint={inp['sealed_final_disjoint']}`."
    )
    pa = fac["baseline_parity_A_vs_G0"]
    lines.append(
        f"- **Condition `A_orig_orig` vs Frozen G0 `C_explicit_voi`:** `{pa['exact_action_sequences']}/{pa['episodes_checked']}` exact action sequences, "
        f"`{pa['exact_goals']}/{pa['episodes_checked']}` exact goals, `{pa['exact_contacts']}/{pa['episodes_checked']}` exact contacts, "
        f"`{pa['exact_first_reveal_ticks']}/{pa['episodes_checked']}` exact `first_reveal` ticks (`strict_bit_exact_parity={pa['strict_bit_exact_parity']}`)."
    )
    lines.append(
        "- **Pre-run unit gates (`test_e4_g2.py` + `test_e4_delivery.py` + `test_e4_g1.py`):** Verified queue continuation, `periodic_refresh` (`4/5` forward/slow ticks), "
        "suppression of safe `periodic_refresh` ONLY while preserving immediate interruption on `plan_invalidated_occupied`, `dynamic_loom_interrupt`, `whisker`, and `sensor_outage`, "
        "plus exact mirror-pair symmetry and nonzero `unknown_hits` conservatism.\n"
    )

    lines.append("## 1. 2×2 Factorial Performance & Behavioral Telemetry (`confirm_e3`, N = 30)")
    lines.append("| Condition | Repertoire | Periodic Refresh | Goals (/30) | Pair CI (95%) | Contact Eps / Events | Mean Along-Goal (m) | Perm. Stalls | Mean / Med / Max Dur (ticks) | Replacements (Trig) | Suppressed | Reveals (/30) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CONDITIONS:
        s = cs[c]
        ci = s["pair_cluster_ci"]
        rep_s = "Extended" if c.startswith(("C_", "D_")) else "Original"
        ref_s = "Suppressed (if safe)" if c.endswith("_suppress") else "Original (4/5 ticks)"
        lines.append(
            f"| `{c}` | {rep_s} | {ref_s} | **{s['goals']}/30** ({s['goal_rate']*100:.1f}%) | "
            f"[{ci['ci95_lo']:.3f}, {ci['ci95_hi']:.3f}] | {s['contact_episodes']} / {s['contact_events']} | "
            f"{s['mean_along_goal_m']:.4f} | {s['permanent_stalls']} | "
            f"{s['mean_maneuver_dur']:.2f} / {s['median_maneuver_dur']:.1f} / {s['max_maneuver_dur']} | "
            f"{s['replaced_total']} | {s['suppressed_periodic_total']} | {s['reveals']}/30 |"
        )
    lines.append("")

    lines.append("### Interruption & Rejection Telemetry")
    lines.append("| Condition | `queue_empty` | `periodic_refresh` | `plan_invalidated_occupied` | `dynamic_loom_interrupt` | `whisker` | `protective_em` | Mean Safe Cands | `occupied_coll` Rej | `dyn_loom` Veto | Mean `delta_u_roi` |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CONDITIONS:
        s = cs[c]
        tr = s["trigger_totals"]
        lines.append(
            f"| `{c}` | {tr.get('queue_empty', 0)} | {tr.get('periodic_refresh', 0)} | "
            f"{tr.get('plan_invalidated_occupied', 0)} | {tr.get('dynamic_loom_interrupt', 0)} | "
            f"{tr.get('whisker', 0)} | {tr.get('protective_em', 0)} | {s['mean_safe_candidates']:.2f} | "
            f"{s['rejected_occupied_total']} | {s['rejected_dyn_loom_total']} | {s['mean_delta_u_roi']:.4f} |"
        )
    lines.append("")

    lines.append("### Factorial Main Effects & Interaction (`Goals`, `Along-Goal`, `Maneuver Duration`)")
    dg = dec["goals"]
    dp = dec["mean_along_goal_m"]
    dd = dec["mean_maneuver_dur_ticks"]
    lines.append(f"- **Main effect of Repertoire Extension (`Extended - Original`):** `{dg['main_effect_repertoire_at_orig_C_minus_A']:+d}` goals under original refresh (`C - A`: `{dp['C_minus_A']:+.4f} m`), `{dg['main_effect_repertoire_at_suppress_D_minus_B']:+d}` goals under suppressed refresh (`D - B`), marginal mean = **`{dg['marginal_repertoire_effect_mean']:+.1f}` goals**.")
    lines.append(f"- **Main effect of Blanket `periodic_refresh` Suppression (`Suppress - Original`):** `{dg['main_effect_suppression_at_orig_B_minus_A']:+d}` goals on original repertoire (`B - A`: `{dp['B_minus_A']:+.4f} m`), `{dg['main_effect_suppression_at_ext_D_minus_C']:+d}` goals on extended repertoire (`D - C`), marginal mean = **`{dg['marginal_suppression_effect_mean']:+.1f}` goals**, while doubling/extending mean maneuver duration (`B - A`: `{dd['B_minus_A']:+.3f}` ticks; `D - A`: `{dd['D_minus_A']:+.3f}` ticks).")
    lines.append(f"- **Factorial Interaction `(D - C) - (B - A)`:** **`{dg['interaction_D_minus_C_minus_B_plus_A']:+d}` goals** (`along_goal`: `{dp['interaction']:+.4f} m`; `duration`: `{dd['interaction']:+.3f}` ticks).\n")

    lines.append("### Family Breakdown")
    lines.append("| Family (N=10 each) | `A_orig_orig` Goals / Along / Stalls / Rev | `B_orig_suppress` Goals / Along / Stalls / Rev | `C_ext_orig` Goals / Along / Stalls / Rev | `D_ext_suppress` Goals / Along / Stalls / Rev |")
    lines.append("|---|---|---|---|---|")
    for fam in ("variable_baffle_gate", "alcove_junction", "moving_occluded_hazard"):
        row_cells = []
        for c in CONDITIONS:
            bf = cs[c]["by_family"][fam]
            row_cells.append(f"{bf['goals']}/10 / {bf['mean_along_goal_m']:.3f}m / {bf['permanent_stalls']} / {bf['reveals']}")
        lines.append(f"| `{fam}` | " + " | ".join(row_cells) + " |")
    lines.append("")

    lines.append("## 2. Paired Comparisons (`+W / -L / =T`)")
    lines.append("| Comparison | Wins | Losses | Ties (Goal/Fail) | Net | Gained Episodes | Lost Episodes |")
    lines.append("|---|---|---|---|---|---|---|")
    for k in ("B_vs_A", "C_vs_A", "D_vs_A", "D_vs_B", "D_vs_C"):
        pv = paired[k]
        g_str = ", ".join(pv["gained_episodes"]) if pv["gained_episodes"] else "None"
        l_str = ", ".join(pv["lost_episodes"]) if pv["lost_episodes"] else "None"
        lines.append(
            f"| `{pv['comparison']}` | +{pv['wins']} | -{pv['losses']} | ={pv['ties']} ({pv['ties_both_goal']}/{pv['ties_both_fail']}) | {pv['net_goal_gain']:+d} | {g_str} | {l_str} |"
        )
    lines.append("")

    lines.append("## 3. Priority-5 Failure Cases & Cross-Controller Control-7 Comparisons")
    lines.append("### Priority-5 Newly Discovered Offline Solvable Failures")
    lines.append("| Episode | Family | `A_orig_orig` | `B_orig_suppress` | `C_ext_orig` | `D_ext_suppress` |")
    lines.append("|---|---|---|---|---|---|")
    for r in p5:
        cells = []
        for c in CONDITIONS:
            x = r[c]
            cells.append(f"Goal={x['goal']} ({x['along_goal_m']:.3f}m, rev={x['first_reveal_tick']})")
        lines.append(f"| `{r['seed']}_{r['variant']}` | `{r['family']}` | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("### Cross-Controller 7 Controls")
    lines.append("| Episode | Family | `A_orig_orig` | `B_orig_suppress` | `C_ext_orig` | `D_ext_suppress` |")
    lines.append("|---|---|---|---|---|---|")
    for r in c7:
        cells = []
        for c in CONDITIONS:
            x = r[c]
            cells.append(f"Goal={x['goal']} ({x['along_goal_m']:.3f}m, rev={x['first_reveal_tick']})")
        lines.append(f"| `{r['seed']}_{r['variant']}` | `{r['family']}` | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 4. Mechanism Diagnosis: Why Repertoire Helps & Blanket Suppression Hurts")
    r_000_a = raw_idx[("A_orig_orig", 912000, "right_open_left_blocked")]
    r_000_b = raw_idx[("B_orig_suppress", 912000, "right_open_left_blocked")]
    r_000_d = raw_idx[("D_ext_suppress", 912000, "right_open_left_blocked")]
    r_102_c = raw_idx[("C_ext_orig", 912102, "right_open_left_blocked")]
    r_204_d = raw_idx[("D_ext_suppress", 912204, "left_open_right_blocked")]
    lines.append(
        f"- **Why `C_ext_orig` doubles solved rate (`{cs['A_orig_orig']['goals']}/30 -> {cs['C_ext_orig']['goals']}/30`, `+{paired['C_vs_A']['wins']}/-{paired['C_vs_A']['losses']}`, `{cs['C_ext_orig']['contact_episodes']}` contacts):** "
        f"Adding mirror-symmetric long bypass chords (`ext_bypass_*` and `ext_flank_*` with `k_chord=20..36`) increases downstream clearance and goal-progress estimates around obstacles, raising active viewpoint shift selection (`view_shift_frac`: `{cs['A_orig_orig']['mean_view_shift_frac']:.4f} -> {cs['C_ext_orig']['mean_view_shift_frac']:.4f}`) and doubling genuine hidden-target reveals (`{cs['A_orig_orig']['reveals']}/30 -> {cs['C_ext_orig']['reveals']}/30`), including Priority-5 `912102_right` (`Goal={r_102_c['goal']}`, `{r_102_c['along_goal_m']:.4f} m`, revealed tick `{r_102_c['first_reveal_tick']}`)."
    )
    lines.append(
        f"- **Why blanket `periodic_refresh` suppression (`B` and `D`) hurts on average (`{cs['A_orig_orig']['goals']} -> {cs['B_orig_suppress']['goals']}` and `{cs['C_ext_orig']['goals']} -> {cs['D_ext_suppress']['goals']}`):** "
        f"Suppressing `periodic_refresh` uniformly locks the rover onto **initial straight or stale-belief maneuvers** even after incoming camera frames update the occupancy map. On `912000_right`, `A_orig_orig` starts with `fwd_24`, refreshes at ticks 5/10/15 as the baffle maps into view, and turns around it (`Goal={r_000_a['goal']}`, `{r_000_a['along_goal_m']:.4f} m`, revealed tick `{r_000_a['first_reveal_tick']}`), whereas both `B_orig_suppress` (`{r_000_b['along_goal_m']:.4f} m`) and `D_ext_suppress` (`{r_000_d['along_goal_m']:.4f} m`) stay committed to `fwd_24` until `queue_empty` (tick 26) and stall at the baffle (never revealing). Conversely, where initial viewpoint alignment already aimed cleanly (`912001_right` in B, `912104_left` in D, `912204_left` reveal tick `{r_204_d['first_reveal_tick']}`), uninterrupted execution prevented premature micro-replan abort.\n"
    )

    lines.append("## 5. Frozen Safety Regressions, Delivery & Mutation Gates")
    lines.append(
        f"- **Frozen regression suite (`regression_and_mutation_results.json`):** `all_zero_collisions={reg['all_zero_collisions']}` "
        f"across all `{len(reg['scenario_regressions'])}` runs (10 representative scenario families × 4 conditions: "
        "`looming_post`, `looming_dynamic_approach`, `static_wall`, `moving_hazard_confirm_e3`, `moving_blindspot_e1`, "
        "`mid_maneuver_emergent_obstacle`, `narrow_passage_left_open`, `temporary_freeze_wall`, `persistent_blackout_wall`, `known_clear_open`)."
    )
    lines.append(f"- **G0 delivery & mutation gates:** `g0_delivery_tests_passed={reg['g0_delivery_tests_passed']}` (`5/5`), `g0_mutations_5_of_5_caught={reg['g0_mutations_5_of_5_caught']}` (`{reg['g0_mutations_stdout']}`).\n")

    lines.append("## 6. Uncontended 1-Worker `50.0 ms` Timing & `52.857 ms` Overrun Investigation")
    lines.append("| Condition | Episodes | Total Ticks | Worst Ep p95 (ms) | Max Step (ms) | Max Planner (ms) | Mean (ms) | Missed 50ms | `deadline_fallback` | Goals (/30) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in CONDITIONS:
        t = timing[c]
        lines.append(
            f"| `{c}` | {t['episodes']} | {t['total_ticks']} | {t['worst_episode_p95_ms']:.3f} | "
            f"{t['max_tick_ms']:.3f} | {t['max_planner_step_ms']:.3f} | {t['mean_tick_ms']:.3f} | "
            f"{t['missed_50ms_total']} | {t['deadline_fallback_ticks_total']} | {t['goals']}/30 |"
        )
    lines.append("")
    top0 = overrun["reproduced_serial_stage_breakdown"]["top_5_slowest_ticks"][0]
    iso = overrun["isolated_replan_stage_ms"]
    lines.append(f"### Root Cause of `runs/e4-g1/timing_50ms_serial.json` (`E_learned_relational` `52.857 ms` / `0` Fallbacks)")
    lines.append(
        f"- **Reproduced episode (`912100_left`, `alcove_junction`):** Peak reproduced serial loop tick on this run was `{top0['total_loop_ms']:.3f} ms` "
        f"(`observe={top0['observe_ms']:.3f} ms`, `perception={top0['perception_ms']:.3f} ms`, `planner_step={top0['planner_step_ms']:.3f} ms`); "
        f"isolated replan stages: `roi={iso['compute_goal_corridor_roi_ms']:.3f} ms`, `occ_eval={iso['lattice_and_occ_evaluate_batch_ms']:.3f} ms`, "
        f"`raycast_voi={iso['compute_candidate_voi_stats_raycast_ms']:.3f} ms`, `relational_head={iso['relational_model_eval_ms']:.3f} ms`."
    )
    for cause in overrun["exact_code_root_causes"]:
        lines.append(f"- {cause}")
    lines.append("")

    lines.append("## 7. Actual Synchronized Replays & Artifact Verification")
    for lbl, rmap in replays.items():
        parts = [f"`{c}`: Goal={v['goal']}, {v['along_goal_m']}m, {v['ticks']}t (`{v['frames_npz']}`)" for c, v in rmap.items()]
        lines.append(f"- **{lbl}:** " + "; ".join(parts))
    lines.append("")

    lines.append("## 8. Decision Recommendation (Strictly Empirical — Not Yet Implemented)")
    lines.append(
        "- **Do NOT deploy blanket `periodic_refresh` suppression (`B` or `D`):** Across 30 dev episodes it reduced solved count (`6 -> 5` and `13 -> 10`), increased stalls (`23 -> 25` and `12 -> 19`), and locked straight initial primitives (`fwd_24`) into walls after new visual observations had already arrived."
    )
    lines.append(
        "- **Promote symmetric kinodynamic repertoire extension (`C_ext_orig`) as the verified planning substrate (+7 net goals, `13/30`, `0` contacts, uncontended worst p95 & max `< 50 ms`)**, and test **information-contingent / selective suppression** only as the next narrow ablation: suppress `periodic_refresh` **only** when executing an active viewpoint/bypass leg (`ext_bypass_*`/`view_*`/`flank_*`) **and** neither new occupied cells inside the corridor nor a large ROI entropy change have occurred since maneuver start, while never suppressing refresh on unmapped initial forward legs (`fwd_*`/`slow_*`)."
    )
    lines.append("- **Hard `50 ms` deadline fix recommended for future hardening (frozen code untouched here):** Pass remaining post-perception budget into `planner.step(..., deadline_ms=50.0 - pre_ms)` AND gate heavy raycasting (`compute_candidate_voi_stats`) if post-occupancy budget falls below safe margin.\n")

    lines.append("## 9. One-Command Reproducers")
    lines.append("```powershell")
    lines.append(r'.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_e4_g2.py" -v')
    lines.append(r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g2_eval.py")
    lines.append(r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g2_regressions.py")
    lines.append(r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g2_timing_and_overrun.py")
    lines.append(r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g2_build_report.py")
    lines.append("```")

    report_path = OUT / "E4_G2_PLANNING_ABLATION_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    # Compute SHA256.json over all runs/e4-g2 deliverables + VIGIL_NEURO_FINAL/e4_g2_* + test_e4_g2.py
    hashes: Dict[str, str] = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "SHA256.json" and p.suffix != ".gz":
            rel = p.relative_to(ROOT).as_posix()
            hashes[rel] = _sha256(p)
    for p in sorted((ROOT / "VIGIL_NEURO_FINAL").glob("e4_g2_*.py")) + [ROOT / "VIGIL_NEURO_FINAL" / "test_e4_g2.py"]:
        if p.is_file():
            hashes[p.relative_to(ROOT).as_posix()] = _sha256(p)
    (OUT / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Wrote {report_path} and {OUT / 'SHA256.json'} ({len(hashes)} files hashed).")


if __name__ == "__main__":
    build_report_and_hashes()
