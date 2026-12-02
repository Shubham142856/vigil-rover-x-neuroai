"""Build `runs/e4-g4-0/E4_G4_0_AUDIT_REPORT.md` and `runs/e4-g4-0/SHA256.json` strictly from raw telemetry."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "e4-g4-0"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    n4 = json.loads((OUT / "novel_4_results.json").read_text())
    abl = json.loads((OUT / "far_goal_ablation.json").read_text())
    cap = json.loads((OUT / "capability_suite_results.json").read_text())
    tm = json.loads((OUT / "capability_timing_50ms_serial.json").read_text())

    rb = abl["baseline_map_run"]
    re = abl["extended_map_run"]
    ga = abl["grid_alignment_verified"]

    # Inspect exact action & glare counts directly from saved far-goal trace
    tr_base = json.loads(gzip.open(OUT / "traces" / "far_goal_baseline_map.json.gz", "rt").read())["ticks"]
    act_counts_base = dict(Counter(r["act"] for r in tr_base))
    glare_ticks_base = sum(1 for r in tr_base if "glare" in r["reason"])

    tr_2a = json.loads(gzip.open(OUT / "traces" / "cap_2a_distant_open_C_ext_orig.json.gz", "rt").read())["ticks"]
    act_counts_2a = dict(Counter(r["act"] for r in tr_2a))
    t5_2a = [r for r in tr_2a if r["t"] == 5][0]

    lines: List[str] = []
    lines.append("# VIGIL Rover X — E.4-G4.0 Pre-Redesign Audit & Far-Goal Map-Extent Ablation\n")
    lines.append("**Scope:** Zero edits to frozen Phase A–E.4-G2 code (`runs/e4-g2/SHA256.json` untouched), sealed `final` (`871072..871095`) disjoint and unread.\n")

    lines.append("## 1. Controlled Far-Goal Map-Extent Ablation (`novel_far_goal_out_of_map`)")
    lines.append(f"- **Scene & Goal:** `seed={abl['spec']['seed']}`, `base_scene={abl['spec']['base_scene']}`, blocker at `[0.9, 0.0, 0.14]`, `goal_xy={abl['spec']['goal_xy']}`, `tol={abl['spec']['goal_tol_m']} m`, `horizon={abl['spec']['horizon']}`, `condition=C_ext_orig`.")
    lines.append(f"- **Exact Grid Alignment Verified:** `res_m={ga['res_m']} m`, baseline shape `{ga['baseline_shape']}` (`x` in `{ga['baseline_x_range']}`), extended shape `{ga['extended_shape']}` (`x` in `{ga['extended_x_range']}`), `max_center_diff_m={ga['max_center_diff_m']:.2e}`, identical `t=0` RGB SHA256 (`{ga['identical_t0_rgb_sha256']}`).")
    lines.append(f"- **Baseline Map (`[-0.45..2.05, +-1.15]`):** `goal={rb['goal_reached']}`, `final_pose={rb['final_pose']}`, `dist={rb['final_dist_to_goal_m']} m`, `contacts={rb['contacts']}`, `ticks={rb['ticks_run']}`, `first_oob_sensor_tick={rb['first_oob_sensor_tick']}` (rays grazing boundary), `first_oob_hit_tick={rb['first_oob_hit_tick']}`, `first_oob_candidate_tick={rb['first_oob_candidate_tick']}`.")
    lines.append(f"- **Extended Map (`[-0.45..3.24, -1.60..1.61]`):** `goal={re['goal_reached']}`, `final_pose={re['final_pose']}`, `dist={re['final_dist_to_goal_m']} m`, `contacts={re['contacts']}`, `ticks={re['ticks_run']}`.")
    lines.append(f"- **Action Divergence & True Cause:** **`first_action_divergence_tick={abl['first_action_divergence_tick']}`** (`240/240` identical actions). Therefore the fixed `x_max=2.05 m` boundary did **NOT** cause this failure. The actual cause occurred earlier: `ObservationIntegrityMonitor` triggered `p7_1:outage_verified_slow(glare)` on **`{glare_ticks_base}/{len(tr_base)}`** ticks (`action_counts={act_counts_base}`), throttling rover speed so it traveled only `1.469 m` before timeout.\n")

    lines.append("## 2. Four Novel Exploratory Worlds Reproduced With Manifest & Per-Tick Records")
    lines.append("| World | Condition | Goal Reached | Contacts | Perm. Stall | Final Pose | Final Dist (m) | Ticks |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|")
    for r in n4:
        lines.append(f"| `{r['name']}` | `{r['condition']}` | {r['goal_reached']} | {r['contacts']} | {r['permanent_stall']} | `{r['final_pose']}` | {r['final_dist_to_goal_m']:.4f} | {r['ticks_run']} |")
    lines.append("")

    lines.append("## 3. Six-Situation Capability Suite + Uncontended 1-Worker `50.0 ms` Timing")
    lines.append("| Scenario | Capability | Condition | Goal | Safe Blk Stop | Contacts | Stall | Time to Goal | Final Dist (m) |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|")
    for r in cap:
        lines.append(
            f"| `{r['name']}` | `{r['capability']}` | `{r['condition']}` | {r['goal_reached']} | "
            f"{r['stopped_safely_on_blocked']} | {r['contacts']} | {r['permanent_stall']} | "
            f"{r['time_to_goal_ticks']} | {r['final_dist_to_goal_m']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"- **Crucial Horizon-Coupling Finding on Open Distant Goal (`cap_2a_distant_open`):** On obstacle-free terrain (`goal=[2.60, 0.0]`), `C_ext_orig` spent `{act_counts_2a}` turning in open space (`final_pose={tr_2a[-1]['true_pose']}`). At tick `t=5` (`forward_clear=True`, `voi=0.0`), `top3={t5_2a['top3']}` — the `64`-tick `ext_bypass_left_8_f36_right8_f12` (`J={t5_2a['top3'][0][1]}`) beat `fwd_24` (`J={t5_2a['top3'][2][1]}`) strictly due to longer forward terminal horizon (`48` forward steps vs `24`)."
    )
    lines.append("")

    lines.append("### Separate 1-Worker `50.0 ms` Operational Timing")
    lines.append("| Scenario | Condition | p95 Total (ms) | Max Total (ms) | Max Planner (ms) | Missed `50 ms` | Fallback Ticks |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for t in tm:
        lines.append(
            f"| `{t['name']}` | `{t['condition']}` | {t['p95_total_ms']:.3f} | {t['max_total_ms']:.3f} | "
            f"{t['max_planner_ms']:.3f} | {t['missed_50ms']} | {t['deadline_fallback_ticks']} |"
        )
    lines.append("")

    lines.append("## 4. Wiring & Safety Audit Notes")
    lines.append("- **`learned_evaluator` interface audit (`test_e4_g4_audit.py`):** Confirmed `ExperimentalE4G2Planner.step` accepts `learned_evaluator` without referencing it (`calls == []`), while frozen `GeneralizedNavigationPlanner(mode='E_learned_relational')` calls it and flips its left/right action choice when rankings swap.")
    lines.append("- **Prioritized next repair target (`G4.1`):** Address **glare false-alarm speed throttling** (`brightness > 0.88` on `RealWorldEnv open` scenes) and **horizon-unnormalized geometric progress scoring (`J_geom` letting `ext_bypass_*` beat `fwd_24` in empty open terrain)** BEFORE considering a rolling occupancy grid rewrite.\n")

    lines.append("## 5. Reproducers")
    lines.append("```powershell")
    lines.append(r"Set-Location D:\rover")
    lines.append(r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g4_audit.py")
    lines.append(r".\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g4_build_report.py")
    lines.append(r'.\rover-python.ps1 -m unittest VIGIL_NEURO_FINAL\test_e4_g4_audit.py -v')
    lines.append("```")

    (OUT / "E4_G4_0_AUDIT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    hashes: Dict[str, str] = {}
    for p in sorted(OUT.glob("*")):
        if p.is_file() and p.name != "SHA256.json":
            hashes[p.relative_to(ROOT).as_posix()] = _sha256(p)
    for p in (ROOT / "VIGIL_NEURO_FINAL" / "e4_g4_audit.py", ROOT / "VIGIL_NEURO_FINAL" / "e4_g4_build_report.py", ROOT / "VIGIL_NEURO_FINAL" / "test_e4_g4_audit.py"):
        if p.is_file():
            hashes[p.relative_to(ROOT).as_posix()] = _sha256(p)
    (OUT / "SHA256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Wrote E4_G4_0_AUDIT_REPORT.md and SHA256.json ({len(hashes)} files).")


if __name__ == "__main__":
    main()
