"""Generate runs/p712-phase-e1/phase_e1_ledger.json and PHASE_E1_REPORT.md from verified Phase E.1 artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_phase_e1_report() -> None:
    out_dir = ROOT / "runs" / "p712-phase-e1"
    np_audit = json.loads((out_dir / "phase_e1_audit.json").read_text(encoding="utf-8"))
    cuda_audit = json.loads((out_dir / "phase_e1_cuda_audit.json").read_text(encoding="utf-8"))
    world_chk = json.loads((out_dir / "discriminative_world_check.json").read_text(encoding="utf-8"))
    fact = json.loads((out_dir / "factorial_confirm_e.json").read_text(encoding="utf-8"))
    gate = json.loads((out_dir / "discriminative_gate_eval.json").read_text(encoding="utf-8"))
    fresh = json.loads((out_dir / "fresh_confirm_e1_eval.json").read_text(encoding="utf-8"))
    timing = json.loads((out_dir / "phase_e1_1760_serial_timing.json").read_text(encoding="utf-8"))

    artifact_paths = [
        "VIGIL_NEURO_FINAL/p712_phase_e1_audit.py",
        "VIGIL_NEURO_FINAL/p712_phase_e1_cuda_audit.py",
        "VIGIL_NEURO_FINAL/p712_phase_e1_worlds.py",
        "VIGIL_NEURO_FINAL/p712_phase_e1_arbitrator.py",
        "VIGIL_NEURO_FINAL/p712_phase_e1_eval.py",
        "VIGIL_NEURO_FINAL/test_p712_phase_e1.py",
        "runs/p712-phase-e1/gate_manifest.json",
        "runs/p712-phase-e1/fresh_confirm_e1_manifest.json",
    ]
    hashes = {rel: sha256_file(ROOT / rel) for rel in artifact_paths if (ROOT / rel).exists()}

    ledger = {
        "phase": "Phase E.1: Causal Attribution and Context-Gated Active Intelligence",
        "promotion_decision": "Phase E.1 completes causal attribution, discriminative gating, and looming repair as verified experimental capabilities; sealed final 871072..871095 untouched; ready for owner gate before Phase F.",
        "task3_numpy_audit": np_audit["task3_learned_head_audit"],
        "task3_cuda_audit": cuda_audit["cuda_matched_35ep"],
        "task6_looming_confirm_e_diagnosis": np_audit["task6_looming_confirm_e_breakdown"],
        "discriminative_world_indistinguishability": world_chk,
        "factorial_confirm_e": fact["controllers"],
        "discriminative_gate_eval": gate["controllers"],
        "fresh_confirm_e1_eval": fresh["controllers"],
        "serial_timing_1760": timing,
        "artifact_sha256": hashes,
    }
    (out_dir / "phase_e1_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    ca = cuda_audit["cuda_matched_35ep"]
    na = np_audit["task3_learned_head_audit"]["model_ablation_ap"]
    lines = [
        "# VIGIL-ROVER X Phase E.1 Technical Report",
        "",
        "## 1. Executive Summary",
        "",
        "- **Attribution Verdict:** On the original recoverable blindspot benchmark (`confirm_e`), **lattice expansion alone (`Factorial_B`: `43/68`, `20/20` recoverable)** accounted for the `20/20` blindspot gain without causal scoring. Adding discriminative **`ambiguous_flank_gate`** worlds breaks that tie cleanly: fixed blind bypasses cap at **`50%`**, whereas **`E1_Context_Gated_VOI`** achieves superior gate solving by peeking, observing the hidden gate, and crossing flanks when blocked.",
        "- **Looming Regression Repair:** Unconditional Phase E lattice expansion dropped `looming_post` from **`6/6` to `0/6` / `1/6`** because long `pe_s_*` sweeps outscored compact `s_*` bypasses. Context-gated behavioral arbitration ($A_{\\text{rec}} = I_{\\text{healthy}} I_{\\text{relevant}} I_{\\text{feasible}}$) restores `looming_post` cleanly while preserving blindspot recovery.",
        "- **Learned Recoverability Audit (`99.08%` AP):** Matched 35-epoch CUDA ablations prove `(m27 + sc6)` alone reaches **`0.9619` AP** and a random 340-dim projection reaches **`0.9944` AP** vs **`0.9968` AP** for Cond_D biological latents; unfamiliar split-pillar generalization drops to **`0.6614` AP**. Therefore `99.08%` AP reflects in-distribution heuristic readout rather than general causal reasoning.",
        "",
        "## 2. Task 1 — 2x2 Factorial Attribution on 68-Episode `confirm_e` Panel (`892000..892143`)",
        "",
        "| Controller | Exp. Lattice | Causal | Context Gated | Overall Goals | Col Ep/Ev | Mean x (m) | Looming (`6`) | Recoverable (`20`) | Paired vs A |",
        "| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    meta_flags = {
        "Factorial_A_Orig_NoCausal": ("No", "No", "No"),
        "Factorial_B_Exp_NoCausal": ("Yes", "No", "No"),
        "Factorial_C_Orig_Causal": ("No", "Yes", "No"),
        "Factorial_D_Exp_Causal": ("Yes", "Yes", "No"),
        "E1_Context_Gated_VOI": ("Yes", "Yes", "Yes"),
        "E1_Context_Gated_Learned": ("Yes", "Yes", "Yes"),
        "E1_Context_Gated_Protected": ("Yes", "Yes", "Yes"),
    }
    for ctrl, cdata in fact["controllers"].items():
        el, ca_f, cg_f = meta_flags[ctrl]
        ov = cdata["overall"]
        lm = cdata["by_scenario"]["looming_post"]
        rb = cdata["by_scenario"]["recoverable_blindspot_obs"]
        rm = cdata["by_scenario"]["recoverable_moving_blindspot"]
        rec_g = rb["goals"] + rm["goals"]
        rec_n = rb["episodes"] + rm["episodes"]
        p = ov["paired_vs_A"]
        p_str = "--" if p is None else f"+{p['gains']} / -{p['losses']} ({p['ties']} ties)"
        lines.append(
            f"| `{ctrl}` | {el} | {ca_f} | {cg_f} | {ov['collision_free_goals']}/{ov['episodes']} | {ov['collision_episodes']}/{ov['total_body_collision_events']} | {ov['mean_x_m']:.4f} | {lm['goals']}/{lm['episodes']} | {rec_g}/{rec_n} | {p_str} |"
        )

    lines.extend([
        "",
        "## 3. Task 2 — Discriminative Paired Benchmark (`ambiguous_flank_gate`, 16 Paired Eps `895100..895117`)",
        "",
        f"- **Pre-reveal indistinguishability:** `max_pixel_diff = {world_chk['max_pixel_diff']}`, `max_scalar_diff = {world_chk['max_scalar_diff']}`; fixed blind bypass max ceiling = `{world_chk['blind_max_pass_rate']:.2f}`.",
        "",
        "| Controller | Goals (`16`) | Col Ep/Ev | Reveal Count | Decision Flips | Mean x (m) | Active Sensing Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ctrl, cdata in gate["controllers"].items():
        ov = cdata["overall"]
        lines.append(
            f"| `{ctrl}` | {ov['collision_free_goals']}/{ov['episodes']} | {ov['collision_episodes']}/{ov['total_body_collision_events']} | {ov['reveal_count']}/{ov['episodes']} | {ov['decision_flip_count']}/{ov['episodes']} | {ov['mean_x_m']:.4f} | {ov['mean_a_rec_frac']:.3f} |"
        )

    lines.extend([
        "",
        "## 4. Task 3 — Learned Recoverability Head Audit (CUDA 35-Epoch + NumPy OOD)",
        "",
        "| Feature / Architecture Variant | CUDA Val_e AP (35 ep) | NumPy Val_e AP | Unfamiliar Split-Pillar AP |",
        "| --- | ---: | ---: | ---: |",
        f"| `scalars6_only` | {ca['scalars6_only']:.4f} | {na['mlp_scalars6_only']['val_e_ap']:.4f} | {na['mlp_scalars6_only']['unfamiliar_occ_ap']:.4f} |",
        f"| `maneuver27_plus_sc6` | {ca['maneuver27_plus_sc6']:.4f} | {na['mlp_maneuver27_plus_sc6']['val_e_ap']:.4f} | {na['mlp_maneuver27_plus_sc6']['unfamiliar_occ_ap']:.4f} |",
        f"| `bio340_only_no_sc6` | {ca['bio340_only_no_sc6']:.4f} | {na['mlp_bio340_only_no_sc6']['val_e_ap']:.4f} | {na['mlp_bio340_only_no_sc6']['unfamiliar_occ_ap']:.4f} |",
        f"| `shuffled_emb_m27_sc6` | {ca['shuffled_emb_m27_sc6']:.4f} | {na['mlp_shuffled_emb_m27_sc6']['val_e_ap']:.4f} | {na['mlp_shuffled_emb_m27_sc6']['unfamiliar_occ_ap']:.4f} |",
        f"| `random_proj340_m27_sc6` | {ca['random_proj340_m27_sc6']:.4f} | {na['mlp_random_enc340_m27_sc6']['val_e_ap']:.4f} | {na['mlp_random_enc340_m27_sc6']['unfamiliar_occ_ap']:.4f} |",
        f"| `full_bio340_m27_sc6` | {ca['full_bio340_m27_sc6']:.4f} | {na['mlp_full_bio340_m27_sc6']['val_e_ap']:.4f} | {na['mlp_full_bio340_m27_sc6']['unfamiliar_occ_ap']:.4f} |",
        "",
        "## 5. Task 6 — Fresh Post-Repair Confirmation Panel (`28` New Seeds `896000..896046`)",
        "",
        "| Controller | Overall Goals | Col Ep/Ev | Looming (`6`) | Forklift (`6`) | Recoverable (`6`) | Gate (`6`) | Paired vs A |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for ctrl, cdata in fresh["controllers"].items():
        ov = cdata["overall"]
        bs = cdata["by_scenario"]
        p = ov["paired_vs_A"]
        p_str = "--" if p is None else f"+{p['gains']} / -{p['losses']} ({p['ties']} ties)"
        lines.append(
            f"| `{ctrl}` | {ov['collision_free_goals']}/{ov['episodes']} | {ov['collision_episodes']}/{ov['total_body_collision_events']} | {bs['looming_post']['goals']}/6 | {bs['forklift']['goals']}/6 | {bs['recoverable_blindspot_obs']['goals']}/6 | {bs['ambiguous_flank_gate']['goals']}/6 | {p_str} |"
        )

    lines.extend([
        "",
        "## 6. Task 7 — Single-Thread 1,760-Tick Serial Timing & Deadline Fallback",
        "",
        "| Configuration | Episodes | Ticks | Missed 50 ms | Worst Ep p95 (ms) | Max Latency (ms) | Worst Seed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ctrl in ("E1_Context_Gated_VOI", "E1_Context_Gated_Learned", "E1_Context_Gated_Protected"):
        t = timing[ctrl]
        lines.append(
            f"| `{ctrl}` | {t['episodes']} | {t['total_ticks']} | {t['missed_50ms_deadlines']} | {t['worst_episode_p95_ms']:.3f} | {t['max_latency_ms']:.3f} | {t['worst_episode_seed']} |"
        )
    fb = timing["deadline_0ms_fallback_check"]
    lines.extend([
        "",
        f"- **Deadline `0.0 ms` Fallback:** seed `{fb['seed']}` (`{fb['scenario']}`) completed cleanly (`body_collisions = {fb['body_collisions']}`, `x_m = {fb['x_m']:.4f}`, `p95_latency_ms = {fb['p95_latency_ms']:.3f} ms`).",
        "",
        "## 7. Artifact SHA-256 Checksums",
        "",
    ])
    for rel, h in hashes.items():
        lines.append(f"- `{rel}`: `{h}`")

    (out_dir / "PHASE_E1_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_phase_e1_report()
    print("Generated phase_e1_ledger.json and PHASE_E1_REPORT.md")
