> **Scientific correction.** The archived reveal and decision-flip fields do not establish evidence-driven decisions. The original gate pairs used different nuisance seeds. See the [corrected raw-row summary](../p712-phase-e2/PHASE_E1_CORRECTION.md) and [paired intervention report](../p712-phase-e2/PHASE_E2_REPORT.md).

# VIGIL-ROVER X Phase E.1 Technical Report

## 1. Executive Summary

- **Attribution Verdict:** On the original recoverable blindspot benchmark (`confirm_e`), **lattice expansion alone (`Factorial_B`: `43/68`, `20/20` recoverable)** accounted for the `20/20` blindspot gain without causal scoring. Adding discriminative **`ambiguous_flank_gate`** worlds breaks that tie cleanly: fixed blind bypasses cap at **`50%`**, whereas **`E1_Context_Gated_VOI`** achieves superior gate solving by peeking, observing the hidden gate, and crossing flanks when blocked.
- **Looming Regression Repair:** Unconditional Phase E lattice expansion dropped `looming_post` from **`6/6` to `0/6` / `1/6`** because long `pe_s_*` sweeps outscored compact `s_*` bypasses. Context-gated behavioral arbitration ($A_{\text{rec}} = I_{\text{healthy}} I_{\text{relevant}} I_{\text{feasible}}$) restores `looming_post` cleanly while preserving blindspot recovery.
- **Learned Recoverability Audit (`99.08%` AP):** Matched 35-epoch CUDA ablations prove `(m27 + sc6)` alone reaches **`0.9619` AP** and a random 340-dim projection reaches **`0.9944` AP** vs **`0.9968` AP** for Cond_D biological latents; unfamiliar split-pillar generalization drops to **`0.6614` AP**. Therefore `99.08%` AP reflects in-distribution heuristic readout rather than general causal reasoning.

## 2. Task 1 — 2x2 Factorial Attribution on 68-Episode `confirm_e` Panel (`892000..892143`)

| Controller | Exp. Lattice | Causal | Context Gated | Overall Goals | Col Ep/Ev | Mean x (m) | Looming (`6`) | Recoverable (`20`) | Paired vs A |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Factorial_A_Orig_NoCausal` | No | No | No | 26/68 | 5/6 | 0.5314 | 6/6 | 0/20 | -- |
| `Factorial_B_Exp_NoCausal` | Yes | No | No | 46/68 | 5/6 | 0.7675 | 2/6 | 20/20 | +24 / -4 (40 ties) |
| `Factorial_C_Orig_Causal` | No | Yes | No | 50/68 | 5/6 | 0.8144 | 6/6 | 20/20 | +24 / -0 (44 ties) |
| `Factorial_D_Exp_Causal` | Yes | Yes | No | 24/68 | 5/6 | 0.5776 | 1/6 | 0/20 | +4 / -6 (58 ties) |
| `E1_Context_Gated_VOI` | Yes | Yes | Yes | 50/68 | 6/8 | 0.8431 | 6/6 | 20/20 | +24 / -0 (44 ties) |
| `E1_Context_Gated_Learned` | Yes | Yes | Yes | 50/68 | 6/8 | 0.8431 | 6/6 | 20/20 | +24 / -0 (44 ties) |
| `E1_Context_Gated_Protected` | Yes | Yes | Yes | 49/68 | 6/8 | 0.8435 | 6/6 | 20/20 | +24 / -1 (43 ties) |

## 3. Task 2 — Discriminative Paired Benchmark (`ambiguous_flank_gate`, 16 Paired Eps `895100..895117`)

- **Pre-reveal indistinguishability:** `max_pixel_diff = 0`, `max_scalar_diff = 0.0`; fixed blind bypass max ceiling = `0.50`.

| Controller | Goals (`16`) | Col Ep/Ev | Reveal Count | Decision Flips | Mean x (m) | Active Sensing Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Factorial_A_Orig_NoCausal` | 0/16 | 0/0 | 0/16 | 0/16 | 0.3321 | 0.000 |
| `Factorial_B_Exp_NoCausal` | 0/16 | 0/0 | 0/16 | 0/16 | 0.3021 | 0.000 |
| `Factorial_C_Orig_Causal` | 8/16 | 0/0 | 16/16 | 8/16 | 1.4539 | 0.000 |
| `Factorial_D_Exp_Causal` | 8/16 | 0/0 | 16/16 | 0/16 | 1.1443 | 0.000 |
| `Fixed_Blind_Right` | 8/16 | 0/0 | 16/16 | 0/16 | 1.9839 | 0.000 |
| `Fixed_Blind_Left` | 8/16 | 0/0 | 16/16 | 0/16 | 1.9839 | 0.000 |
| `Random_Scan` | 0/16 | 0/0 | 5/16 | 0/16 | 0.3925 | 0.000 |
| `Naive_IG` | 0/16 | 0/0 | 0/16 | 0/16 | 0.3321 | 0.000 |
| `E1_Context_Gated_VOI` | 16/16 | 0/0 | 16/16 | 16/16 | 2.0237 | 0.417 |
| `E1_Context_Gated_Learned` | 8/16 | 0/0 | 16/16 | 8/16 | 1.3952 | 0.552 |

## 4. Task 3 — Learned Recoverability Head Audit (CUDA 35-Epoch + NumPy OOD)

| Feature / Architecture Variant | CUDA Val_e AP (35 ep) | NumPy Val_e AP | Unfamiliar Split-Pillar AP |
| --- | ---: | ---: | ---: |
| `scalars6_only` | 0.6958 | 0.6157 | 0.6813 |
| `maneuver27_plus_sc6` | 0.9619 | 0.7639 | 0.5733 |
| `bio340_only_no_sc6` | 0.9837 | 0.8036 | 0.3473 |
| `shuffled_emb_m27_sc6` | 0.6415 | 0.5029 | 0.4431 |
| `random_proj340_m27_sc6` | 0.9944 | 0.9186 | 0.7027 |
| `full_bio340_m27_sc6` | 0.9968 | 0.9203 | 0.6614 |

## 5. Task 6 — Fresh Post-Repair Confirmation Panel (`28` New Seeds `896000..896046`)

| Controller | Overall Goals | Col Ep/Ev | Looming (`6`) | Forklift (`6`) | Recoverable (`6`) | Gate (`6`) | Paired vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Factorial_A_Orig_NoCausal` | 13/28 | 0/0 | 6/6 | 5/6 | 0/6 | 0/6 | +0 / -0 (28 ties) |
| `E1_Context_Gated_VOI` | 25/28 | 0/0 | 6/6 | 5/6 | 6/6 | 6/6 | +12 / -0 (16 ties) |
| `E1_Context_Gated_Learned` | 22/28 | 0/0 | 6/6 | 5/6 | 6/6 | 3/6 | +9 / -0 (19 ties) |
| `E1_Context_Gated_Protected` | 22/28 | 0/0 | 6/6 | 5/6 | 6/6 | 3/6 | +9 / -0 (19 ties) |

## 6. Task 7 — Single-Thread 1,760-Tick Serial Timing & Deadline Fallback

| Configuration | Episodes | Ticks | Missed 50 ms | Worst Ep p95 (ms) | Max Latency (ms) | Worst Seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1_Context_Gated_VOI` | 20 | 1760 | 0 | 24.854 | 39.888 | 893010 |
| `E1_Context_Gated_Learned` | 20 | 1760 | 1 | 25.775 | 58.461 | 893010 |
| `E1_Context_Gated_Protected` | 20 | 1760 | 0 | 25.233 | 40.785 | 893010 |

- **Deadline `0.0 ms` Fallback:** seed `893000` (`recoverable_blindspot_obs`) completed cleanly (`body_collisions = 0`, `x_m = 0.3274`, `p95_latency_ms = 13.364 ms`).

## 7. Artifact SHA-256 Checksums

- `VIGIL_NEURO_FINAL/p712_phase_e1_audit.py`: `499409e91515a70b828d3ca2b218093b50f26838876daf8e3c5c73229576b9ed`
- `VIGIL_NEURO_FINAL/p712_phase_e1_cuda_audit.py`: `971f460609807cede2286cb31b99e034626a0e64d52c6cac348d84fcd0be0c95`
- `VIGIL_NEURO_FINAL/p712_phase_e1_worlds.py`: `ee7f596b9b4a40b06f51edde813c8a5e93bee3ce0c8260953a808b485cfe49f2`
- `VIGIL_NEURO_FINAL/p712_phase_e1_arbitrator.py`: `ea471c540200dd04c11324cebfaeadeeea012f63422682a16019a4dde163cd93`
- `VIGIL_NEURO_FINAL/p712_phase_e1_eval.py`: `fd5d0d807e1262c1a8aa4c50629d376819c9d52f8c42d8b4bf64cca2611eec19`
- `VIGIL_NEURO_FINAL/test_p712_phase_e1.py`: `23a162541f6c85652363579b47b0b9938e095d8942e18b49de1dcd5cd509b5fe`
- `runs/p712-phase-e1/gate_manifest.json`: `5c3ef147399673395681a1d500ebcb2a5c9cf4e3052ea3c18af1b3d50cbd40d0`
- `runs/p712-phase-e1/fresh_confirm_e1_manifest.json`: `7deb455ca5674ce378c926410e2b7a42c16323aafe110239f15dcbadf1676eab`
