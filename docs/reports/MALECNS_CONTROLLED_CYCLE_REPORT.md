# VIGIL Rover X — Controlled MaleCNS Integration & Learning Cycle Report (Gates 4–8)

**Date:** 2026-12-04  
**Primary Archive:** [runs/controlled-cns-cycle-v1](file:///D:/rover/runs/controlled-cns-cycle-v1/summary.json) ([summary.txt](file:///D:/rover/runs/controlled-cns-cycle-v1/summary.txt), [SHA256.json](file:///D:/rover/runs/controlled-cns-cycle-v1/SHA256.json))  
**Clean Training Dataset:** [runs/p02-clean-dataset-verified](file:///D:/rover/runs/p02-clean-dataset-verified/summary.json)  
**Upstream Closed Gate Reports:** [P0_2_OCCUPANCY_REPORT.md](file:///D:/rover/docs/reports/P0_2_OCCUPANCY_REPORT.md), [MALECNS_IMPLEMENTATION_AUDIT.md](file:///D:/rover/docs/reports/MALECNS_IMPLEMENTATION_AUDIT.md), [SHARED_PREDICTIVE_BELIEF_SPEC.md](file:///D:/rover/docs/reports/SHARED_PREDICTIVE_BELIEF_SPEC.md), [VIGIL_MATHEMATICAL_REGISTRY.md](file:///D:/rover/docs/reports/VIGIL_MATHEMATICAL_REGISTRY.md)

> [!CAUTION]
> **Authorization & Gate Decision: FAIL — NO CONTROLLER PROMOTED.**
> Across one controlled 25-epoch cycle under matched `P0-1 + P0_2b_LocalClear + Phase D` perception, **all 7 learned controllers (3 matched GELU MLPs and 4 MaleCNS connectome variants) underperformed the frozen `Planner_Only` baseline** on `val(36)`, static `controls(12)`, and the single non-tuned held-out `test(48)` pass (`0/48` vs `2/48` collision-free goals). Additionally, **none** of the evaluated arms satisfied a strict `50 ms` hard real-time contract on a 1-worker serial audit (`65.4–91.3 ms` max tick latency). **Zero held-out test tuning or follow-up sweeps were performed.**

---

## 1. Clean Non-Sealed Rollout Dataset Audit (Gate 4)

Collected with [e4_clean_rollout_collector.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_clean_rollout_collector.py) on frozen `P0_2b_LocalClear` + flat-camera `P0-1` + calibrated `ProbabilisticDynamicTracker` ([predictive_belief_interface.py](file:///D:/rover/VIGIL_NEURO_FINAL/predictive_belief_interface.py)):

- **Shapes & Integrity:** `train = 2,868` rows, `val = 1,454` rows, `state_dim = 171` (`155` base + `16` tracker features), `cand_dim = 18` (`14` prefix + `4` Eq. 5 space-time risk features), zero `NaN`s, `ORACLE_KEYS` disjoint (`0` leaks), `SEALED_SEEDS (871072..871095)` excluded, train/val/test seeds disjoint.
- **Training Signal Separation (`train`):** Risk rate `0.1063`, decision-critical fraction `0.8926`, counterfactual risk separation `hold_brake = 0.0712` vs `g41_forward_80 = 0.1738` (`g41_slow_20 = 0.0278`). Pearson correlation of candidate spacetime risk `r_dyn_st` (`C[:, 15]`) with ground-truth collision `Y[:, 0]`: **`r = +0.1551` (`bio`) / `+0.1737` (`conv`)** (`mean bio r_dyn_st | y=1` = `0.5975` vs `y=0` = `0.4025`).
- **Validation Signal Diagnostic (Simpson's Paradox Across Families):** Pooled `val` `r_dyn_st` correlation with `Y[:, 0]` dropped to `-0.0024` (`bio`) / `-0.0277` (`conv`), because `val` mixes two starkly different regimes:
  - `va_alcove_ped` (`604` rows, `risk_rate = 0.2533`): **`r = +0.1683`** positive dynamic correlation (`g41_forward_20` risk `0.2157` vs `hold_brake` `0.0740`).
  - `va_funnel_cross` (`694` rows, `risk_rate = 0.0360`): `r = -0.0107` (few moving contacts because funnel geometry stalls near walls, yet dynamic tracker emits mid-level `r_dyn_st`). Overall static occupancy risk `val_C[:, 14]` correlated **`r = +0.1866`**.

---

## 2. Matched Learning & Calibration (Gate 6 — 25 Epochs, Identical Dataset)

Trained cleanly on `runs/p02-clean-dataset-verified/bio_crossing_clean_dataset.npz` with identical L<->R mirror augmentation ([mirror_crossing_batch](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_interface.py)) and strictly train-only post-hoc Platt logistic calibration `(cal_a, cal_b)` ([malecns_batch_learn.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_batch_learn.py), [e4_controlled_cns_cycle.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_controlled_cns_cycle.py)):

| Arm | Graph / Params | Device (Time) | Best Ep (Val Loss) | Val AP (Best / Ep25) | Val Brier Cal | Val ECE Cal | Prog r | Util r | `g_ij` `[min, mean, max]` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Conventional_MLP` | `171+18 -> 96 -> 32` (`21,347`) | CPU (`2.57 s`) | `0.28792` | `0.6269` | `0.0776` | `0.0560` | `0.5034` | `0.5920` | — |
| `Bio_Full_MLP` | `171+18 -> 96 -> 32` (`21,347`) | CPU (`3.06 s`) | `0.29416` | `0.6619` | `0.0737` | `0.0532` | `0.5033` | `0.5597` | — |
| `Bio_Dir_Ablated_MLP` | `171+18` masked (`21,347`) | CPU (`3.06 s`) | `0.29404` | `0.6290` | `0.0790` | `0.0569` | `0.5444` | `0.5417` | — |
| `MaleCNS_Mode2` | `5,177` nodes / `255,448` edges | RTX 4050 (`47.82 s`) | Ep `3` (`0.37887`) | `0.6233` / `0.6425` | `0.0755` | `0.0379` | `0.5424` | `0.3961` | `[0.7352, 1.0174, 1.3293]` |
| `MaleCNS_Mode3` | `1,674` nodes / `35,057` edges | RTX 4050 (`24.78 s`) | Ep `5` (`0.38030`) | `0.6178` / `0.6392` | `0.0773` | `0.0486` | `0.5797` | `0.4829` | `[0.5872, 1.0655, 1.5885]` |
| `MaleCNS_UntrainedGains` | `5,177` (`freeze_gains=True`) | RTX 4050 (`46.44 s`) | Ep `5` (`0.37591`) | `0.6243` / `0.6291` | `0.0777` | `0.0477` | `0.6210` | `0.4684` | `[1.0, 1.0, 1.0]` |
| `MaleCNS_Rewired` | `5,177` (`rewired_seed=42`) | RTX 4050 (`56.80 s`) | Ep `2` (`0.36725`) | `0.6392` / `0.6751` | `0.0753` | `0.0411` | `0.5744` | `0.4969` | `[0.8365, 1.0033, 1.1816]` |

**Key Training Finding:** Over 25 epochs (`best_val_loss` checkpointing stopped at epochs `2–5`), **both `MaleCNS_UntrainedGains` (`g_ij = 1.0`, `val_loss = 0.37591`) and `MaleCNS_Rewired` (`0.36725`) matched or slightly beat intact `MaleCNS_Mode2` (`0.37887`)** on dataset validation loss, while MLPs beat all MaleCNS models decisively (`val_loss ~0.29`, `util_r ~0.56–0.59` vs `0.40–0.50`). Direct linear candidate adapters (`d_cand`, `c_out`, `b_in`) dominated updates while internal connectome conductance gains `g_ij` barely moved (`mean = 1.0174`).

---

## 3. Pathway Lesion & Restoration Audit (Gate 7 — Converged `MaleCNS_Mode2`)

Acute silencing of annotated circuit populations (plus input-level predictive channels) followed by verified restoration (`set_ablation(None)`):

| Intervention on `MaleCNS_Mode2` | Dataset AP | Brier Cal | Util `r` | `mean|\Delta\text{logit}|` | Closed-Loop `val(36)` Ep Diffs vs Intact | Closed-Loop Contact Eps (Total) | Needless Stops |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_none` (intact) | `0.6233` | `0.0755` | `0.3961` | `0.0` | `0` (`0/36` CF goals) | `21` (`26`) | `36.53` |
| `lesion_lc4_lplc2_looming` | **`0.2759`** | **`0.1292`** | `0.2562` | **`2.01043`** | **`29 / 36`** | `15` (`18`) | `42.19` |
| `lesion_dynamic_predictive_belief` | `0.6113` | `0.0756` | **`0.1916`** | `0.28771` | `31 / 36` | `23` (`26`) | `31.58` |
| `lesion_central_complex_heading` | `0.6174` | `0.0748` | **`0.2356`** | `0.22829` | `24 / 36` | `23` (`23`) | `29.67` |
| `lesion_recurrent_temporal_memory` | `0.6188` | `0.0759` | `0.3213` | `0.09073` | `29 / 36` | `23` (`25`) | `30.03` |
| `lesion_vnc_ascending_feedback` | `0.6227` | `0.0747` | `0.4126` | `0.14788` | `14 / 36` | `23` (`25`) | `31.92` |
| `lesion_t4t5_directional_motion` | `0.6229` | `0.0755` | `0.3952` | **`0.00736`** | **`0 / 36`** | `21` (`26`) | `36.50` |
| `input_zero_predictive_belief` (inputs `[155:171]`, `[14:18]`) | `0.6334` | `0.0690` | `0.3659` | `0.55941` | — | — | — |
| `restored_none` (post-lesion restore) | **`0.6233`** | **`0.0755`** | **`0.3961`** | `max diff = 0.0` | **Exact action match (`True`)** | — | — |

- **`lc4_lplc2_looming` carries the dominant risk pathway** (`AP` collapsed `-0.3474`, `mean|Δlogit| = 2.01`), while **`dynamic_predictive_belief`** and **`central_complex_heading`** sustain `pred_util` (`0.3961 -> 0.1916 / 0.2356`).
- **Negative finding on biological motion pathway:** `t4t5_directional_motion` had nearly zero effect (`mean|Δlogit| = 0.0074`, **`0/36` closed-loop trajectory changes**), proving the trained Mode 2 connectome did not learn to depend on T4/T5 directional populations.

---

## 4. Closed-Loop Dev, Static Non-Regression, Held-Out Test & Real-Time Timing (Gate 8)

### 4.1 Static Substrate Preservation & Dev (`val(36)` + `controls(12)`)

- **Static Chicanes (`16` held-out `P0_2b_LocalClear` episodes):** `16/16` CF goals (`0` contacts; `16/16` B1 clear, `15/16` B2 clear).
- **Dev `controls(12)` (no moving actors):** `Planner_Only = 9/12` (`0` contacts, `0.0` needless stops), whereas every learned arm stalled extensively: `Bio_Dir_Ablated_MLP = 8/12` (`68.5` stops), `Conventional_MLP = 6/12` (`78.2` stops), `Bio_Full_MLP = 5/12` (`84.4` stops, `1` contact), `MaleCNS_Mode3 = 3/12` (`113.9` stops), `MaleCNS_UntrainedGains = 3/12` (`104.9` stops), `MaleCNS_Mode2 = 1/12` (`113.3` stops, `1` static contact / `4` total), `MaleCNS_Rewired = 1/12` (`142.6` stops).

| Arm | Dev `val(36)` CF (`%`) | Dev `val(36)` Contact Eps (Total / Moving / Static) | Dev Delays (`t`) | Dev `controls(12)` CF | Dev Paired `cf_goal` vs `Planner_Only` `[95% CI]` |
| --- | --- | --- | --- | --- | --- |
| `Planner_Only` | **`4 / 36`** (`11.1%`) | `21` (`27` / `20` mv / `2` st) | `18.31` | **`9 / 12`** | `0.0000` (`[0.0, 0.0]`) |
| `Conventional_MLP` | `2 / 36` (`5.6%`) | `20` (`24` / `20` mv / `5` st) | `17.83` | `6 / 12` | `-0.0556` (`[-0.1944, +0.0556]`) |
| `Bio_Full_MLP` | `1 / 36` (`2.8%`) | `27` (`33` / `27` mv / `8` st) | `16.64` | `5 / 12` | `-0.0833` (`[-0.2222, 0.0]`) |
| `Bio_Dir_Ablated_MLP` | `1 / 36` (`2.8%`) | `24` (`36` / `24` mv / `4` st) | `18.03` | `8 / 12` | `-0.0833` (`[-0.2222, 0.0]`) |
| `MaleCNS_Mode2` | `0 / 36` (`0.0%`) | `21` (`26` / `21` mv / `4` st) | `17.47` | `1 / 12` | `-0.1111` (`[-0.2500, 0.0]`) |
| `MaleCNS_Mode3` | `0 / 36` (`0.0%`) | `22` (`30` / `22` mv / `6` st) | `14.08` | `3 / 12` | `-0.1111` (`[-0.2500, 0.0]`) |
| `MaleCNS_UntrainedGains` | `0 / 36` (`0.0%`) | `23` (`37` / `23` mv / `4` st) | `16.44` | `3 / 12` | `-0.1111` (`[-0.2500, 0.0]`) |
| `MaleCNS_Rewired` | `0 / 36` (`0.0%`) | `24` (`30` / `24` mv / `3` st) | `16.28` | `1 / 12` | `-0.1111` (`[-0.2500, 0.0]`) |

### 4.2 Single Non-Tuned Held-Out `Test(48)` Pass

Evaluated **once cleanly** across `te_blind_bay_cross (16)`, `te_chicane_ped_cross (16)`, and `te_open_dock_cross (16)`:

| Arm | `test(48)` CF (`%`) | Contact Eps (`Total` / `Moving` / `Static`) | Delays (`t`) | Needless Stops | Paired Diff vs `Planner_Only` `[95% CI]` |
| --- | --- | --- | --- | --- | --- |
| `Planner_Only` | **`2 / 48`** (`4.17%`) | `27` (`34` / `27` mv / `4` st) | `27.54` | `17.62` | `0.0000` (`[0.0, 0.0]`) |
| `Conventional_MLP` | `0 / 48` (`0.0%`) | **`18`** (`29` / `18` mv / `1` st) | `32.96` | `28.31` | `-0.0417` (`[-0.1042, 0.0]`) |
| `Bio_Full_MLP` | `0 / 48` (`0.0%`) | **`18`** (`29` / `18` mv / `2` st) | `35.21` | `33.35` | `-0.0417` (`[-0.1042, 0.0]`) |
| `Bio_Dir_Ablated_MLP` | `0 / 48` (`0.0%`) | `30` (`46` / `30` mv / `2` st) | `31.31` | `28.00` | `-0.0417` (`[-0.1042, 0.0]`) |
| `MaleCNS_Mode2` | `0 / 48` (`0.0%`) | `32` (`47` / `32` mv / `6` st) | `26.48` | `25.71` | `-0.0417` (`[-0.1042, 0.0]`) |
| `MaleCNS_Mode3` | `0 / 48` (`0.0%`) | `22` (`40` / `22` mv / `2` st) | `29.25` | `27.92` | `-0.0417` (`[-0.1042, 0.0]`) |
| `MaleCNS_UntrainedGains` | `0 / 48` (`0.0%`) | `28` (`40` / `28` mv / `4` st) | `29.00` | `28.27` | `-0.0417` (`[-0.1042, 0.0]`) |
| `MaleCNS_Rewired` | `0 / 48` (`0.0%`) | `33` (`41` / `33` mv / `8` st) | `25.00` | `24.25` | `-0.0417` (`[-0.1042, 0.0]`) |

*(Note on reproducibility audit: When re-running frozen checkpoints cleanly solely to fix `sim._dynamic_objs` moving/static contact-partner telemetry, `cf_goal` matched `100%` (`0` diffs across all `252` dev and `336` test runs); `3` episodes showed 1-contact boundary sensitivity: `Bio_Dir_Ablated_MLP` `va_alcove_ped__depart_clear__amber__mL` (`1->2`), `Bio_Full_MLP` `te_chicane_ped_cross__approach_conflict__charcoal__mL` (`1->0`), and `Bio_Dir_Ablated_MLP` `te_blind_bay_cross__depart_flank__gray__mL` (`3->2`).)*

### 4.3 Real-Time 1-Worker `48 ms` Timing Audit (`12` `val` Dynamic Crossings)

| Arm (1 Worker, `deadline_ms=48.0`) | `p50_ms` | `p95_ms` | `max_ms` | `>50 ms` Ticks (12 eps) | `eng_ms` | `pred_ms` | `plan_ms` | Hard `<=50 ms` Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Planner_Only` | — | `39.71` | `66.02` | `28` | — | — | — | **NO** |
| `Bio_Full_MLP` | `12.55` | `41.52` | `72.57` | `7` | `4.70` | `4.44` | `8.44` | **NO** |
| `MaleCNS_Mode3` | `12.44` | `45.58` | `65.45` | `37` | `4.79` | `6.87` | `9.67` | **NO** |
| `MaleCNS_Mode2` | `13.63` | `52.90` | `91.35` | `204` | `4.75` | `16.61` | `11.27` | **NO** |

*(Note: `Bio_Full_MLP`'s `pred_ms = 4.44 ms` reflects `pref_eval` `occ_map` prefix rollouts + `st4` + feature extraction inside `PredictiveCrossingExecutive` alongside MLP inference; `MaleCNS_Mode2` CPU scoring adds ~`10–12 ms` per replan call, causing `204` `>50 ms` deadline overruns.)*

---

## 5. Exact Causal Diagnosis & Recommended Architectural Fixes

1. **Executive Plan Truncation & Static Detour Regression:** `PredictiveCrossingExecutive` replanned every 6 ticks (`active_cmds = best_cmds[1:8]`) and applied `-2.4*p_risk + 0.45*pred_prog + 1.25*pred_util` over `15`-tick prefixes even in empty detour rooms. Because `MaleCNS` models underfit progress/utility (`util_r = 0.396–0.497`, negative zero-state utility offset) and the training distribution lacked static detour diversity, learned scores repeatedly overrode long-horizon bypass plans with `slow`/`brake` (`113–143` needless stops on `controls`).
   - **Next Fix:** Keep frozen `Planner_Only`'s long-horizon `80`-tick detour commitment when no dynamic obstacle track is active, and gate learned spacetime risk penalties strictly on dynamic track confidence (`dyn_weight >= 0.30`).
2. **Shortcut Adapter Dominance in `SparseMaleCNSRateNetwork`:** Direct candidate skip `c_dev @ d_cand` and unconstrained `b_in` / `c_out` matrices (`>330k` weights) allowed 25-epoch AdamW to solve offline risk/loss mostly through linear readouts while bypassing `t4t5_directional_motion` (`0/36` closed-loop impact) and leaving `g_ij` near `1.0` (`UntrainedGains` & `Rewired` matched intact `Mode 2`).
   - **Next Fix:** Remove or heavily bottleneck direct linear candidate-to-risk bypass `d_cand` so predictions must traverse connectome pathways (`Optic/T4T5/LPLC2 -> CX -> DN -> VNC`), select checkpoints by validation AP+utility calibration rather than epoch-2 Huber loss, and inject explicit directional `T4/T5` velocity targets into optic interneurons.
3. **Hard `50 ms` Real-Time Contract Violations:** `occ_map.evaluate_batch` over 97 candidate trajectories + replanning occasionally exceeded `48 ms` even without triggering the pre-search timeout guard (`deadline_fallbacks = 0`).
   - **Next Fix:** Pre-prune candidate trajectories via fast coarse geometry to `<= 24` paths (budgeted `< 4 ms` occupancy check) and keep runtime candidate inference on GPU/batched `Mode 3` (`~1.6 ms`) or distilled MLP (`< 0.5 ms`) with an unconditional hard cutoff before occupancy sweeps.

---

## 6. Verification Command Ledger

- `.\rover-python.ps1 -m unittest VIGIL_NEURO_FINAL\test_controlled_cns_cycle.py VIGIL_NEURO_FINAL\test_p02_occupancy.py VIGIL_NEURO_FINAL\test_predictive_belief.py VIGIL_NEURO_FINAL\test_malecns.py -v` -> `Ran 19 tests in 2.699s OK`
- `.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_e4_*.py" -v` -> `Ran 27 tests in 10.219s OK`
