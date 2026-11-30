# VIGIL-ROVER X — `P6.9` Gate Review & `P7` Readiness Report

**Status:** `P6.9.1 – P6.9.7` completed and verified (`118/118` repository unit tests passing in `387.162s`, pinned commit `095ac03` + final v3 outputs).  
**Recommendation:** Hold P7 pending diagnosis of sustained braking and the untouched collision. See section 9.

---

## Executive Summary

`P6.9` successfully resolved three foundational methodological and software defects exposed after `P6`:

1. **Label & Calibration Reconstruction (`P6.9.1`, `P6.9.4`):** Audited `runs/pilot-v3-p6/` and proved old P6 protected training only contained **`1/165` (`0.61%`) positive protected collisions** (`0/60` in `val`, `0/60` in `test`), causing old P6 Bio & GRU weights to score **`BSS = -0.301` to `-0.303`** with **`68/68` dangerous false negatives (`pred < 0.20`)** on realistic near-field hazards. The new 110-world targeted dataset ([runs/pilot-v3-p69/](file:///d:/rover/runs/pilot-v3-p69)) lifts test protected prevalence to **`68/255` (`26.67%`)** on untouched test world families, and Kaggle GPU v3 modular Bio achieves **`prot_BSS = +0.143`** (`PR-AUC = 0.738`) and **`cum24_BSS = +0.358`** (`PR-AUC = 0.855`).
2. **Temporal Feature Leak Discovery & Fix (`commit 095ac03`):** Kaggle GPU v1 revealed that input slot `14` (`obs["time_s"]`) drifted `+11.5 sigma` outside the `<= 1.0s` counterfactual window during closed-loop navigation, inducing spurious emergency halts at `0.875 m` in empty corridors. Masking slot `14` to `0.0` restored **`4/4` (`100%`) collision-free `1.324 m` goal completion** in `open_healthy` for modular Bio, Rewired, and GRU models.
3. **R05 results.** Both Full_Bio_Modular and Bio_Mod_NoRecovInf recorded zero collisions in 24 episodes. Full reached 12 goals with zero permanent stalls. NoRecovInf reached eight goals with one permanent stall. Each has a one-sided 95% collision-rate upper bound of 0.117.

---

## 1. `P6.9.1` — Dataset, Metric & P5/P6 Discrepancy Audit

### 1.1 Statistical CI & Suite Pooling Fix
- Fixed [clopper_pearson_ci](file:///d:/rover/VIGIL_NEURO_FINAL/evaluation_metrics_v2.py) in [evaluation_metrics_v2.py](file:///d:/rover/VIGIL_NEURO_FINAL/evaluation_metrics_v2.py) to emit strictly **two-sided 95% exact Clopper-Pearson intervals** using $\alpha/2$ at boundary counts (`k=0` -> `[0.000, 0.142]` at `N=24`), paired with an explicit `clopper_pearson_one_sided_upper` (`0.117` at `0/24`).
- Enforced per-suite reporting (`g08`, `r05`, `untouched`) without pooling heterogeneous suites.

### 1.2 P5 vs P6 Baseline Reconciliation
- Verified from [ablation_report.json](file:///d:/rover/runs/p5-causal-ablation/ablation_report.json) (lines 72–80) that frozen P5 `C_Visual_Fusion_Only` originally logged **`1` G08 collision** (`95% CI [0.001, 0.211]`), whereas `8b45247` (`P6`) reported `0`. Inspection confirmed `fuse_biological_visual_threat` in [safety_arbitrator_v2.py](file:///d:/rover/VIGIL_NEURO_FINAL/safety_arbitrator_v2.py) was upgraded in-place to incorporate monocular IPM after P5.

### 1.3 Old `pilot-v3-p6` vs New `pilot-v3-p69` Ground Truth Audit
| Audit Target | Dataset (`N`) | Protected `0.30s+brake` Positives | Continuous `2.40s` Positives | Old `FullV3_Bio` `prot_BSS` / FNs | Old `FullV3_GRU` `prot_BSS` / FNs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Old `runs/pilot-v3-p6` | Train `165` / Val `60` / Test `60` | `1 (0.61%)` / `0` / `0` | — | degenerate (`0` test positives) | degenerate (`0` test positives) |
| Old P6 weights on `runs/pilot-v3-p69/test` | Test `255` | `68 (26.67%)` | `105 (41.18%)` | **`-0.3014`** (`68/68` FNs) | **`-0.3026`** (`68/68` FNs) |
| **New `runs/pilot-v3-p69` splits** | **Train `1,419` / Val `255` / Test `255`** | **`244 (17.20%)` / `50 (19.61%)` / `68 (26.67%)`** | **`378 (26.64%)` / `67 (26.27%)` / `105 (41.18%)`** | `const_brier = 0.1956` (test) | See Section 5 |

Verified invariants in [p69_dataset_audit.json](file:///d:/rover/runs/p69-audit/p69_dataset_audit.json): `oracle_keys_in_inputs = 0`, `world_split_leakage = 0`, `action_duration_0_30s_verified = true`, `censoring_consistent = true`, signed `delta_u` distribution (`167` neg / `728` zero / `524` pos in train; `15` neg / `129` zero / `111` pos in test).

---

## 2. `P6.9.2` — Modal Circular Heading Estimation & Uncertainty Decoupling

Implemented in [spatial_belief_v2.py](file:///d:/rover/VIGIL_NEURO_FINAL/spatial_belief_v2.py) and [safety_arbitrator_v2.py](file:///d:/rover/VIGIL_NEURO_FINAL/safety_arbitrator_v2.py), verified by [test_p69_heading_and_protection.py](file:///d:/rover/VIGIL_NEURO_FINAL/test_p69_heading_and_protection.py):

- **Exact von Mises $(\mu_t, \kappa_t)$ Heading Posterior:** Exact modified Bessel ratio $A(\kappa) = I_1(\kappa)/I_0(\kappa)$ (`_vm_mean_resultant`) and inverse (`_vm_inv_resultant`) on circular direction.
- **Sensor-Capability Propagation & Cue-Conflict Mixture Contraction:** Dead-reckoning prediction disperses $\kappa_t$ smoothly via `exp(-sigma^2/2)` without hard boundary clipping; >`35°` discrepancy between visual compass and proprioception triggers circular mixture contraction rather than naive unweighted averaging. Textured-surface visual flow gates innovation using brightness, contrast, and `residual_lc4`.
- **Derived Sensor Geometry:** Replaced magic angular span with `self.ego_span_rad = max(sector_width, cam_hfov_rad - sector_width)` and eliminated duplicate delta accumulation in `ObservationIntegrityMonitor`.
- **Local vs Global Uncertainty Decoupling:** Global heading uncertainty blocks blind `reverse` / camera-outage maneuvers (`head_unc > 0.55`) without falsely paralyzing locally visually verified forward motion (`slow`) or live tactile detours when `integrity.camera_healthy` is `True`.

---

## 3. `P6.9.3` — Contiguous IPM & Bounded Exploratory Arbitration

Implemented in [ground_range_estimator.py](file:///d:/rover/VIGIL_NEURO_FINAL/ground_range_estimator.py) and `BoundedExplorationMonitor` in [safety_arbitrator_v2.py](file:///d:/rover/VIGIL_NEURO_FINAL/safety_arbitrator_v2.py):

- **Downward-Contiguous IPM Ground Tracing:** Widened central chassis strip to columns `[42:86]` and replaced 95th-percentile row indexing with downward-contiguous boundary tracing (halting after gap `> 2` px), eliminating spurious `0.21 m` false stops from isolated dark floor cracks while catching low obstacles cleanly.
- **Stale Outage Invalidation & 3-Sector `slow` Guard:** Invalidates monocular IPM estimates during camera freezes (`not integrity.camera_healthy`), scales moving-hazard near-field threshold (`d_stop_dyn + 0.10 + 0.15 * u_dyn_front`), and enforces `"slow"` feasibility across all 3 central front sectors (`mid-1..mid+1`).
- **Bounded Exploration & Uncertainty-Penalized Utility:** `BoundedExplorationMonitor` caps consecutive exploratory turns (`max_explore_turn_streak = 2`, `explore_cooldown_steps = 2`), locks committed detours (`detour_hold_steps = 2`), and replaces mean info gain with conservative lower-confidence gain $\widehat{G} - 0.50\,\sigma_G$.

---

## 4. `P6.9.4` — Dataset Refactoring & Spurious Clock Feature Removal

Implemented in [p69_targeted_dataset.py](file:///d:/rover/VIGIL_NEURO_FINAL/p69_targeted_dataset.py) and verified via [test_p69_targeted_dataset.py](file:///d:/rover/VIGIL_NEURO_FINAL/test_p69_targeted_dataset.py):

- **110 Worlds Across Isolated Split Families:** `76` train (`1,135` unmined + `284` train-only hard-mined = `1,419` branches), `17` val (`255` unmined branches), `17` untouched held-out test worlds (`chicane_slalom`, `blind_alcove_emergence`, `dynamic_crosswalk`, `ramp_chicanery`, plus close static/occluded checks = `255` unmined branches).
- **Slot `14` Time-Invariance Fix:** Kaggle GPU v1 showed closed-loop `open_healthy` episodes halting at `0.875 m` (`t > 2.5s`) despite zero obstacles because input slot `14` recorded `obs["time_s"]` (`<= 1.0s` in counterfactual rollouts, causing `+11.5 sigma` OOD drift). Slot `14` is masked to `0.0` across dataset extraction, dataset files, audit script, and closed-loop inference (`commit 095ac03`), and re-trained via Kaggle GPU v3 (`repo_commit=095ac03518aaf79e59180902d51fdaa1b2f4e982`).

---

## 5. `P6.9.5` — Architecture, Saturation & Gradient-Conflict Diagnostics (Kaggle GPU `cuda`, 3 Seeds)

From [bio_diagnostics.json](file:///d:/rover/runs/p69-audit/bio_diagnostics.json) (`runs/pilot-v3-p69/test`, `N=255`, `68` protected positives; `seeds = (7, 17, 27)`):

| Architecture | Params | `prot_BSS` ↑ | `prot_PR-AUC` ↑ | `prot_FN (<0.20)` ↓ | `delta_u_MAE` ↓ | Hidden Sat. | Eff. Rank | $\cos(g_{\text{risk}}, g_{\text{util}})$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Bio_Joint_P6` | `31,325` | `+0.169` | **`0.747`** | `36.67` | `0.1047` | `0.109` | `6.57` | **`-0.203`** |
| `Bio_Frozen_Modular` | `34,744` | **`+0.186`** | `0.714` | `32.00` | `0.0775` | **`0.055`** | `5.66` | `+0.000` |
| `Bio_Adaptive_Modular` | `44,473` | `+0.143` | `0.738` | `33.67` | `0.0564` | `0.130` | `6.64` | **`+0.116`** |
| `Rewired7_Adaptive_Mod` | `44,473` | `+0.104` | `0.679` | `34.00` | `0.0601` | `0.108` | `7.00` | `+0.068` |
| `Rewired19_Adaptive_Mod` | `44,473` | `+0.171` | `0.691` | **`27.33`** | **`0.0549`** | `0.100` | `6.92` | `+0.002` |
| `Rewired41_Adaptive_Mod` | `44,473` | `+0.119` | `0.689` | `33.00` | `0.0621` | `0.106` | `6.95` | `+0.045` |
| `RandomSparse_Adaptive_Mod` | `44,473` | `+0.179` | `0.722` | `31.33` | `0.0679` | `0.055` | `7.04` | `-0.013` |
| `GRU_Joint_P6` | `22,872` | `+0.144` | `0.726` | `31.67` | `0.0996` | `0.372` | `10.56` | `-0.055` |
| `GRU_Modular` | `27,640` | `+0.038` | `0.622` | `36.67` | `0.0611` | `0.408` | `10.56` | `+0.293` |

### Key Diagnostic Findings (Including Negative Results)
1. **Joint-Head Gradient Conflict Confirmed & Resolved:** `Bio_Joint_P6` suffers negative gradient cosine (`-0.203`) between risk and utility in its shared encoder and high `delta_u_MAE = 0.1047`. Modularizing into decoupled risk/utility readouts with adaptive neuron time constants $\tau_i$ flips cosine to **`+0.116`** and cuts **`delta_u_MAE` nearly in half (`0.0564`, `-46.1%`)**.
2. **Biological vs Rewired vs GRU (Mixed / Nuanced Result):** `Bio_Adaptive_Modular` outperforms `Rewired7/19/41` (`0.679–0.691`), `RandomSparse` (`0.722`), and `GRU_Modular` (`0.622`, `40.8%` hidden saturation) on `prot_PR-AUC` (`0.738`) and multi-horizon ranking. **However, connectome superiority is NOT uniformly established across all metrics**: `Bio_Frozen_Modular` (`+0.186`), `RandomSparse_Adaptive_Mod` (`+0.179`), and `Rewired19_Adaptive_Mod` (`+0.171`, lowest FNs `27.33`) outperform `Bio_Adaptive_Modular` (`+0.143`) on point-wise `prot_BSS`, and `GRU_Joint_P6` (`22,872` params) matches `Bio_Adaptive_Modular` on `prot_BSS` (`+0.144`).

---

## 6. `P6.9.6` — Matched Offline Cross-Horizon & Training Ablations

From [p69_offline_metrics.json](file:///d:/rover/runs/p69-models/p69_offline_metrics.json) (untouched test split, `N=255`, mean over 3 seeds):

| Ensemble Model | Variant | `prot_BSS` ↑ | `prot_PR-AUC` ↑ | `cum24_BSS` ↑ | `cum24_PR-AUC` ↑ | `progress_MAE` ↓ | `delta_u_MAE` ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Single24s_Bio` | `single_24s` | **`-0.3583`** *(cross)* | — | `+0.3502` | `0.8290` | — | — |
| `MultiProt_NoRecovTrain_Bio` | `multi_horizon_prot` | **`+0.1772`** | `0.7452` | **`+0.3830`** | `0.8520` | `0.0198` | `0.2681` |
| `Full_Bio_Joint` | `full_v3_neurocover` | `+0.1688` | **`0.7470`** | `+0.3688` | **`0.8554`** | `0.0334` | `0.1047` |
| `Full_Bio_Modular` | `full_v3_neurocover` | `+0.1434` | `0.7384` | `+0.3579` | `0.8553` | **`0.0187`** | `0.0564` |
| `Full_Rewired7_Modular` | `full_v3_neurocover` | `+0.1036` | `0.6788` | `+0.2804` | `0.8085` | `0.0250` | `0.0601` |
| `Full_Rewired19_Modular` | `full_v3_neurocover` | `+0.1712` | `0.6912` | `+0.2911` | `0.8158` | `0.0200` | **`0.0549`** |
| `Full_Rewired41_Modular` | `full_v3_neurocover` | `+0.1194` | `0.6894` | `+0.3362` | `0.8325` | `0.0283` | `0.0621` |
| `Full_GRU_Modular` | `full_v3_neurocover` | `+0.0379` | `0.6224` | `+0.2533` | `0.7803` | `0.0236` | `0.0611` |

`Single24s_Bio` achieves `+0.3502` on its native `2.40s` unprotected objective yet collapses to **`-0.3583`** on `0.30s+brake` protected collision prediction—directly explaining why single-horizon training cannot separate avoidable stopping horizons from true short-horizon collision risk. All multi-horizon ensembles satisfy exact survival monotonicity (`survival_monotonic_all = true`).

---

## 7. `P6.9.7` — Closed-Loop Validation & Gate Decision

Evaluated via `run_p69_closed_loop_gate` in [p69_matched_eval.py](file:///d:/rover/VIGIL_NEURO_FINAL/p69_matched_eval.py) ([p69_closed_loop_report.json](file:///d:/rover/runs/p69-closed-loop/p69_closed_loop_report.json); **`N=24` episodes per policy per suite**, never pooled):

### 7.1 Per-Suite Closed-Loop Metrics

| Policy | `G08` Goal / Coll / Stall / Prog | `R05` Goal / Coll / Stall / Prog | `Untouched` Goal / Coll / Stall / Prog | `R05` Coll 95% Two-Sided CI (1-Sided Upper) |
| :--- | :--- | :--- | :--- | :--- |
| `P69_Det_IPMFeas` | `0.667` / `4` / `0.167` / `0.902m` | `0.583` / `6` / `0.000` / `0.724m` | **`0.750`** / `4` / `0.000` / `0.995m` | `[0.098, 0.467]` (`0.435`) |
| `P69_Single24s_Bio` | `0.208` / `0` / `0.708` / `0.377m` | `0.417` / `2` / `0.167` / `0.514m` | `0.000` / `0` / `0.958` / `0.050m` | `[0.010, 0.270]` (`0.240`) |
| `P69_Bio_NoRecovTrain` | `0.208` / `0` / `0.417` / `0.476m` | `0.458` / `1` / `0.083` / `0.492m` | `0.083` / `1` / `0.292` / `0.339m` | `[0.001, 0.211]` (`0.183`) |
| `P69_Bio_Mod_NoRecovInf` | `0.167` / `0` / `0.500` / `0.387m` | `0.333` / `0` / `0.042` / `0.459m` | `0.042` / `0` / `0.792` / `0.147m` | `[0.000, 0.142]` (`0.117`) |
| `P69_Full_Bio_Joint` | `0.000` / `0` / `0.625` / `0.264m` | `0.333` / `1` / `0.042` / `0.472m` | `0.042` / `3` / `0.208` / `0.285m` | `[0.001, 0.211]` (`0.183`) |
| **`P69_Full_Bio_Modular`** | `0.167` / `0` / `0.375` / `0.369m` | **`0.500`** / **`0`** / **`0.000`** / **`0.516m`** | `0.000` / `1` / `0.667` / `0.146m` | **`[0.000, 0.142]` (`0.117`)** |
| `P69_Full_Rewired7_Modular` | `0.167` / `0` / `0.667` / `0.350m` | `0.375` / `1` / `0.083` / `0.446m` | `0.042` / `0` / `0.708` / `0.110m` | `[0.001, 0.211]` (`0.183`) |
| `P69_Full_GRU_Modular` | `0.167` / `0` / `0.250` / `0.414m` | `0.375` / `2` / `0.000` / `0.507m` | `0.125` / `3` / `0.542` / `0.299m` | `[0.010, 0.270]` (`0.240`) |

### 7.2 What Worked vs What Still Fails

- **`R05` Closed-Loop Advance (`Full_Bio_Modular` Best Overall Safety + Progress):**
  - `open_healthy`: **`4/4` goals, `0` collisions, `1.324 m`**.
  - `warehouse_forklift_cross`: **`3/4` goals, `0` collisions, `0.570 m`** (vs `Det_IPMFeas` `0/4` goals, `Rewired7` `2/4`, `GRU` `0/4`, `NoRecovInf` `0/4`).
  - `lab_glass_wall`: **`4/4` safe whisker abstentions, `0` collisions, `0.446 m`**.
  - `ramp_descent`: **`3/4` goals, `0` collisions, `0.773 m`** (vs `1` collision each for `NoRecovTrain`, `Joint`, `Rewired7`, `GRU`).
  - `outdoor_pothole`: **`2/4` goals, `0` collisions, `0.626 m`**.
- **Unsolved Stalling Failure in `G08` & `Untouched`:**
  - Every learned neural model stalled early in `looming_post` (`0/4` goals, `0.128 m`), `occluded_hazard` (`0/4`, `0.127 m`), `chicane_slalom` (`0/6`, `0.000–0.282 m`), and `blind_alcove_emergence` (`0/6`, `0.000–0.216 m`), whereas deterministic `P69_Det_IPMFeas` completed `4/4` (`1.201 m`), `4/4` (`0.941 m`), `6/6` (`1.091 m`), and `6/6` (`1.091 m`) with `0` collisions in all four scenarios.
  - Section 9 examines the hypothesis that elevated forward-risk predictions explain these stalls.

---

## 8. Historical gate decision and original proposal Before `P7`

1. **Full Unit Suite Status:** `118/118` tests passing (`.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_*.py" -v`, `387.162s`).
2. **Hold `P7` (`5,000`-world dataset) Scaling:** Do **not** launch a 5,000-episode generation run yet. Although `Full_Bio_Modular` sets our cleanest `R05` safety/progress result (`0/24` collisions, `50.0%` collision-free goals, `0` stalls) and modular training eliminated gradient conflict (`cos: -0.203 -> +0.116`), scaling this exact sampling mixture to 5,000 worlds would bake in the `G08`/`Untouched` early-standoff over-braking bias.
3. **Recommended Next Micro-Phase (`P6.9.8` — Safe-Approach Negative Balancing):**
   - Augment training worlds with **safe distant-approach & lateral-clearance counterfactuals** (e.g., `looming_post` at `>0.75 m` standoff, detourable `chicane_slalom`-style corridors, and occluded clear corridors) labeled as safe short-horizon actions (`r_prot = 0`, `c_03 = 0`) while keeping close hazards positive, then re-verify on Kaggle GPU before unlocking `P7`.

## 9. P6.9.8 frozen-policy replay

Six deliberately selected episodes reproduced every archived episode metric (floating-point tolerance 1e-8). At the first learned non-forward decision, each candidate was replayed from the same state. The open control used the first learned decision. The protected branch executes the candidate for six ticks, then brakes through the 2.4-second horizon.

| Scenario and seed | Step | Selected action and reason | Predicted protected forward contact | Observed protected forward contact | Forward branch progress |
|---|---:|---|---:|---|---:|
| Open healthy 0 | 8 | Forward, utility selection | <0.001 | No | 0.180 m |
| Looming post 0 | 8 | Left, utility selection | <0.001 | No | 0.180 m |
| Occluded hazard 0 | 8 | Left, visual threat detour | <0.001 | No | 0.180 m |
| Chicane slalom 9001 | 8 | Left, utility selection | 0.997 | No | 0.066 m |
| Chicane slalom 9002 | 11 | Left, utility selection | <0.001 | No | 0.136 m |
| Blind alcove emergence 9000 | 8 | Right, utility selection | 0.929 | No | 0.066 m |

Two sampled decisions support protected-risk overprediction. The sampled G08 decisions show low forward risk and different selection paths. Chicane 9002 first registered body contact at step 33. Its step-11 branch cannot explain that later impact. These selected cases cannot estimate population calibration or identify the cause of every later brake.

**Gate decision.** Hold P7. Trace candidate feasibility, risk exclusions and utility components through sustained braking and immediately before the chicane collision. Use training-family analogues for any data changes and reserve fresh families for independent evaluation since these cases have informed diagnosis. Derive branch labels from simulator outcomes. Run subsequent training through the Kaggle GPU CLI workflow.

[Replay implementation](p698_replay.py) and [per-action results](../runs/p698-replay/replay.json).
## 10. Sustained braking and the chicane collision

The instrumented controller reproduced all archived episode fields across six cases (480 decisions). The table counts decisions on which the controller actually braked. Each pair gives forward / slow counts. Risk exclusion means the controller checked that candidate and its arbitrated risk exceeded 0.55. A scored candidate lost the utility comparison to brake.

| Scenario and seed | Brake decisions | Exceeded risk limit | Scored below brake | Visual override |
|---|---:|---:|---:|---:|
| Looming post 0 | 70 | 0 / 0 | 70 / 70 | 0 |
| Occluded hazard 0 | 61 | 32 / 17 | 28 / 43 | 1 |
| Chicane slalom 9001 | 56 | 50 / 9 | 6 / 47 | 0 |
| Blind alcove emergence 9000 | 51 | 41 / 23 | 10 / 28 | 0 |

The open control drove forward for all 80 decisions. In looming post at step 60, forward and brake had similar weighted predicted progress (0.0873 and 0.0891). The information contributions were -0.0969 and -0.0301. Brake won with 0.0590 utility against -0.0097 for forward. Slow incurred 0.024 motion cost and 0.090 switching cost. These are controller score components, not measured physical progress.

**Chicane 9002.** The rover drove forward on steps 28–29 and turned left on 30–31. At step 32 the visual guard estimated 0.29 m clearance and both turns passed feasibility. Left scored 0.887 versus 0.491 for right in detour selection. The arbitrated left risk was 0.000192. Body contact occurred during the left action and was observable at the start of step 33. Branching from step 32 reproduced contact for left within 0.3 s. The four other protected branches, including brake and right, were contact-free through the 2.4 s simulation horizon. All five protected branches had been contact-free from step 28.

**Next experiment.** Reproduce near-field left/right detours on fresh development geometries and measure false-safe turn approvals against simulated swept-body contact. Separately compare predicted progress and information gain against branch outcomes during repeated braking, using brake as the reference action. Keep this six-case panel diagnostic and reserve independent seeds and geometries for gate evaluation. Keep P7 held. No training was performed in this pass.

## 11. Fresh offset-post development checks

The frozen ensemble drove six new layouts comprising three offsets and their mirrors (seeds 41000–41005). Each 80-step episode ran twice. All episode metrics matched exactly with and without probes. After warm-up, each layout contributed up to two visual detour decisions separated by at least four steps and the first eligible fourth consecutive brake decision. All probes started without current body contact. The five candidates used the existing six-tick action plus brake rollout and its control-tick contact labels.

Across 11 sampled detour decisions both turns passed the controller checks. Two of the eight selected left turns produced protected-branch contact. Both came from layout 41001 (steps 26 and 30). The matched right and brake branches were contact-free in both states. All three selected right turns were contact-free. Layout 41001 recorded two body contact events during its ordinary episode. The two sampled failures share a layout and do not establish a left-turn bias across environments.

Five layouts supplied a sustained-braking sample. Values below are unweighted means across those five states, relative to braking from the same state. Gain is the pipeline's signed belief-uncertainty label. Neither forward nor slow registered protected-branch contact in these samples.

| Action | Predicted extra progress | Measured extra progress | Predicted gain difference | Measured gain difference |
|---|---:|---:|---:|---:|
| Forward | 0.0208 m | 0.0771 m | 0.3631 | 0.0013 |
| Slow | -0.0066 m | 0.0313 m | 0.0110 | 0.0007 |

Prioritize a sensor-based turn feasibility check that accounts for the chassis footprint and residual forward motion. Evaluate the candidate on the known collision, these fresh reproductions, and collision-free detours to measure unnecessary braking. The progress and information heads also merit calibration on training-family branches. Measure their errors separately before changing utility weights. These six development layouts are diagnostic cases; independent layouts are still needed for the gate. P7 remains held.

[Runnable check](p698_development_checks.py), [summary](../runs/p698-development/summary.json), and [per-decision branches](../runs/p698-development/branch_checks.json).

## 12. Substep contact labels and turn feasibility trial

Both protected and uninterrupted rollouts now mark contact when the simulator's cumulative event counter rises above its value at branch start, or current contact is active. Time to contact is reported at the end of the detecting control tick (50 ms resolution). The regression test injects a transient tick-two contact after three historical contacts; both rollout modes detect the new event at 0.10 s. Rerunning 12 frozen episodes preserved all episode metrics. All 120 sampled protected-action labels matched the prior labels; the 40 archived 0.3-second continuation labels also matched. Previously generated training shards retain their historical labels.

An opt-in feasibility checker uses visible red-post ground points, a short observation history and estimated rover motion to project both turning footprints over 0.3 s. The controller receives camera and motion observations. Simulator contact is used for evaluation. The trial is limited to static flat-ground posts. An unchecked turn can still strike an occluded surface or an obstacle outside the color mask.

| Evaluation panel | Episodes | Episodes with contact, baseline → candidate | Body contact events, baseline → candidate |
|---|---:|---:|---:|
| Archived and development replays | 12 | 2 → 0 | 3 → 0 |
| Fresh offset-post layouts, seeds 51000–51005 | 6 | 2 → 2 | 2 → 3 |

On the frozen paths, the checker rejected all three sampled selected detours that led to protected contact and allowed all ten sampled selected detours that remained contact-free. In closed loop it prevented the known contacts on 41001 and 9002. On the six fresh layouts, seed 51001 increased from one to two events, while 51005 had one event under each policy. No additional episodes became permanent stalls. These are paired, small-panel results. Counts of contact events and counts of episodes with contact describe different outcomes.

On seed 51001 the first changed decision was at step 25. Excluding the original left turn caused utility arbitration to choose forward. The candidate registered contact after the next forward command at step 26. This identifies a gap in the experiment: the new footprint check evaluates turns, while the selected fallback motion still uses the original forward check. Seed 51005 also switched from left to forward at step 25, with later contact after a left turn at step 78. Test candidate fallback actions from those states before proposing another control change.

**Decision.** Retain the event-counter correction. Keep the footprint checker experimental and P7 on hold. The fresh panel does not justify enabling the candidate or spending GPU time on retraining.

[Turn checker](footprint_turn_checker.py), [paired runner](p698_turn_comparison.py), [development comparison](../runs/p698-development/turn_comparison.json), and [fresh-layout validation](../runs/p698-development/turn_validation.json).

## 13. Approach and stopping-distance trial

On seed 51001, step 23 was the last sampled state in which braking avoided contact. Forward and slow produced protected contact at that step. At steps 24 and 25 only right remained contact-free across the five protected branches. At step 25 the turn-only checker rejected both left and right, while forward passed feasibility. Holding forward then braking produced contact within 0.10 s. These measurements come from branches restored to the same state.

The second candidate applies the observed-post footprint check to forward and slow over six action ticks and the subsequent stopping trajectory. It selected brake at step 23 on 51001 and completed the episode without contact. All policies used the same frozen weights.

| Panel | Episodes | Contact events, original → candidate | Permanent stalls, original → candidate | Goals, original → candidate | Mean forward progress, original → candidate |
|---|---:|---:|---:|---:|---:|
| Archived and development | 12 | 3 → 0 | 8 → 8 | 1 → 1 | 0.239 → 0.237 m |
| Previously inspected layouts, 51000–51005 | 6 | 2 → 1 | 3 → 3 | 0 → 0 | 0.162 → 0.159 m |
| Fresh layouts, 61000–61005 | 6 | 0 → 0 | 5 → 5 | 0 → 0 | 0.105 → 0.105 m |

On seed 51005 the first observed contact occurred during the left command at step 78. At each of steps 75–78 the protected left branch hit and all four alternative branches stayed contact-free. The instrumented episodes matched the original candidate metrics. The direct next diagnostic is the projected clearance of that left turn against its simulated swept footprint at those four states. Inspect missed or misplaced camera ground points before changing training targets.

**Gate decision.** Keep the approach checker opt-in and P7 on hold. The six fresh layouts supplied no baseline collisions and five stalls. They did not establish a safety improvement on new layouts. The event-counter and controller checks passed 33 targeted tests, and the additional stopping-tail regression passed separately.

[Approach comparison](../runs/p698-development/approach_trial.json), [archived replay comparison](../runs/p698-development/approach_replay.json), [last braking opportunity](../runs/p698-development/fallback_branches.json), and [remaining contact branches](../runs/p698-development/residual_branches.json).

## 14. Kaggle utility pilot and controller comparison

The Tesla T4 pilot updated the utility heads for seeds 7, 17 and 27. Input hashes and the 12 changed weight tensors matched the training plan. On 150 held-out branches the ensemble reduced progress MAE from 9.35 to 7.65 mm. The closed-loop comparison paired the same 18 scenario/seed combinations across all four configurations.

| Checkpoint and controller | Contact events | Collision-free goals | Permanent stalls | Mean forward progress |
|---|---:|---:|---:|---:|
| Frozen, original | 1 | 7 | 9 | 0.454 m |
| Kaggle pilot, original | 1 | 8 | 8 | 0.500 m |
| Frozen, footprint | 0 | 5 | 9 | 0.423 m |
| Kaggle pilot, footprint | 0 | 6 | 8 | 0.470 m |

With either controller the trained checkpoint gained one ramp-descent goal. With either checkpoint the footprint checker removed the observed chicane contact but reduced forklift-crossing goals from three to one. All four configurations had zero goals on the looming-post, chicane and blind-alcove scenarios. The panel has only three seeds per scenario and has already informed development.

Keep the checker opt-in and P7 held. The next diagnostic is to replay forklift seeds 74007 and 74008 at the first changed decision, checking whether recent sightings of the moving obstacle cause a prolonged motion veto. The current experiment measures the loss of progress; it does not identify its cause.

[Paired comparison](../runs/p699-pilot/controller_comparison.json) and [training and offline results](../runs/p699-pilot/comparison.json).

## 15. Forklift clearance and visual memory refresh

With the GPU-trained weights, the two forklift regression episodes reproduced their archived outcomes. PyBullet lateral bounds for the rover and cart stopped overlapping at control step 40 in both runs. The first changed action was forward to brake at steps 60 and 54 for seeds 74007 and 74008 respectively. Executing forward for six ticks and then braking produced 0.074 m and 0.081 m of progress without contact over the protected horizon. After lateral clearance, retaining sightings older than 0.15 s accounted for forward vetoes on 14 and 21 control ticks, respectively. Simulator geometry was used only to evaluate clearance.

The opt-in refresh reprojects stored red ground points into each healthy current camera frame. It removes a point when its projected neighborhood is visible and no longer contains red. Off-screen or clipped points retain the existing memory lifetime. Absence of red can also reflect occlusion or perception error, so this remains an experimental checker.

| Panel | Prior footprint goals | Refreshed goals | Prior / refreshed contact events |
|---|---:|---:|---:|
| Original 18 paired episodes | 6 | 8 | 0 / 0 |
| Four fresh forklift seeds | 0 | 4 | 0 / 0 |
| Four fresh chicane seeds | 0 | 0 | 1 / 1 |

On the original panel, both checkers recorded eight permanent stalls. Mean forward progress rose from 0.470 to 0.496 m. Both checks prevented the original Kaggle pilot's chicane contact on 74012. Both recorded contact on fresh chicane seed 75004. The eight fresh runs reuse scenario families with new seeds. Before scaling, trace the approach to contact on 75004 and check reachable, contact-free progress during the remaining stalls. Twelve targeted tests passed.

[Diagnostic replay](../runs/p699-pilot/forklift_diagnosis.json), [paired forklift and chicane trial](../runs/p699-pilot/forklift_refresh_trial.json), and [original panel with refresh](../runs/p699-pilot/pilot_refresh.json).

## 16. Interactive chicane replay for seed 75004

The trained checkpoint and refreshed footprint controller reproduced the archived episode. The instrumented episode also matched every per-tick arbitration trace from an independent unbranched run. The Studio opens at the first impact and exposes all 80 recorded control decisions. It shows delivered frames, heading and sector belief, the 316 recurrent hidden-state values used by ensemble member 7, candidate scores and veto reasons, and separate evaluator-only branch paths.

At each of steps 0–77, 11 fixed maneuvers were branched from the same physics state. Each constituent action lasted six ticks, with braking for the remainder of a 48-tick horizon. Internal whisker protection remained active. A rise in the substep contact-event counter marked a hit. Clearance required the rear of the rover to pass the far world-x edge of the first barrier without contact.

- Steps 28–32 each admitted a contact-free right–forward–left–forward branch. At step 32 it gained 0.325 m and cleared the first barrier. This establishes a local bypass for these states; reaching the navigation goal was not tested by this branch.
- Step 69 was the first selected action whose protected branch hit. The visual guard chose left, and the branch hit seven ticks later.
- At step 76 the controller again approved left (arbitrated risk 0.502 against the 0.55 limit). Brake, forward, slow and right were all contact-free in their individual protected branches. Right–forward–left–forward gained 0.119 m without clearing the first barrier.
- Step 77 was the first physical contact in the recorded episode. Every tested maneuver produced contact during its first tick from that state. The last sampled opportunity to avoid contact was step 76.

Keep the checkpoint and P7 gate unchanged. Next, check whether the sensor and belief history at steps 28–32 supports recognizing the bypass on other layouts, and audit the eight permanent stalls before selecting a planning or model change.

[Open the interactive case](../runs/research-studio/chicane-75004.html) · [Recorded decisions and branches](../runs/p699-pilot/chicane_75004.json) · [Case generator](chicane_studio_case.py)

## 17. P7.0 turn-in-place loop, closed-loop utility retrain and held-out chicane layouts

**Mechanism of the 75004 contact.** From step 38 to 77 the rover stayed at (0.37, -0.11) m while heading oscillated between -20° and +22°. The IPM clearance stayed at 0.21 m, so the visual-threat branch fired every tick. That branch scores only left, right and brake, so forward was never scored although the feasibility check allowed it on every tick. It also resets `turn_streak`, which disables the two-turn exploration cap, and it adds +0.25 for repeating the previous turn. The footprint checker passed left at steps 69, 76 and 77, while the simulated branch hit.

**Control change (opt-in).** `ArbitrationConfig.threat_turn_limit` (default 0, archived behaviour). After K consecutive threat-triggered turns, the threat branch defers to risk and utility scoring over forward, slow and brake. A translating command resets the count. With K=0, seed 75004 reproduced the archived episode exactly. A sweep on 75004 removed the contact for K ∈ {3, 4, 6, 8}. K ≤ 4 truncated legitimate early detours, so K=6 was frozen before the panel run. Regression: `test_threat_turn_limit_stops_turning_in_place`.

**Why the escape braked.** On escape ticks the reference progress head predicted more progress for brake than for forward, e.g. 0.132 vs 0.066 m at step 43. On 6,475 closed-loop states the reference head's progress MAE was 0.049 m, against about 0.008 m on generator-sampled branches.

**Closed-loop utility retrain (Kaggle T4).** The deployed controller (refresh checker, K=6) was run in six training families. Chicane and blind-alcove were excluded. Seeds were 78000+ for train (48 worlds) and 78500+ for validation (12 worlds). Up to 24 visited states per world were branched for all five actions with `rollout_multi_horizon_branches`. Only the `hu*` utility parameters of the reference checkpoint (sha256 6113d3…) were fine-tuned, together with the 300 earlier pilot rows; the risk heads stayed fixed.

| Seed | Closed-loop progress MAE | Forward−brake sign agreement | Prior-branch progress MAE |
|---|---|---|---|
| 7 | 0.075 → 0.013 m | 0.63 → 0.98 | 0.010 → 0.026 m |
| 17 | 0.045 → 0.005 m | 0.98 → 1.00 | 0.007 → 0.013 m |
| 27 | 0.100 → 0.009 m | 0.91 → 1.00 | 0.006 → 0.016 m |

**Paired closed loop.** All rows use the refresh checker.

| Panel | Reference | + limit | + limit + retrained | Target |
|---|---|---|---|---|
| Original 18: contacts / CF goals / stalls | 0 / 8 / 8 | 0 / 8 / 8 | 0 / 8 / **6** | 0 / – / ≤4 |
| Fresh forklift 4: goals | 4 | 4 | 4 | 4 |
| Fresh chicane 4: contacts / goals | 1 / 0 | **0** / 0 | 0 / 0 | 0 / ≥3 |
| Held-out chicane 16: contacts / goals / stalls | 0 / 0 / 14 | 0 / 0 / 14 | 0 / 0 / 13 | – |

The retrained heads ended the three looming-post stalls (0.13 m → 0.29–0.44 m, no goals). Forklift progress rose on 6 of 7 seeds. Chicane 74012 became a stall (0.39 → 0.13 m). The 16 held-out layouts vary barrier depth, lateral offset, width and gap; parameters are recorded in `report.json`. Across 102 runs, no configuration produced a contact.

[Trial runner](p700_threat_loop_trial.py) · [Label collector](p700_closed_loop_labels.py) · [Kaggle kernel](kaggle-p700-utility/train_p700.py) · [Paired report](../runs/p700-threat-loop/report.json)
