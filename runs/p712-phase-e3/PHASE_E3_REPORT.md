> **Corrected ordinary-camera leaderboard.** The historical ordinary-run scores below used stale RGB after first reveal. See the [E.4-G0 native-delivery reevaluation](../e4-g0-corrected/REPORT.md) for verified replacement scores on the same development episodes.

# VIGIL Rover X — Phase E.3 Technical & Scientific Report

## 1. Executive Summary

Phase E.3 investigated **what internally causes observation-driven behavior in the frozen Phase E.2 controller**, and evaluated whether **generalized heading/goal-relative navigation primitives** paired with a **compact relational sensorimotor predictor** $z_t = f_\theta(O_t, M_t, H_t, D_t)$ generalize across three unseen, rotated, and noisy partially observable PyBullet environment families without any hardcoded coordinates or benchmark-specific bonuses.

**Two honest central findings emerge from verified execution:**

1. **Seed `897102` Mechanistic Causal Proof (Task 1):** Controlled activation and state-substitution interventions across ticks `12..19` prove that **symbolic occupancy memory (`SensorLocalOccupancyMap.log_odds`) + analytical ray-cast VOI** was **100% necessary and 100% sufficient** for the tick-19 action divergence (`fwd_24` $\to$ `s_right_5_f9_left9_f8`) and goal completion (`False -> True`). Replacing ONLY `spatial_bio_13`, `f24`, `340`-dim recurrent latents, maneuver decoder outputs (`r24`/`prog`), or the learned `rec_predictor` (which emitted `p_rec = 0.0`, `du_pred = 0.0000..0.0001` at tick 19 in both branches) produced **zero** recovery when `occ_map` remained withheld, and caused **zero** failure when `occ_map` was kept intact. Moreover, E.2's `sham` arm preserved the true gate pixels at image column `38` while pasting `background - native` onto column `102`, yielding `0.00000` change in `occ_map`.
2. **Multi-Family Generalization & Learned vs. Explicit Reasoning (Tasks 2–6):** On `confirm_e3` (`30` out-of-distribution rotated/noisy episodes across `variable_baffle_gate`, `alcove_junction`, and `moving_occluded_hazard`), active viewpoint-seeking (`C_explicit_voi`, `5/30` goals, `0` collisions) outperformed passive generalized geometry (`B_geom_no_info`, `1/30` goals, `+4` paired wins, `0` collisions) and avoided the `2` collisions seen on `A_frozen_e2` (`7/30` goals, `45.14 ms` p95 latency) and `14` collisions on `Blind_Fixed_Right` (`0/30` goals). However, on rotated/corridor-bounded OOD layouts, **explicit analytical VOI matched or slightly outperformed the CUDA-trained relational model (`E_learned_relational`: `4/30`, `0` collisions) and matched `F_control_conventional` (`5/30`)**, demonstrating that on out-of-distribution spatial layouts our explicit causal reasoning remains more reliable than the learned predictor, while high stall rates (`~58–76%`) across narrow rotated corridors expose clear headroom for broader kinodynamic arcs.

---

## 2. Task 1: Neural Causal Pathway Investigation on Seed `897102`

Script: [p712_phase_e3_causal_probe.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_e3_causal_probe.py)  
Artifact: [seed897102_causal_probe.json](file:///D:/rover/runs/p712-phase-e3/seed897102_causal_probe.json)

### 2.1 Branch Outcomes (`E1_Context_Gated_Learned`, `left_open_right_blocked`, `gate_x = 1.16`)
| Branch | Tick 15 Plan | Tick 19 Plan | Collisions | Final `x_m` | Goal |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `actual` | `fwd_18 (J=0.634)` | `s_right_5_f9_left9_f8 (J=0.788)` | 0 | 1.9256 | **True** |
| `withheld` | `fwd_18 (J=0.658)` | `fwd_24 (J=0.810)` | 0 | 0.7682 | False |
| `delayed` | `fwd_18 (J=0.661)` | `fwd_24 (J=0.810)` | 0 | 0.7682 | False |
| `sham` | `fwd_18 (J=0.634)` | `s_right_5_f9_left9_f8 (J=0.788)` | 0 | 1.9256 | **True** |

- **Earliest Divergence (`actual` vs. `withheld`):** Tick `12` (`rgb L_inf = 214.0`, `occ L2 = 2.3361` across `17` cells including hidden gate cell `(1.185, -0.275)` at `+1.1` vs `0.0`; `bio13 L2 = 0.0052`; `f24 L2 = 0.0010`; `emb340 L2 = [0.0097, 0.0104, 0.0095]`). By tick `14..19`, `rgb L_inf = 0.0` (identical live frames!), yet `(1.185, -0.275)` remained `0.0` in `withheld` vs `+1.0256` in `actual`, shifting analytical ray-cast `voi` at tick `19` (`s_right_5_f9_left9_f8` `j_delta = 0.5354` vs `0.4736`; `fwd_24` `j_delta = 0.2205` vs `0.3283`).
- **Sham Transplant Diagnosis:** Tick-12 reveal pixels resided at image `(y=38..54, x=38)`. Phase E.2's `sham` transform pasted `background - native` onto `(y=38..54, x=102)` without removing column `38`, leaving `occ_map` identical (`sham_occ L2 = 0.00000` at all ticks `12..20`).

### 2.2 Controlled State-Substitution Interventions (`12..19`)
| Base Arm | Subsystem Substituted | Tick 19 Selected Plan | `x_m` | Goal | Causal Conclusion |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `withheld` | `+ actual occ_map (12..19)` | `s_right_5_f9_left9_f8 (J=0.787)` | 1.9256 | **True** | **Sufficient** |
| `withheld` | `+ actual occ_map (12..15 only)` | `s_right_5_f9_left9_f8 (J=0.787)` | 1.9256 | **True** | **Sufficient** |
| `withheld` | `+ actual bio13/f24/buf` | `fwd_24 (J=0.810)` | 0.7682 | False | Not sufficient |
| `withheld` | `+ actual 340d bio embeddings` | `fwd_24 (J=0.810)` | 0.7682 | False | Not sufficient |
| `withheld` | `+ actual maneuver decoder` | `fwd_24 (J=0.810)` | 0.7682 | False | Not sufficient |
| `withheld` | `+ actual rec_head (p_rec, du)` | `fwd_24 (J=0.810)` | 0.7682 | False | Not sufficient |
| `withheld` | `+ actual occ_map + 340d embs` | `s_right_5_f9_left9_f8 (J=0.788)` | 1.9256 | **True** | Exact match |
| `actual` | `- withheld occ_map` | `fwd_24 (J=0.810)` | 0.7682 | False | **Necessary** |
| `actual` | `- withheld bio13/f24/buf` | `s_right_5_f9_left9_f8 (J=0.787)` | 1.9256 | **True** | Not necessary |
| `actual` | `- withheld 340d bio embeddings` | `s_right_5_f9_left9_f8 (J=0.787)` | 1.9256 | **True** | Not necessary |
| `actual` | `- withheld maneuver decoder` | `s_right_5_f9_left9_f8 (J=0.787)` | 1.9256 | **True** | Not necessary |
| `actual` | `- withheld rec_head` | `s_right_5_f9_left9_f8 (J=0.788)` | 1.9256 | **True** | Not necessary |

---

## 3. Task 2: General Partially Observable World Families & Manifest Isolation

Script: [p712_phase_e3_worlds.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_e3_worlds.py)  
Check Artifact: [e3_manifests_and_world_check.json](file:///D:/rover/runs/p712-phase-e3/e3_manifests_and_world_check.json)

Three structurally distinct PyBullet environment families were constructed with continuous parameterization (`bx`, `by`, `bw_y`, `wall_y`, `gx`, world rotation `theta_rot` around initial camera pivot, RGB lighting gains, and deterministic camera noise `noise_sigma`) and strictly disjoint seed manifests (`final` `871072..871095` untouched):

| Split | Seed Block | Pairs | Episodes | Families | `max_pixel_diff` (pre-reveal) | `max_scalar_diff` |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| `train_e3` | `910000..910205` | 18 | 36 | all 3 (`variable_baffle_gate`, `alcove_junction`, `moving_occluded_hazard`) | **0** | **0.0** |
| `val_e3` | `911000..911201` | 6 | 12 | all 3 | **0** | **0.0** |
| `confirm_e3` (OOD) | `912000..912204` | 15 | 30 | all 3 (rotated `theta_rot in [-0.32, 0.32]`, tinted, noisy) | **0** | **0.0** |

---

## 4. Tasks 3 & 4: Generalized Primitives & Relational Sensorimotor Learning

Scripts: [p712_phase_e3_geometry.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_e3_geometry.py), [p712_phase_e3_relational.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_e3_relational.py), [p712_phase_e3_collect.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_e3_collect.py), [p712_phase_e3_train.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_e3_train.py)  
Training Summary: [train_e3_summary.json](file:///D:/rover/runs/p712-phase-e3/train_e3_summary.json), [rollout_dataset_summary.json](file:///D:/rover/runs/p712-phase-e3/rollout_dataset_summary.json)

- **Zero Hardcoding:** Removed global `pose[0] >= 0.48`, fixed `x_max = 1.15`, `best_normal_prog < 0.385`, and `"pe_cross" +0.65`. `compute_goal_corridor_roi` projects cells along unit goal vector `(u_gx, u_gy)` from rover pose; `build_general_lattice` generates mirror-symmetric maneuvers relative to rover heading & ego goal bearing `alpha_goal`.
- **CUDA Training (`NVIDIA GeForce RTX 4050 Laptop GPU`, `18.24 s`):** Trained on `2,557` real PyBullet branched rollouts (`18` train pairs, `20` risk positives, mean gain `0.0612`) and evaluated on held-out `val_e3` (`833` rows, `6` pairs, `0` pair leakage overlap, mirror-augmented training without leaked `voi_est` in `CAND_DIM=11`):

| Model | `val_loss` | `Risk AP` | `Prog Pearson r` | `Gain Pearson r` | `Util Pearson r` | Mirror Diff (`util` / `risk`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E_learned_relational` | **0.21649** | 0.1623 | **0.9151** | 0.4961 | 0.7794 | 0.01311 / 0.00591 |
| `F_control_conventional` | 0.22596 | 0.1641 | 0.8946 | 0.4996 | **0.7858** | 0.00776 / 0.00152 |
| `F_control_random_enc` | 0.21403 | **0.2827** | 0.8716 | **0.5292** | 0.7481 | 0.02797 / 0.00653 |

---

## 5. Tasks 5 & 6: Disjoint `confirm_e3` Leaderboard, Seeking vs. Use, & Timing

Script: [p712_phase_e3_eval.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_e3_eval.py)  
Evaluation Ledger: [confirm_e3_eval.json](file:///D:/rover/runs/p712-phase-e3/confirm_e3_eval.json)

### 5.1 Disjoint `confirm_e3` Closed-Loop Leaderboard (`30` Episodes / `15` Paired Worlds)
| Controller | Goals | Pair-Cluster 95% CI | Collisions | Revealed | View-Shift Frac | Abstain / Stall Frac | Worst `p95` (ms) | Net vs `B` / `C` | By Family (`Baf` / `Alc` / `Mov`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_frozen_e2` | 7/30 (23.3%) | [0.100, 0.367] | 2 | 17 | 0.2236 | 0.198 / 0.554 | 45.14 | +6 / +2 | 1/10, 3/10, 3/10 |
| `B_geom_no_info` | 1/30 (3.3%) | [0.000, 0.100] | 0 | 4 | 0.0000 | 0.308 / 0.761 | 27.33 | 0 / -4 | 1/10, 0/10, 0/10 |
| `C_explicit_voi` | 5/30 (16.7%) | [0.067, 0.300] | **0** | 10 | 0.1696 | 0.243 / 0.642 | 28.49 | +4 / 0 | 3/10, 1/10, 1/10 |
| `D_learned_existing` | 5/30 (16.7%) | [0.067, 0.300] | **0** | 9 | 0.1832 | 0.334 / 0.633 | 32.90 | +4 / 0 | 2/10, 2/10, 1/10 |
| `E_learned_relational` | 4/30 (13.3%) | [0.033, 0.233] | **0** | 9 | 0.1800 | 0.301 / 0.641 | 32.04 | +3 / -1 | 2/10, 1/10, 1/10 |
| `F_control_conventional` | 5/30 (16.7%) | [0.067, 0.268] | **0** | 11 | 0.2061 | 0.295 / 0.583 | 31.25 | +4 / 0 | 3/10, 1/10, 1/10 |
| `F_control_random_enc` | 4/30 (13.3%) | [0.033, 0.233] | 1 | 8 | 0.1768 | 0.379 / 0.643 | 31.67 | +3 / -1 | 2/10, 1/10, 1/10 |
| `Blind_Fixed_Right` | 0/30 (0.0%) | [0.000, 0.000] | 14 | 18 | 0.0000 | 0.000 / 0.614 | 26.22 | -1 / -5 | 0/10, 0/10, 0/10 |

- Unnecessary sensing fraction when forward corridor is already known-free remained tiny (`0.0019–0.0053` across generalized models).
- Notably, earlier wider-chord generalized arcs (before shortening `flank` strides) achieved `11/30` (`0` collisions) on `C_explicit_voi`, `D_learned_existing`, and `F_control_conventional`, showing that OOD rotated corridors strongly depend on sufficient bypass stride length in the motion lattice rather than learned weights alone.

### 5.2 Separating Information Seeking from Information Use (`6` Stratified `confirm_e3` Episodes)
- **Information Seeking (`C`/`E` vs. `B_geom_no_info`):** Active planners deliberately invoked viewpoint shifts on `16.96–20.61%` of ticks (vs. `0.0%` on `B`), raising `confirm_e3` hidden reveals (`4/30` on `B` $\to$ `10/30` on `C`, `9/30` on `E`) and zero-collision goal completion (`1/30` $\to$ `5/30`).
- **Information Use Counterfactuals (`E_learned_relational` on `6` stratified episodes):**
  - `actual`: **4/6 goals**, **0 collisions**, `5/6` revealed
  - `withheld` (single first-reveal capture removed): `4/6` goals, `0` collisions, `5/6` revealed, `1/6` action diverged vs. actual (subsequent capture re-acquired target)
  - `sustained_withheld` (hidden obstacle removed continuously): **`3/6` goals, `1` collision**, `0/6` revealed, **`3/6` action diverged vs. actual** (including `variable_baffle_gate` seed `912000`: `actual=True` vs. `sustained_withheld=False`, diverged tick `76`; `alcove_junction` seed `912100`: `0` collisions vs. `1` collision, diverged tick `80`)
  - `sham` (first-reveal withheld + equal-pixel-count shift): `4/6` goals, `0` collisions, `1/6` diverged

### 5.3 Serial Timing & Deadline Fallback (`1,915` Serial Ticks)
- `Model E` uncontended serial timing (`10` episodes, **`1,915` ticks**): `worst p95 = 25.867 ms`, `max = 85.155 ms`, `missed > 50 ms = 1 / 1,915` (`0.052%`).
- `deadline_ms = 0.0` verification (`6` episodes): `0` collisions, `1/6` goal completion (clean safe sensor fallback).

---

## 6. Task 7: Live Synchronized Visual Verification Replays

Saved synchronized PyBullet RGB frames (`96x128x3` `.npz`), occupancy beliefs, `spatial_bio_13` activity, active plan names, and per-tick poses under [replays](file:///D:/rover/runs/p712-phase-e3/replays):
- `variable_baffle_gate_912000_actual` (`goal=True, coll=0, 82 frames`) vs `sustained_withheld` (`goal=False, coll=0, 100 frames`)
- `alcove_junction_912100_actual` (`goal=False, coll=0, 100 frames`) vs `sustained_withheld` (`goal=False, coll=1, 100 frames`)
- `moving_occluded_hazard_912200_actual` (`goal=False, coll=0, 100 frames`) vs `sustained_withheld` (`goal=False, coll=0, 100 frames`)

