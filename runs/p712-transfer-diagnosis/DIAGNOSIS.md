# VIGIL-ROVER X — P7.12 Failure Diagnosis, Phase A Integrity & Phase B Planner Audit

**Date:** 2026-12-02  
**Repository Revision:** `9cf5fddf88c2b2c3d37104d20ae334a25c4baa74` (`main...origin/main`)  
**Authorized Scope:** Phase A (Experimental Integrity) & Phase B (Planner Integration Before Retraining) under `runs/p712-transfer-diagnosis/`, keeping frozen references (`P7.10`, `P7.11`), frozen `P7.12` checkpoints, and sealed `final` (`871072..871095`) untouched.

---

## Executive Verdict & Promotion Decision

- **Operational Decision:** **REJECT** both frozen P7.12 checkpoints (`runs/p712-learning-gate/train_run/p712_weights.npz` and `runs/p712-transfer-diagnosis/repair_train/p712_weights.npz`) for operational promotion. Retain **P7.10 `lattice_sensor_only`** and **P7.11 `MotionConfirmedPlanner`** (separate experimental dynamic-protection reference). Keep `final` (`871072..871095`) **sealed**.
- **Phase A Root Cause Resolved:** The 6 observation restoration mismatches (`obs["rgb"]` drift on `872004, 872005, 872007, 872008, 872009, 872011`) were caused by `RealWorldEnv.observe()` calling `self._sensor_model.whisker()` on duplicate snapshot observations (advancing `_rng` by 2 draws and shifting all downstream camera noise) plus omitted `rng_state`/`motor` in `snapshot_state()` and a stale `planner._plan = ()` attribute typo in `_rollout_remaining` (live queue is `planner.plan`). Fixing both yielded **`25/25` bit-exact unforced restorations** across initial observations, per-tick observation digests, action sequences, pose traces, and final states.
- **Phase B Planner Defect Isolated:** Factorial ablation on `dev_v2` isolated `soft_risk_pen` (`bio_risk_weight = 0.70` applied sub-threshold via inflated `r_arb = max(r4, r8) + 0.5*|r4 - r8|` and weighted `0.70` on straight vs `0.25` on turns) as the exact cause of closed-loop collapse: `P712_repair` **risk-only** reproduced **`0/12`** `dev_v2` forklift goals (`12` col), whereas **info-only** (`5/12`) and **progress-only** (`7/12`) incurred `0` losses vs P7.10. Removing that bias (`bio_symmetric_excess_risk=True`, `bio_risk_weight * max(0.0, r4 - 0.50)`) recovered **`871068` (`0` col, `1.3144 m`)** and lifted `dev_confirm` forklift goals from **`1/12 -> 6/12`** (repair) and **`8/12`** (orig), yet failed strict superiority over P7.10 across all 36 `dev_confirm` episodes (`4` gains / `5` losses with repair; `lab_glass_wall` `11/12` vs `12/12`), proving `m4/m8` single-step (`a0`) `6+42` predictions still cannot distinguish full candidate maneuver sequences $\tau$.
- **Selected Next Experiment (Phase C only):** Implement **maneuver-conditioned supervised physical-outcome prediction** $R_\theta(b_t, \tau, H)$ while holding the `24x24` representation and graph masks fixed first (do not simultaneously execute Phases D–G).

---

## Phase A — Experimental Integrity & Contact Label Separation

### 1. Counterfactual Restoration Verification (`25/25` Bit-Exact)
- **Before Phase A fix:** `19/25` bit-exact; `6` `warehouse_forklift_cross` seeds had `obs["rgb"]` divergence (`max abs diff = 12` on `872004`).
- **Fixes verified in `real_world_env.py` & `p712_diagnosis_causal.py`:**
  1. Per-tick `(tick, raw_left, raw_right)` whisker caching inside `RealWorldEnv.observe()` + saving `rng_state`, `motor`, and `whisker_cache` in `snapshot_state()`/`restore_state()`.
  2. Queue reset fix `planner.plan = []` (instead of `planner._plan = ()`) in `_rollout_remaining`.
  3. Unforced replay verification checking `init_obs_exact`, `obs_digests_exact`, `actions_exact`, `pose_trace_exact`, `final_obs_sha256_exact`, and `final_state_exact`.
- **After Phase A fix (`causal_and_stage3_audit.json`):** **`25/25` (`871068` + `24` `dev_v2`) passed all 6 bit-exact checks (`100%`)**.
- **Updated `dev_v2` verified disagreement summary (`n = 24` verified):**
  - State types (`6+42`): `23` `all_contact_free`, `0` `mixed`, `1` `all_tested_contact`.
  - Under **common `sensor_only` continuation** (`n = 24`): `p712_action` had `5` fewer collisions, `19` equal, `0` more; `3/24` had accurate `6+42` prediction yet collided downstream (`8/24` under native `bio_p712`).
- **Updated `871068` (`disagree_tick = 26`, `restoration_verified: true`) with fixed `planner.plan` reset:**
  - `sensor_action = "forward"` (`6` ticks) + `sensor_only` -> **`0` collisions, goal completed (`x_m = 1.5206 m`)**.
  - `p712_action = "right"` (`cautious_right_6_slow8`, `6` ticks) + `sensor_only` -> **`1` collision at tick `105` (`goal=false`, `x_m = 1.1751 m`)**, matching native `bio_p712` (`1` col at tick `107`).

### 2. Separated Contact & Decision Metrics (`dev_v2`, `dev_v2_audit.json`)
| Scenario (`12` eps) | `decisions` | `contacts_full` (`6+42`) | `contacts_at_start` (`started_in_contact` dec.) | `new_contacts_full` | `tactile_contacts` | `within_budget` (`new`) | `beyond_budget` (`rows_over_budget`) | Mixed States (`full` / `new` / `budget`) | `all_tested_new_contact` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `warehouse_forklift_cross` | `84` | `210` | `25` (`5`) | `185` | `120` | `199` (`174`) | `11` (`300`) | `15` (`8` eps) / `15` (`8` eps) / `14` (`8` eps) | `30` |
| `looming_post` | `72` | `2` | `0` (`0`) | `2` | `7` | `2` (`2`) | `0` (`300`) | `2` (`1` ep) / `2` (`1` ep) / `2` (`1` ep) | `0` |

*(Note: `all_tested_new_contact` counts states where all 5 primitive actions suffered new contact under `6+42`; it does not assert no physical maneuver exists.)*

---

## Phase B — Planner Integration Audit (Frozen Checkpoints)

### 1. Decision Trace on Diagnostic Seed `871068` (`tick = 26`, `phase_b_planner_audit.json`)
- **Geometry Rank 1 (`fwd_6`):** `geom_j = +0.20885` (`progress_x = 0.1686 m`, `min_clear = 0.0849 m`). Under original P7.12 weights: `r4_prot = 0.3411`, `r8_prot = 0.1023`, **`r_arb = 0.4606`**, `bio_risk_term = -0.22567`, dropping `fwd_6` to **`bio_j = -0.00539` (Rank 9)**.
- **Bio Rank 1 (`cautious_right_6_slow8`, 14 steps):** `geom_j = +0.15997` (Rank 2), `r4_prot = 0.0127`, `bio_prog_term = +0.03190`, `bio_info_term = +0.02323`, `bio_risk_term = -0.00241` -> **`bio_j = +0.21270` (Rank 1)**, committing `103` persist steps (`replan_count = 17` vs `26`) and reaching the crossing at tick `107`.

### 2. Factorial Term Isolation & Repair Screening on `dev_v2` + `871068` (`phase_b_planner_audit.json` & `phase_b_repair_screening.json`)
| Variant (Identical Sensor Pipeline) | `forklift` G / Col / `x_m` | `looming_post` G / Col / `x_m` | Paired vs P7.10 (forklift) | `seed 871068` |
|---|---:|---:|---:|---|
| `P710_sensor_only` | `3/12` / `9` / `1.0108 m` | `0/12` / `0` / `0.7489 m` | ref | Goal (`0` col, `1.5206 m`) |
| `P711_sensor_only` | `6/12` / `6` / `1.1105 m` | `0/12` / `0` / `0.7209 m` | `+5 / -2` | Goal (`0` col, `0.8925 m`) |
| `P712_orig_full_bio_term` | `2/12` / `10` / `1.0853 m` | `2/12` / `0` / `0.7815 m` | `+1 / -2` | Col tick `107` (`1.1802 m`) |
| `P712_repair_full_bio_term` | `0/12` / `12` / `0.9452 m` | `0/12` / `0` / `0.7922 m` | `+0 / -3` | Col tick `113` (`1.0813 m`) |
| `P711_plus_repair_bio_term` | `2/12` / `10` / `0.8432 m` | `0/12` / `0` / `0.7718 m` | `+1 / -2` | — |
| `P712_repair_risk_only_no_prog_info` | `0/12` / `12` / `0.9632 m` | `4/12` / `0` / `0.7977 m` | `+0 / -3` | — |
| `P712_repair_info_only_no_risk_prog` | `5/12` / `7` / `1.1091 m` | `0/12` / `0` / `0.7594 m` | `+2 / -0` | — |
| `P712_repair_prog_only_no_risk_info` | `7/12` / `5` / `1.1089 m` | `1/12` / `0` / `0.6940 m` | `+4 / -0` | — |
| `R2_replan4_repair` (`replan_interval=4`) | `0/12` / `12` / `0.8098 m` | `0/12` / `0` / `0.7827 m` | `+0 / -3` | Col tick `115` (`0.7438 m`) |
| `R3_prog_info_repair` (`bio_risk_weight=0`) | `7/12` / `5` / `1.0829 m` | `1/12` / `0` / `0.7738 m` | `+4 / -0` | Col tick `117` (`0.9324 m`) |
| **`R1_sym_excess_orig`** | `8/12` / `4` / `1.0859 m` | `2/12` / `0` / `0.7864 m` | `+7 / -2` | Col tick `116` (`0.8269 m`) |
| **`R1_sym_excess_repair`** *(selected)* | **`7/12` / `5` / `1.0841 m`** | **`1/12` / `0` / `0.7774 m`** | **`+4 / -0`** | **Goal (`0` col, `1.3144 m`)** |

### 3. Selected Repair Verification (`R1: bio_symmetric_excess_risk=True`, `phase_b_repair_verification.json`)
- **Restored-state causal test (`871068`, `disagree_tick = 26`, `restoration_exact = true`):**
  - Legacy `bio_terminal` (`"right"`): common `sensor_only` continuation collided (`1` col, `1.1751 m`); native collided (`1` col, `1.0813 m`).
  - Selected `R1` (`"forward"`): common `sensor_only` continuation completed goal (`0` col, `1.5206 m`); native completed goal (`0` col, `1.3144 m`).
- **Confirmation panel (`dev_confirm`, `873000..873035`, `36` eps per controller):**
  - `P710_sensor_only`: forklift `7/12` (`5` col), looming `0/12` (`0` col), `lab_glass_wall` `12/12` (`0` col).
  - `P711_sensor_only`: forklift `6/12` (`6` col), looming `0/12` (`0` col), `lab_glass_wall` `12/12` (`0` col) [`+2/-3` vs P7.10].
  - `P712_repair_legacy`: forklift `1/12` (`11` col), looming `0/12` (`0` col), `lab_glass_wall` `12/12` (`0` col) [`+0/-6` vs P7.10].
  - `P712_orig_R1_sym_excess`: forklift **`8/12` (`4` col)**, looming `2/12` (`0` col), `lab_glass_wall` `11/12` (`0` col) [`+5/-3` vs P7.10; `+9/-1` vs legacy].
  - `P712_repair_R1_sym_excess`: forklift **`6/12` (`5` col)**, looming `1/12` (`0` col), `lab_glass_wall` `11/12` (`0` col) [`+4/-5` vs P7.10; `+6/-1` vs legacy].
  - `P711_plus_repair_R1`: forklift `2/12` (`10` col), looming `1/12` (`0` col), `lab_glass_wall` `11/12` (`0` col) [`+2/-7` vs P7.10].

### 4. Single-Worker `20 Hz` (`50 ms` Budget) Operational Timing (`phase_b_operational_timing.json`)
Measured on 1 worker across `304` ticks (`871068`, `872000`, `872012`):
- `P710_sensor_only`: `0/304` missed deadlines — `p50 = 4.957 ms`, `p95 = 12.608 ms`, `p99 = 13.638 ms`, `max = 14.458 ms`.
- `P711_motion_confirmed`: `0/304` missed deadlines — `p50 = 4.987 ms`, `p95 = 12.855 ms`, `p99 = 14.832 ms`, `max = 15.860 ms`.
- `P712_repair_R1` (3-seed BioModular ensemble enabled): `0/304` missed deadlines — `p50 = 8.277 ms`, `p95 = 16.060 ms`, `p99 = 17.760 ms`, `max = 18.894 ms`.

---

## Reproducibility Commands & Verification Status

- **Targeted regression suite (`27/27` passing in `8.376 s`, `0` failures, `0` skips):**  
  `.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_p71*.py" -v`
- **Reproduce Phase A (`dev_v2` collection & `25/25` unforced causal restoration):**  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_diagnosis_collect.py --workers 6`  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_diagnosis_causal.py --workers 6`
- **Reproduce Phase B (factorial isolation, R1 screening/verification, single-worker timing, ledger):**  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_b_planner_audit.py --workers 6`  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_b_planner_audit.py --screen-repairs --workers 6`  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_b_planner_audit.py --verify-repair --workers 6`  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_b_planner_audit.py --timing`  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_b_planner_audit.py --write-ledger`

*(Exact SHA-256 hashes for all scripts, frozen checkpoints, and datasets are recorded in `runs/p712-transfer-diagnosis/decision_ledger.json`.)*
