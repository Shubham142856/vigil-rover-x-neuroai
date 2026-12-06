# Stage 1 — Executive Failure Isolation & Event-Triggered Commitment Report (Deliverable 2)

**Audit Script:** [e4_stage1_executive_factorial.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_stage1_executive_factorial.py)  
**Verified Artifact:** [runs/stage1-executive-factorial-20261204-034624-621669/summary.json](file:///D:/rover/runs/stage1-executive-factorial-20261204-034624-621669/summary.json) (`408` factorial/component + `48` `Planner_Only` runs, deterministic `P0-1 + P0_2b_LocalClear` + `_vigil_uid`, `ORACLE_KEYS` zero-leak).

---

## 1. Matched `2×2` Factorial + Event-Triggered Commitment Summary (`controls(12)` & `val(36)`)

| Experimental Arm | Schedule | Score Terms | `controls(12)` CF | `controls` Stops | `controls` Contacts | `val(36)` CF | `val(36)` CE / Tot | `val` Stops |
| --- | --- | --- | :---: | ---: | :---: | :---: | :---: | ---: |
| `Planner_Only` *(Native)* | Native geom | Native `j_geom` | **`9/12` (`75.0%`)** | **`0.00`** | `0 / 0` | **`4/36` (`11.1%`)** | `21 / 27` | `16.72` |
| `A_OrigSched_NoScore` | Long macro | `j_base` only | `7/12` (`58.3%`) | `63.83` | `0 / 0` | `1/36` (`2.8%`) | `21 / 36` | `29.36` |
| `C_SixTick_NoScore` | 6-tick trunc | `j_base` only | **`5/12` (`41.7%`)** | `71.50` | `2 / 6` | `1/36` (`2.8%`) | `21 / 26` | `29.19` |
| `B1_OrigSched_BioMLP` | Long macro | `Bio_Full_MLP` | `5/12` (`41.7%`) | `93.75` | `1 / 1` | `1/36` (`2.8%`) | `28 / 32` | `25.39` |
| `D1_SixTick_BioMLP` | 6-tick trunc | `Bio_Full_MLP` | `5/12` (`41.7%`) | `84.42` | `1 / 1` | `1/36` (`2.8%`) | `27 / 33` | `27.11` |
| **`E1_EventCommit_BioMLP`** | **EventCommit** | `Bio_Full_MLP` | **`7/12` (`58.3%`)** | `75.75` | **`0 / 0`** | `1/36` (`2.8%`) | `24 / 30` | `29.36` |
| `B2_OrigSched_Mode2` | Long macro | `MaleCNS_Mode2` | `1/12` (`8.3%`) | `112.50` | `1 / 4` | `0/36` (`0.0%`) | `21 / 23` | `34.22` |
| `D2_SixTick_Mode2` | 6-tick trunc | `MaleCNS_Mode2` | `1/12` (`8.3%`) | `113.25` | `1 / 4` | `0/36` (`0.0%`) | `21 / 26` | `36.50` |
| `E2_EventCommit_Mode2` | EventCommit | `MaleCNS_Mode2` | `1/12` (`8.3%`) | `110.17` | `0 / 0` | `0/36` (`0.0%`) | `23 / 28` | `37.28` |

---

## 2. Risk vs Utility+Progress Component Isolation on `MaleCNS_Mode2` (`controls(12)`)

Running `D2_SixTick_Mode2` with **only** the calibrated hazard term (`risk_only`) vs **only** the progress+utility terms (`util_prog_only`) completely overturns the hypothesis that over-conservative risk braking caused `MaleCNS_Mode2`'s control collapse:

| Component Arm (`controls(12)`) | `cf_goals` | `cf_goal_rate` | `contact_episodes` / `total` | `mean_needless_stops` | `mean_final_dist_m` |
| --- | :---: | :---: | :---: | ---: | ---: |
| `D2_SixTick_Mode2` (Risk + Util/Prog) | `1/12` | `8.33%` | `1 / 4` | `113.25` | `0.781 m` |
| **`D2_RiskOnly_Mode2`** *(No Util/Prog)* | **`7/12`** | **`58.33%`** | `1 / 2` | **`56.83`** | **`0.357 m`** |
| **`D2_UtilProgOnly_Mode2`** *(No Risk)* | **`0/12`** | **`0.00%`** | `1 / 4` | **`126.92`** | **`0.837 m`** |

### First-Divergence Mechanism (`first_div_controls_vs_A`)

- On static detour controls (e.g., `ctrl_static_detour_0__mL`, `ctrl_static_detour_0__mR`, `ctrl_static_detour_1__mL/mR`) as early as `t = 2`:
  - `A_OrigSched_NoScore` chooses a lateral detour (`right` / `left`) around the alcove obstacle.
  - `MaleCNS_Mode2` predicts tiny calibrated collision risk (`p_risk_cal = 0.0021..0.0079`) yet emits an inflated **`pred_util = +1.012..+1.294`** (`delta_learned = +1.09..+1.50`) on **`fwd_8`** (a short 8-tick forward move pointed directly at the wall), overwhelming geometric + VOI detour utility (`j_base = 0.21..0.33`).
  - Removing `-2.40 * p_risk_cal` (`D2_UtilProgOnly_Mode2`) preserves that exact `fwd_8` greedy pull (`t=2`, `delta_learned = +1.4836`), driving the rover nose-first up to the obstacle where Stage-0 / safety stops lock it in place for the remaining horizon (`126.92` needless stops, `0/12` goals).
  - Conversely, keeping **only** risk (`D2_RiskOnly_Mode2`) restores **`7/12` (`58.33%`)** goal completion and drops needless stops below `A_OrigSched_NoScore` (`56.83` vs `63.83`), choosing multi-step `ext_bypass_left/right` detours cleanly.

---

## 3. Event-Triggered Hierarchical Motor Commitment Prototype (`E1`, `E2`)

We implemented event-triggered commitment (`schedule_mode="event_commit"` in [e4_stage1_executive_factorial.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_stage1_executive_factorial.py)):
- **Immediate safety overrides (zero suppression):** Stage-0 tactile whiskers, camera blackout, Stage-0 biological threat fusion, or `is_fresh and dyn_urgent` immediately interrupt the committed plan (no `dyn_weight < 0.30` gate or fixed `80`-tick lock).
- **Continuation safety verification & switching hysteresis:** The remaining committed tail is scored alongside fresh candidates (`__continue_active__`), and replanning switches away from a safe active plan only when
  `J_t(a_new) - J_t(a_continue) > C_switch + eta_t`, with `C_switch = 0.08` and `eta_t = 0.12 * mean(roi["cell_u"])`.
- **Empirical Outcome:**
  - On `Bio_Full_MLP`, **`E1_EventCommit_BioMLP` raises `controls(12)` from `5/12` (`B1`, `D1`) to `7/12` (`58.33%`) with `0` contacts**, matching `A_OrigSched_NoScore` while reducing stops vs `B1` (`93.75 -> 75.75`).
  - On `MaleCNS_Mode2`, `E2_EventCommit_Mode2` (`1/12`, `0` contacts vs `1` in `D2`) **cannot** rescue behavior on its own because `pred_util` (`d_cand`-dominated) already corrupts the initial `t=2` maneuver selection (`fwd_8`) before any valid detour is committed.
  - Note also the candidate-pool difference: native `Planner_Only` (`9/12` controls, `4/36` val, `0.0` stops on controls) still outperforms both `comparison_candidates("D")` `j_base` executives (`A=7/12`, `C=5/12`) and `val_36` (`4/36` vs `0–1/36`), showing that learned utilities must improve *upon* native geometric planning rather than overriding long-horizon detours with short-sighted `d_cand` bias.
