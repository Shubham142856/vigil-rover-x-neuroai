# VIGIL Rover X — Biological T4/T5 Directional-Motion Crossing Experiment

- **Run Directory:** `runs/e4-bio-crossing-20261203-020200` | **Dataset:** `2006` train / `1038` val prefix rollouts (`risk_rate`: train `0.1196`, val `0.1416`).
- **Contract:** Base=`ExperimentalG41Planner(arm='D')`, `STATE_DIM=155`, `CAND_DIM=14`, validated action prefix=`10` ticks (`0.5 s`), `3` identifiable replicates per learned arm.

## 1. Held-Out Validation Metrics (Disjoint `val` Layout Families)
| Model | Mean Val Risk AP | Mean Val Util Pearson | Mean Val Prog Pearson | Mirror Abs Diff (Util) |
|---|---:|---:|---:|---:|
| `Full_T4T5` | 0.6567 | 0.5082 | 0.3731 | 0.16109 |
| `Dir_Ablated` | 0.6616 | 0.5427 | 0.4343 | 0.1183 |
| `Conv_Motion` | 0.6637 | 0.5276 | 0.3793 | 0.16219 |

## 2. Held-Out Unseen Crossing Layouts (`N = 48` Episodes × Replicates)
| Arm | CF Goals (All Test) | Approaching Conflict Goals | Departing Clear Goals | Contact Episodes | Moving Contact Ep | Mean Delay After Clear (t) | Mean Needless Stops (t) | Diverged vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Planner_Only` | **2/48** (4.2%) | 2/24 (8.3%) | 0/24 (0.0%) | 29 | 29 | 27.38 | 16.21 | 0 |
| `Full_T4T5` | **1/144** (0.7%) | 1/72 (1.4%) | 0/72 (0.0%) | 72 | 72 | 26.87 | 16.03 | 144 |
| `Dir_Ablated` | **0/144** (0.0%) | 0/72 (0.0%) | 0/72 (0.0%) | 69 | 69 | 26.35 | 15.2 | 144 |
| `Conv_Motion` | **1/144** (0.7%) | 1/72 (1.4%) | 0/72 (0.0%) | 72 | 72 | 27.05 | 16.86 | 144 |

## 3. Controls & Canonical Zero-Shot R05 Probes
| Arm | Ego-Rot Static Goals | Static Detour Goals | Controls Needless Stops | R05 Canonical Goals | R05 Contacts |
|---|---:|---:|---:|---:|---:|
| `Planner_Only` | 4/6 | 5/6 | 0.0 | 0/2 | 2 |
| `Full_T4T5` | 11/18 | 11/18 | 4.67 | 0/6 | 5 |
| `Dir_Ablated` | 11/18 | 12/18 | 13.22 | 0/6 | 3 |
| `Conv_Motion` | 11/18 | 15/18 | 6.94 | 0/6 | 4 |

## 4. Paired Cluster Comparisons & Family Breakdown (`Test`)
- **`Full_T4T5_vs_Planner_Only`:** `mean_pair_diff=-0.0347` (95% CI `[-0.1042, 0.0139]` over `24` layout pairs; episode W/L/T=`1/6/137`).
- **`Full_T4T5_vs_Dir_Ablated`:** `mean_pair_diff=0.0069` (95% CI `[0.0, 0.0208]` over `24` layout pairs; episode W/L/T=`1/0/143`).
- **`Full_T4T5_vs_Conv_Motion`:** `mean_pair_diff=0.0` (95% CI `[0.0, 0.0]` over `24` layout pairs; episode W/L/T=`1/1/142`).
- **`Dir_Ablated_vs_Planner_Only`:** `mean_pair_diff=-0.0417` (95% CI `[-0.1042, 0.0]` over `24` layout pairs; episode W/L/T=`0/6/138`).
- **`Conv_Motion_vs_Planner_Only`:** `mean_pair_diff=-0.0347` (95% CI `[-0.1042, 0.0139]` over `24` layout pairs; episode W/L/T=`1/6/137`).

| Layout Family | `Planner_Only` | `Full_T4T5` | `Dir_Ablated` | `Conv_Motion` |
|---|---|---|---|---|
| `te_blind_bay_cross` | 0/16 (colEp=9) | 0/48 (colEp=16) | 0/48 (colEp=15) | 0/48 (colEp=12) |
| `te_chicane_ped_cross` | 2/16 (colEp=11) | 1/48 (colEp=36) | 0/48 (colEp=36) | 1/48 (colEp=34) |
| `te_open_dock_cross` | 0/16 (colEp=9) | 0/48 (colEp=20) | 0/48 (colEp=18) | 0/48 (colEp=26) |

## 5. Model Call Validations (Recording / Reversed / Forced Failure)
- **`te_blind_bay_cross__approach_conflict__gray__mL` (approaching_conflict):** calls=`64`, normal=`G=False, col=0` | reversed_div_tick=`16` (`G=False, col=1`) | forced_fail_count=`72` (exact_fallback_to_base=`True`).
- **`te_blind_bay_cross__depart_clear__gray__mL` (departing_clear):** calls=`32`, normal=`G=False, col=2` | reversed_div_tick=`12` (`G=False, col=1`) | forced_fail_count=`47` (exact_fallback_to_base=`True`).
- **`ctrl_ego_rot_0__mL` (ctrl_ego_rotation_static):** calls=`31`, normal=`G=False, col=0` | reversed_div_tick=`21` (`G=False, col=0`) | forced_fail_count=`32` (exact_fallback_to_base=`True`).
- **`ctrl_static_detour_0__mL` (ctrl_stationary_detour):** calls=`25`, normal=`G=True, col=0` | reversed_div_tick=`0` (`G=False, col=4`) | forced_fail_count=`22` (exact_fallback_to_base=`True`).

## 6. 1-Worker Serial 50 ms Timing (`rep0`)
| Arm | Worst Ep p95 (ms) | Max Total (ms) | Max Planner (ms) | Missed 50 ms |
|---|---:|---:|---:|---:|
| `Planner_Only` | 52.07 | 96.884 | 61.517 | 29 |
| `Full_T4T5` | 51.539 | 136.938 | 131.895 | 47 |
| `Dir_Ablated` | 54.653 | 69.9 | 59.093 | 68 |
| `Conv_Motion` | 49.882 | 63.555 | 56.774 | 62 |
