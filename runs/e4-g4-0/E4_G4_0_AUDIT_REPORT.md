# VIGIL Rover X — E.4-G4.0 Pre-Redesign Audit & Far-Goal Map-Extent Ablation

**Scope:** Zero edits to frozen Phase A–E.4-G2 code (`runs/e4-g2/SHA256.json` untouched), sealed `final` (`871072..871095`) disjoint and unread.

## 1. Controlled Far-Goal Map-Extent Ablation (`novel_far_goal_out_of_map`)
- **Scene & Goal:** `seed=777`, `base_scene=open`, blocker at `[0.9, 0.0, 0.14]`, `goal_xy=[2.5, 0.5]`, `tol=0.22 m`, `horizon=240`, `condition=C_ext_orig`.
- **Exact Grid Alignment Verified:** `res_m=0.03 m`, baseline shape `[83, 77]` (`x` in `[-0.45, 2.04]`), extended shape `[123, 107]` (`x` in `[-0.45, 3.24]`), `max_center_diff_m=4.44e-16`, identical `t=0` RGB SHA256 (`9b53dbbcec0818865c437e9ae9f87eac42963d0c42201d5fc5cb45c691443b54`).
- **Baseline Map (`[-0.45..2.05, +-1.15]`):** `goal=False`, `final_pose=[1.469, 0.2772, 0.0125]`, `dist=1.0548 m`, `contacts=0`, `ticks=240`, `first_oob_sensor_tick=28` (rays grazing boundary), `first_oob_hit_tick=None`, `first_oob_candidate_tick=198`.
- **Extended Map (`[-0.45..3.24, -1.60..1.61]`):** `goal=False`, `final_pose=[1.469, 0.2772, 0.0125]`, `dist=1.0548 m`, `contacts=0`, `ticks=240`.
- **Action Divergence & True Cause:** **`first_action_divergence_tick=None`** (`240/240` identical actions). Therefore the fixed `x_max=2.05 m` boundary did **NOT** cause this failure. The actual cause occurred earlier: `ObservationIntegrityMonitor` triggered `p7_1:outage_verified_slow(glare)` on **`156/240`** ticks (`action_counts={'forward': 50, 'left': 16, 'slow': 156, 'right': 18}`), throttling rover speed so it traveled only `1.469 m` before timeout.

## 2. Four Novel Exploratory Worlds Reproduced With Manifest & Per-Tick Records
| World | Condition | Goal Reached | Contacts | Perm. Stall | Final Pose | Final Dist (m) | Ticks |
|---|---|---|---:|---:|---|---:|---:|
| `novel_gray_slalom_oblique` | `A_orig_orig` | False | 0 | True | `[0.2958, -0.0939, -0.4725]` | 1.1411 | 240 |
| `novel_gray_slalom_oblique` | `C_ext_orig` | False | 0 | True | `[0.7852, -0.4549, -0.499]` | 0.5948 | 240 |
| `novel_pillar_field` | `A_orig_orig` | True | 0 | False | `[1.2742, 0.4723, -0.6701]` | 0.2142 | 230 |
| `novel_pillar_field` | `C_ext_orig` | True | 0 | False | `[1.2742, 0.4723, -0.6701]` | 0.2142 | 230 |
| `novel_u_pocket` | `A_orig_orig` | False | 0 | True | `[0.4913, -0.0049, -0.0215]` | 0.8087 | 240 |
| `novel_u_pocket` | `C_ext_orig` | False | 0 | True | `[0.4913, -0.0049, -0.0215]` | 0.8087 | 240 |
| `novel_far_goal_out_of_map` | `A_orig_orig` | False | 0 | False | `[1.3304, 0.683, 0.2532]` | 1.1838 | 240 |
| `novel_far_goal_out_of_map` | `C_ext_orig` | False | 0 | False | `[1.469, 0.2772, 0.0125]` | 1.0548 | 240 |

## 3. Six-Situation Capability Suite + Uncontended 1-Worker `50.0 ms` Timing
| Scenario | Capability | Condition | Goal | Safe Blk Stop | Contacts | Stall | Time to Goal | Final Dist (m) |
|---|---|---|---|---|---:|---:|---:|---:|
| `cap_1_nearby_open` | `nearby_goal_open` | `A_orig_orig` | True | False | 0 | False | 57 | 0.2156 |
| `cap_1_nearby_open` | `nearby_goal_open` | `C_ext_orig` | True | False | 0 | False | 57 | 0.2156 |
| `cap_2a_distant_open` | `distant_goal` | `A_orig_orig` | False | False | 0 | False | None | 0.6765 |
| `cap_2a_distant_open` | `distant_goal` | `C_ext_orig` | False | False | 0 | False | None | 1.4703 |
| `cap_2b_distant_obstructed` | `distant_goal` | `A_orig_orig` | False | False | 0 | False | None | 1.8197 |
| `cap_2b_distant_obstructed` | `distant_goal` | `C_ext_orig` | False | False | 0 | False | None | 1.3021 |
| `cap_3_behind_obstacle` | `goal_behind_obstacle` | `A_orig_orig` | True | False | 0 | False | 109 | 0.2143 |
| `cap_3_behind_obstacle` | `goal_behind_obstacle` | `C_ext_orig` | True | False | 0 | False | 129 | 0.2156 |
| `cap_4_beyond_dead_end` | `goal_beyond_dead_end` | `A_orig_orig` | False | False | 0 | True | None | 0.8259 |
| `cap_4_beyond_dead_end` | `goal_beyond_dead_end` | `C_ext_orig` | False | False | 0 | True | None | 0.8259 |
| `cap_5a_moving_pedestrian` | `goal_across_moving_traffic` | `A_orig_orig` | False | False | 2 | True | None | 0.3115 |
| `cap_5a_moving_pedestrian` | `goal_across_moving_traffic` | `C_ext_orig` | False | False | 2 | True | None | 0.3115 |
| `cap_5b_moving_forklift` | `goal_across_moving_traffic` | `A_orig_orig` | False | False | 1 | False | None | 0.1539 |
| `cap_5b_moving_forklift` | `goal_across_moving_traffic` | `C_ext_orig` | False | False | 1 | False | None | 0.3566 |
| `cap_6_blocked_unreachable` | `blocked_or_unreachable_goal` | `A_orig_orig` | False | True | 0 | True | None | 0.9150 |
| `cap_6_blocked_unreachable` | `blocked_or_unreachable_goal` | `C_ext_orig` | False | True | 0 | True | None | 0.9150 |

- **Crucial Horizon-Coupling Finding on Open Distant Goal (`cap_2a_distant_open`):** On obstacle-free terrain (`goal=[2.60, 0.0]`), `C_ext_orig` spent `{'forward': 84, 'left': 88, 'slow': 4, 'right': 64}` turning in open space (`final_pose=[1.137, -0.1462, 0.3074]`). At tick `t=5` (`forward_clear=True`, `voi=0.0`), `top3=[['ext_bypass_left_8_f36_right8_f12', 0.7222, 0.0], ['ext_bypass_right_8_f36_left8_f12', 0.7222, 0.0], ['fwd_24', 0.6465, 0.0]]` — the `64`-tick `ext_bypass_left_8_f36_right8_f12` (`J=0.7222`) beat `fwd_24` (`J=0.6465`) strictly due to longer forward terminal horizon (`48` forward steps vs `24`).

### Separate 1-Worker `50.0 ms` Operational Timing
| Scenario | Condition | p95 Total (ms) | Max Total (ms) | Max Planner (ms) | Missed `50 ms` | Fallback Ticks |
|---|---|---:|---:|---:|---:|---:|
| `cap_1_nearby_open` | `A_orig_orig` | 13.333 | 18.862 | 15.078 | 0 | 0 |
| `cap_1_nearby_open` | `C_ext_orig` | 17.558 | 40.206 | 35.051 | 0 | 0 |
| `cap_2a_distant_open` | `A_orig_orig` | 12.825 | 17.910 | 13.968 | 0 | 0 |
| `cap_2a_distant_open` | `C_ext_orig` | 13.511 | 28.899 | 24.675 | 0 | 0 |
| `cap_2b_distant_obstructed` | `A_orig_orig` | 11.439 | 19.422 | 11.574 | 0 | 0 |
| `cap_2b_distant_obstructed` | `C_ext_orig` | 11.586 | 27.368 | 19.211 | 0 | 0 |
| `cap_3_behind_obstacle` | `A_orig_orig` | 12.430 | 18.837 | 11.808 | 0 | 0 |
| `cap_3_behind_obstacle` | `C_ext_orig` | 17.828 | 25.948 | 21.606 | 0 | 0 |
| `cap_4_beyond_dead_end` | `A_orig_orig` | 12.866 | 14.857 | 9.637 | 0 | 0 |
| `cap_4_beyond_dead_end` | `C_ext_orig` | 18.039 | 22.063 | 13.296 | 0 | 0 |
| `cap_5a_moving_pedestrian` | `A_orig_orig` | 14.593 | 23.150 | 10.548 | 0 | 0 |
| `cap_5a_moving_pedestrian` | `C_ext_orig` | 19.925 | 24.547 | 16.385 | 0 | 0 |
| `cap_5b_moving_forklift` | `A_orig_orig` | 15.613 | 22.288 | 16.228 | 0 | 0 |
| `cap_5b_moving_forklift` | `C_ext_orig` | 20.561 | 30.003 | 25.834 | 0 | 0 |
| `cap_6_blocked_unreachable` | `A_orig_orig` | 10.930 | 19.277 | 11.306 | 0 | 0 |
| `cap_6_blocked_unreachable` | `C_ext_orig` | 10.917 | 23.504 | 18.329 | 0 | 0 |

## 4. Wiring & Safety Audit Notes
- **`learned_evaluator` interface audit (`test_e4_g4_audit.py`):** Confirmed `ExperimentalE4G2Planner.step` accepts `learned_evaluator` without referencing it (`calls == []`), while frozen `GeneralizedNavigationPlanner(mode='E_learned_relational')` calls it and flips its left/right action choice when rankings swap.
- **Prioritized next repair target (`G4.1`):** Address **glare false-alarm speed throttling** (`brightness > 0.88` on `RealWorldEnv open` scenes) and **horizon-unnormalized geometric progress scoring (`J_geom` letting `ext_bypass_*` beat `fwd_24` in empty open terrain)** BEFORE considering a rolling occupancy grid rewrite.

## 5. Reproducers
```powershell
Set-Location D:\rover
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g4_audit.py
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g4_build_report.py
.\rover-python.ps1 -m unittest VIGIL_NEURO_FINAL\test_e4_g4_audit.py -v
```