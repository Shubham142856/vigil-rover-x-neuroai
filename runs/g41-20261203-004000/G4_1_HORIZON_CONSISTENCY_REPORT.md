# VIGIL Rover X — G4.1 Horizon Consistency & Duration Balancing Report

- **Run Directory:** `runs/g41-20261203-004000` | **HEAD:** `3ec8e0dd` | **G2 Verified Hashes:** `37` | **Sealed Final:** `871072..871095 (untouched)`.
- **Step 3 Baseline Arm `A` Replay Parity vs. G4 `C_ext_orig`:** `12/12` bit-exact action, contact, and goal matches (`all_exact_parity=True`).
- **Manifest Deduplication:** `13` total `(layout, seed)` cases -> **`10` unique reachable physical layouts + `1` blocked layout** (`2` geometry duplicates across `novel_4_manifest` & `capability_suite_manifest` differing only in nuisance seed: `[('cap_2b_distant_obstructed', 'novel_far_goal_out_of_map'), ('cap_4_beyond_dead_end', 'novel_u_pocket')]`).

## 1. 2×2 Factorial Outcomes — Unique Physical Cases (`Primary Reachable N = 10`, Blocked `N = 1`)
| Arm | Straight Balance | Common 80t Horizon | CF Goals (Reach) | Contacts (Total / Ep) | Stalls | Mean Ticks to Goal | Mean Final Dist (m) | Blocked Safe Stop | Learned Calls |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| `A` | Off | Off (own len) | **3/10** (30.0%) | 3 / 2 | 4 | 138.67 | 0.6125 | 1/1 | 0 |
| `B` | On | Off (own len) | **3/10** (30.0%) | 3 / 2 | 4 | 138.0 | 0.5342 | 1/1 | 0 |
| `C` | Off | On (80t+brake) | **3/10** (30.0%) | 2 / 2 | 3 | 125.67 | 0.6558 | 1/1 | 0 |
| `D` | On | On (80t+brake) | **4/10** (40.0%) | 2 / 2 | 3 | 137.5 | 0.5061 | 1/1 | 0 |

**All-manifest slice (`N = 12 reachable + 1 blocked`):** `A`=3/12 (col=3), `B`=3/12 (col=3), `C`=3/12 (col=2), `D`=4/12 (col=2)

### Factorial Contrasts & Interaction (`Primary Physical Cases`)
| Contrast | Goal Delta | Contact Delta | Gained Cases | Lost Cases |
|---|---:|---:|---|---|
| `B - A` | +0 | +0 | None | None |
| `C - A` | +0 | -1 | novel_gray_slalom_oblique (goal_behind_obstacle) | novel_pillar_field (goal_behind_obstacle) |
| `D - C` | +1 | +0 | novel_pillar_field (goal_behind_obstacle) | None |
| `D - B` | +1 | -1 | novel_gray_slalom_oblique (goal_behind_obstacle) | None |
- **Factorial Interaction `(D - C) - (B - A)`:** `+1` goals, `+0` contacts.

## 2. Per-Case Outcome Matrix (`All 13 Manifest Cases`)
| Case | Capability | Primary? | `A` | `B` | `C` | `D` |
|---|---|---|---|---|---|---|
| `novel_gray_slalom_oblique` | `goal_behind_obstacle` | Yes | G=False col=0 d=0.59m t=240 | G=False col=0 d=0.58m t=240 | G=True col=0 d=0.21m t=150 | G=True col=0 d=0.22m t=157 |
| `novel_pillar_field` | `goal_behind_obstacle` | Yes | G=True col=0 d=0.21m t=230 | G=True col=0 d=0.21m t=230 | G=False col=0 d=0.56m t=240 | G=True col=0 d=0.22m t=217 |
| `novel_u_pocket` | `goal_beyond_dead_end` | Yes | G=False col=0 d=0.81m t=240 | G=False col=0 d=0.81m t=240 | G=False col=0 d=0.81m t=240 | G=False col=0 d=0.81m t=240 |
| `novel_far_goal_out_of_map` | `distant_goal` | Yes | G=False col=0 d=1.05m t=240 | G=False col=0 d=1.18m t=240 | G=False col=0 d=1.31m t=240 | G=False col=0 d=1.16m t=240 |
| `cap_1_nearby_open` | `nearby_goal_open` | Yes | G=True col=0 d=0.22m t=57 | G=True col=0 d=0.21m t=55 | G=True col=0 d=0.22m t=120 | G=True col=0 d=0.21m t=64 |
| `cap_2a_distant_open` | `distant_goal` | Yes | G=False col=0 d=1.47m t=240 | G=False col=0 d=0.54m t=240 | G=False col=0 d=1.34m t=240 | G=False col=0 d=0.43m t=240 |
| `cap_2b_distant_obstructed` | `distant_goal` | Dup(novel_far_goal_out_of_map) | G=False col=0 d=1.30m t=240 | G=False col=0 d=1.30m t=240 | G=False col=0 d=1.38m t=240 | G=False col=0 d=1.50m t=240 |
| `cap_3_behind_obstacle` | `goal_behind_obstacle` | Yes | G=True col=0 d=0.22m t=129 | G=True col=0 d=0.22m t=129 | G=True col=0 d=0.22m t=107 | G=True col=0 d=0.21m t=112 |
| `cap_4_beyond_dead_end` | `goal_beyond_dead_end` | Dup(novel_u_pocket) | G=False col=0 d=0.83m t=240 | G=False col=0 d=0.83m t=240 | G=False col=0 d=0.83m t=240 | G=False col=0 d=0.83m t=240 |
| `cap_5a_moving_pedestrian` | `goal_across_moving_traffic` | Yes | G=False col=2 d=0.31m t=200 | G=False col=2 d=0.44m t=200 | G=False col=1 d=0.85m t=200 | G=False col=1 d=0.86m t=200 |
| `cap_5b_moving_forklift` | `goal_across_moving_traffic` | Yes | G=False col=1 d=0.36m t=200 | G=False col=1 d=0.27m t=200 | G=False col=1 d=0.16m t=200 | G=False col=1 d=0.04m t=200 |
| `cap_6_blocked_unreachable` | `blocked_or_unreachable_goal` | Yes | BlkStop=True (col=0) | BlkStop=True (col=0) | BlkStop=True (col=0) | BlkStop=True (col=0) |
| `cap_corridor_narrow_static` | `narrow_passage` | Yes | G=False col=0 d=0.88m t=200 | G=False col=0 d=0.88m t=200 | G=False col=0 d=0.89m t=200 | G=False col=0 d=0.91m t=200 |

## 3. `cap_2a_distant_open` Early Turns vs. Final 40 Ticks (`seed=940200`)
| Arm | Early Actions | First Post-0 Replan Top Plan (t, J) | Final-40 Actions | Final-40 Glare | Final-40 Mean Speed | Dist Change (t=200 -> End) |
|---|---|---|---|---:|---:|---|
| `A` | `{'forward': 68, 'left': 64, 'slow': 4, 'right': 64}` | `t=5: ext_bypass_left_8_f36_right8_f12 (J=0.7222)` | `{'forward': 16, 'left': 24}` | 0 | 0.087 m/s | 1.5675m -> 1.4703m |
| `B` | `{'forward': 128, 'slow': 34, 'right': 38}` | `t=5: g41_forward_80 (J=1.6195)` | `{'forward': 10, 'slow': 30}` | 0 | 0.128 m/s | 0.756m -> 0.5409m |
| `C` | `{'left': 56, 'forward': 68, 'slow': 10, 'right': 66}` | `t=16: ext_bypass_right_8_f36_left8_f12 (J=0.4308)` | `{'right': 14, 'forward': 13, 'left': 11, 'slow': 2}` | 2 | 0.119 m/s | 1.5754m -> 1.3428m |
| `D` | `{'forward': 134, 'slow': 29, 'right': 30, 'left': 7}` | `t=5: g41_forward_80 (J=1.6195)` | `{'slow': 32, 'left': 8}` | 0 | 0.078 m/s | 0.5469m -> 0.4294m |

## 4. Separate 1-Worker `50.0 ms` Operational Timing (`record_candidates=False`)
- **Clock scope disclaimer:** `max_total_ms` covers `observe() + perception + planner.step()`, whereas `ExperimentalG41Planner.step` checks its internal `50.0 ms` budget starting after perception and before raycasting.

| Arm | Cases | Total Ticks | Worst Ep p95 (ms) | Max Total (ms) | Max Pre-Planner (ms) | Max Planner (ms) | Missed `50 ms` | Fallback Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 13 | 2636 | 17.642 | 30.703 | 15.178 | 28.079 | 0 | 0 |
| `B` | 13 | 2634 | 25.517 | 41.033 | 29.760 | 38.128 | 0 | 0 |
| `C` | 13 | 2597 | 26.823 | 31.127 | 10.664 | 27.637 | 0 | 0 |
| `D` | 13 | 2530 | 35.397 | 53.217 | 32.341 | 45.555 | 1 | 0 |

## 5. Actual Simulator Replays
- **`cap_2a_distant_open`:** Arm `A`: Goal=False, col=0, d=1.4703m, frames=120 (`replays/cap_2a_distant_open_armA_frames.npz`); Arm `D`: Goal=False, col=0, d=0.4294m, frames=120 (`replays/cap_2a_distant_open_armD_frames.npz`)
- **`cap_3_behind_obstacle`:** Arm `A`: Goal=True, col=0, d=0.2156m, frames=65 (`replays/cap_3_behind_obstacle_armA_frames.npz`); Arm `D`: Goal=True, col=0, d=0.2143m, frames=57 (`replays/cap_3_behind_obstacle_armD_frames.npz`)
- **`novel_gray_slalom_oblique`:** Arm `A`: Goal=False, col=0, d=0.5948m, frames=120 (`replays/novel_gray_slalom_oblique_armA_frames.npz`); Arm `D`: Goal=True, col=0, d=0.2162m, frames=79 (`replays/novel_gray_slalom_oblique_armD_frames.npz`)
- **`cap_5a_moving_pedestrian`:** Arm `A`: Goal=False, col=2, d=0.3115m, frames=100 (`replays/cap_5a_moving_pedestrian_armA_frames.npz`); Arm `D`: Goal=False, col=1, d=0.8553m, frames=100 (`replays/cap_5a_moving_pedestrian_armD_frames.npz`)
- **`cap_corridor_narrow_static`:** Arm `A`: Goal=False, col=0, d=0.8826m, frames=100 (`replays/cap_corridor_narrow_static_armA_frames.npz`); Arm `D`: Goal=False, col=0, d=0.9067m, frames=100 (`replays/cap_corridor_narrow_static_armD_frames.npz`)
- **`cap_6_blocked_unreachable`:** Arm `A`: Goal=False, col=0, d=0.915m, frames=90 (`replays/cap_6_blocked_unreachable_armA_frames.npz`); Arm `D`: Goal=False, col=0, d=0.9012m, frames=90 (`replays/cap_6_blocked_unreachable_armD_frames.npz`)

## 6. Advancement Gate Verdict (Step 6 Criterion)
- **Arm `B` vs `A`:** `verdict=HOLD_MIXED_OR_NULL` (`multi_type_improvement=False` [], `lost_obstacle_avoidance=[]`, `added_contacts=[]`).
- **Arm `C` vs `A`:** `verdict=HOLD_MIXED_OR_NULL` (`multi_type_improvement=False` ['goal_behind_obstacle'], `lost_obstacle_avoidance=['novel_pillar_field']`, `added_contacts=[]`).
- **Arm `D` vs `A`:** `verdict=HOLD_MIXED_OR_NULL` (`multi_type_improvement=False` ['goal_behind_obstacle'], `lost_obstacle_avoidance=[]`, `added_contacts=[]`).
- **Review Gate Status:** Stopping cleanly at Step 7 review gate; no biological milestone or downstream changes started.

## 7. Reproducers
```powershell
Set-Location D:\rover
.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_e4_g41*.py" -v
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g41_eval.py --phase run_all --run-dir runs\g41-20261203-004000
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g41_build_report.py --run-dir runs\g41-20261203-004000
```