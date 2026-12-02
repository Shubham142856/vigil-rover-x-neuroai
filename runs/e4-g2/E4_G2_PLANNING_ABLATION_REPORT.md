# VIGIL Rover X — E.4-G2 Controlled Sensorimotor Planning Ablation Report

**Status:** Strictly zero neural retraining; all frozen weights, risk/VOI weights, sensor integrity checks, physics, and sealed `final` (`871072..871095`) left untouched.

## 0. Baseline Freeze & Semantics Parity
- **Frozen baseline verification (`inputs.json`):** `7` G0 hashes matched, `34` G1 hashes matched, `30` dev episodes (`confirm_e3`), `sealed_final_disjoint=True`.
- **Condition `A_orig_orig` vs Frozen G0 `C_explicit_voi`:** `30/30` exact action sequences, `30/30` exact goals, `30/30` exact contacts, `30/30` exact `first_reveal` ticks (`strict_bit_exact_parity=True`).
- **Pre-run unit gates (`test_e4_g2.py` + `test_e4_delivery.py` + `test_e4_g1.py`):** Verified queue continuation, `periodic_refresh` (`4/5` forward/slow ticks), suppression of safe `periodic_refresh` ONLY while preserving immediate interruption on `plan_invalidated_occupied`, `dynamic_loom_interrupt`, `whisker`, and `sensor_outage`, plus exact mirror-pair symmetry and nonzero `unknown_hits` conservatism.

## 1. 2×2 Factorial Performance & Behavioral Telemetry (`confirm_e3`, N = 30)
| Condition | Repertoire | Periodic Refresh | Goals (/30) | Pair CI (95%) | Contact Eps / Events | Mean Along-Goal (m) | Perm. Stalls | Mean / Med / Max Dur (ticks) | Replacements (Trig) | Suppressed | Reveals (/30) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `A_orig_orig` | Original | Original (4/5 ticks) | **6/30** (20.0%) | [0.067, 0.333] | 0 / 0 | 0.6265 | 23 | 7.88 / 6.0 / 176 | 721 | 0 | 10/30 |
| `B_orig_suppress` | Original | Suppressed (if safe) | **5/30** (16.7%) | [0.000, 0.367] | 0 / 0 | 0.5364 | 25 | 16.17 / 6.0 / 184 | 352 | 572 | 6/30 |
| `C_ext_orig` | Extended | Original (4/5 ticks) | **13/30** (43.3%) | [0.267, 0.600] | 0 / 0 | 0.9675 | 12 | 6.19 / 6.0 / 46 | 837 | 0 | 22/30 |
| `D_ext_suppress` | Extended | Suppressed (if safe) | **10/30** (33.3%) | [0.200, 0.433] | 0 / 0 | 0.8390 | 19 | 10.23 / 6.0 / 167 | 529 | 1071 | 19/30 |

### Interruption & Rejection Telemetry
| Condition | `queue_empty` | `periodic_refresh` | `plan_invalidated_occupied` | `dynamic_loom_interrupt` | `whisker` | `protective_em` | Mean Safe Cands | `occupied_coll` Rej | `dyn_loom` Veto | Mean `delta_u_roi` |
|---|---|---|---|---|---|---|---|---|---|---|
| `A_orig_orig` | 254 | 325 | 14 | 77 | 49 | 2 | 12.05 | 18096 | 182 | 0.4071 |
| `B_orig_suppress` | 226 | 0 | 8 | 78 | 24 | 16 | 14.69 | 8374 | 157 | 0.3603 |
| `C_ext_orig` | 244 | 465 | 29 | 95 | 4 | 0 | 15.32 | 42485 | 227 | 0.7112 |
| `D_ext_suppress` | 391 | 0 | 26 | 102 | 6 | 4 | 15.06 | 28400 | 215 | 0.5107 |

### Factorial Main Effects & Interaction (`Goals`, `Along-Goal`, `Maneuver Duration`)
- **Main effect of Repertoire Extension (`Extended - Original`):** `+7` goals under original refresh (`C - A`: `+0.3410 m`), `+5` goals under suppressed refresh (`D - B`), marginal mean = **`+6.0` goals**.
- **Main effect of Blanket `periodic_refresh` Suppression (`Suppress - Original`):** `-1` goals on original repertoire (`B - A`: `-0.0901 m`), `-3` goals on extended repertoire (`D - C`), marginal mean = **`-2.0` goals**, while doubling/extending mean maneuver duration (`B - A`: `+8.292` ticks; `D - A`: `+2.353` ticks).
- **Factorial Interaction `(D - C) - (B - A)`:** **`-2` goals** (`along_goal`: `-0.0384 m`; `duration`: `-4.244` ticks).

### Family Breakdown
| Family (N=10 each) | `A_orig_orig` Goals / Along / Stalls / Rev | `B_orig_suppress` Goals / Along / Stalls / Rev | `C_ext_orig` Goals / Along / Stalls / Rev | `D_ext_suppress` Goals / Along / Stalls / Rev |
|---|---|---|---|---|
| `variable_baffle_gate` | 4/10 / 0.911m / 5 / 7 | 2/10 / 0.601m / 8 / 3 | 5/10 / 1.170m / 2 / 10 | 4/10 / 0.966m / 6 / 8 |
| `alcove_junction` | 1/10 / 0.506m / 9 / 1 | 2/10 / 0.547m / 8 / 1 | 5/10 / 1.034m / 3 / 5 | 3/10 / 0.797m / 6 / 4 |
| `moving_occluded_hazard` | 1/10 / 0.463m / 9 / 2 | 1/10 / 0.461m / 9 / 2 | 3/10 / 0.699m / 7 / 7 | 3/10 / 0.754m / 7 / 7 |

## 2. Paired Comparisons (`+W / -L / =T`)
| Comparison | Wins | Losses | Ties (Goal/Fail) | Net | Gained Episodes | Lost Episodes |
|---|---|---|---|---|---|---|
| `B_orig_suppress_vs_A_orig_orig` | +2 | -3 | =25 (3/22) | -1 | 912001_right_open_left_blocked, 912100_left_open_right_blocked | 912000_right_open_left_blocked, 912002_left_open_right_blocked, 912003_right_open_left_blocked |
| `C_ext_orig_vs_A_orig_orig` | +9 | -2 | =19 (4/15) | +7 | 912000_left_open_right_blocked, 912002_right_open_left_blocked, 912004_left_open_right_blocked, 912100_left_open_right_blocked, 912101_left_open_right_blocked, 912102_left_open_right_blocked, 912102_right_open_left_blocked, 912201_left_open_right_blocked, 912204_right_open_left_blocked | 912001_left_open_right_blocked, 912002_left_open_right_blocked |
| `D_ext_suppress_vs_A_orig_orig` | +6 | -2 | =22 (4/18) | +4 | 912002_right_open_left_blocked, 912004_left_open_right_blocked, 912102_left_open_right_blocked, 912104_left_open_right_blocked, 912201_left_open_right_blocked, 912204_right_open_left_blocked | 912000_right_open_left_blocked, 912002_left_open_right_blocked |
| `D_ext_suppress_vs_B_orig_suppress` | +7 | -2 | =21 (3/18) | +5 | 912002_right_open_left_blocked, 912003_right_open_left_blocked, 912004_left_open_right_blocked, 912102_left_open_right_blocked, 912104_left_open_right_blocked, 912201_left_open_right_blocked, 912204_right_open_left_blocked | 912001_right_open_left_blocked, 912100_left_open_right_blocked |
| `D_ext_suppress_vs_C_ext_orig` | +2 | -5 | =23 (8/15) | -3 | 912001_left_open_right_blocked, 912104_left_open_right_blocked | 912000_left_open_right_blocked, 912000_right_open_left_blocked, 912100_left_open_right_blocked, 912101_left_open_right_blocked, 912102_right_open_left_blocked |

## 3. Priority-5 Failure Cases & Cross-Controller Control-7 Comparisons
### Priority-5 Newly Discovered Offline Solvable Failures
| Episode | Family | `A_orig_orig` | `B_orig_suppress` | `C_ext_orig` | `D_ext_suppress` |
|---|---|---|---|---|---|
| `912004_right_open_left_blocked` | `variable_baffle_gate` | Goal=False (0.447m, rev=None) | Goal=False (0.450m, rev=None) | Goal=False (0.934m, rev=62) | Goal=False (0.970m, rev=22) |
| `912102_right_open_left_blocked` | `alcove_junction` | Goal=False (0.289m, rev=None) | Goal=False (0.288m, rev=None) | Goal=True (1.215m, rev=8) | Goal=False (0.786m, rev=8) |
| `912104_left_open_right_blocked` | `alcove_junction` | Goal=False (0.363m, rev=None) | Goal=False (0.363m, rev=None) | Goal=False (1.245m, rev=None) | Goal=True (1.293m, rev=None) |
| `912203_left_open_right_blocked` | `moving_occluded_hazard` | Goal=False (0.263m, rev=None) | Goal=False (0.269m, rev=None) | Goal=False (0.346m, rev=None) | Goal=False (0.357m, rev=None) |
| `912204_left_open_right_blocked` | `moving_occluded_hazard` | Goal=False (0.326m, rev=None) | Goal=False (0.321m, rev=None) | Goal=False (0.437m, rev=32) | Goal=False (0.897m, rev=24) |

### Cross-Controller 7 Controls
| Episode | Family | `A_orig_orig` | `B_orig_suppress` | `C_ext_orig` | `D_ext_suppress` |
|---|---|---|---|---|---|
| `912001_right_open_left_blocked` | `variable_baffle_gate` | Goal=False (0.974m, rev=22) | Goal=True (1.386m, rev=22) | Goal=False (1.302m, rev=14) | Goal=False (0.968m, rev=18) |
| `912004_left_open_right_blocked` | `variable_baffle_gate` | Goal=False (0.447m, rev=None) | Goal=False (0.450m, rev=None) | Goal=True (1.287m, rev=126) | Goal=True (1.296m, rev=74) |
| `912100_left_open_right_blocked` | `alcove_junction` | Goal=False (0.933m, rev=20) | Goal=True (1.353m, rev=20) | Goal=True (1.355m, rev=44) | Goal=False (0.982m, rev=20) |
| `912002_left_open_right_blocked` | `variable_baffle_gate` | Goal=True (1.297m, rev=30) | Goal=False (0.310m, rev=30) | Goal=False (0.844m, rev=8) | Goal=False (0.832m, rev=8) |
| `912003_right_open_left_blocked` | `variable_baffle_gate` | Goal=True (1.218m, rev=90) | Goal=False (0.423m, rev=None) | Goal=True (1.212m, rev=82) | Goal=True (1.205m, rev=100) |
| `912104_right_open_left_blocked` | `alcove_junction` | Goal=False (0.363m, rev=None) | Goal=False (0.363m, rev=None) | Goal=False (0.812m, rev=8) | Goal=False (0.821m, rev=8) |
| `912202_left_open_right_blocked` | `moving_occluded_hazard` | Goal=False (0.473m, rev=None) | Goal=False (0.471m, rev=None) | Goal=False (0.458m, rev=None) | Goal=False (0.480m, rev=None) |

## 4. Mechanism Diagnosis: Why Repertoire Helps & Blanket Suppression Hurts
- **Why `C_ext_orig` doubles solved rate (`6/30 -> 13/30`, `+9/-2`, `0` contacts):** Adding mirror-symmetric long bypass chords (`ext_bypass_*` and `ext_flank_*` with `k_chord=20..36`) increases downstream clearance and goal-progress estimates around obstacles, raising active viewpoint shift selection (`view_shift_frac`: `0.2247 -> 0.5094`) and doubling genuine hidden-target reveals (`10/30 -> 22/30`), including Priority-5 `912102_right` (`Goal=True`, `1.2149 m`, revealed tick `8`).
- **Why blanket `periodic_refresh` suppression (`B` and `D`) hurts on average (`6 -> 5` and `13 -> 10`):** Suppressing `periodic_refresh` uniformly locks the rover onto **initial straight or stale-belief maneuvers** even after incoming camera frames update the occupancy map. On `912000_right`, `A_orig_orig` starts with `fwd_24`, refreshes at ticks 5/10/15 as the baffle maps into view, and turns around it (`Goal=True`, `1.3600 m`, revealed tick `94`), whereas both `B_orig_suppress` (`0.4329 m`) and `D_ext_suppress` (`0.4329 m`) stay committed to `fwd_24` until `queue_empty` (tick 26) and stall at the baffle (never revealing). Conversely, where initial viewpoint alignment already aimed cleanly (`912001_right` in B, `912104_left` in D, `912204_left` reveal tick `24`), uninterrupted execution prevented premature micro-replan abort.

## 5. Frozen Safety Regressions, Delivery & Mutation Gates
- **Frozen regression suite (`regression_and_mutation_results.json`):** `all_zero_collisions=True` across all `40` runs (10 representative scenario families × 4 conditions: `looming_post`, `looming_dynamic_approach`, `static_wall`, `moving_hazard_confirm_e3`, `moving_blindspot_e1`, `mid_maneuver_emergent_obstacle`, `narrow_passage_left_open`, `temporary_freeze_wall`, `persistent_blackout_wall`, `known_clear_open`).
- **G0 delivery & mutation gates:** `g0_delivery_tests_passed=True` (`5/5`), `g0_mutations_5_of_5_caught=True` (`{'original_cached_delivery': True, 'false_capture_identity': True, 'unbounded_mask': True, 'progress_as_reveal': True, 'aliased_snapshot': True}`).

## 6. Uncontended 1-Worker `50.0 ms` Timing & `52.857 ms` Overrun Investigation
| Condition | Episodes | Total Ticks | Worst Ep p95 (ms) | Max Step (ms) | Max Planner (ms) | Mean (ms) | Missed 50ms | `deadline_fallback` | Goals (/30) |
|---|---|---|---|---|---|---|---|---|---|
| `A_orig_orig` | 30 | 5682 | 12.674 | 47.934 | 42.622 | 4.357 | 0 | 0 | 6/30 |
| `B_orig_suppress` | 30 | 5693 | 9.503 | 34.032 | 22.150 | 3.974 | 0 | 0 | 5/30 |
| `C_ext_orig` | 30 | 5178 | 17.196 | 29.384 | 24.338 | 5.115 | 0 | 0 | 13/30 |
| `D_ext_suppress` | 30 | 5414 | 13.815 | 26.407 | 22.974 | 4.407 | 0 | 0 | 10/30 |

### Root Cause of `runs/e4-g1/timing_50ms_serial.json` (`E_learned_relational` `52.857 ms` / `0` Fallbacks)
- **Reproduced episode (`912100_left`, `alcove_junction`):** Peak reproduced serial loop tick on this run was `23.874 ms` (`observe=0.219 ms`, `perception=7.409 ms`, `planner_step=16.244 ms`); isolated replan stages: `roi=0.352 ms`, `occ_eval=2.966 ms`, `raycast_voi=0.752 ms`, `relational_head=0.977 ms`.
- 1. Clock Scope Mismatch: e4_g1_timing_and_replays.py started t0 BEFORE sim.observe()+_step_perception(), while GeneralizedNavigationPlanner.step starts its internal t0 at line 335 AFTER perception. Thus pre-planner work consumed wall budget before planner.step even entered line 335, while deadline_ms=50.0 inside planner.step measured 0ms of perception latency.
- 2. Pre-Raycast Guard Placement (p712_phase_e3_geometry.py line 391): The only deadline_fallback branch sits at line 391 (before compute_goal_corridor_roi at line 415, occ_map.evaluate_batch at line 419, and compute_candidate_voi_stats raycasting at line 421). Once line 391 passes with remaining budget > 2.0 ms, the subsequent raycast + neural pass (~13-20 ms + any OS/PyBullet render spike) CANNOT trigger deadline_fallback.
- 3. Post-Raycast Guard Scope (line 424): Line 424 (`if learned_evaluator is not None and rem_ms > 2.0`) only skips the learned neural head when remaining budget drops <= 2.0 ms after raycasting; it returns normal planner selection rather than emitting `e3:deadline_fallback`.

## 7. Actual Synchronized Replays & Artifact Verification
- **priority_912102_right:** `A_orig_orig`: Goal=False, 0.2888m, 200t (`replays/priority_912102_right_A_orig_orig_frames.npz`); `C_ext_orig`: Goal=True, 1.2149m, 138t (`replays/priority_912102_right_C_ext_orig_frames.npz`)
- **priority_912104_left:** `A_orig_orig`: Goal=False, 0.3628m, 200t (`replays/priority_912104_left_A_orig_orig_frames.npz`); `D_ext_suppress`: Goal=True, 1.2929m, 194t (`replays/priority_912104_left_D_ext_suppress_frames.npz`)
- **suppression_loss_912000_right:** `A_orig_orig`: Goal=True, 1.36m, 141t (`replays/suppression_loss_912000_right_A_orig_orig_frames.npz`); `B_orig_suppress`: Goal=False, 0.4329m, 200t (`replays/suppression_loss_912000_right_B_orig_suppress_frames.npz`)
- **suppression_win_912001_right:** `A_orig_orig`: Goal=False, 0.9741m, 200t (`replays/suppression_win_912001_right_A_orig_orig_frames.npz`); `B_orig_suppress`: Goal=True, 1.3863m, 142t (`replays/suppression_win_912001_right_B_orig_suppress_frames.npz`)
- **moving_hazard_912204_left:** `A_orig_orig`: Goal=False, 0.3262m, 200t (`replays/moving_hazard_912204_left_A_orig_orig_frames.npz`); `D_ext_suppress`: Goal=False, 0.8973m, 200t (`replays/moving_hazard_912204_left_D_ext_suppress_frames.npz`)

## 8. Decision Recommendation (Strictly Empirical — Not Yet Implemented)
- **Do NOT deploy blanket `periodic_refresh` suppression (`B` or `D`):** Across 30 dev episodes it reduced solved count (`6 -> 5` and `13 -> 10`), increased stalls (`23 -> 25` and `12 -> 19`), and locked straight initial primitives (`fwd_24`) into walls after new visual observations had already arrived.
- **Promote symmetric kinodynamic repertoire extension (`C_ext_orig`) as the verified planning substrate (+7 net goals, `13/30`, `0` contacts, uncontended worst p95 & max `< 50 ms`)**, and test **information-contingent / selective suppression** only as the next narrow ablation: suppress `periodic_refresh` **only** when executing an active viewpoint/bypass leg (`ext_bypass_*`/`view_*`/`flank_*`) **and** neither new occupied cells inside the corridor nor a large ROI entropy change have occurred since maneuver start, while never suppressing refresh on unmapped initial forward legs (`fwd_*`/`slow_*`).
- **Hard `50 ms` deadline fix recommended for future hardening (frozen code untouched here):** Pass remaining post-perception budget into `planner.step(..., deadline_ms=50.0 - pre_ms)` AND gate heavy raycasting (`compute_candidate_voi_stats`) if post-occupancy budget falls below safe margin.

## 9. One-Command Reproducers
```powershell
.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_e4_g2.py" -v
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g2_eval.py
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g2_regressions.py
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g2_timing_and_overrun.py
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g2_build_report.py
```