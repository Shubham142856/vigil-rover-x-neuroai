# VIGIL Rover X — E.4-G1 Failure Attribution Report

## 1. Executive Summary & Stopping Decision

Across the 30 corrected E.4-G0 development episodes (`confirm_e3`, 240 controller-episode trials totaling 39 successes and 201 failures), offline search confirmed **`23/30` episodes** are physically solvable (`18` by `realized_lattice`, `14` by `expanded`, `12` by `grid_astar`), leaving **`5` newly discovered solvable failures** missed by every frozen controller and **`7` episodes** with **no solution found within the search budget**.

**Central Scientific Verdict — Causes Are Heterogeneous Across the 5 Priority Episodes:**
- On **4 of the 5** priority failures (`912004_right`, `912102_right`, `912104_left`, `912204_left`), **winning maneuvers ALREADY existed inside the deployed `build_general_lattice` at `t=0`** (verified for `C_explicit_voi` on `4/5` and `E_learned_relational` on `3/5` with `0` contacts). These trajectories were suppressed by **ranking errors** (`fwd`/`goal_align` beating high-VOI `flank_*`/`view_*` candidates due to forward-progress vs. turn/sensing-cost weighting) and **5-tick `periodic_refresh` replanning interruptions** (`C` oscillating into spins `147–162` ticks; `E` stalling on `brake` `95–171` ticks). On `912204_left`, even an exploratory right-first lattice turn (`lat_flank_step_right_14_f12`) succeeded **without oracle knowledge** by revealing the moving cart at tick `36` and switching cleanly to the left lane (`1.2640 m`).
- On **`912203_left`** (`moving_occluded_hazard`), **`0/22`** safe active deployed-lattice candidates succeeded from `t=0` (`C_best_x = 0.3802 m`), establishing a genuine **`candidate_absent`** bottleneck (requiring `expanded:left-14-38`'s `38`-tick forward clear chord vs. deployed max `12` ticks, though `left-14-38` committed at `t=0` with `first_reveal=None`).
- Cross-controller controls across the **18 frozen-union episodes** independently establish **post-reveal ranking errors under identical candidate sets and observations**: on `(912001, right_open_left_blocked)`, `F_control_conventional` and `E_learned_relational` shared **102 identical actions**, revealed the gate identically at tick `22` (`500` pixels visible and `22` occupied cells in belief at tick `102`), and forcing **1 tick** of `F_control_conventional`'s `forward` choice (`continue_f10_right11_f12`, `J=0.7068`) over `E_learned_relational`'s `right` choice (`continue_right_4_f10_right11_f10`, `J=0.8529`) converted `0.9712 m (fail)` into `1.3906 m (goal)`.

**Recommended Next Experiment (No Repair Implemented Yet):**
Because the priority failures combine **(i) progress-vs-turn scoring imbalance / `periodic_refresh=5` interruption** on `4/5` episodes with **(ii) short-chord repertoire limits** on `912203_left` and **non-zero observation delay** (`t_turn=0 < t_reveal`), run one small, frozen-weight **ablation control without retraining**: test removing mid-maneuver `periodic_refresh=5` interruption on `view_*`/`flank_*` arcs alongside extending symmetric chord length (`f24..f38`) on `C_explicit_voi` alone across `confirm_e3` (`30` episodes). This cleanly separates replanning/repertoire limits from learned scoring before designing any biological learning upgrade.

---

## 2. Recomputed Evidence & Observability Audit

- **Frozen G0 Verification:** `inputs.json` SHA-256 check `ok (0 mismatches)`. Raw G0 recomputed across all `240` combinations (`39` successes, `201` failures).
- **Search Counts (`search.json`, joined by `(seed, variant)`):** `realized_lattice = 18`, `expanded = 14`, `grid_astar = 12`, **`union = 23/30`**, `priority_new5 = 5`, `unsolved = 7`.
- **Offline Replay Verification:** Replayed all **`62`** distinct winning action sequences from `search.json` — `100%` matched recorded goals, `0` contacts, and `along_goal_m`.
- **Observability Reality Check (Safeguards A & B):** All `12/12` `grid_astar`, `19/19` `expanded`, and `31/31` `realized_lattice` verified replays had `first_turn_tick < first_reveal_tick` because paired worlds are pixel-identical (`max_pixel_diff == 0`) behind foreground occluders until a viewpoint shift occurs; `5/12` `grid_astar`, `7/19` `expanded`, and `11/31` `realized_lattice` solutions completed without ever exposing the hidden blocker (`first_reveal_tick = None`).

### 2.1 Corrected G0 Controller Baseline
| Controller | Old Goals | Corrected Goals | Contacts (Old -> Corrected) | Failure Count |
|---|---:|---:|---:|---:|
| `A_frozen_e2` | 7/30 | **10/30** | 2 -> 0 | 20 |
| `B_geom_no_info` | 1/30 | **2/30** | 0 -> 0 | 28 |
| `C_explicit_voi` | 5/30 | **6/30** | 0 -> 0 | 24 |
| `D_learned_existing` | 5/30 | **5/30** | 0 -> 0 | 25 |
| `E_learned_relational` | 4/30 | **5/30** | 0 -> 0 | 25 |
| `F_control_conventional` | 5/30 | **7/30** | 0 -> 0 | 23 |
| `F_control_random_enc` | 4/30 | **4/30** | 1 -> 0 | 26 |
| `Blind_Fixed_Right` | 0/30 | **0/30** | 14 -> 14 | 30 |

---

## 3. Five Priority Episodes — Mechanism & Matched Counterfactuals

Every matched intervention restored the exact simulator and controller snapshot and verified `repeat == orig` parity (`actions`, `native_hashes`, `captures`, `collisions`, `goal`, `along_goal_m`).

| Episode | Family | Offline Winner (t_turn, t_rev) | Deployed Lattice Wins at `t=0` (`C` / `E`) | `t=0` Offline Prefix Handoff (`C` / `E` / `A`) | `t_late` Onset Interventions (`C`/`E`/`A`) | Attributed Cause |
|---|---|---|---:|---:|---:|---|
| `912004 right_open_left_blocked` | `variable_baffle_gate` | `grid_astar:0.11` (104t; turn=0, rev=38) | 1 / 0 | C:F(0.59m) / E:F(0.59m) / A:F(0.59m) | C@60:0/6 / E@49:0/6 / A@82:0/4 | `ranking_error_and_replanning_interruption` |
| `912102 right_open_left_blocked` | `alcove_junction` | `expanded:left-8-38` (92t; turn=0, rev=8) | 7 / 1 | C:T(1.21m) / E:T(1.22m) / A:T(1.21m) | C@25:0/7 / E@25:0/7 / A@125:0/4 | `ranking_error_and_replanning_interruption` |
| `912104 left_open_right_blocked` | `alcove_junction` | `grid_astar:0.11` (106t; turn=0, rev=None) | 3 / 5 | C:T(1.29m) / E:T(1.29m) / A:T(1.29m) | C@41:0/7 / E@62:0/6 / A@132:0/4 | `ranking_error_and_replanning_interruption` |
| `912203 left_open_right_blocked` | `moving_occluded_hazard` | `expanded:left-14-38` (104t; turn=0, rev=None) | 0 / 0 | C:F(0.59m) / E:F(0.59m) / A:F(0.59m) | C@52:0/6 / E@72:0/6 / A@48:0/4 | `candidate_absent` |
| `912204 left_open_right_blocked` | `moving_occluded_hazard` | `expanded:left-14-38` (109t; turn=0, rev=62) | 5 / 3 | C:T(1.27m) / E:T(1.26m) / A:T(1.26m) | C@56:0/6 / E@105:0/6 / A@108:0/4 | `ranking_error_and_replanning_interruption` |

### 3.1 Priority-5 Information Availability Audit at Intervention States
| Episode | Controller @ `t*` | Sensor Obs Present (`t<=t*`) | In `occ_map` Belief (`hidden_cells`) | Obtainable via Safe Deployed Lattice (`t=0`) | Physical Limitation Note |
|---|---|---:|---:|---:|---|
| `912004 right_open_left_blocked` | `C_explicit_voi` @ `t=60` | False | False (0) | 12 rev / 1 win | G0 `0.447m`, rem_ticks=140 |
| `912004 right_open_left_blocked` | `E_learned_relational` @ `t=49` | False | False (0) | 12 rev / 0 win | G0 `0.440m`, rem_ticks=151 |
| `912102 right_open_left_blocked` | `C_explicit_voi` @ `t=25` | False | False (0) | 11 rev / 7 win | G0 `0.289m`, rem_ticks=175 |
| `912102 right_open_left_blocked` | `E_learned_relational` @ `t=25` | False | False (0) | 11 rev / 1 win | G0 `0.289m`, rem_ticks=175 |
| `912104 left_open_right_blocked` | `C_explicit_voi` @ `t=41` | False | False (0) | 11 rev / 3 win | G0 `0.363m`, rem_ticks=159 |
| `912104 left_open_right_blocked` | `E_learned_relational` @ `t=62` | False | False (0) | 11 rev / 5 win | G0 `0.344m`, rem_ticks=138 |
| `912203 left_open_right_blocked` | `C_explicit_voi` @ `t=52` | False | False (0) | 9 rev / 0 win | G0 `0.263m`, rem_ticks=148 |
| `912203 left_open_right_blocked` | `E_learned_relational` @ `t=72` | False | False (0) | 9 rev / 0 win | G0 `0.313m`, rem_ticks=128 |
| `912204 left_open_right_blocked` | `C_explicit_voi` @ `t=56` | False | False (0) | 12 rev / 5 win | G0 `0.326m`, rem_ticks=144 |
| `912204 left_open_right_blocked` | `E_learned_relational` @ `t=105` | True | True (19) | 12 rev / 3 win | G0 `0.447m`, rem_ticks=95 |

---

## 4. Cross-Controller Disagreements on the 18 Frozen-Union Episodes

Natural controls where one frozen controller succeeded (`goal=True, coll=0`) and another failed under identical physics and initial observations:

| Episode | Winner > Loser | Div Tick | Reveal (W / L) | Obs/Belief Present at `t_div` | `1`-Tick Handoff | `14`-Tick Handoff | `28`-Tick Handoff | Mechanism |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `912001 right_open_left_blocked` | `F_control_conventional` > `E_learned_relational` | 102 | 22 / 22 | True / True (22) | True (1.39m) | False | False | Ranking error (`continue_f10_right11_f12` vs `continue_right_4_f10_right11_f10`) |
| `912004 left_open_right_blocked` | `F_control_conventional` > `E_learned_relational` | 9 | 108 / None | False / False (0) | False (0.45m) | False | True | Ranking error (`scurve_right_4_f7_left4_f8` vs `fwd_16`) |
| `912100 left_open_right_blocked` | `F_control_conventional` > `E_learned_relational` | 9 | 18 / 36 | False / False (0) | True (1.35m) | False | True | Ranking error (`scurve_right_4_f7_left4_f8` vs `scurve_left_4_f7_right4_f8`) |
| `912002 left_open_right_blocked` | `C_explicit_voi` > `E_learned_relational` | 29 | 30 / None | False / False (0) | False (0.31m) | False | False | Ranking error (`slow_6` vs `turn_slow_left_8_f8`) |
| `912003 right_open_left_blocked` | `C_explicit_voi` > `E_learned_relational` | 0 | 90 / None | False / False (0) | False (0.39m) | False | False | Ranking error (`goal_align_right_2_f20` vs `fwd_24`) |
| `912104 right_open_left_blocked` | `A_frozen_e2` > `C_explicit_voi` | 6 | None / None | False / False (0) | False (0.36m) | False | True | Repertoire chord / E2 gate |
| `912202 left_open_right_blocked` | `A_frozen_e2` > `C_explicit_voi` | 8 | None / None | False / False (0) | True (1.41m) | False | True | Repertoire chord / E2 gate |

---

## 5. Seven Unsolved Episodes & Complete 201-Failure Ledger Breakdown

All **7** episodes below have **no solution found within the search budget** (`realized_lattice`, `expanded`, and `grid_astar` all returned `0` successes):
`912003 left_open_right_blocked (variable_baffle_gate)`, `912101 right_open_left_blocked (alcove_junction)`, `912103 right_open_left_blocked (alcove_junction)`, `912200 left_open_right_blocked (moving_occluded_hazard)`, `912201 right_open_left_blocked (moving_occluded_hazard)`, `912202 right_open_left_blocked (moving_occluded_hazard)`, `912203 right_open_left_blocked (moving_occluded_hazard)`.

### Full `unsuccessful_ledger.json` Cause Counts (`201` rows)
| Attributed Cause | Count |
|---|---:|
| `no_solution_found_within_search_budget` | 56 |
| `repertoire_or_replan_limit_vs_A_frozen_e2` | 30 |
| `ranking_error_vs_lattice_peer` | 28 |
| `blind_open_loop_control` | 23 |
| `passive_no_active_sensing` | 21 |
| `ranking_error_and_replanning_interruption` | 19 |
| `frozen_e2_context_or_coordinate_limit` | 8 |
| `candidate_absent` | 6 |
| `unresolved` | 5 |
| `frozen_e2_baffle_stall` | 2 |
| `replanning_or_late_reentry_candidate_absent` | 2 |
| `ranking_and_reentry_failure` | 1 |

---

## 6. Operational Serial Timing Under Real 50 ms Budget (1 Worker)

Measured sequentially (`max_workers=1`) after all multi-worker behavior jobs completed, with `deadline_ms=50.0` across all 30 `confirm_e3` episodes:

| Controller | Episodes | Total Ticks | Goals | Collisions | Worst Ep p95 (ms) | Max Tick (ms) | Missed >50 ms | Fallback Ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C_explicit_voi` | 30 | 5682 | 6 | 0 | 14.567 | 27.118 | 0 | 0 |
| `E_learned_relational` | 30 | 5750 | 5 | 0 | 17.218 | 52.857 | 1 | 0 |
| `A_frozen_e2` | 30 | 5386 | 10 | 0 | 26.538 | 35.362 | 0 | 0 |

---

## 7. Representative Replays & Single-Command Reproduction

Saved under `runs/e4-g1/replays/`:
- `priority_912104_C_spin_vs_prefix_orig` (`seed=912104 left_open_right_blocked`, `C_explicit_voi`): goal=False, collisions=0, ticks=200
- `priority_912104_C_spin_vs_prefix_counterfactual_handoff` (`seed=912104 left_open_right_blocked`, `C_explicit_voi`): goal=True, collisions=0, ticks=142
- `cross_ctrl_912001_E_vs_F_conv_orig` (`seed=912001 right_open_left_blocked`, `E_learned_relational`): goal=False, collisions=0, ticks=200
- `cross_ctrl_912001_E_vs_F_conv_counterfactual_handoff` (`seed=912001 right_open_left_blocked`, `E_learned_relational`): goal=True, collisions=0, ticks=191
- `cross_ctrl_912104_C_vs_A_frozen_orig` (`seed=912104 right_open_left_blocked`, `C_explicit_voi`): goal=False, collisions=0, ticks=200
- `cross_ctrl_912104_C_vs_A_frozen_counterfactual_handoff` (`seed=912104 right_open_left_blocked`, `C_explicit_voi`): goal=True, collisions=0, ticks=129

### One-Command Reproduction From `D:\rover`
```powershell
# 1. Post-reveal ranking error on 912001 (E_learned_relational vs 1-tick F_control_conventional override at t=102)
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g1_timing_and_replays.py --reproduce 912001 right_open_left_blocked E_learned_relational 102 ctrl:F_control_conventional 1

# 2. Priority episode 912102 early ranking/replan failure on C_explicit_voi (expanded left-8-38 prefix 46 ticks at t=0)
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g1_timing_and_replays.py --reproduce 912102 right_open_left_blocked C_explicit_voi 0 expanded 46

# 3. Priority episode 912104 spin-trap vs offline grid_astar (44-tick prefix vs full execution at t=0)
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g1_timing_and_replays.py --reproduce 912104 left_open_right_blocked C_explicit_voi 0 grid_astar 44

# 4. Priority episode 912203 candidate_absent (expanded left-14-38 full sequence vs frozen C_explicit_voi)
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_g1_timing_and_replays.py --reproduce 912203 left_open_right_blocked C_explicit_voi 0 expanded 0
```
