# VIGIL Rover X — Consolidated Research Results, Answers & Verification Ledger

All numerical values below come strictly from verified run artifacts and test outputs on disk in `D:\rover`.

---

## 1. E.4-G4.1 Horizon Consistency & Duration Balancing (`runs/g41-20261203-004000`)
- **Report & Verification:** [G4_1_HORIZON_CONSISTENCY_REPORT.md](../../runs/g41-20261203-004000/G4_1_HORIZON_CONSISTENCY_REPORT.md) · `SHA256.json` (`105` files including compressed `.json.gz` traces).
- **Arm A Replay Parity vs G4 `C_ext_orig`:** `12/12` bit-exact action, contact, and goal matches (`all_exact_parity=True`).
- **Deduplicated Primary Unique Layouts (`N = 10` reachable + `1` blocked):**
  - `Arm A` (frozen repertoire, own len): `3/10` (`30.0%`) CF goals, `3` contacts (`2` ep), `1/1` blocked safe stop.
  - `Arm B` (straight balanced, own len): `3/10` (`30.0%`) CF goals, `3` contacts (`2` ep), `1/1` blocked safe stop.
  - `Arm C` (frozen repertoire, `80`-tick brake-padded common horizon): `3/10` (`30.0%`) CF goals (`+novel_gray_slalom_oblique`, `-novel_pillar_field`), `2` contacts (`2` ep).
  - `Arm D` (balanced + `80`-tick common horizon): **`4/10` (`40.0%`) CF goals**, `2` contacts (`2` ep), zero lost obstacle-avoidance successes, `1` missed `50 ms` tick (`max_total_ms=53.217 ms`, `max_planner_ms=45.555 ms`).
- **Gate Verdict:** `HOLD_MIXED_OR_NULL` for `B`, `C`, and `D` (improvement confined to a single capability type `goal_behind_obstacle`).

---

## 2. Codex Audit Fixes & Crossing-Recovery Feasibility (`runs/crossing-recovery-20261203-010821`)
- **Report:** [REPORT.md](../../runs/crossing-recovery-20261203-010821/REPORT.md)
- **Engineering Fixes:**
  - `archive_source` ([e4_g41_evidence.py](../../VIGIL_NEURO_FINAL/e4_g41_evidence.py)) archives tracked and untracked research `.py`/handoff files against `HEAD` using a temporary private Git index and validates `git apply --cached --check`.
  - [e4_g41_eval.py](../../VIGIL_NEURO_FINAL/e4_g41_eval.py) logs `feature_capture_s`, `feature_present`, and `feature_fresh`, returning `None` via `bio_channels` before first camera capture instead of fake `0.0` vectors (`test_e4_g41_evidence.py`, `202/202` tests passing in [unittest_202_codex_corrected_runner.log](logs/unittest_202_codex_corrected_runner.log)).
- **Key Empirical Findings:**
  - **Baseline Collisions:** Frozen G4.1 Arm A struck `cap_5a_moving_pedestrian` at tick `61` (`1,106` dynamic pixels at `t=0`) and `cap_5b_moving_forklift` at tick `108` (`2,448` dynamic pixels at `t=0`).
  - **24 Braking Interventions:** `5/24` avoided contact (`3` pedestrian, `2` forklift); `0/24` reached the goal within `200` ticks.
  - **34 Wait-Then-Forward Trials:** Physical feasibility confirmed in both scenes (`cap_5a` at wait `75`, `t=150`; `cap_5b` at waits `15, 25, 30, 70, 80`), with no common fixed wait solving both.
  - **T4/T5 Stationary-Camera Probe:** `10/10` matched triplets (`corridor_pedestrian`, `warehouse_forklift_cross`, seeds `945000..945004`) ordered strictly (`left < still=0.0 < right`) across byte-identical final RGB frames.

---

## 3. Biological T4/T5 Directional-Motion Crossing Experiment (`runs/e4-bio-crossing-20261203-020200`)
- **Report & Summary:** [REPORT.md](../../runs/e4-bio-crossing-20261203-020200/REPORT.md) · [summary.json](../../runs/e4-bio-crossing-20261203-020200/summary.json)
- **Experimental Design:**
  - Disjoint layout families (`train`: `72` eps -> `2,006` prefix rollouts; `val`: `36` eps -> `1,038` rollouts; held-out `test`: `48` eps across `te_blind_bay_cross`, `te_chicane_ped_cross`, `te_open_dock_cross` × mirrored pairs × approaching/departing phases × red/gray/blue/charcoal/amber appearances; `12` explicit `ctrl_ego_rotation_static` & `ctrl_stationary_detour` controls; `2` zero-shot canonical R05 crossing scenes).
  - Pure-NumPy analytical backprop (`max_rel_err = 2.63e-10` vs central finite differences) trained across `3` identifiable replicates (`71203, 71204, 71205`) for `Full_T4T5`, `Dir_Ablated` (all signed EMD direction zeroed + FOV scalar energy pooling), and `Conv_Motion` (IMU-compensated Lucas-Kanade gradient flow, `10/10` on the stationary probe), all evaluated on frozen common `ExperimentalG41Planner(arm='D')` over the validated `K = 10` tick (`0.50 s`) action prefix.
- **Validation & Results (Honest Null / Hold Outcome):**
  - **Held-out Validation Metrics:** `Full_T4T5` AP `0.6567` / util Pearson `0.5082`, `Dir_Ablated` `0.6616` / `0.5427`, `Conv_Motion` `0.6637` / `0.5276`.
  - **Held-out Closed-Loop Test (`N = 48` eps × 3 reps):** `Planner_Only` `2/48` (`4.2%`, `29` contact eps, `27.38 t` mean delay after clear), `Full_T4T5` `1/144` (`0.7%`, `72` contact eps, `26.87 t` delay), `Dir_Ablated` `0/144` (`0.0%`, `69` contact eps), `Conv_Motion` `1/144` (`0.7%`, `72` contact eps). Paired `Full_T4T5 vs Dir_Ablated` diff = `+0.0069` (`95% CI [0.0, 0.0208]`, episode W/L/T = `1/0/143`). Zero goals on zero-shot R05 probes (`0/2` `Planner_Only`, `0/6` learned arms).
  - **Controls:** `Planner_Only` `9/12` (`0.0` needless stops), `Full_T4T5` `22/36` (`4.67` stops), `Dir_Ablated` `23/36` (`13.22` stops), `Conv_Motion` `26/36` (`6.94` stops).
  - **Model-Call Validation Hooks:** Recording evaluator active (`25..64` calls), reversed candidate rankings diverged cleanly and degraded `ctrl_static_detour_0__mL` (`G=True col=0 -> G=False col=4`), forced prediction failure triggered exact zero-crash fallback (`forced_failure_matches_planner_only=True` on all `4/4` probes).
- **Root-Cause Diagnosis of Null Result:** Shared static `SensorLocalOccupancyMap` persists occupied hits (`log_odds >= 0.60`, 8s expiry, slow `-0.50`/frame free-ray decrement over `1.05 m`) so oscillating crossing obstacles paint a solid ghost wall across narrow doorways (`Planner_Only` alone suffered `27.38 t` delay and `0/16` in `te_blind_bay_cross` / `te_open_dock_cross`). Meanwhile, base `ExperimentalG41Planner(arm='D')` + full `80`-tick VOI raycasting exceeded `50 ms` (`max_total_ms = 96.884 ms` base / `136.938 ms` learned), and static occupancy `M_t` already dominated the `11.96%` collision targets offline.

---

## 4. Full Codebase Verification
- **Full Suite Log:** [unittest_207_full_suite.log](logs/unittest_207_full_suite.log) — **`207/207` tests passed (`131.217s`, `EXIT=0`)** across all modules including [test_e4_g41.py](../../VIGIL_NEURO_FINAL/test_e4_g41.py), [test_e4_g41_evidence.py](../../VIGIL_NEURO_FINAL/test_e4_g41_evidence.py), and [test_e4_bio_crossing.py](../../VIGIL_NEURO_FINAL/test_e4_bio_crossing.py).
