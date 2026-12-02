# VIGIL-ROVER X — Phase C: Maneuver-Conditioned Predictive Learning Report

**Date:** 2026-12-02  
**Repository Revision:** `9cf5fddf88c2b2c3d37104d20ae334a25c4baa74` (`main...origin/main`)  
**Authorized Scope:** Phase C only (fixed `24x24` observation history, fixed female FlyWire masks, supervised discrete-time survival over explicit candidate maneuvers `tau`, matching `execute_seq_then_brake_tail` across collection, training, evaluation, and runtime planning). Sealed `final` (`871072..871095`) and frozen `P7.10`/`P7.11`/`P7.12` checkpoints remain preserved.

---

## Executive Verdict & Promotion Decision

- **Operational Decision:** **Do NOT promote** any Phase C model operationally yet; keep `final` (`871072..871095`) **sealed**. Retain `P7.10_sensor_only` and `P7.11_motion_confirmed` as frozen references.
- **Core Scientific Finding:** Switching supervision from short protected primitives (`a_6 + brake_42`) to maneuver-conditioned discrete-time survival over full candidate trajectories $\tau$ produced both stronger offline calibration and clear closed-loop improvements over the matched `6+42` control:
  - On disjoint `val_c` (`3,018` rows, `23.13%` new-contact prevalence), `BioManeuverC` reached **`AP = 0.8128`**, **`ROC = 0.9245`**, **`Brier = 0.1000`**, **`BSS = +0.4377`** (vs. matched conventional `ConvManeuverMLP`: `AP = 0.6078`, `ROC = 0.7980`, `BSS = +0.0852`), with monotonic cumulative hazards across all 5 horizons (`[0.1, 0.3, 0.6, 1.2, 2.4] s`) and `24/26` mixed-state safe-first ranking.
  - On fresh independent `dev_confirm_c` (`56` episodes across 7 regimes), `BioManeuverC` achieved **`35/56` goals (`5` col)** and **`P711_plus_BioManeuverC` achieved `36/56` goals (`3` col)**, improving paired outcomes cleanly over **`ProtActionControl_R1` (`31/56`, `9` col -> `+5/-1` and `+6/-1`)** and matching/beating **`P711_motion_confirmed` (`34/56`, `5` col -> `+2/-0`, zero losses)** with zero static/looming/glass/outage/chicane regressions.
  - On the serial single-worker `1,760`-tick deadline workload (`20` episodes), batched `BioManeuverC` (`encode_once` + `decode_batch`) missed **`0/1,760` deadlines** (`worst p95 = 15.984 ms`, `max = 17.602 ms` vs. `50.0 ms` budget).
- **Honest Remaining Limitations (Why No Promotion & Why Phase D Is Next):**
  1. **Conventional vs. Biological Closed-Loop Parity:** Although `BioManeuverC` beat `ConvManeuverMLP` substantially offline (`AP 0.8128 vs. 0.6078`, `BSS +0.4377 vs. +0.0852`), both scored **`35/56` (`5` col)** in standalone closed loop. Do **not** claim biological connectivity provides a closed-loop navigation advantage without degree-preserving rewired controls (`Phase G`).
  2. **Residual Crossing & Blind-Spot Limits:** Standalone `BioManeuverC` still had `5/12` `warehouse_forklift_cross` collisions (`3/12` with P7.11 guard), and `occluded_hazard` remained `0/8` goals (`0` col, safe stopping). Because the `24x24` history lacks explicit spatial `(x, y, vx, vy)` motion and directional T4/T5 channels, **Phase D** (controlled sensor representation comparison under matched maneuver targets) is the evidence-justified next step.
  3. **Looming Horizon Clarification:** All controllers scored `8/8` (`0` col, `0` brake ticks) on `80`-tick `looming_post` (`4.0 s`), proving the earlier `0/8` at `64` ticks (`3.2 s`) was insufficient episode horizon to turn + bypass a post past `x = 0.85 m` at `0.35 m/s`, not excessive braking.

---

## Before-Phase-C Reference Check & Data Integrity

- **Frozen P7.11 Reproducibility Verified After Edits:** `p711_crossing_eval.py static --mode confirmed` (`16/16` `0` col, exact distances) and `contacts --mode confirmed` (`4/4` `0` col: `74007`, `75000`, `78008`, `78009`) matched prior baselines cleanly.
- **Disjoint Datasets (`train_c` & `val_c`, Zero Episode Overlap):**
  - `train_c.npz` (`sha256: 15a1286828296de9c8a8fa438fc2d3bdb6c8abe9a8610eee013583c0d58e7e5e`): `38` episodes (`880000..880037`), `10,104` full-lattice maneuver rows, `0` `contact_at_start`, `2,869` new body contacts (`28.39%`), `3,268` tactile contacts.
  - `val_c.npz` (`sha256: ee2f2933b8fb23854b33e2de12df7e408dbdc180b5942a0543d385840e687ddf`): `12` episodes (`881000..881011`), `3,177` rows (`3,018` valid disjoint rows after excluding `159` deterministic `occluded_hazard` prefix rows on odd seed `881011` that matched `train_c`), `23.13%` disjoint new-contact prevalence.

---

## Single-Sample End-to-End Trace (`880000` & `882000`)

1. **Label-Level (`seed 880000`, `tick 72`, `phase_c_smoke_sample.json`):** All five `6+42` primitives (`prim6_*`) were contact-free, whereas `6` extended maneuvers collided (including `app3_right_7_f10`, which starts with `a0 = "forward"` identically to safe `app3_left_7_f10` but collides after turning right into the forklift).
2. **Closed-Loop Consumption (`seed 882000`, `phase_c_consumption_smoke.json`):** `BioManeuverC` invoked batched neural inference `23` times, altered `31` executed actions (first change tick `37`), and completed the goal collision-free (`x_m = 1.1224 m`, `0` col vs. `sensor_only` `1.0624 m`, `p95 = 24.057 ms`, `0` missed deadlines).

---

## Fresh Confirmation (`dev_confirm_c`, `882000..882055`, `56` Episodes × `6` Controllers)

| Controller | `overall` Goals / Col / Stall | `forklift` (`12`) | `looming_80t` (`8`) | `looming_64t` (`8`) | `lab_glass` (`8`) | `outage` (`6`) | `chicane` (`6`) | `occluded` (`8`) | Paired vs `P7.10` | Paired vs `ProtControl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P710_sensor_only` | `34/56` / `6` / `0` | `6/12` (`6`) | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `6/6` (`0`) | `6/6` (`0`) | `0/8` (`0`) | ref | `+3 / -0` |
| `P711_motion_confirmed` | `34/56` / `5` / `1` | `6/12` (`5`) | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `6/6` (`0`) | `6/6` (`0`) | `0/8` (`0`) | `+4 / -4` | `+5 / -2` |
| `ProtActionControl_R1` (`6+42`) | `31/56` / `9` / `0` | `3/12` (`9`) | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `6/6` (`0`) | `6/6` (`0`) | `0/8` (`0`) | `+0 / -3` | ref |
| `ConvManeuverMLP` | `35/56` / `5` / `0` | `7/12` (`5`) | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `6/6` (`0`) | `6/6` (`0`) | `0/8` (`0`) | `+3 / -2` | `+5 / -1` |
| **`BioManeuverC`** | `35/56` / `5` / `0` | `7/12` (`5`) | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `6/6` (`0`) | `6/6` (`0`) | `0/8` (`0`) | `+2 / -1` | **`+5 / -1`** |
| **`P711_plus_BioManeuverC`** | **`36/56` / `3` / `1`** | **`8/12` (`3`)** | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `6/6` (`0`) | `6/6` (`0`) | `0/8` (`0`) | **`+4 / -2`** | **`+6 / -1`** (`+2/-0` vs `P7.11`) |

---

## Serial `1,760`-Tick Timing Benchmark (`phase_c_1760_serial_timing.json`)

| Controller (`workers=1`, `20` eps, `1,760` ticks) | Missed `50 ms` Deadlines | Worst Episode `p95` (`ms`) | Worst Seed | Max Latency (`ms`) |
|---|---:|---:|---:|---:|
| `P710_sensor_only` | `0` | `11.626` | `78008` | `13.740` |
| `P711_motion_confirmed` | `0` | `10.634` | `74007` | `13.075` |
| **`BioManeuverC`** | **`0`** | **`15.984`** | `78008` | **`17.602`** |

Deadline fallback verified in `test_p712_phase_c.py::test_deadline_fallback_reverts_cleanly_to_sensor_only` (zero-budget deadline skips neural scorer cleanly and reverts to `sensor_only`).

---

## Reproducibility Commands & Verification Status

- **Targeted regression suite (`31/31` passing, `0` failures, `0` skips):**  
  `.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_p71*.py" -v`
- **Collect & Train Phase C:**  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_c_collect.py --workers 6`  
  `C:\Users\shiva\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe VIGIL_NEURO_FINAL\p712_phase_c_train.py --epochs 45`
- **Evaluate & Time Phase C:**  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_c_eval.py --smoke`  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_c_eval.py --confirm --workers 6`  
  `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_c_eval.py --timing-1760`

*(Exact SHA-256 hashes for all Phase C scripts, datasets, and checkpoints are stored in `runs/p712-phase-c/phase_c_ledger.json`.)*
