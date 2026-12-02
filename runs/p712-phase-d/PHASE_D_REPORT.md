# VIGIL-ROVER X — Phase D: Spatial Biological Motion & Probabilistic Dynamic Belief Report

**Date:** 2026-12-02  
**Repository Revision:** `9cf5fddf88c2b2c3d37104d20ae334a25c4baa74` (`main...origin/main`)  
**Authorized Scope:** Phase D only (Tasks 0–6). Preserved Phase C weights (`BioManeuverC`, `ConvManeuverMLP`, `ProtActionControl_R1`), frozen `P7.10`/`P7.11` references, and sealed `final` (`871072..871095`). Phase E, predictive viability, adaptive memory expansion, and MaleCNS operational integration were **not** started.

---

## Executive Verdict & Promotion Decision

- **Operational Decision:** **Retain `Cond_D_Bio_53` and `P711_plus_Cond_D_Bio` as strongest experimental Phase D configurations; do NOT promote operationally yet and keep `final` (`871072..871095`) sealed.** Advance cleanly to **Phase E (Causal Blind-Spot Active Sensing)** for occluded-hazard resolution.
- **Key Experimental Findings:**
  1. **Task 0 Integrity Resolved:** All Phase C hashes passed (`hashes_ok: true`); open-loop camera-render stub matched rendering-enabled physics across `16/16` checked branches (`0` mismatches); excluding smoke seed `882000` (`55` episodes) left `P711_plus_BioManeuverC` strongest at `36/55` (`8/11` forklift, `3` col); full serial `1,760`-tick `P711_plus_BioManeuverC` missed **`0/1,760` deadlines** (`worst p95 = 21.326 ms`, `max = 29.000 ms`).
  2. **Task 1 Remaining Failure Classification:** Of `4` forklift non-goals under `P711_plus_BioManeuverC`, `1` (`882000`) was Category 5/6 early crossing braking stall (`113` brake ticks, `x_m = 0.1029 m`), while `3` collisions (`882005, 882008, 882010`) showed strong late `lateral_imbalance` (`0.52–1.15`) + early track availability (tick `0`/`6`) omitted from the `24x24` input tensor (Category 2). All `occluded_hazard` failures stopped cleanly at tactile/foreground baffles (`Category 1`, requiring Phase E active sensing).
  3. **Task 4 Controlled 4-Way Representation Ablation (`train_d.npz` `10,104` rows, `val_d.npz` `3,177` rows, `X_24x24` parity `True`):**
     - **Offline (`3,018` disjoint validation rows, `23.13%` prevalence):** Adding `ProbabilisticDynamicTracker` (`Cond_C_Bio_40`) achieved **`AP = 0.8485`, `ROC = 0.9428`, `Brier = 0.0863`, `BSS = +0.5149`** (`+0.0772` BSS over frozen `Cond_A_Bio_24`); `Cond_D_Bio_53` (`Spatial T4/T5 + Dynamic Tracks`) achieved **`AP = 0.8213`, `BSS = +0.4591`**, beating matched **`Cond_D_Conv_53`** (`AP = 0.6714`, `BSS = +0.1867`).
     - **Closed-Loop Fresh Independent `dev_confirm_d` (`64` episodes `883000..883063` across `9` scenarios):**
       - **`Cond_D_Bio_53`** achieved the highest overall goal completion **`40/64` (`11` col, `0` stalls)** with **`+8/-1` vs. `P710_sensor_only` (`33/64`), `+11/-0` vs. `P711_motion_confirmed` (`29/64`), `+6/-1` vs. `Cond_A_Bio_24` (`35/64`)**, and beat `Cond_D_Conv_53` (`36/64`, `+5/-2` vs `P710`). `Cond_B_Bio_37` (`Spatial T4/T5`) also scored `40/64` (`looming_post_64`: `5/8` vs. `0/8` for A/C/P710/P711).
       - **`P711_plus_Cond_D_Bio`** reduced collisions to **`4/64` (`-69%` vs. `P710`'s `13` and `-64%` vs. `P711`'s `11`, `0` stalls)** with **`38/64` goals (`+7/-2` vs. `P710`, `+10/-1` vs. `P711`, `+6/-3` vs. `Cond_A_Bio_24`)** and **`7/12` forklift goals (`4` col)** + **`0/8` `corridor_pedestrian` collisions**.
  4. **Task 6 Real-Time Serial `1,760`-Tick Benchmark (`workers=1`):** Both **`Cond_D_Bio_53`** (`worst p95 = 25.948 ms`, `max = 28.793 ms`) and **`P711_plus_Cond_D_Bio`** (`worst p95 = 26.787 ms`, `max = 30.392 ms`) recorded **`0/1,760` missed `50 ms` deadlines**.

---

## Controlled 4-Way Offline Ablation (`val_d.npz`, `3,018` Disjoint Rows)

| Condition | Input Dims | `AP` (2.4s) | `ROC` | `Brier` ↓ | `BSS` ↑ | `prog MAE` (m) ↓ | Monotonic All | Safe-First Mixed (`26`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `Cond_A_Bio_24` (Phase C) | `24` | `0.8128` | `0.9245` | `0.1000` | `+0.4377` | `0.0399` | `True` | `24/26` |
| `Cond_A_Conv_24` (Phase C MLP) | `24` | `0.6078` | `0.7980` | `0.1626` | `+0.0852` | `0.0551` | `True` | `23/26` |
| `Cond_B_Bio_37` (`+ Spatial T4/T5`) | `37` | `0.7900` | `0.9024` | `0.1036` | `+0.4172` | **`0.0367`** | `True` | `24/26` |
| **`Cond_C_Bio_40`** (`+ Dynamic Tracks`) | `40` | **`0.8485`** | **`0.9428`** | **`0.0863`** | **`+0.5149`** | `0.0395` | `True` | `24/26` |
| **`Cond_D_Bio_53`** (`+ Spatial + Tracks`) | `53` | `0.8213` | `0.9229` | `0.0962` | `+0.4591` | `0.0392` | `True` | `24/26` |
| `Cond_D_Conv_53` (`53d` MLP baseline) | `53` | `0.6714` | `0.8601` | `0.1446` | `+0.1867` | `0.0468` | `True` | `24/26` |

---

## Fresh Independent Confirmation (`dev_confirm_d`, `883000..883063`, `64` Episodes × `9` Regimes)

| Controller | `overall` G / Col / Stall | `forklift` (`12`) | `pedestrian` (`8`) | `loom_80t` (`8`) | `loom_64t` (`8`) | `night` (`8`) | `lab_glass` (`6`) | `outage` (`4`) | `chicane` (`4`) | `occluded` (`6`) | Paired vs `P7.10` / `Cond_A` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `P710_sensor_only` | `33/64` / `13` / `0` | `6/12` (`6`) | `0/8` (`7`) | `7/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `4/6` (`0`) | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | ref / `+1/-3` |
| `P711_motion_confirmed` | `29/64` / `11` / `0` | `1/12` (`11`) | `0/8` (`0`) | `7/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `5/6` (`0`) | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | `+1/-5` / `+1/-7` |
| `Cond_A_Bio_24` | `35/64` / `12` / `0` | `7/12` (`5`) | `0/8` (`7`) | `7/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `5/6` (`0`) | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | `+3/-1` / ref |
| `Cond_B_Bio_37` | `40/64` / `12` / `0` | `7/12` (`5`) | `0/8` (`7`) | `8/8` (`0`) | **`5/8` (`0`)** | `8/8` (`0`) | `4/6` (`0`) | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | `+7/-0` / `+7/-2` |
| `Cond_C_Bio_40` | `35/64` / `11` / `0` | `7/12` (`5`) | `0/8` (`6`) | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `4/6` (`0`) | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | `+2/-0` / `+2/-2` |
| **`Cond_D_Bio_53`** | **`40/64` / `11` / `0`** | **`8/12` (`4`)** | `0/8` (`7`) | `8/8` (`0`) | `2/8` (`0`) | `8/8` (`0`) | **`6/6` (`0`)** | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | **`+8/-1` / `+6/-1`** |
| `Cond_D_Conv_53` | `36/64` / `10` / `0` | `7/12` (`5`) | `0/8` (`5`) | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `5/6` (`0`) | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | `+5/-2` / `+5/-4` |
| `P711_plus_Cond_C_Bio` | `33/64` / `6` / `0` | `4/12` (`6`) | `0/8` (`0`) | `8/8` (`0`) | `0/8` (`0`) | `8/8` (`0`) | `5/6` (`0`) | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | `+3/-3` / `+2/-4` |
| **`P711_plus_Cond_D_Bio`** | **`38/64` / `4` / `0`** | `7/12` (`4`) | **`0/8` (`0`)** | `8/8` (`0`) | `2/8` (`0`) | `7/8` (`0`) | **`6/6` (`0`)** | `4/4` (`0`) | `4/4` (`0`) | `0/6` (`0`) | **`+7/-2` / `+6/-3`** |

---

## Remaining Limitations & Honest Caveats

1. **No Connectome-Superiority Claim Yet:** While `Cond_D_Bio_53` (`40/64`) outperformed `Cond_D_Conv_53` (`36/64`), their recurrent vs. feedforward architectures differ; matched rewired/GRU controls remain reserved for Phase G.
2. **Occluded Blind Spots (`0/6`) & Dense Dynamic Corridor (`0/8` Goals):** Hidden barriers behind foreground occluders remain unobservable without active exploration (**Phase E: Causal Active Sensing**), and `corridor_pedestrian` dynamic overtaking remains limited to safe yielding (`0/8` collisions under `P711_plus_Cond_D_Bio`).

---

## Serial `1,760`-Tick Timing & Reproducibility

- `Cond_C_Bio_40`: `0/1,760` misses, `worst p95 = 26.940 ms` (`78009`), `max = 29.048 ms`.
- `P711_plus_Cond_C_Bio`: `0/1,760` misses, `worst p95 = 23.932 ms` (`78008`), `max = 30.363 ms`.
- `Cond_D_Bio_53`: `0/1,760` misses, `worst p95 = 25.948 ms` (`75000`), `max = 28.793 ms`.
- `P711_plus_Cond_D_Bio`: `0/1,760` misses, `worst p95 = 26.787 ms` (`75000`), `max = 30.392 ms`.

**Commands:**
- `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_d_task0_task1.py`
- `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_d_belief.py --workers 6`
- `C:\Users\shiva\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe VIGIL_NEURO_FINAL\p712_phase_d_train.py --epochs 45`
- `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_d_eval.py --confirm --workers 6`
- `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_d_eval.py --timing-1760`
- `.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_p71*.py" -v`
