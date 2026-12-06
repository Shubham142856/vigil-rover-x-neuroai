# Stage 2 — Absolute Tick Deadline Budgeting & Bounded Candidate Pruning Report (Deliverable 3)

**Audit Script:** [e4_stage2_deadline_pruning_audit.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_stage2_deadline_pruning_audit.py)  
**Verified Artifact:** [runs/stage2-deadline-audit-20261204-035501-581565/summary.json](file:///D:/rover/runs/stage2-deadline-audit-20261204-035501-581565/summary.json) (evaluated uncontended on 1 CPU worker across `2,160` ticks per arm, starting wall-clock timer `t0 = perf_counter()` at observation receipt).

---

## 1. Empirical Audit of Coarse Pre-Screening (`K = 12, 16, 20, 24, 32, 48` vs `97`)

Measured across `124` snapshots spanning `controls(4) + va_alcove_ped(4) + va_funnel_cross(4)` using full `comparison_candidates("D")` (`97` candidates) as oracle reference:

| Candidate Shortlist `K` | Best-Choice Recall | Any Safe Non-Brake Recall | Mean `j_base` Regret | Max `j_base` Regret | Occ Batch `p50` (ms) | Occ Batch `p95` (ms) | Occ Batch `max` (ms) |
| --- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `K = 12` | `14.52%` | `25.81%` | `0.24952` | `0.85931` | `4.398` | `5.654` | `11.894` |
| `K = 16` | `20.97%` | `30.65%` | `0.21380` | `0.73951` | `4.444` | `5.519` | `7.659` |
| `K = 20` | `29.84%` | `45.16%` | `0.18707` | `0.63606` | `4.655` | `5.958` | `6.699` |
| **`K = 24`** | **`29.84%`** | **`53.23%`** | **`0.18267`** | **`0.63606`** | `4.941` | `6.429` | `8.097` |
| `K = 32` | `46.77%` | `76.61%` | `0.11609` | `0.47760` | `6.056` | `8.125` | `10.017` |
| `K = 48` | `63.71%` | `90.32%` | `0.06268` | `0.29845` | `8.792` | `11.481` | `13.172` |
| **Full `97` Pool** | `100.0%` | `100.0%` | `0.00000` | `0.00000` | `15.902` | `18.771` | `20.913` |

**Decision Result:** Blindly hardcoding `K = 24` coarse pre-screening would **miss the best geometric candidate `70.16%` of the time** and **drop every safe non-brake bypass in `46.77%` of snapshots** while saving only `~11–12 ms`. Therefore Stage 2 rejects fixed `K = 24` hardcoding in favor of **chunked progressive anytime evaluation** (`chunk_size = 16`, evaluating `hold_brake` + validated reflex first and sweeping additional chunks only while remaining wall-clock budget allows).

---

## 2. Uncontended 1-Worker `ProgressiveDeadlineExecutive` Audit (`deadline_ms = 48.0`)

Measured from observation processing (`eng.step`, `mon.step`, `sb2.update`) through command dispatch on 12 dynamic validation episodes (`2,160` ticks per arm), under both nominal load and injected `+14 ms` synthetic CPU stalls every `7`th tick (`t % 7 == 3`):

| Audited Arm | Regime | `p50` (ms) | `p95` (ms) | `p99` (ms) | `max` (ms) | `missed > 50 ms` | Fallbacks | Mean Chunks | CF Goals / Contacts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Anytime_Geom` (`None`) | Nominal | `27.189` | **`47.635`** | `52.315` | `175.980` | `47 / 2160` (`2.18%`) | `39` | `3.85` | `0/12` / `13` |
| `Bio_Full_MLP` | Nominal | **`19.892`** | **`47.775`** | `50.451` | `77.676` | `28 / 2160` (`1.30%`) | `332` | `5.48` | `0/12` / `11` |
| `MaleCNS_Mode3` (`1,674` nodes) | Nominal | `19.769` | `50.345` | `52.156` | `53.516` | `131 / 2160` (`6.06%`) | `390` | `5.99` | `0/12` / `10` |
| `MaleCNS_Mode2` (`5,177` nodes) | Nominal | `19.742` | **`55.927`** | **`59.301`** | **`79.069`** | **`276 / 2160` (`12.78%`)** | `141` | `3.63` | `0/12` / `5` |
| `Bio_Full_MLP` | `+14 ms` stall (`1/7` ticks) | `20.974` | **`47.868`** | **`49.242`** | `50.655` | `7 / 2160` (`0.32%`) | `269` | `5.73` | `0/12` / `14` |
| `MaleCNS_Mode3` | `+14 ms` stall (`1/7` ticks) | `20.660` | `50.457` | `52.066` | `53.335` | `144 / 2160` (`6.67%`) | `369` | `5.60` | `0/12` / `14` |

### Why Overruns Still Occurred (No False Hard Real-Time Claim)

Compared to the prior unguarded 1-worker run in `controlled-cns-cycle-v1` (`Bio_Full_MLP p95=56.45 / max=78.73 ms`, `Mode 3 p95=76.19`, `Mode 2 max=91.35 ms`), progressive chunked budgeting drove `Bio_Full_MLP` `p95` under `48 ms` even with `14 ms` stalls (`47.87 ms, p99=49.24 ms`). **However, true deterministic hard-RT compliance is NOT yet achieved** because:
1. **`neural_reserve_ms` was under-provisioned for prefix feature assembly + Mode 2/3 CPU `SpMM`:** `ProgressiveDeadlineExecutive` only checked `_rem() <= 4.5 ms` (`12.0 ms` for `Mode 2`), then sequentially ran `pref_eval` (`10×4` ticks) + `batch_predict_spacetime_risk` + `extract_prefix_candidate_features` + `score_candidates` without intermediate budget cuts (`Mode 3 max=53.52 ms`, `Mode 2 p95=55.93 ms` with `12.8%` misses).
2. **Pre-loop perception + warmup spikes (`Anytime_Geom max=175.98 ms`):** Camera processing (`eng.step`), `roi`, and initial reflex check occur before chunk-loop termination; combined with non-RTOS Python GC/NumPy/SciPy allocation jitter on Windows, user-space Python cannot give mathematical hard-RT worst-case guarantees.
3. **Architectural Consequence for Stage 4 / Stage 5:** `MaleCNS_Mode2` CPU `SpMM` cannot sustain `20 Hz` within `50 ms` (`12.78%` misses nominal). Online closed-loop deployment of MaleCNS V2 must execute sequential connectome steps (`step_observation`) cleanly on GPU (persistent `online_h` in VRAM with single-step `torch/cupy` SpMV) or use a strictly budgeted `<= 15 ms` core (`Mode 3` / compact circuit) with pre- neural deadline cutoff (`>= 18 ms` CPU margin or `<= 3 ms` GPU step).
