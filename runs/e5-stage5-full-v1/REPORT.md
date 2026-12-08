# Stage 5 VIGIL-MaleCNS V2 Motion-History Crossing Report

**Run Directory:** `runs/e5-stage5-full-v1`  
**Frozen Benchmark:** `runs/e5-crossing-benchmark-20261205-014942` (`dev=58` pairs / `eval=34` pairs / `unfiltered=24` pairs)  
**Seeds:** `[71203, 71204, 71205]` · **Epochs:** `30` · **Runtime:** CPU `step_observation + decode_candidates`

## 1. Multi-Seed Summary Across Held-Out Eval & Unfiltered Navigation Panel

| Method | Seeds | `eval_all` CF Rate (Goals / N) | `eval_all` Both-Pair Rate | `eval_balanced` | `unfiltered` CF Rate | Tick `p95` (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | ---: |
| `Always_Go` (Constant) | — | `50.0%` (`34/68`) | `0.0%` | `50.0%` | `52.1%` (`25/48`) | — |
| `Always_Wait` (Constant) | — | `50.0%` (`34/68`) | `0.0%` | `50.0%` | `33.3%` (`16/48`) | — |
| `Planner_Only` (Live PyBullet) | — | `19.1%` (`13/68`) | `5.9%` | `15.9%` | `10.4%` (`5/48`) | — |
| `Physical_Oracle` (Upper Bound) | — | `100.0%` (`68/68`) | `100.0%` | `100.0%` | `68.8%` (`33/48`) | — |
| `MLP_V2_Matched` | 3 | `99.5%` ± `0.7%` (`203/204`) | `99.0%` | `100.0%` | `52.8%` (`76/144`) | `0.61` |
| `MaleCNS_V2_Full` | 3 | `77.5%` ± `5.0%` (`158/204`) | `54.9%` | `81.1%` | `50.7%` (`73/144`) | `14.13` |
| `MaleCNS_V2_FrozenGains` | 3 | `77.9%` ± `3.2%` (`159/204`) | `55.9%` | `81.8%` | `50.0%` (`72/144`) | `6.78` |
| `MaleCNS_V2_Rewired` | 3 | `100.0%` ± `0.0%` (`204/204`) | `100.0%` | `100.0%` | `47.9%` (`69/144`) | `7.52` |
| `MaleCNS_V2_T4T5_Ablated` | 3 | `82.8%` ± `4.9%` (`169/204`) | `65.7%` | `86.4%` | `52.1%` (`75/144`) | `4.67` |
| `MaleCNS_V2_Mode2` | 1 | `79.4%` ± `0.0%` (`54/68`) | `58.8%` | `84.1%` | `50.0%` (`24/48`) | `43.79` |

## 2. Paired Bootstrap Contrasts on Held-Out `eval_all`

- **`MaleCNS_V2_Full_vs_MLP_V2_Matched`:** mean diff = `-0.2206`, `95% CI = [-0.2794, -0.1618]`, history W/L/T = `[1, 46, 157]`
- **`MaleCNS_V2_Full_vs_MaleCNS_V2_FrozenGains`:** mean diff = `-0.0049`, `95% CI = [-0.0245, 0.0098]`, history W/L/T = `[1, 2, 201]`
- **`MaleCNS_V2_Full_vs_MaleCNS_V2_Rewired`:** mean diff = `-0.2255`, `95% CI = [-0.2843, -0.1667]`, history W/L/T = `[0, 46, 158]`
- **`MaleCNS_V2_Full_vs_MaleCNS_V2_T4T5_Ablated`:** mean diff = `-0.0539`, `95% CI = [-0.0931, -0.0147]`, history W/L/T = `[3, 14, 187]`
- **`MaleCNS_V2_Full_vs_BestConst`:** mean diff = `+0.2745`, `95% CI = [0.2059, 0.3431]`, history W/L/T = `[61, 5, 138]`

## 3. Acute Circuit Lesions & Restoration Check (Seed 0)

### `MaleCNS_V2_Full` (`mode3_realtime_sub`)
- Baseline `eval_all` rate: `0.7941` · Restoration max diff: `0.00e+00`
  - `t4t5_directional_motion`: `eval_rate=0.7941`, `pair_rate=0.5882`, `mean|Δutil|=0.00117`
  - `lc4_lplc2_looming`: `eval_rate=0.7500`, `pair_rate=0.5000`, `mean|Δutil|=0.72281`
  - `central_complex_heading`: `eval_rate=0.6471`, `pair_rate=0.2941`, `mean|Δutil|=0.32366`
  - `dynamic_predictive_belief`: `eval_rate=0.6471`, `pair_rate=0.2941`, `mean|Δutil|=0.32366`

### `MaleCNS_V2_Mode2` (`mode2_functional_reduced`)
- Baseline `eval_all` rate: `0.7941` · Restoration max diff: `0.00e+00`
  - `t4t5_directional_motion`: `eval_rate=0.7794`, `pair_rate=0.5588`, `mean|Δutil|=0.00559`
  - `lc4_lplc2_looming`: `eval_rate=0.7647`, `pair_rate=0.5294`, `mean|Δutil|=0.23463`
  - `central_complex_heading`: `eval_rate=0.6618`, `pair_rate=0.3824`, `mean|Δutil|=0.31548`
  - `dynamic_predictive_belief`: `eval_rate=0.6618`, `pair_rate=0.3824`, `mean|Δutil|=0.31549`

