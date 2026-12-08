# E.6 RelayDN: Frozen-Weight Transmission Test

**Untrained networks, matched initialisation, seeds 71203/71204/71205, eval_all histories (68). Gates in `PREREGISTRATION.json`, written 2026-12-09T00:25:56 before the first measurement and not changed.** Runtime: 150 s for 15 runs.

## Gate result: **PASS**, progression gate **PASS**

| Check | Required | Result | Per seed | |
|---|---|---:|---|---|
| G1: T4/T5 decision gain, RelayDN ÷ Variant | ≥ 1.5 | **1.89×** | 2.10, 1.47, 2.20 | ✓ |
| G2: T4/T5 decision gain, RelayDN ÷ matched CtrlDN | ≥ 1.5 | **2.14×** | 2.50, 1.87, 2.09 | ✓ |
| G3: genuine looming channel, RelayDN ÷ Variant | 0.5–1.5 | **1.40×** | 1.06, 1.15, 2.26 | ✓ |
| Integrity: raw-feather edge match, no artificial edges, matched init, finite, readout saturation ≤ 0.10 | all | all true | | ✓ |
| Progression: T4/T5 decision gain, RelayDN ÷ Mode 3 | ≥ 5 | **7.05×** | 7.32, 4.52, 10.58 | ✓ |

Ratios are geometric means over seeds of same-seed ratios, as preregistered. The failed 5× gate of `mode3_motion_relay_v1` (`runs/e6-variant-transmission-v1`, 3.72×) is not re-adjudicated and stays FAIL; this run reproduces that value exactly (3.7232×).

### Read this before relying on the pass

1. **Seed 71204 fails G1 and the progression gate on its own** (1.47×, 4.52×). The pass rests on the preregistered geometric mean of three seeds.
2. **G3 sits near its upper bound**, and seed 71205 is at 2.26×. Decoder-free, looming access to the readout is unchanged (LC4 readout gain 1.006×). The decision-level looming shift therefore comes from the untrained decoder's random weights landing on different neurons after the swap, not from any change in looming circuitry. The same mechanism adds seed noise to G1/G2.
3. **The decoder-free measures agree with the gates.** The T4/T5 readout gain is 1.58× vs Variant and 1.61× vs CtrlDN, which supports the decision-level result without the decoder.
4. **These are untrained networks.** The test shows motion information is *accessible* at the readout, not that a trained controller uses it.

## 1. Factorial decomposition (what caused the gain)

T4/T5 decision gain ratios (geometric mean over seeds):

| Comparison | Isolates | T4/T5 decision | T4/T5 readout (decoder-free) | Looming channel |
|---|---|---:|---:|---:|
| DNexp ÷ Variant | adding 156 relay-fed DNs to the graph only | **0.93×** | 0.97× | 0.99× |
| RelayDN ÷ DNexp | swapping them into the readout (same graph) | **2.03×** | 1.63× | 1.41× |
| CtrlDN ÷ Variant | adding matched non-relay DNs + same swap | 0.89× | 0.98× | 1.13× |
| RelayDN ÷ CtrlDN | relay-fed vs matched DNs | 2.14× | 1.61× | 1.24× |

**All of the gain comes from readout placement.** Adding the DNs as computational nodes without reading them out slightly lowers motion transmission (0.93×). The matched control with the same readout swap gives no gain, so the effect is specific to the relay-fed DNs.

## 2. Absolute transmission and comparison with structure

| Graph | Nodes | Edges | G T4/T5 (mean) | T4/T5 ÷ LC4 group | vs Mode 3 measured | vs Mode 3 structural flow |
|---|---:|---:|---:|---:|---:|---:|
| Mode3 | 1,674 | 35,057 | 4.9e-6 | 0.031 | 1 | 1 |
| Variant | 3,147 | 49,534 | 1.8e-5 | 0.172 | 3.72× | 5.47× |
| DNexp | 3,303 | 52,401 | 1.7e-5 | 0.161 | 3.47× | 5.64× |
| **RelayDN** | 3,303 | 52,401 | 3.5e-5 | **0.258** | **7.05×** | 17.51× |
| CtrlDN | 3,303 | 52,181 | 1.6e-5 | 0.159 | 3.30× | 5.41× |

Structural flow overpredicts the dynamics: by 1.5× for Variant and 2.5× for RelayDN. Structural predictions must not be quoted as measured performance.

Motion reaching the decision is now about 1/4 of the looming signal in RelayDN, up from 1/32 in Mode 3 and 1/6 in Variant. Looming still dominates.

## 3. Timing: unchanged

T4/T5 decision gain by capture k (impulse at capture k, decision at capture 8), mean over seeds:

| Graph | k=0 | k=2 | k=4 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|
| Mode3 | 8.2e-6 | 8.1e-6 | 5.5e-6 | 1.9e-6 | 0 | 0 |
| Variant | 2.7e-5 | 3.0e-5 | 2.3e-5 | 8.5e-6 | 0 | 0 |
| RelayDN | 4.3e-5 | 5.5e-5 | 4.9e-5 | 2.1e-5 | 0 | 0 |

The last two captures still do not reach the decision in any graph. Readout placement does not shorten the path, so AEGIS must keep its timestamp-aware tracker and independent fast protection.

## 4. Directional readability (not discriminating)

| Graph | Accuracy | T4/T5 drive zeroed |
|---|---:|---:|
| Mode3 | 0.766 | 0.513 |
| Variant | 0.967 | 0.511 |
| DNexp | 0.966 | 0.513 |
| RelayDN | 0.976 | 0.505 |
| CtrlDN | 0.967 | 0.502 |

Every expanded graph is near the ceiling (raw EMD channels give 1.000), so this metric cannot separate RelayDN from its control. Zeroing T4/T5 drive returns every graph to chance, confirming the information arrives through the T4/T5 path.

## 5. Stability

Spectral radius at the final step: 0.92 (Mode 3), 0.98 (Variant, DNexp, RelayDN), 0.976 (CtrlDN). Readout saturation (|tanh| > 0.95) is 0.000 in all 15 runs, and all values are finite. Max |h| after 12 held steps is 1.000 in every graph, including Mode 3, meaning some non-readout nodes sit at tanh saturation under held input. No runaway activity was observed. Spectral radius is a local linear diagnostic and is not proof of global nonlinear stability.

## 6. Runtime and the earlier latency spikes

Machine: HP OMEN 16-xd0xxx, AMD Ryzen 7 7840HS (8 cores / 16 threads), 15.3 GB usable RAM, RTX 4050 Laptop 6 GB (unused; all measurements on CPU). Python 3.11.18, numpy 2.4.6, scipy 1.17.1, single thread (OPENBLAS/OMP = 1), float32 deployed step path, float64 analysis.

| Graph | tick p50 | p95 | p99 | max (ms) |
|---|---:|---:|---:|---:|
| Mode3 | 0.42–0.80 | 0.71–1.10 | 0.93–1.40 | 2.25 |
| Variant | 0.54–1.05 | 0.97–1.44 | 1.18–1.68 | 2.57 |
| RelayDN | 0.56–1.01 | 0.93–1.45 | 1.12–1.66 | 2.47 |
| CtrlDN | 0.55–1.00 | 0.89–1.43 | 1.12–1.62 | 2.30 |

(ranges across seeds; 612 ticks per run, 9,180 in total, one warm-up history excluded)

**No spike above 5× the median occurred in any of the 9,180 ticks** (worst tick 2.57 ms). Process page faults during timed ticks were effectively zero, and total CPU time ≈ total wall time (0.88–1.10), so the thread was running, not waiting.

Meanwhile the system *was* under memory pressure. The external counter log (`system_counters.csv`) shows available memory at 858–2,170 MB and hard page-ins (Pages Input/sec) up to 94,594/s, median 408/s.

**Conclusion on the earlier 46–81 ms spikes.** They did not recur on this machine under real memory pressure, because the timed loop's working set stayed resident. The earlier explanation ("memory pressure") is therefore **not supported** as stated. The spikes came from an earlier machine and environment that cannot be re-measured here, so their cause remains undetermined. Earlier p50 was 2.4–2.9 ms, against about 1 ms now.

Timer note: Windows reports a 100 ns nominal resolution for process CPU time, but per-tick CPU values update in 15.6 ms steps (observed in the smoke test). Per-tick CPU and wall-minus-CPU values are therefore not used for attribution; only totals, page faults and the external counters are.

## 7. Environment reproduction

The repository's `.tools/rover-env` was unusable (numpy's compiled `.pyd` was missing from the git-tracked copy). A fresh env was created at `.tools/rover-env-20261209` from `environment-rover-env.yml` with the bundled micromamba 2.10.0 (conda-forge, exact pins), plus `psutil==7.2.2 pyarrow==25.0.1 pandas==3.0.5` via pip. Reproduction of the v1 per-run G values: max relative difference **≤ 5×10⁻¹¹** across all six Mode3/Variant runs.

## Reproduce

```powershell
$rt = (Resolve-Path .tools\rover-env-20261209).Path
$env:PATH = "$rt\Library\bin;$rt;" + $env:PATH; $env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
& "$rt\python.exe" -B VIGIL_NEURO_FINAL\e6_output_placement.py      # audit + frozen follow-up rule
& "$rt\python.exe" -B VIGIL_NEURO_FINAL\e6_build_relaydn.py          # graphs, raw-feather verification
& "$rt\python.exe" -B VIGIL_NEURO_FINAL\e6_relaydn_transmission.py   # this test (resumes from per_run/)
& "$rt\python.exe" -B -m unittest VIGIL_NEURO_FINAL/test_e6_relaydn.py VIGIL_NEURO_FINAL/test_e6_output_placement.py VIGIL_NEURO_FINAL/test_e6_relay_variant.py
```

Hashes: `SHA256.json` (this folder), `runs/e6-relaydn-build-v1/build.json` (`cache_sha256`, `script_sha256`).
