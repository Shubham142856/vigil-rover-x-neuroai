# E.6 Pathway-Preserving Variant: Frozen-Weight Transmission Test

**Untrained networks, matched initialisation, 3 declared seeds [71203, 71204, 71205], eval_all histories (68). Gate preregistered in `PREREGISTRATION.json` before measurement.**

## Gate: **FAIL**

- R(T4/T5) = **3.72×** (required ≥ 5)
- R(LC4/LPLC2) = **0.69×** (required 0.5–1.5)

Matched initialisation verified (all non-edge parameters identical to Mode 3 at the same seed): True. Stage 5 input normalisation identical across arms: True.

## 1. Absolute and relative transmission

G = mean over captures of decision path gain (RMS per sensory node of ∂Δ/∂drive); G_readout = decoder-free RMS readout response per unit-energy impulse. Mean over seeds; ratios are geometric means of per-seed ratios to Mode 3.

| Graph | Nodes | Edges | G T4/T5 | G LC4/LPLC2 | G heading/belief | T4/T5 ÷ LC4 | R T4/T5 (decision / readout) | R LC4 (decision / readout) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Mode3 | 1,674 | 35,057 | 4.85e-06 | 1.54e-04 | 5.85e-05 | 0.031 | 1 | 1 |
| Variant | 3,147 | 49,534 | 1.81e-05 | 1.05e-04 | 4.43e-05 | 0.172 | 3.72× / 2.04× | 0.69× / 0.68× |
| SizeCtrl | 3,147 | 41,838 | 4.11e-06 | 1.12e-04 | 4.94e-05 | 0.037 | 0.85× / 0.70× | 0.73× / 0.71× |
| Mode3_Rewired | 1,674 | 35,057 | 7.13e-05 | 4.58e-04 | 4.33e-04 | 0.155 | 14.27× / 1.53× | 2.93× / 0.40× |
| Variant_Rewired | 3,147 | 49,534 | 1.80e-04 | 3.60e-04 | 3.45e-04 | 0.499 | 35.58× / 3.76× | 2.29× / 0.28× |

Reference (trained Stage 5 intact Mode 3, from `runs/e6-transmission-dynamics-v1`): T4/T5 ≈ 2×10⁻⁴, LC4/LPLC2 ≈ 7×10⁻³, ratio ≈ 0.03.

## 2. Temporal propagation across camera captures (decoder-free readout gain, impulse at capture k)

| Graph | Group | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mode3 | T4T5 | 1.3e-04 | 1.6e-04 | 1.4e-04 | 1.1e-04 | 8.4e-05 | 5.4e-05 | 2.4e-05 | 0.0e+00 | 0.0e+00 |
| Mode3 | LC4_LPLC2 | 3.5e-03 | 3.5e-03 | 3.5e-03 | 3.5e-03 | 3.4e-03 | 3.1e-03 | 2.6e-03 | 1.7e-03 | 0.0e+00 |
| Variant | T4T5 | 2.2e-04 | 2.7e-04 | 2.6e-04 | 2.4e-04 | 2.0e-04 | 1.5e-04 | 8.1e-05 | 0.0e+00 | 0.0e+00 |
| Variant | LC4_LPLC2 | 2.0e-03 | 2.1e-03 | 2.3e-03 | 2.4e-03 | 2.4e-03 | 2.3e-03 | 2.0e-03 | 1.3e-03 | 0.0e+00 |
| SizeCtrl | T4T5 | 8.3e-05 | 1.1e-04 | 9.7e-05 | 8.2e-05 | 6.3e-05 | 4.1e-05 | 1.8e-05 | 0.0e+00 | 0.0e+00 |
| SizeCtrl | LC4_LPLC2 | 2.0e-03 | 2.1e-03 | 2.3e-03 | 2.5e-03 | 2.5e-03 | 2.5e-03 | 2.2e-03 | 1.5e-03 | 0.0e+00 |
| Mode3_Rewired | T4T5 | 3.4e-05 | 6.0e-05 | 8.6e-05 | 1.2e-04 | 1.6e-04 | 2.0e-04 | 2.3e-04 | 1.9e-04 | 0.0e+00 |
| Mode3_Rewired | LC4_LPLC2 | 4.8e-04 | 6.5e-04 | 8.8e-04 | 1.2e-03 | 1.5e-03 | 1.8e-03 | 1.9e-03 | 1.6e-03 | 0.0e+00 |
| Variant_Rewired | T4T5 | 9.5e-05 | 1.6e-04 | 2.2e-04 | 3.0e-04 | 3.8e-04 | 4.8e-04 | 5.4e-04 | 4.5e-04 | 0.0e+00 |
| Variant_Rewired | LC4_LPLC2 | 3.4e-04 | 4.6e-04 | 6.2e-04 | 8.1e-04 | 1.0e-03 | 1.2e-03 | 1.3e-03 | 1.1e-03 | 0.0e+00 |

## 3. Directional discriminability

Leave-one-pair-out ridge decoding of the actor's lateral motion sign from the final readout state, with all channels except EMD motion averaged within each pair (184 histories, 92 pairs). Chance = 0.50; ceiling from raw final-capture EMD channels = **1.000**.

| Graph | Accuracy | With T4/T5 drive zeroed | EMD-only within-pair readout difference (RMS) | Readout RMS |
|---|---:|---:|---:|---:|
| Mode3 | 0.766 | 0.513 | 6.07e-03 | 1.28e-02 |
| Variant | 0.967 | 0.511 | 4.59e-03 | 9.62e-03 |
| SizeCtrl | 0.855 | 0.498 | 4.71e-03 | 9.82e-03 |
| Mode3_Rewired | 0.986 | 0.551 | 2.71e-02 | 5.99e-02 |
| Variant_Rewired | 0.986 | 0.511 | 3.29e-02 | 5.07e-02 |

Untrained networks: this tests whether direction is *available* at the readout, not whether it is used appropriately. Appropriateness can only be judged after training.

## 4. Channel attribution (decoder-free, per-channel RMS readout gain, impulse at capture k)

| Graph | Channel group | k=0 | k=3 | k=6 |
|---|---|---:|---:|---:|
| Mode3 | emd_motion | 4.34e-03 | 4.61e-03 | 4.23e-03 |
| Mode3 | looming | 1.54e-02 | 1.72e-02 | 1.53e-02 |
| Mode3 | ipm | 1.47e-02 | 1.69e-02 | 1.67e-02 |
| Mode3 | brightness_contrast | 1.76e-02 | 1.96e-02 | 1.91e-02 |
| Mode3 | polar_memory | 1.65e-03 | 4.80e-03 | 7.84e-03 |
| Mode3 | tracker | 1.44e-03 | 4.47e-03 | 7.45e-03 |
| Variant | emd_motion | 2.87e-03 | 3.42e-03 | 3.16e-03 |
| Variant | looming | 8.77e-03 | 1.10e-02 | 1.09e-02 |
| Variant | ipm | 8.40e-03 | 1.16e-02 | 1.30e-02 |
| Variant | brightness_contrast | 9.89e-03 | 1.34e-02 | 1.56e-02 |
| Variant | polar_memory | 2.00e-03 | 4.30e-03 | 6.49e-03 |
| Variant | tracker | 1.18e-03 | 3.74e-03 | 6.20e-03 |
| SizeCtrl | emd_motion | 2.50e-03 | 3.20e-03 | 3.42e-03 |
| SizeCtrl | looming | 8.81e-03 | 1.17e-02 | 1.25e-02 |
| SizeCtrl | ipm | 8.21e-03 | 1.17e-02 | 1.36e-02 |
| SizeCtrl | brightness_contrast | 1.01e-02 | 1.37e-02 | 1.57e-02 |
| SizeCtrl | polar_memory | 1.30e-03 | 3.89e-03 | 6.59e-03 |
| SizeCtrl | tracker | 1.13e-03 | 3.59e-03 | 6.09e-03 |

LC4/LPLC2 nodes also receive IPM and brightness/contrast channels, so the `looming` row is the only genuine looming measure.

## 5. Stability and cost

| Graph | sat. T4/T5 | sat. LC4 | sat. readout | max |h| after 12 held steps | spectral radius (final step) | tick p50 ms | tick p95 ms | params MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mode3 | 0.128 | 0.007 | 0.000 | 1.000 | 0.922 | 2.70 | 80.75 | 1.21 |
| Variant | 0.127 | 0.007 | 0.000 | 1.000 | 0.980 | 2.91 | 68.76 | 1.44 |
| SizeCtrl | 0.127 | 0.007 | 0.000 | 1.000 | 0.998 | 2.43 | 62.81 | 1.32 |
| Mode3_Rewired | 0.125 | 0.007 | 0.000 | 1.000 | 0.653 | 2.28 | 46.01 | 1.21 |
| Variant_Rewired | 0.124 | 0.007 | 0.000 | 1.000 | 0.675 | 2.90 | 80.03 | 1.44 |

Tick = one `step_observation` (plus `decode_candidates` on the last step) on this CPU, untrained weights, single thread.
