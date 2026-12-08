# E.6 Transmission Dynamics and Channel Split (frozen Stage 5 checkpoints)

**Run:** `runs/e6-transmission-dynamics-v1` · **Created:** 2026-12-08T19:41:25 · CPU, no training · eval_all, 68 histories, 3 seeds per arm

## A. Which non-motion channels carry the intact model's decision

Transfer of the within-pair decision gap when only that channel group is swapped A↔B at every capture (0 = none, 1 = all), median over histories then mean over seeds; flips of 68 in brackets.

| Channel group | `MaleCNS_V2_Full` | `MaleCNS_V2_Rewired` | `MLP_V2_Matched` | `MaleCNS_V2_T4T5_Ablated` |
|---|---:|---:|---:|---:|
| `ipm` | +0.11 (4) | +0.00 (0) | +0.00 (0) | +0.10 (5) |
| `brightness_contrast` | +0.12 (5) | +0.01 (0) | -0.00 (0) | +0.09 (7) |
| `looming` | +0.05 (4) | -0.00 (4) | -0.00 (2) | +0.04 (4) |
| `polar_memory` | +0.54 (21) | +0.23 (18) | +0.02 (4) | +0.57 (26) |
| `polar_occupancy` | +0.47 (17) | +0.17 (15) | +0.02 (1) | +0.51 (22) |
| `polar_knownness` | +0.03 (2) | +0.00 (2) | +0.00 (0) | +0.02 (2) |
| `polar_memory+looming` | +0.66 (27) | +0.23 (21) | +0.02 (8) | +0.67 (33) |
| `non_motion` | +0.94 (35) | +0.28 (21) | +0.02 (8) | +0.94 (40) |
| `emd_motion` | +0.00 (7) | +0.73 (44) | +0.97 (56) | +0.01 (6) |
| `tracker` | +0.02 (4) | -0.00 (1) | +0.01 (1) | +0.02 (4) |

Channel group × node group: swap only the part of the drive that a channel group sends into one node group (MaleCNS). Transfer (flips); `—` = no routed weights.

| Channel → node group | `MaleCNS_V2_Full` | `MaleCNS_V2_Rewired` | `MaleCNS_V2_T4T5_Ablated` |
|---|---:|---:|---:|
| `polar_memory -> T4T5` | +0.00 (0) | +0.01 (1) | +0.00 (0) |
| `polar_memory -> LC4_LPLC2` | — | — | — |
| `polar_memory -> heading_belief_shared` | +0.54 (21) | +0.21 (15) | +0.57 (26) |
| `looming -> T4T5` | — | — | — |
| `looming -> LC4_LPLC2` | +0.05 (4) | -0.00 (4) | +0.04 (4) |
| `looming -> heading_belief_shared` | — | — | — |
| `ipm -> T4T5` | — | — | — |
| `ipm -> LC4_LPLC2` | +0.11 (3) | +0.00 (0) | +0.08 (5) |
| `ipm -> heading_belief_shared` | +0.01 (1) | +0.00 (0) | +0.01 (1) |
| `brightness_contrast -> T4T5` | — | — | — |
| `brightness_contrast -> LC4_LPLC2` | +0.09 (4) | +0.01 (0) | +0.07 (6) |
| `brightness_contrast -> heading_belief_shared` | +0.02 (0) | +0.00 (0) | +0.02 (2) |
| `emd_motion -> T4T5` | +0.00 (0) | +0.73 (45) | +0.00 (0) |
| `emd_motion -> LC4_LPLC2` | +0.00 (6) | +0.00 (5) | +0.01 (6) |
| `emd_motion -> heading_belief_shared` | — | — | — |
| `tracker -> T4T5` | — | — | — |
| `tracker -> LC4_LPLC2` | — | — | — |
| `tracker -> heading_belief_shared` | +0.02 (4) | -0.00 (1) | +0.02 (4) |

## B. Transmission on the actual recurrent dynamics

### B.1 Path gain vs input weights

**Path gain**: RMS per node of ∂Δ/∂(drive) for drive injected into a node group at capture k (Δ = J_go − J_wait at the decision). It depends only on the recurrent graph, its trained gains and the network state, not on input weights. Mean over seeds.

| Arm | Node group | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MaleCNS_V2_Full` | T4T5 | 2.43e-04 | 2.78e-04 | 2.32e-04 | 1.81e-04 | 1.32e-04 | 8.60e-05 | 3.90e-05 | 0.00e+00 | 0.00e+00 |
| `MaleCNS_V2_Full` | LC4_LPLC2 | 7.43e-03 | 7.14e-03 | 6.81e-03 | 6.36e-03 | 5.83e-03 | 5.20e-03 | 4.28e-03 | 2.80e-03 | 0.00e+00 |
| `MaleCNS_V2_Full` | heading_belief_shared | 3.03e-03 | 5.09e-03 | 6.17e-03 | 7.14e-03 | 7.96e-03 | 8.44e-03 | 7.73e-03 | 5.35e-03 | 0.00e+00 |
| `MaleCNS_V2_Rewired` | T4T5 | 6.87e-04 | 1.29e-03 | 1.77e-03 | 2.26e-03 | 2.57e-03 | 2.68e-03 | 2.70e-03 | 2.15e-03 | 0.00e+00 |
| `MaleCNS_V2_Rewired` | LC4_LPLC2 | 1.36e-03 | 1.99e-03 | 2.94e-03 | 4.22e-03 | 5.81e-03 | 7.57e-03 | 8.73e-03 | 7.83e-03 | 0.00e+00 |
| `MaleCNS_V2_Rewired` | heading_belief_shared | 1.15e-03 | 2.65e-03 | 4.02e-03 | 5.59e-03 | 7.46e-03 | 9.31e-03 | 1.07e-02 | 9.33e-03 | 0.00e+00 |
| `MaleCNS_V2_T4T5_Ablated` | T4T5 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| `MaleCNS_V2_T4T5_Ablated` | LC4_LPLC2 | 7.62e-03 | 7.31e-03 | 6.96e-03 | 6.49e-03 | 5.89e-03 | 5.19e-03 | 4.19e-03 | 2.69e-03 | 0.00e+00 |
| `MaleCNS_V2_T4T5_Ablated` | heading_belief_shared | 3.97e-03 | 6.14e-03 | 7.55e-03 | 8.58e-03 | 9.28e-03 | 9.27e-03 | 8.23e-03 | 5.46e-03 | 0.00e+00 |

Input-weight size and natural drive, mean over seeds:

| Arm | ‖B‖ emd→T4T5 | ‖B‖ memory→heading/belief | ‖B‖ looming→LC4 | drive A−B RMS: T4T5 | heading/belief | LC4 |
|---|---:|---:|---:|---:|---:|---:|
| `MaleCNS_V2_Full` | 10.314 | 7.172 | 3.530 | 2.9857 | 0.5739 | 0.6900 |
| `MaleCNS_V2_Rewired` | 10.561 | 9.416 | 2.736 | 3.4276 | 0.6394 | 0.5443 |
| `MaleCNS_V2_T4T5_Ablated` | 6.053 | 7.466 | 3.510 | 0.8731 | 0.5490 | 0.6857 |

Input gain ‖∂Δ/∂o_k‖ per channel group (normalized input units), mean over seeds:

| Arm | Channel group | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MaleCNS_V2_Full` | emd_motion | 1.21e-01 | 1.16e-01 | 1.10e-01 | 1.02e-01 | 9.29e-02 | 8.33e-02 | 6.76e-02 | 4.24e-02 | 0.00e+00 |
| `MaleCNS_V2_Full` | polar_memory | 1.33e-01 | 2.33e-01 | 2.76e-01 | 3.04e-01 | 3.16e-01 | 3.03e-01 | 2.49e-01 | 1.47e-01 | 0.00e+00 |
| `MaleCNS_V2_Full` | looming | 1.65e-01 | 1.57e-01 | 1.48e-01 | 1.37e-01 | 1.23e-01 | 1.08e-01 | 8.57e-02 | 5.23e-02 | 0.00e+00 |
| `MaleCNS_V2_Full` | tracker | 7.94e-02 | 1.40e-01 | 1.67e-01 | 1.87e-01 | 2.02e-01 | 2.02e-01 | 1.71e-01 | 1.06e-01 | 0.00e+00 |
| `MaleCNS_V2_Rewired` | emd_motion | 2.44e-02 | 4.57e-02 | 6.44e-02 | 8.40e-02 | 1.03e-01 | 1.21e-01 | 1.31e-01 | 1.13e-01 | 0.00e+00 |
| `MaleCNS_V2_Rewired` | polar_memory | 3.06e-02 | 8.04e-02 | 1.22e-01 | 1.69e-01 | 2.21e-01 | 2.67e-01 | 2.99e-01 | 2.55e-01 | 0.00e+00 |
| `MaleCNS_V2_Rewired` | looming | 4.78e-03 | 7.27e-03 | 1.13e-02 | 1.72e-02 | 2.52e-02 | 3.34e-02 | 3.86e-02 | 3.55e-02 | 0.00e+00 |
| `MaleCNS_V2_Rewired` | tracker | 1.26e-02 | 3.49e-02 | 5.25e-02 | 7.31e-02 | 9.72e-02 | 1.21e-01 | 1.37e-01 | 1.18e-01 | 0.00e+00 |
| `MaleCNS_V2_T4T5_Ablated` | emd_motion | 1.27e-01 | 1.20e-01 | 1.13e-01 | 1.03e-01 | 9.30e-02 | 8.16e-02 | 6.48e-02 | 3.99e-02 | 0.00e+00 |
| `MaleCNS_V2_T4T5_Ablated` | polar_memory | 1.72e-01 | 2.91e-01 | 3.47e-01 | 3.74e-01 | 3.76e-01 | 3.46e-01 | 2.76e-01 | 1.58e-01 | 0.00e+00 |
| `MaleCNS_V2_T4T5_Ablated` | looming | 1.72e-01 | 1.64e-01 | 1.56e-01 | 1.45e-01 | 1.32e-01 | 1.15e-01 | 9.08e-02 | 5.48e-02 | 0.00e+00 |
| `MaleCNS_V2_T4T5_Ablated` | tracker | 9.24e-02 | 1.60e-01 | 1.89e-01 | 2.02e-01 | 2.05e-01 | 1.90e-01 | 1.53e-01 | 8.91e-02 | 0.00e+00 |

Linearization check (sustained A↔B swap, linear prediction from the Jacobian products vs the actual nonlinear effect), seed 0:

- `MaleCNS_V2_Full`: polar_memory corr +0.81 (|lin| 2.04 vs |actual| 2.72); emd_motion corr +0.95 (|lin| 0.28 vs |actual| 0.318); looming corr +0.82 (|lin| 0.251 vs |actual| 0.502); tracker corr +0.94 (|lin| 0.515 vs |actual| 0.624)
- `MaleCNS_V2_Rewired`: polar_memory corr +0.91 (|lin| 1.2 vs |actual| 1.8); emd_motion corr +0.73 (|lin| 1.39 vs |actual| 3.3); looming corr +0.94 (|lin| 0.341 vs |actual| 0.435); tracker corr +0.96 (|lin| 0.344 vs |actual| 0.378)
- `MaleCNS_V2_T4T5_Ablated`: polar_memory corr +0.76 (|lin| 2.4 vs |actual| 2.94); emd_motion corr +0.94 (|lin| 0.299 vs |actual| 0.349); looming corr +0.80 (|lin| 0.245 vs |actual| 0.5); tracker corr +0.89 (|lin| 0.432 vs |actual| 0.497)

### B.2 Saturation

| Arm | Group | mean (1 − z²) | frac |z| > 0.95 |
|---|---|---:|---:|
| `MaleCNS_V2_Full` | T4T5 | 0.544 | 0.182 |
| `MaleCNS_V2_Full` | LC4_LPLC2 | 0.788 | 0.024 |
| `MaleCNS_V2_Full` | heading_belief_shared | 0.764 | 0.042 |
| `MaleCNS_V2_Full` | readout | 0.997 | 0.000 |
| `MaleCNS_V2_Rewired` | T4T5 | 0.528 | 0.201 |
| `MaleCNS_V2_Rewired` | LC4_LPLC2 | 0.903 | 0.009 |
| `MaleCNS_V2_Rewired` | heading_belief_shared | 0.654 | 0.078 |
| `MaleCNS_V2_Rewired` | readout | 0.994 | 0.000 |
| `MaleCNS_V2_T4T5_Ablated` | T4T5 | 0.652 | 0.067 |
| `MaleCNS_V2_T4T5_Ablated` | LC4_LPLC2 | 0.794 | 0.023 |
| `MaleCNS_V2_T4T5_Ablated` | heading_belief_shared | 0.765 | 0.044 |
| `MaleCNS_V2_T4T5_Ablated` | readout | 0.997 | 0.000 |

### B.3 Late or weak? Unit-energy impulse, extended horizon

A unit-energy drive impulse into a node group at capture k; the last observation is then held for 12 extra steps. |δΔ| at the decision (capture 8) vs the peak over the extended horizon. Cancellation index = |Σ w·δh| / Σ|w·δh| over downstream nodes for the next two steps (1 = no cancellation, 0 = complete). Mean over seeds.

| Arm | Impulse | |δΔ| at decision | peak |δΔ| (extended) | peak step | cancellation index |
|---|---|---:|---:|---:|---|
| `MaleCNS_V2_Full` | T4T5 @ k=0 | 1.80e-03 | 2.35e-03 | 9.0 | [1.0, 1.0] |
| `MaleCNS_V2_Full` | T4T5 @ k=4 | 9.77e-04 | 2.43e-03 | 13.3 | [1.0, 1.0] |
| `MaleCNS_V2_Full` | T4T5 @ k=8 | 0.00e+00 | 1.43e-03 | 16.7 | [1.0, 1.0] |
| `MaleCNS_V2_Full` | LC4_LPLC2 @ k=0 | 1.03e-01 | 1.53e-01 | 5.3 | [1.0, 0.9852] |
| `MaleCNS_V2_Full` | LC4_LPLC2 @ k=4 | 7.46e-02 | 8.29e-02 | 9.7 | [1.0, 0.9857] |
| `MaleCNS_V2_Full` | LC4_LPLC2 @ k=8 | 0.00e+00 | 8.41e-02 | 14.3 | [1.0, 0.986] |
| `MaleCNS_V2_Full` | heading_belief_shared @ k=0 | 9.24e-03 | 5.67e-02 | 2.0 | [1.0, 0.8136] |
| `MaleCNS_V2_Full` | heading_belief_shared @ k=4 | 2.67e-02 | 4.07e-02 | 6.0 | [1.0, 0.8308] |
| `MaleCNS_V2_Full` | heading_belief_shared @ k=8 | 0.00e+00 | 2.69e-02 | 10.0 | [1.0, 0.8347] |
| `MaleCNS_V2_Rewired` | T4T5 @ k=0 | 3.16e-04 | 4.55e-03 | 1.0 | [0.9851, 0.8052] |
| `MaleCNS_V2_Rewired` | T4T5 @ k=4 | 1.82e-03 | 4.97e-03 | 5.0 | [0.9776, 0.809] |
| `MaleCNS_V2_Rewired` | T4T5 @ k=8 | 0.00e+00 | 1.85e-03 | 10.0 | [0.9846, 0.8386] |
| `MaleCNS_V2_Rewired` | LC4_LPLC2 @ k=0 | 3.32e-03 | 2.62e-02 | 1.3 | [0.6228, 0.5358] |
| `MaleCNS_V2_Rewired` | LC4_LPLC2 @ k=4 | 1.17e-02 | 2.62e-02 | 5.3 | [0.6254, 0.5389] |
| `MaleCNS_V2_Rewired` | LC4_LPLC2 @ k=8 | 0.00e+00 | 1.35e-02 | 10.0 | [0.6256, 0.5397] |
| `MaleCNS_V2_Rewired` | heading_belief_shared @ k=0 | 2.45e-03 | 2.00e-02 | 2.3 | [0.7735, 0.6492] |
| `MaleCNS_V2_Rewired` | heading_belief_shared @ k=4 | 1.41e-02 | 2.90e-02 | 5.3 | [0.7215, 0.62] |
| `MaleCNS_V2_Rewired` | heading_belief_shared @ k=8 | 0.00e+00 | 1.59e-02 | 10.3 | [0.7349, 0.6274] |
| `MaleCNS_V2_T4T5_Ablated` | T4T5 @ k=0 | 0.00e+00 | 0.00e+00 | 0.0 | [0.0, 0.0] |
| `MaleCNS_V2_T4T5_Ablated` | T4T5 @ k=4 | 0.00e+00 | 0.00e+00 | 0.0 | [0.0, 0.0] |
| `MaleCNS_V2_T4T5_Ablated` | T4T5 @ k=8 | 0.00e+00 | 0.00e+00 | 0.0 | [0.0, 0.0] |
| `MaleCNS_V2_T4T5_Ablated` | LC4_LPLC2 @ k=0 | 1.07e-01 | 1.47e-01 | 4.0 | [1.0, 0.9852] |
| `MaleCNS_V2_T4T5_Ablated` | LC4_LPLC2 @ k=4 | 7.50e-02 | 8.38e-02 | 11.0 | [1.0, 0.9857] |
| `MaleCNS_V2_T4T5_Ablated` | LC4_LPLC2 @ k=8 | 0.00e+00 | 8.30e-02 | 14.7 | [1.0, 0.986] |
| `MaleCNS_V2_T4T5_Ablated` | heading_belief_shared @ k=0 | 1.26e-02 | 5.99e-02 | 2.3 | [1.0, 0.8275] |
| `MaleCNS_V2_T4T5_Ablated` | heading_belief_shared @ k=4 | 3.27e-02 | 4.52e-02 | 6.0 | [1.0, 0.8336] |
| `MaleCNS_V2_T4T5_Ablated` | heading_belief_shared @ k=8 | 0.00e+00 | 2.93e-02 | 10.7 | [1.0, 0.8369] |

### B.4 Multirate diagnostic (frozen weights, same time constant)

m substeps per capture with a/m per substep (Euler discretisation of the same leaky dynamics; a = 0.45 per 0.1 s capture, τ ≈ 0.22 s). Entry = |δΔ| at the decision for a unit-energy impulse held over capture k. **Only propagation is interpreted:** the weights were trained at m = 1, so decisions under m > 1 are out of distribution (agreement with m = 1 shown).

| Arm | m | Group | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | decisions = m1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MaleCNS_V2_Full` | 1 | T4T5 | 1.8e-03 | 2.3e-03 | 1.9e-03 | 1.4e-03 | 9.8e-04 | 5.9e-04 | 2.4e-04 | 0.0e+00 | 0.0e+00 | 1.00 |
| `MaleCNS_V2_Full` | 1 | LC4_LPLC2 | 1.0e-01 | 9.8e-02 | 9.2e-02 | 8.4e-02 | 7.5e-02 | 6.4e-02 | 4.9e-02 | 3.0e-02 | 0.0e+00 | 1.00 |
| `MaleCNS_V2_Full` | 2 | T4T5 | 1.8e-03 | 2.4e-03 | 2.0e-03 | 1.5e-03 | 1.1e-03 | 6.8e-04 | 3.5e-04 | 1.0e-04 | 0.0e+00 | 0.99 |
| `MaleCNS_V2_Full` | 2 | LC4_LPLC2 | 1.1e-01 | 1.0e-01 | 9.4e-02 | 8.6e-02 | 7.7e-02 | 6.7e-02 | 5.3e-02 | 3.5e-02 | 7.8e-03 | 0.99 |
| `MaleCNS_V2_Full` | 5 | T4T5 | 1.8e-03 | 2.4e-03 | 2.0e-03 | 1.5e-03 | 1.1e-03 | 7.3e-04 | 4.0e-04 | 1.5e-04 | 1.6e-05 | 0.99 |
| `MaleCNS_V2_Full` | 5 | LC4_LPLC2 | 1.1e-01 | 1.0e-01 | 9.5e-02 | 8.7e-02 | 7.8e-02 | 6.8e-02 | 5.5e-02 | 3.7e-02 | 1.2e-02 | 0.99 |
| `MaleCNS_V2_Rewired` | 1 | T4T5 | 3.2e-04 | 6.0e-04 | 9.1e-04 | 1.4e-03 | 1.8e-03 | 2.1e-03 | 2.1e-03 | 1.9e-03 | 0.0e+00 | 1.00 |
| `MaleCNS_V2_Rewired` | 1 | LC4_LPLC2 | 3.3e-03 | 4.6e-03 | 6.4e-03 | 8.9e-03 | 1.2e-02 | 1.4e-02 | 1.5e-02 | 1.2e-02 | 0.0e+00 | 1.00 |
| `MaleCNS_V2_Rewired` | 2 | T4T5 | 3.7e-04 | 7.5e-04 | 1.0e-03 | 1.5e-03 | 1.8e-03 | 2.0e-03 | 1.9e-03 | 1.7e-03 | 4.8e-04 | 1.00 |
| `MaleCNS_V2_Rewired` | 2 | LC4_LPLC2 | 4.0e-03 | 5.3e-03 | 7.0e-03 | 9.3e-03 | 1.2e-02 | 1.3e-02 | 1.4e-02 | 1.2e-02 | 3.2e-03 | 1.00 |
| `MaleCNS_V2_Rewired` | 5 | T4T5 | 3.9e-04 | 8.2e-04 | 1.1e-03 | 1.5e-03 | 1.8e-03 | 1.9e-03 | 1.8e-03 | 1.7e-03 | 6.6e-04 | 1.00 |
| `MaleCNS_V2_Rewired` | 5 | LC4_LPLC2 | 4.3e-03 | 5.5e-03 | 7.2e-03 | 9.4e-03 | 1.1e-02 | 1.3e-02 | 1.3e-02 | 1.1e-02 | 4.5e-03 | 1.00 |
| `MaleCNS_V2_T4T5_Ablated` | 1 | T4T5 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 1.00 |
| `MaleCNS_V2_T4T5_Ablated` | 1 | LC4_LPLC2 | 1.1e-01 | 1.0e-01 | 9.5e-02 | 8.6e-02 | 7.5e-02 | 6.3e-02 | 4.7e-02 | 2.7e-02 | 0.0e+00 | 1.00 |
| `MaleCNS_V2_T4T5_Ablated` | 2 | T4T5 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.99 |
| `MaleCNS_V2_T4T5_Ablated` | 2 | LC4_LPLC2 | 1.1e-01 | 1.0e-01 | 9.4e-02 | 8.5e-02 | 7.5e-02 | 6.5e-02 | 5.0e-02 | 3.2e-02 | 7.1e-03 | 0.99 |
| `MaleCNS_V2_T4T5_Ablated` | 5 | T4T5 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.99 |
| `MaleCNS_V2_T4T5_Ablated` | 5 | LC4_LPLC2 | 1.1e-01 | 9.9e-02 | 9.3e-02 | 8.5e-02 | 7.5e-02 | 6.5e-02 | 5.2e-02 | 3.5e-02 | 1.1e-02 | 0.99 |

float64 analysis path vs float32 replay, max |ΔΔ| = `1.12e-06`.
