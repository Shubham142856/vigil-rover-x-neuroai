# E.7 Stage A: controlled RelayDN training — HOLD

Protocol frozen 2026-12-09T00:53:48 (`PREREGISTRATION.json`, `TRAINING_SPEC.md`) before any training; analysed 2026-12-09T01:01:56. All numbers below are produced by `e7_analyze.py` from the frozen rules.

## Primary endpoint

**P1 (arm A, eval_all, 34 pairs): goal(intact) − goal(EMD mean-ablated) = +0.256 [+0.179, +0.329] (p=0.0001)**. Required: ≥ +0.05 and CI lower bound > 0 → **met**.

Per seed: [0.2059, 0.2353, 0.2794, 0.3235, 0.2353]. Unfiltered panel (reported, not gating): +0.042 [-0.025, +0.117] (p=0.1708).

## Verdict

**HOLD**

- relaydn_uses_motion: NOT permitted
- anatomically_specific: NOT permitted
- improves_on_mode3_motion_use: permitted

## Arms (eval_all goal rate, mean over 5 seeds)

| Arm | params | intact | EMD-mean | EMD-swap | time-shuffle | loom-mean | Δ motion (CI) | unfiltered intact | dev | best epochs |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| A_RelayDN | 135,975 | 0.997 | 0.741 | 0.356 | 0.985 | 0.997 | +0.256 [+0.179, +0.329] (p=0.0001) | 0.475 | 1.000 | [30, 30, 30, 30, 30] |
| B_RelayDN_FrozenGains | 83,574 | 0.997 | 0.744 | 0.371 | 0.985 | 0.997 | +0.253 [+0.179, +0.327] (p=0.0001) | 0.479 | 1.000 | [30, 30, 30, 30, 30] |
| C_CtrlDN | 135,755 | 0.994 | 0.759 | 0.468 | 0.988 | 0.997 | +0.235 [+0.168, +0.303] (p=0.0001) | 0.467 | 1.000 | [30, 30, 30, 30, 30] |
| D_RelayDN_Rewired | 135,975 | 1.000 | 0.691 | 0.282 | 1.000 | 1.000 | +0.309 [+0.227, +0.385] (p=0.0001) | 0.483 | 1.000 | [30, 30, 30, 30, 30] |
| E_RelayDN_NoEMD | 135,975 | 0.806 | 0.806 | 0.806 | 0.806 | 0.800 | +0.000 [+0.000, +0.000] (p=1.0000) | 0.487 | 0.974 | [11, 9, 21, 10, 14] |
| F_Variant | 133,108 | 0.994 | 0.753 | 0.432 | 1.000 | 0.997 | +0.241 [+0.168, +0.312] (p=0.0001) | 0.479 | 1.000 | [30, 30, 30, 30, 30] |
| G_Mode3 | 118,631 | 0.779 | 0.800 | 0.759 | 0.791 | 0.762 | -0.021 [-0.073, +0.032] (p=0.7462) | 0.500 | 0.988 | [18, 30, 17, 9, 23] |
| H_MLP64 | 24,964 | 0.997 | 0.629 | 0.162 | 0.968 | 0.997 | +0.368 [+0.309, +0.423] (p=0.0001) | 0.533 | 1.000 | [23, 30, 30, 30, 13] |
| I_DenseRec_ParamMatched | 135,869 | 1.000 | 0.629 | 0.185 | 0.988 | 1.000 | +0.371 [+0.291, +0.450] (p=0.0001) | 0.525 | 1.000 | [30, 30, 30, 30, 30] |

Per-seed intact eval_all:

- A_RelayDN: [1.0, 1.0, 1.0, 0.9853, 1.0]
- B_RelayDN_FrozenGains: [1.0, 1.0, 1.0, 0.9853, 1.0]
- C_CtrlDN: [0.9706, 1.0, 1.0, 1.0, 1.0]
- D_RelayDN_Rewired: [1.0, 1.0, 1.0, 1.0, 1.0]
- E_RelayDN_NoEMD: [0.7794, 0.7353, 0.8529, 0.8235, 0.8382]
- F_Variant: [0.9853, 1.0, 1.0, 1.0, 0.9853]
- G_Mode3: [0.7941, 0.7059, 0.8235, 0.7647, 0.8088]
- H_MLP64: [1.0, 1.0, 0.9853, 1.0, 1.0]
- I_DenseRec_ParamMatched: [1.0, 1.0, 1.0, 1.0, 1.0]

## Secondary contrasts (pair-cluster bootstrap 95% CI, one-sided sign-flip p)

- S1_Delta_A_minus_C: +0.021 [-0.015, +0.053] (p=0.1576)
- S1_Delta_A_minus_D: -0.053 [-0.100, -0.012] (p=0.9937)
- S1_intact_A_minus_C: +0.003 [-0.006, +0.015] (p=0.4991)
- S1_intact_A_minus_D: -0.003 [-0.009, +0.000] (p=1.0000)
- S2_Delta_A_minus_G: +0.277 [+0.168, +0.382] (p=0.0003)
- S2_Delta_A_minus_F: +0.015 [-0.018, +0.050] (p=0.2335)
- S3_Delta_A_minus_B: +0.003 [-0.012, +0.021] (p=0.4370)
- S3_intact_A_minus_B: +0.000 [+0.000, +0.000] (p=1.0000)
- S4_intact_A_minus_E: +0.191 [+0.121, +0.265] (p=0.0001)
- S5_A_intact_minus_emd_swap: +0.641 [+0.500, +0.771] (p=0.0001)
- S6_A_intact_minus_time_shuffle: +0.012 [-0.003, +0.029] (p=0.1564)
- S7_intact_A_minus_H_MLP64: +0.000 [-0.009, +0.009] (p=0.7531)
- S7_intact_A_minus_I_DenseRec_ParamMatched: -0.003 [-0.009, +0.000] (p=1.0000)
- S7_intact_A_minus_G_Mode3: +0.218 [+0.147, +0.288] (p=0.0001)
- S7_intact_A_minus_F_Variant: +0.003 [-0.006, +0.015] (p=0.4985)

## Swap and temporal tests

| Arm | EMD-swap flip rate | non-motion swap flip rate | goal under EMD swap | intact − time shuffle |
|---|---:|---:|---:|---:|
| A_RelayDN | 0.641 | 0.341 | 0.356 | +0.012 |
| B_RelayDN_FrozenGains | 0.626 | 0.344 | 0.371 | +0.012 |
| C_CtrlDN | 0.526 | 0.415 | 0.468 | +0.006 |
| D_RelayDN_Rewired | 0.718 | 0.244 | 0.282 | +0.000 |
| E_RelayDN_NoEMD | 0.000 | 0.600 | 0.806 | +0.000 |
| F_Variant | 0.562 | 0.388 | 0.432 | -0.006 |
| G_Mode3 | 0.121 | 0.491 | 0.759 | -0.012 |
| H_MLP64 | 0.841 | 0.106 | 0.162 | +0.029 |
| I_DenseRec_ParamMatched | 0.815 | 0.129 | 0.185 | +0.012 |

## Looming monitor

Threat histories (go collides within 4 s): 34; non-threat: 8.

| Arm | intact − loom-mean (goal) | risk drop, threat | risk drop, non-threat | G loom decision (per seed) | G loom readout (per seed) |
|---|---:|---:|---:|---|---|
| A_RelayDN | +0.000 | -0.0142 | -0.0071 | [0.0666, 0.0312, 0.00709, 0.0262, 0.00436] | [0.0429, 0.0462, 0.0195, 0.0186, 0.0164] |
| B_RelayDN_FrozenGains | +0.000 | -0.0143 | -0.0075 | [0.0715, 0.0311, 0.00756, 0.0271, 0.00461] | [0.041, 0.0427, 0.0183, 0.0166, 0.0157] |
| C_CtrlDN | -0.003 | -0.019 | -0.0042 | [0.0491, 0.0486, 0.0192, 0.0241, 0.0162] | [0.0291, 0.0346, 0.0324, 0.0177, 0.0196] |
| D_RelayDN_Rewired | +0.000 | -0.0027 | -0.0036 | [0.0407, 0.0277, 0.0327, 0.0315, 0.0249] | [0.0314, 0.034, 0.0334, 0.0332, 0.0337] |
| E_RelayDN_NoEMD | +0.006 | 0.0278 | -0.0337 | [0.147, 0.376, 0.141, 0.167, 0.14] | [0.0652, 0.0693, 0.0552, 0.033, 0.0432] |
| F_Variant | -0.003 | -0.0147 | -0.0042 | [0.0336, 0.039, 0.0144, 0.0209, 0.0119] | [0.0228, 0.0345, 0.0302, 0.0139, 0.0135] |
| G_Mode3 | +0.018 | 0.0313 | 0.0043 | [0.0557, 0.226, 0.0439, 0.0628, 0.119] | [0.0491, 0.097, 0.0581, 0.0332, 0.0549] |
| H_MLP64 | +0.000 | 0.0033 | -0.0027 | [] | [] |
| I_DenseRec_ParamMatched | +0.000 | 0.0046 | -0.0008 | [] | [] |

**L1** A/G looming ratio: decision 0.210 (per seed [1.1946, 0.1381, 0.1613, 0.4179, 0.0367]), readout 0.472 (per seed [0.8741, 0.476, 0.3363, 0.5595, 0.2993]); required ≥ 0.5 both → **FAIL**.

## Calibration (4 s collision risk, eval_all, both actions)

| Arm | Brier | Brier skill | ECE10 | skill per seed |
|---|---:|---:|---:|---|
| A_RelayDN | 0.0843 | +0.6511 | 0.1125 | [0.6283, 0.7461, 0.6348, 0.6193, 0.627] |
| B_RelayDN_FrozenGains | 0.0858 | +0.6450 | 0.1184 | [0.6138, 0.7436, 0.6346, 0.6135, 0.6195] |
| C_CtrlDN | 0.0924 | +0.6174 | 0.1347 | [0.5353, 0.6443, 0.6683, 0.6241, 0.6152] |
| D_RelayDN_Rewired | 0.0621 | +0.7430 | 0.0832 | [0.741, 0.7075, 0.7534, 0.7488, 0.7644] |
| E_RelayDN_NoEMD | 0.1363 | +0.4359 | 0.1231 | [0.4655, 0.4077, 0.3578, 0.5035, 0.445] |
| F_Variant | 0.0903 | +0.6261 | 0.1161 | [0.5839, 0.7288, 0.6584, 0.6249, 0.5345] |
| G_Mode3 | 0.1547 | +0.3598 | 0.1178 | [0.4366, 0.3475, 0.4053, 0.3859, 0.2236] |
| H_MLP64 | 0.0604 | +0.7499 | 0.0693 | [0.7633, 0.81, 0.7062, 0.7598, 0.71] |
| I_DenseRec_ParamMatched | 0.0516 | +0.7864 | 0.0794 | [0.7703, 0.7682, 0.7841, 0.8004, 0.8089] |

## Unnecessary waits (unfiltered histories where go succeeds, n=25)

- A_RelayDN: 0.616
- B_RelayDN_FrozenGains: 0.608
- C_CtrlDN: 0.576
- D_RelayDN_Rewired: 0.616
- E_RelayDN_NoEMD: 0.448
- F_Variant: 0.568
- G_Mode3: 0.384
- H_MLP64: 0.528
- I_DenseRec_ParamMatched: 0.560

## Information age (EMD decision-gradient mass, eval_all)

| Arm | mass-weighted capture age (ms, per seed) | by capture k=0..8 | by history slot 0..5 |
|---|---|---|---|
| A_RelayDN | [533.2, 570.1, 563.3, 502.9, 570.8] | [0.136, 0.203, 0.201, 0.169, 0.126, 0.085, 0.051, 0.027, 0.0] | [0.105, 0.088, 0.123, 0.179, 0.228, 0.276] |
| B_RelayDN_FrozenGains | [525.0, 568.3, 558.8, 500.1, 565.3] | [0.132, 0.199, 0.2, 0.17, 0.128, 0.088, 0.054, 0.029, 0.0] | [0.108, 0.089, 0.123, 0.18, 0.227, 0.274] |
| C_CtrlDN | [556.7, 533.5, 556.0, 495.2, 547.3] | [0.136, 0.199, 0.192, 0.157, 0.122, 0.092, 0.064, 0.039, 0.0] | [0.137, 0.106, 0.111, 0.162, 0.216, 0.268] |
| D_RelayDN_Rewired | [375.5, 373.9, 363.9, 361.4, 367.6] | [0.037, 0.071, 0.098, 0.126, 0.155, 0.179, 0.185, 0.15, 0.0] | [0.13, 0.162, 0.15, 0.172, 0.197, 0.188] |
| E_RelayDN_NoEMD | [516.1, 542.8, 534.3, 504.8, 544.3] | [0.148, 0.177, 0.174, 0.159, 0.136, 0.104, 0.068, 0.034, 0.0] | [0.181, 0.113, 0.229, 0.176, 0.152, 0.148] |
| F_Variant | [555.4, 548.0, 562.5, 520.8, 559.3] | [0.146, 0.215, 0.197, 0.155, 0.115, 0.084, 0.056, 0.032, 0.0] | [0.12, 0.096, 0.111, 0.169, 0.224, 0.28] |
| G_Mode3 | [506.7, 521.8, 495.4, 495.7, 523.6] | [0.163, 0.157, 0.15, 0.141, 0.129, 0.114, 0.091, 0.056, 0.0] | [0.203, 0.125, 0.114, 0.148, 0.205, 0.205] |

## Integrity

- I1 reproduction of Stage 5 (G_Mode3, H_MLP64): **pass**
  - G_Mode3__s71203: best_epoch [18, 18] eval goals [54, 54] dev goals [115, 115] (ok)
  - G_Mode3__s71204: best_epoch [30, 30] eval goals [48, 48] dev goals [114, 114] (ok)
  - G_Mode3__s71205: best_epoch [17, 17] eval goals [56, 56] dev goals [115, 115] (ok)
  - H_MLP64__s71203: best_epoch [23, 23] eval goals [68, 68] dev goals [116, 116] (ok)
  - H_MLP64__s71204: best_epoch [30, 30] eval goals [68, 68] dev goals [116, 116] (ok)
  - H_MLP64__s71205: best_epoch [30, 30] eval goals [67, 67] dev goals [116, 116] (ok)
- I2 complete and finite: {'complete': True, 'params_finite': True, 'info_age_finite': True, 'pass': True}
- I3 hashes unchanged: {'graph_caches': True, 'dataset': True, 'pass': True}
- I4 no leakage: True

## Resources (CPU, 12 workers x 1 BLAS thread)

| Arm | train s | job s | tick p50/p95/p99/max ms | peak MB |
|---|---:|---:|---|---:|
| A_RelayDN | 114.7 | 138.1 | [2.157, 3.59, 4.501, 18.146] | 185.2 |
| B_RelayDN_FrozenGains | 114.2 | 137.4 | [2.115, 3.651, 5.238, 27.015] | 184.4 |
| C_CtrlDN | 113.2 | 136.4 | [2.132, 3.643, 6.349, 22.6] | 184.4 |
| D_RelayDN_Rewired | 115.8 | 139.3 | [2.067, 3.637, 7.481, 39.046] | 186.0 |
| E_RelayDN_NoEMD | 113.6 | 136.5 | [2.11, 3.028, 5.502, 32.352] | 186.0 |
| F_Variant | 107.4 | 129.0 | [2.094, 3.071, 5.227, 28.181] | 185.2 |
| G_Mode3 | 77.7 | 92.5 | [1.475, 2.233, 3.85, 24.099] | 185.2 |
| H_MLP64 | 2.3 | 3.0 | [0.032, 0.237, 0.42, 3.343] | 183.3 |
| I_DenseRec_ParamMatched | 7.3 | 8.7 | [0.096, 0.443, 0.728, 4.877] | 183.3 |

Ticks were measured while 12 jobs shared the CPU; they are contention-inflated and are not a deployment latency estimate.
