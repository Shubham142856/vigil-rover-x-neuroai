# E.7 looming test — HOLD

Preregistered 2026-12-09T01:31:55 before training; analysed 2026-12-09T01:41:49. Task: radial_rail pairs (44 eval pairs) where an approaching cart makes wait correct and a receding cart makes go correct; the final frame is identical within each pair.

## Primary endpoints

- **P1_looming_use**: +0.089 [+0.043, +0.141] (p=0.0002) → **pass**
- **P2_noninferior_to_mode3**: -0.161 [-0.209, -0.114] (p=1.0000) → **FAIL**
- **P3_motion_retained**: +0.147 [+0.079, +0.218] (p=0.0002) → **pass**

**Verdict: HOLD**

## Secondary

- A_minus_C_Dloom: -0.068 [-0.109, -0.029] (p=0.9996)
- A_minus_NoLoom_intact_loom_eval: +0.004 [-0.016, +0.023] (p=0.4302)
- A_intact_minus_G_intact_loom_eval: +0.061 [+0.027, +0.100] (p=0.0009)
- looming gain A/G on loom_eval: decision 0.3678 [0.243, 0.394, 0.327, 0.49, 0.439], readout 0.6423 [0.528, 0.647, 0.825, 0.632, 0.614]
- integrity: {'complete': True, 'finite': True, 'inputs_unchanged': True, 'dev_eval_disjoint': True, 'pass': True}

## Arms (mean over 5 seeds)

| Arm | loom_eval intact | − loom | − EMD | − both | loom-swap flip | EMD-swap flip | Δloom (CI) | Stage 5 eval intact | Δemd Stage 5 (CI) | train s |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| A_RelayDN | 0.980 | 0.891 | 0.968 | 0.739 | 0.257 | 0.202 | +0.089 [+0.043, +0.141] (p=0.0002) | 0.974 | +0.147 [+0.079, +0.218] (p=0.0002) | 238.6 |
| A_RelayDN_NoLoom | 0.975 | 0.975 | 0.814 | 0.814 | 0.000 | 0.859 | +0.000 [+0.000, +0.000] (p=1.0000) | 0.968 | +0.171 [+0.091, +0.250] (p=0.0002) | 239.5 |
| C_CtrlDN | 0.977 | 0.821 | 0.964 | 0.761 | 0.345 | 0.104 | +0.157 [+0.098, +0.223] (p=0.0001) | 0.938 | +0.106 [+0.050, +0.168] (p=0.0008) | 234.1 |
| F_Variant | 0.961 | 0.832 | 0.955 | 0.716 | 0.277 | 0.173 | +0.130 [+0.073, +0.193] (p=0.0002) | 0.965 | +0.132 [+0.068, +0.203] (p=0.0007) | 223.9 |
| G_Mode3 | 0.918 | 0.668 | 0.946 | 0.709 | 0.382 | 0.009 | +0.250 [+0.189, +0.316] (p=0.0001) | 0.865 | +0.021 [-0.018, +0.062] (p=0.1973) | 149.3 |
| H_MLP64 | 1.000 | 1.000 | 0.839 | 0.677 | 0.016 | 0.898 | +0.000 [+0.000, +0.000] (p=1.0000) | 0.985 | +0.303 [+0.262, +0.347] (p=0.0001) | 4.1 |
| I_DenseRec_ParamMatched | 0.996 | 0.996 | 0.871 | 0.679 | 0.007 | 0.821 | +0.000 [+0.000, +0.000] (p=1.0000) | 0.994 | +0.285 [+0.229, +0.341] (p=0.0001) | 11.9 |

Per-seed loom_eval intact:

- A_RelayDN: [0.9659, 0.9773, 0.9886, 0.9659, 1.0]
- A_RelayDN_NoLoom: [0.9773, 0.9659, 0.9773, 0.9773, 0.9773]
- C_CtrlDN: [0.9773, 0.9659, 0.9773, 0.9886, 0.9773]
- F_Variant: [0.9659, 0.9659, 0.9659, 0.9545, 0.9545]
- G_Mode3: [0.9205, 0.8523, 0.8864, 0.9432, 0.9886]
- H_MLP64: [1.0, 1.0, 1.0, 1.0, 1.0]
- I_DenseRec_ParamMatched: [0.9773, 1.0, 1.0, 1.0, 1.0]
