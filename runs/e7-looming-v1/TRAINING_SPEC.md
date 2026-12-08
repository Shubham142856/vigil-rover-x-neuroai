# E.7 looming test specification (frozen 2026-12-09T01:31:55)

E.7 Stage A verdict HOLD: looming gate L1 failed (A/Mode3 0.21 decision, 0.47 readout). The Stage 5 task never required looming. This test supplies a task where it does.

## Primary endpoints

- **P1_looming_use**: Dloom_A = goal(intact) - goal(loom_mean) on loom_eval, arm A; pass if >= 0.05 and 95% CI lower > 0
- **P2_noninferior_to_mode3**: Dloom_A - Dloom_G on loom_eval; pass if 95% CI lower bound > -0.05
- **P3_motion_retained**: Demd_A = goal(intact) - goal(emd_mean) on Stage 5 eval_all, arm A; pass if >= 0.05 and CI lower > 0

## Verdict

- **PASS**: P1 and P2 and P3 pass and integrity passes
- **FAIL**: Dloom_A < 0.05
- **HOLD**: otherwise (e.g. Dloom_A >= 0.05 but CI includes 0, or P2/P3/integrity fails)
- **consequence**: a PASS here lifts the looming concern behind the Stage A HOLD only as evidence; it does not convert Stage A to PASS or authorise Stage B without explicit approval

## Arms

- A_RelayDN: {'kind': 'malecns', 'sub': 'mode3_relaydn_v1'}
- A_RelayDN_NoLoom: {'kind': 'malecns', 'sub': 'mode3_relaydn_v1', 'train_ablate': 'loom'}
- C_CtrlDN: {'kind': 'malecns', 'sub': 'mode3_ctrldn_v1'}
- F_Variant: {'kind': 'malecns', 'sub': 'mode3_motion_relay_v1'}
- G_Mode3: {'kind': 'malecns', 'sub': 'mode3_realtime_sub'}
- H_MLP64: {'kind': 'dense', 'n_hidden': 64}
- I_DenseRec_ParamMatched: {'kind': 'dense', 'n_hidden': None}

## Benchmark

- family: radial_rail: cart patrols along the rover's line of sight; final frame identical within a pair; approaching history -> wait-only, receding -> go-only (determined physically, E5 audit rules)
- dev_pairs: 58
- eval_pairs: 44
- polarity: all 102 decisive pairs: receding = go-only (A=approach is wait-only)
- input_check: {'looming_dims_mean_wait_correct': [0.06809999793767929, 0.066600002348423, 0.21529999375343323], 'looming_dims_mean_go_correct': [0.003800000064074993, 0.0038999998942017555, 0.006899999920278788], 'emd_mean_abs_pair_diff': 0.3527, 'loom_mean_abs_pair_diff': 0.1136}
- note: approach also produces EMD (edge expansion) differences, so looming-specific use is tested by ablation and swap

## Secondary (not gating)

- loom_emd_mean and emd_mean on loom_eval (redundancy of motion and looming)
- loom_swap flip rate vs emd_swap
- A_RelayDN_NoLoom (looming removed in training): intact loom_eval and A - NoLoom
- Dloom for C, F, H, I; A - C (specificity)
- decision/readout looming gains on loom_eval (A/G ratio, seed level)
- intact accuracies on both panels; resources

## Rules

- no unrestricted reinforcement learning
- trained controllers are not promoted; P7.10 remains the frozen operational baseline
- the failed relay-variant experiment and all historical thresholds are preserved unchanged
- criteria are not altered after any confirmation result is inspected
- no direct T4/T5-to-decision shortcut (allow_direct_bypass=False); learning changes only gains on existing anatomical edges
- no reward or loss term for using T4/T5 beyond the historical Stage 5 auxiliary motion head (kept for comparability)
- no architecture, checkpoint or threshold is selected on eval_all, unfiltered or uncertainty outcomes
- no tuning toward known failure seeds; seeds fixed in advance
- successful motion transmission or use is not claimed as learned intelligence
- Stage A verdict (HOLD) is not re-adjudicated by this experiment
- GPU not used: the training loop is CPU/NumPy only (CuPy path supports inference only; a 2-epoch GPU attempt raised on implicit host conversion)
