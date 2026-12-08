# E.7 Stage A training specification (frozen 2026-12-09T00:53:48)

Generated from `PREREGISTRATION.json` by `VIGIL_NEURO_FINAL/e7_preregister.py` before any training. It does not change after results.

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

## Arms

| Arm | Spec | Trainable params |
|---|---|---:|
| A_RelayDN | kind=malecns, sub=mode3_relaydn_v1 | 135,975 |
| B_RelayDN_FrozenGains | kind=malecns, sub=mode3_relaydn_v1, freeze=True | 83,574 |
| C_CtrlDN | kind=malecns, sub=mode3_ctrldn_v1 | 135,755 |
| D_RelayDN_Rewired | kind=malecns, sub=mode3_relaydn_v1, rewired=42 | 135,975 |
| E_RelayDN_NoEMD | kind=malecns, sub=mode3_relaydn_v1, train_ablate=emd | 135,975 |
| F_Variant | kind=malecns, sub=mode3_motion_relay_v1 | 133,108 |
| G_Mode3 | kind=malecns, sub=mode3_realtime_sub | 118,631 |
| H_MLP64 | kind=dense, n_hidden=64 | 24,964 |
| I_DenseRec_ParamMatched | kind=dense, n_hidden=269 | 135,869 |

- **B_RelayDN_FrozenGains**: theta (edge gains) frozen at init; b_in, h_bias, w_z, decoder and heads trained
- **D_RelayDN_Rewired**: apply_circuit_ablation(rewired_seed=42), the historical Stage 5 rewiring; it does not preserve Dale's law per neuron
- **E_RelayDN_NoEMD**: raw EMD channels (78 = 6 slots x 13 dims) set to 0 before standardisation in training and evaluation
- **I_DenseRec_ParamMatched**: s5.DenseRecurrentV2Baseline, n_hidden=269 chosen to match arm A trainable parameters; it receives the same 171-dim observation (information-matched)

Seeds: [71203, 71204, 71205, 71206, 71207]

## Channels

- EMD: e6.channel_groups()['emd_motion']: 78 dims = 6 history slots x 13 (slot dims 0-11 routed to T4/T5 only; slot dim 12 routed to T4/T5 and LPLC). History dims 13-16 (routed to CX and T4/T5) and tracker dims 155-170 are NOT part of the EMD set, so other history information remains available under EMD ablation.
- Looming: observation dims 4-6 (raw/residual LPLC2, LC4), routed only to LC4/LPLC2 nodes

## Training

- protocol: verbatim copy of e5_stage5_experiment._train_and_eval_arm (validated by the reproduction gate I1)
- dataset: runs\e5-stage5-full-v1\e5_stage5_sequences.npz
- fit_pairs: 44
- selection_pairs: 14
- standardisation: fit pairs only
- augmentation: left/right mirror of fit rows (s5.mirror_sequence_sample_batch)
- loss_lambdas: [0.45, 0.2, 1.0, 0.5, 1.4]
- optimizer: Adam(0.9, 0.999, 1e-8)
- lr: 0.0025
- lr_schedule: lr*(0.15+0.85*0.5*(1+cos(pi*(ep-1)/30)))
- epochs: 30
- batch_size: 32
- grad_clip_per_tensor: 5.0
- weight_decay: 0.0001
- theta_pull_to_init: 1e-05
- bptt: full, all 9 captures (no truncation; verified in gradient_validation.json)
- hyperparameter_selection: none: all hyperparameters inherited unchanged from Stage 5
- checkpoint_selection: best epoch by (dev-selection both-pair rate, dev-selection goal rate, -train loss); ties keep the earlier epoch
- device: CPU, 12 worker processes x 1 BLAS thread; GPU not used (no parity-verified speed benefit at this scale)
- budget: 9 arms x 5 seeds = 45 runs x 30 epochs; no additional runs, seeds or epochs

## Evaluation

- Path: sequential deployed path: reset_online_state, step_observation per capture, decode_candidates; decision = argmax s5._score_decision
- Scoring: archived counterfactual goal lookup (goal_pair), not live navigation
- `emd_mean`: standardised EMD channels set to 0 (= fit-split mean) at every capture (acute inference ablation)
- `emd_swap`: EMD channels replaced by the pair partner's (same final frame, opposite correct action)
- `emd_time_shuffle`: EMD channels permuted across the 9 captures (non-identity permutation, rng seed+7)
- `loom_mean`: looming dims 4-6 set to fit mean (acute looming ablation)
- `nonmotion_swap`: non-motion channels swapped with the pair partner (control for emd_swap)

## Populations

- primary: motion-sensitive eval_all pairs: eval_all pairs whose two histories differ in the EMD channels (34 of 34 pairs, listed in dataset_manifest.json, defined from inputs before training)
- unfiltered: all unfiltered pairs (reported alongside, not gating)

## Statistics

- unit: pair (both histories of a pair resampled together)
- seed_handling: per-history outcomes averaged over the 5 seeds, then averaged within pair
- ci: 95% percentile pair-cluster bootstrap, 10000 resamples, numpy default_rng(20261209)
- permutation: sign-flip permutation on per-pair seed-averaged differences, 10000 flips, one-sided (reported)
- seed_level: every endpoint also reported per seed; no seed is excluded
- ratios: geometric mean over seeds of same-seed ratios

## Primary endpoint

**P1 motion dependence of trained RelayDN.** Delta_A = mean over seeds and primary-population histories of goal(intact) - goal(emd_mean), arm A. Pass if Delta_A >= 0.05 AND 95% CI lower bound > 0.

## Secondary endpoints (not gating)

- S1_specificity: Delta_A - Delta_C and Delta_A - Delta_D (pair-cluster CI); also intact A - C and A - D
- S2_progression: Delta_A - Delta_G (Mode 3) and Delta_A - Delta_F (Variant)
- S3_frozen_gains: Delta_A - Delta_B and intact A - B
- S4_retrained_ablation: intact A - intact E (E trained and evaluated without EMD)
- S5_swap: choice flip rate under emd_swap vs intact; goal rate under emd_swap (follows partner = drops toward 0); nonmotion_swap flip rate as control
- S6_temporal: intact - emd_time_shuffle
- S7_performance: intact eval_all goal rate, both-pair rate, eval_balanced; A vs H (MLP64) and A vs I (param-matched)
- S8_unnecessary_wait: unfiltered histories where go succeeds: fraction choosing wait
- S9_calibration: 4 s collision risk (r_cum[-1]) on eval_all both actions: Brier, Brier skill vs dev base rate, ECE (10 bins); censored excluded
- S10_information_age: EMD decision-gradient mass by capture and by history slot; mass-weighted capture age (ms)
- S11_looming: decision-level (G_looming_channel) and decoder-free readout-level (G_readout_looming) looming gains, seed-level; behavioural loom_mean effect; decoder-level risk drop under loom_mean on threat (go collides within 4 s) vs non-threat histories
- S12_resources: train/eval seconds, tick p50/p95/p99/max, peak working set per run

## Integrity and looming gates

- I1_reproduction: G_Mode3 and H_MLP64 seeds 71203-71205 reproduce Stage 5 MaleCNS_V2_Full / MLP_V2_Matched: identical best_epoch and eval_all goals within +/-1 history per seed
- I2_complete_finite: all 45 runs complete with finite parameters and gradients-derived measures
- I3_hashes: graph caches and dataset unchanged (asserted at launch)
- I4_no_leakage: pair splits disjoint; normalisation and checkpoint selection use dev pairs only
- L1: arm A / arm G same-seed ratio (geometric mean over seeds) >= 0.5 for BOTH the decision-level looming channel gain and the decoder-free readout looming gain
- note: the historical 0.5-1.5 band applied to untrained networks; for trained networks only a drop below 0.5 counts as looming loss. Values above 1.5 are reported, not failed.

## Verdict

- **PASS**: P1 passes AND I1-I4 pass AND L1 passes
- **HOLD**: (Delta_A >= 0.05 but CI lower bound <= 0) OR (P1 passes but any integrity or looming gate fails)
- **FAIL**: Delta_A < 0.05

Claims:
- 'RelayDN uses motion' only under PASS
- 'anatomically specific' only if Delta_A - Delta_C and Delta_A - Delta_D both have CI lower bound > 0
- 'improves on Mode 3' only if Delta_A - Delta_G has CI lower bound > 0
- high intact accuracy alone is never evidence of biological benefit (MLP and rewired reached ~100% in Stage 5)

## Stopping

- no additional seeds, epochs or arms after launch
- a crashed run is resumed with identical configuration only
- non-finite runs count as completed failures and are not rerun
- Stage B (maneuver prediction) only after a Stage A PASS

## Known limits

- end-to-end perception-to-action latency is not measurable offline; deferred to live evaluation
- eval_all was used in earlier descriptive analyses (Stage 5, E.6) but never for selection
- unfiltered has only ~25 resolvable histories in Stage 5; it has low power
- Windows process_time resolution is 15.6 ms; tick CPU time is reported only in aggregate

## Hashes

| File | SHA-256 |
|---|---|
| mode3_ctrldn_v1 | `1b18e924ee7eeac3…` |
| mode3_motion_relay_v1 | `903ca8f300338f80…` |
| mode3_realtime_sub | `a75a1ab01de042a7…` |
| mode3_relaydn_v1 | `a311ff10febc61d9…` |
| dataset | `1d7657534c9e3365…` |
| e7_stageA.py | `6e2dca24584b1a04…` |
| e7_preregister.py | `75a13ebf46fed858…` |
| e7_gradcheck.py | `d3ac127c89031ec1…` |
| e5_stage5_experiment.py | `db9fafc8dbfcd5e0…` |
| malecns_v2_arch.py | `6256292d4e42666b…` |
| malecns_batch_learn.py | `d02dcf7e110f9860…` |
| e6_motion_transmission.py | `74c424b18972e904…` |
| e6_transmission_dynamics.py | `d2601a1168aef1ee…` |
| e6_variant_transmission.py | `2571924955cf41ef…` |
| e6_relaydn_transmission.py | `cc057f6e3ed93c5a…` |
| predictive_belief_interface.py | `f76ad9bea3debd1e…` |

## Commands

```
python -B VIGIL_NEURO_FINAL/e7_gradcheck.py
python -B VIGIL_NEURO_FINAL/e7_preregister.py
python -B VIGIL_NEURO_FINAL/e7_stageA.py --workers 12
python -B VIGIL_NEURO_FINAL/e7_analyze.py
```
(runtime `.tools/rover-env-20261209`, `Library/bin` on PATH, OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1)
