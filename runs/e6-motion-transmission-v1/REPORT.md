# E.6 Steps 1-2: Score Audit and Motion-Signal Transmission (frozen Stage 5 checkpoints)

**Run:** `runs/e6-motion-transmission-v1` · **Source:** `runs/e5-stage5-full-v1` · **Created:** 2026-12-08T18:17:35 · CPU replay, no training

## Step 1: score audit

### 1.1 How a decision is scored

- Every Stage 5 model score is an **archived counterfactual lookup**. The model replays a 9-capture warmup history (`o_seq`), scores two fixed candidates (`go_now` = forward immediately, `wait_then` = 45-tick brake then forward) using `c_pair`, and takes the argmax. The scored outcome is `outcomes['<A|B>_<go|wait>']['goal']` from the frozen benchmark: one PyBullet rollout per (history, action), recorded when the benchmark was built. No model ever drives the robot in Stage 5.
- `Planner_Only` is different: a **live closed-loop** `BioCrossingPlanner` rollout in PyBullet that picks an action each tick from the full action set. Its 19.1% is a different protocol and does not sit on the same scale as the model rows.
- The npz `goal_pair` table matches the benchmark JSON outcome records: eval_all `True`, unfiltered `True`.
- Unfiltered panel: only **4/24** pairs are decisive. In 8 of 48 histories both actions succeed and in 15 both fail, so only **25** histories can separate any two policies. This explains why every model lands near always-go there; the panel has almost no resolving power.

### 1.2 Re-derivation of archived decisions

Batched replay of all 5 arms × 3 seeds on eval_all and unfiltered: **all choices and goals match `arm_results` exactly**.

### 1.3 One matched pair, end to end (eval pair 67, `patrol_reversal_rail`)

Endpoint RGB identical: `True` (sha `addbddad5336848b…`). Go-correct history: **B**; wait-correct: **A**.

| History | Actor-0 y over captures (m) | Archived go | Archived wait | Model | J_go | J_wait | Chosen | Scored |
|---|---|---|---|---|---:|---:|---|---:|
| A | 0.120 → 0.333 | goal=False (collided, t=51) | goal=True (none, t=134) | `MaleCNS_V2_Full__s71203` | -2.675 | +1.193 | wait_then | 1 |
| A | 0.120 → 0.333 | goal=False (collided, t=51) | goal=True (none, t=134) | `MLP_V2_Matched__s71203` | -2.242 | +1.173 | wait_then | 1 |
| A | 0.120 → 0.333 | goal=False (collided, t=51) | goal=True (none, t=134) | `MaleCNS_V2_Rewired__s71203` | -2.382 | +1.389 | wait_then | 1 |
| B | 0.545 → 0.333 | goal=True (none, t=93) | goal=False (collided, t=100) | `MaleCNS_V2_Full__s71203` | +0.458 | -0.308 | go_now | 1 |
| B | 0.545 → 0.333 | goal=True (none, t=93) | goal=False (collided, t=100) | `MLP_V2_Matched__s71203` | +0.314 | -1.091 | go_now | 1 |
| B | 0.545 → 0.333 | goal=True (none, t=93) | goal=False (collided, t=100) | `MaleCNS_V2_Rewired__s71203` | +0.955 | -0.599 | go_now | 1 |

### 1.4 Independent evidence and recomputed intervals

eval_all: **204** scored decisions = 68 histories × 3 training seeds, from **34 pairs** (34 world seeds); pairs by family {'patrol_reversal_rail': 9, 'pedestrian_cart_corridor': 18, 'two_actor_scissors': 7}. The correct action is fixed by history label within each family: {'patrol_reversal_rail': ['B'], 'pedestrian_cart_corridor': ['A'], 'two_actor_scissors': ['A']}.

Intervals below: the reported iid bootstrap over 204 rows; a family-stratified bootstrap over pairs with seeds fixed; the same with seeds also resampled; and a pair-level sign-flip permutation p-value.

| Contrast | Mean diff | Per-seed | 95% CI iid (reported) | 95% CI pair-cluster | 95% CI pair+seed | Pairs better/worse/tied | Sign-flip p |
|---|---:|---|---|---|---|---|---:|
| eval_all: Full - MLP_V2_Matched | -0.221 | -0.21, -0.29, -0.16 | [-0.279, -0.162] | [-0.275, -0.167] | [-0.309, -0.132] | 1/21/12 | 0.0001 |
| eval_all: Full - MaleCNS_V2_FrozenGains | -0.005 | +0.00, -0.03, +0.01 | [-0.025, +0.010] | [-0.025, +0.010] | [-0.039, +0.020] | 1/2/31 | 1.0000 |
| eval_all: Full - MaleCNS_V2_Rewired | -0.226 | -0.21, -0.29, -0.18 | [-0.284, -0.167] | [-0.279, -0.176] | [-0.309, -0.142] | 0/21/13 | 0.0001 |
| eval_all: Full - MaleCNS_V2_T4T5_Ablated | -0.054 | -0.04, -0.06, -0.06 | [-0.093, -0.015] | [-0.103, -0.010] | [-0.108, +0.000] | 2/8/24 | 0.0587 |
| eval_all: Full - Always_Go | +0.275 | +0.29, +0.21, +0.32 | [+0.206, +0.343] | [+0.221, +0.324] | [+0.191, +0.358] | 23/0/11 | 0.0001 |
| eval_all: Full - Always_Wait | +0.275 | +0.29, +0.21, +0.32 | [+0.167, +0.378] | [+0.221, +0.324] | [+0.191, +0.358] | 23/0/11 | 0.0001 |
| unfiltered: Full - MLP_V2_Matched | -0.021 | -0.04, -0.08, +0.06 | [-0.083, +0.049] | [-0.111, +0.062] | [-0.132, +0.104] | 6/5/13 | 0.7813 |
| unfiltered: Full - MaleCNS_V2_FrozenGains | +0.007 | -0.02, +0.00, +0.04 | [-0.014, +0.035] | [+0.000, +0.021] | [-0.028, +0.056] | 1/0/23 | 1.0000 |
| unfiltered: Full - MaleCNS_V2_Rewired | +0.028 | +0.04, -0.02, +0.06 | [-0.035, +0.097] | [-0.056, +0.104] | [-0.062, +0.125] | 6/4/14 | 0.6683 |
| unfiltered: Full - MaleCNS_V2_T4T5_Ablated | -0.014 | -0.04, +0.00, +0.00 | [-0.056, +0.028] | [-0.049, +0.021] | [-0.069, +0.035] | 2/3/19 | 0.7547 |
| unfiltered: Full - Always_Go | -0.014 | -0.02, -0.06, +0.04 | [-0.090, +0.062] | [-0.111, +0.090] | [-0.132, +0.104] | 5/6/13 | 0.9061 |
| unfiltered: Full - Always_Wait | +0.174 | +0.17, +0.12, +0.23 | [+0.083, +0.264] | [+0.062, +0.278] | [+0.056, +0.299] | 11/1/12 | 0.0099 |

Family breakdown of the eval_all contrasts (mean diff):

- eval_all: Full - MLP_V2_Matched: `patrol_reversal_rail` +0.000, `pedestrian_cart_corridor` -0.352, `two_actor_scissors` -0.167
- eval_all: Full - MaleCNS_V2_FrozenGains: `patrol_reversal_rail` -0.018, `pedestrian_cart_corridor` +0.000, `two_actor_scissors` +0.000
- eval_all: Full - MaleCNS_V2_Rewired: `patrol_reversal_rail` -0.018, `pedestrian_cart_corridor` -0.352, `two_actor_scissors` -0.167
- eval_all: Full - MaleCNS_V2_T4T5_Ablated: `patrol_reversal_rail` -0.018, `pedestrian_cart_corridor` -0.046, `two_actor_scissors` -0.119
- eval_all: Full - Always_Go: `patrol_reversal_rail` +0.481, `pedestrian_cart_corridor` +0.148, `two_actor_scissors` +0.333
- eval_all: Full - Always_Wait: `patrol_reversal_rail` +0.481, `pedestrian_cart_corridor` +0.148, `two_actor_scissors` +0.333

### 1.5 What differs between the two histories of a pair (eval_all)

Mean |A−B| in units of the channel's std, and the number of pairs (of 34) that differ at the final capture:

| Channel group | Final frame mean abs z | Pairs differing at final frame | First frame mean abs z |
|---|---:|---:|---:|
| `static_looming` | 0.267 | 14 | 0.483 |
| `polar_memory` | 0.250 | 34 | 0.208 |
| `heading` | 0.000 | 0 | 0.000 |
| `emd_motion` | 1.480 | 34 | 0.000 |
| `slot_meta` | 0.000 | 0 | 0.000 |
| `tracker` | 0.646 | 34 | 0.811 |
| `tracker_signed_vel` | 0.923 | 34 | 1.219 |
| `c_pair` (candidate features, fed straight to the decoder) | — | 34 | — |

## Step 2: signal transmission

All perturbations are applied to frozen checkpoints on identical eval_all histories; the baseline is re-run afterwards and must match bit-for-bit.
**Transfer fraction** = (Δ_perturbed − Δ_own) / (Δ_partner − Δ_own) at the final step, where Δ = J_go − J_wait and *partner* is the other history of the same pair (identical endpoint RGB, opposite correct action). 0 means the swapped inputs carry none of the pair's decision gap; 1 means they carry all of it. Median over histories, then mean over 3 seeds.

| Perturbation (sustained, all 9 steps) | `MaleCNS_V2_Full` transfer / flips | `MaleCNS_V2_Rewired` transfer / flips | `MLP_V2_Matched` transfer / flips | `MaleCNS_V2_T4T5_Ablated` transfer / flips |
|---|---|---|---|---|
| Swap entire observation history `o_seq` (circuit path) | +0.98 / 37.0 | +1.00 / 67.7 | +1.00 / 67.7 | +0.98 / 43.7 |
| Swap candidate features `c_pair` only (decoder path) | +0.02 / 1.0 | +0.00 / 0.3 | +0.00 / 0.3 | +0.02 / 1.7 |
| Swap all motion channels (EMD + tracker) | +0.02 / 10.7 | +0.67 / 43.0 | +0.97 / 57.3 | +0.02 / 8.7 |
| Swap EMD (T4/T5) motion channels | +0.00 / 6.7 | +0.73 / 44.3 | +0.97 / 56.3 | +0.01 / 6.0 |
| Swap Kalman tracker channels | +0.02 / 4.3 | -0.00 / 1.3 | +0.01 / 0.7 | +0.02 / 4.0 |
| Swap non-motion channels (memory, heading, looming, slot meta) | +0.94 / 35.0 | +0.28 / 21.3 | +0.02 / 8.3 | +0.94 / 40.0 |
| Swap observation drive into T4/T5 nodes | +0.00 / 0.0 | +0.73 / 46.0 | — | +0.00 / 0.0 |
| Swap drive into LC4/LPLC2 nodes | +0.32 / 13.0 | +0.01 / 7.3 | — | +0.31 / 14.7 |
| Swap drive into the 272 heading/belief sensory nodes | +0.61 / 25.0 | +0.20 / 17.7 | — | +0.62 / 31.3 |

Zeroing perturbations (sustained), effect at the final step relative to the mean within-pair gap, and decision flips (of 68):

| Perturbation | `MaleCNS_V2_Full` effect / flips | `MaleCNS_V2_Rewired` effect / flips | `MLP_V2_Matched` effect / flips | `MaleCNS_V2_T4T5_Ablated` effect / flips |
|---|---|---|---|---|
| Zero T4/T5 drive | 0.005 / 0.0 | 0.297 / 14.7 | — | 0.000 / 0.0 |
| Zero LC4/LPLC2 drive (positive control) | 0.313 / 10.3 | 0.062 / 2.3 | — | 0.316 / 12.0 |
| Zero the 272 heading/belief sensory nodes | 0.331 / 11.3 | 0.188 / 5.3 | — | 0.346 / 13.7 |
| Input ablation used to train `T4T5_Ablated` | 0.086 / 3.0 | 0.269 / 12.3 | 0.423 / 23.3 | — |

### 2.1 Timing: single-step pulses

Final-step effect (relative to mean pair gap) of a perturbation applied at only one capture step k; mean over seeds.

| Arm | Pulse | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MaleCNS_V2_Full` | `swap_all_motion` | 0.017 | 0.018 | 0.034 | 0.043 | 0.048 | 0.044 | 0.040 | 0.029 | 0.000 |
| `MaleCNS_V2_Full` | `swap_T4T5_drive` | 0.000 | 0.000 | 0.002 | 0.002 | 0.002 | 0.002 | 0.001 | 0.000 | 0.000 |
| `MaleCNS_V2_Full` | `zero_T4T5` | 0.002 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 |
| `MaleCNS_V2_Full` | `zero_LC4_LPLC2` | 0.058 | 0.051 | 0.044 | 0.037 | 0.032 | 0.030 | 0.031 | 0.026 | 0.000 |
| `MaleCNS_V2_Rewired` | `swap_all_motion` | 0.002 | 0.003 | 0.011 | 0.025 | 0.054 | 0.099 | 0.133 | 0.127 | 0.000 |
| `MaleCNS_V2_Rewired` | `swap_T4T5_drive` | 0.000 | 0.001 | 0.011 | 0.031 | 0.065 | 0.109 | 0.144 | 0.127 | 0.000 |
| `MaleCNS_V2_Rewired` | `zero_T4T5` | 0.002 | 0.002 | 0.007 | 0.017 | 0.032 | 0.051 | 0.065 | 0.057 | 0.000 |
| `MaleCNS_V2_Rewired` | `zero_LC4_LPLC2` | 0.003 | 0.005 | 0.005 | 0.007 | 0.010 | 0.015 | 0.013 | 0.012 | 0.000 |
| `MLP_V2_Matched` | `swap_all_motion` | 0.001 | 0.001 | 0.004 | 0.010 | 0.019 | 0.033 | 0.059 | 0.141 | 0.315 |
| `MaleCNS_V2_T4T5_Ablated` | `swap_all_motion` | 0.022 | 0.020 | 0.035 | 0.036 | 0.037 | 0.036 | 0.030 | 0.025 | 0.000 |
| `MaleCNS_V2_T4T5_Ablated` | `swap_T4T5_drive` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `MaleCNS_V2_T4T5_Ablated` | `zero_T4T5` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `MaleCNS_V2_T4T5_Ablated` | `zero_LC4_LPLC2` | 0.055 | 0.050 | 0.044 | 0.038 | 0.033 | 0.029 | 0.029 | 0.022 | 0.000 |

Readout nodes reachable from each sensory group within h synaptic hops (cumulative, of 731). Readout nodes take no direct input, so a capture at step k reaches the final decision only through paths of at most 8−k hops.

| Graph | Source group | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 |
|---|---|---:|---:|---:|---:|---:|---:|
| intact | `t4t5_directional_motion` | 0 | 16 | 212 | 694 | 721 | 722 |
| intact | `lc4_lplc2_looming` | 39 | 348 | 709 | 722 | 722 | 722 |
| intact | `central_complex_heading` | 18 | 189 | 562 | 712 | 722 | 722 |
| rewired | `t4t5_directional_motion` | 128 | 666 | 720 | 722 | 722 | 722 |
| rewired | `lc4_lplc2_looming` | 662 | 722 | 722 | 722 | 722 | 722 |
| rewired | `central_complex_heading` | 684 | 722 | 722 | 722 | 722 | 722 |

### 2.2 Group audit: heading vs belief

Sensory-node counts per perturbation target (`mode3_realtime_sub`): {'T4T5': 160, 'LC4_LPLC2': 311, 'heading_belief_shared': 272, 'heading_only': 0, 'belief_only': 0}. `central_complex_heading` (272 nodes) is exactly the sensory part of `dynamic_predictive_belief` (472 = 272 + 200 non-sensory `recurrent_temporal_memory` nodes). Their Stage 5 lesions therefore removed the same input and produced identical results; they cannot be attributed separately with input-side perturbations.

Restoration check (max |ΔJ| after all perturbations): max over checkpoints = `0.00e+00`.
