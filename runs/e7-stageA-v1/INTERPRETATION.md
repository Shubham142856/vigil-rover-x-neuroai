# E.7 Stage A — scientific interpretation

**Verdict under the frozen rules: HOLD.** The primary endpoint passed decisively. The looming gate L1, frozen before training, failed. No criterion was changed after results. Stage B (maneuver prediction) is **not** authorised, and nothing is promoted. P7.10 remains the operational baseline.

This file is interpretation. The mechanical results are in `REPORT.md` and `results.json`, both produced by `e7_analyze.py` from `PREREGISTRATION.json` (frozen 2026-12-09T00:53:48, before the first training run).

## 1. What was established

**Trained RelayDN depends on motion.** Mean-ablating the EMD channels at inference lowers eval_all from 0.997 to 0.741: **Δ = +0.256 [+0.179, +0.329]**, pair-cluster bootstrap over 34 pairs, sign-flip p = 0.0001. Every seed is above +0.20 (0.21, 0.24, 0.28, 0.32, 0.24).

Three causal tests agree:
- **Matched swap:** giving each history its partner's motion (same final frame, opposite correct action) flips 64% of choices, against 34% for a swap of non-motion channels. Goal rate falls to 0.356, so choices follow the swapped motion.
- **Retrained ablation:** arm E, trained without EMD, plateaus at 0.806. That is 0.191 [+0.121, +0.265] below A and close to Mode 3's 0.779.
- **Reproduction against Mode 3:** the historical Stage 5 result reproduces exactly (best epochs and goal counts identical for Mode 3 and MLP, seeds 71203–71205). Mode 3 still does not use motion: Δ = −0.021 [−0.073, +0.032]. The Stage 5 failure is therefore fixed: Δ_A − Δ_G = +0.277 [+0.168, +0.382].

## 2. What was not established

**Anatomical specificity: no.** The matched non-relay readout (C, +0.235), the plain relay Variant (F, +0.241) and the degree-preserving rewired graph (D, +0.309) all depend on motion as much as A. D depends on it slightly more: Δ_A − Δ_D = −0.053 [−0.100, −0.012]. The frozen rule for claiming specificity (A − C and A − D CIs above 0) is not met.

The causal factor separating motion-using from non-using networks is **graph expansion with the lobula-plate relays (Mode 3 → Variant)**. Readout placement is not that factor: A − F = +0.015 [−0.018, +0.050]. This contradicts the frozen-weight E.6 result, where all of the transmission gain came from readout placement. Once the input and readout adapters train, they recover motion from the expanded graph whichever 156 DNs are read out.

**Learning in the connectome is not what produces motion use.** With edge gains frozen (B), performance and motion dependence are the same as A (Δ_A − Δ_B = +0.003 [−0.012, +0.021]). The motion use is learned in the input weights (b_in), readout projection (w_z) and decoder, not in anatomical edge gains.

**No advantage over conventional models.** The 64-unit MLP (H) and the parameter-matched dense recurrent model (I) reach the same intact accuracy (~1.0). Both depend on motion more (Δ ≈ +0.37), and both are better calibrated (Brier skill 0.75–0.79 vs 0.65 for A). At this task scale the connectome constraint gives no accuracy or calibration benefit.

**No benefit on the unfiltered panel.** A reaches 0.475 on unfiltered histories. Its motion benefit there is +0.042 [−0.025, +0.117], and it waits unnecessarily on 62% of histories where going would succeed (Mode 3: 38%). The eval_all gain does not carry over to the harder, mostly unresolvable histories. Unfiltered has only ~25 resolvable histories, so this test has low power.

**Temporal order adds little.** Shuffling EMD across captures costs only +0.012 [−0.003, +0.029]. Each capture already carries six history slots, so the network can read motion history from any recent capture without integrating over time. Decision-gradient mass leans toward the newest history slot (0.28 of mass in slot 5) and toward early captures. The mass-weighted capture age is about 0.5–0.57 s for every relay arm.

## 3. Why the looming gate failed, and what it means

L1 required A's looming gain to stay at least half of trained Mode 3's:

| Level | Ratio (geometric mean) | Seed 71203 | Seed 71204 | Seed 71205 | Seed 71206 | Seed 71207 |
|---|---:|---:|---:|---:|---:|---:|
| Decision | 0.21 | 1.19 | 0.14 | 0.16 | 0.42 | 0.04 |
| Readout | 0.47 | 0.87 | 0.48 | 0.34 | 0.56 | 0.30 |

Behaviourally, looming carries little weight in either network on this task:
- Mean-ablating the looming inputs changes A's eval_all by 0.000 and Mode 3's by +0.018.
- Mode 3 shows a threat-specific risk response: risk drop 0.031 on threat histories vs 0.004 on non-threat ones.
- A does not: −0.014 vs −0.007, a slight increase in predicted risk when looming is removed.

Training on this go/wait task moves A's decision away from looming and toward motion. Because the task never requires looming, the training set gives no pressure to keep it. The seed spread is large: Mode 3 seed 71204's looming gain is unusually high, 0.226 vs 0.04–0.12 for its other seeds.

The failure is real and is reported as a HOLD, not explained away. Before any controller with this readout is near a collision-avoidance path, looming must be shown to be preserved on a task where looming matters.

## 4. Caveats carried forward

- **E.6 frozen-weight test:** the 7.05× transmission gain is a three-seed geometric mean. Seed 71204 failed individually (4.52× vs Mode 3, 1.47× vs Variant), and the looming ratio varied by seed (up to 2.26×). The fresh reproduction in `foundation_verification.json` is bit-identical.
- **Accessible vs used:** motion transmission showed motion was available at the readout. This experiment shows a trained network uses it on an archived counterfactual task. Neither is evidence of learned intelligence or closed-loop competence.
- **Rewired control:** the rewired graph does not preserve Dale's law per neuron.
- **Score saturation:** intact eval_all is saturated near 1.0 for all relay and dense arms. Differences show up only under intervention.
- **Ticks:** measured with 12 jobs sharing the CPU, so they are contention-inflated. End-to-end perception-to-action latency is not measurable offline.

## 5. What a next step could be (not authorised; proposals only)

1. A looming-relevant evaluation, such as approach-threat histories where wait is correct only because of looming, run under the same frozen protocol, to test whether the L1 loss matters behaviourally.
2. Explaining the gap between transmission (readout placement mattered) and training (only relay expansion mattered), for example by evaluating motion use with b_in and w_z frozen at init. This would be a separate preregistration.
3. Stage B only after a Stage A PASS. Under the current rules, that needs a new preregistered experiment, not a re-analysis of this one.
