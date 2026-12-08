# E.7 looming test — interpretation

**Verdict under the frozen rules: HOLD.** P1 (looming use) passed, P3 (motion retained) passed, and integrity passed. P2 (looming use not inferior to Mode 3) failed. The criteria, written at 01:31:55 before training, were not changed. The Stage A verdict stays HOLD. Stage B is not authorised, and nothing is promoted.

## Findings

1. **Trained RelayDN does use looming when the task needs it.** Removing looming lowers held-out accuracy from 0.980 to 0.891: +0.089 [+0.043, +0.141]. Swapping looming between the two histories of a pair flips 26% of choices.
2. **RelayDN solves the looming task better than Mode 3.** Intact accuracy is 0.980 vs 0.918 (+0.061 [+0.027, +0.100]). RelayDN also keeps motion use on the Stage 5 task (+0.147), which Mode 3 lacks (+0.021, not significant).
3. **RelayDN relies on looming less than Mode 3: +0.089 vs +0.250.** This is why P2 failed. The cause is **redundancy**, not lost looming capability:
   - An approaching cart also produces edge-expansion motion in the EMD channels, so the looming task can be solved from motion as well.
   - RelayDN uses both channels: removing either alone costs little (looming −0.089, EMD −0.012), but removing both costs 0.24.
   - Mode 3 cannot use motion (EMD-swap flip rate 0.009), so it must rely on looming.
   - The RelayDN arm trained without looming solves the task just as well (0.975), using motion alone.
   - The MLP and the dense recurrent model ignore looming entirely (Δ = 0) and solve the task from motion.
4. **Looming gain at the readout, relative to Mode 3, is 0.64.** On this task it clears the 0.5 band, unlike Stage A's 0.47. At the decision level it is still 0.37, consistent with the shift toward motion.
5. **No relay specificity.** The matched control readout (C) relies on looming more than RelayDN does: Δ_A − Δ_C = −0.068.

## What this means

The Stage A concern was that training removes looming. That is only partly confirmed. When looming is useful, RelayDN keeps and uses it, and it performs better than Mode 3. However, its decisions lean on motion wherever motion and looming carry the same information. A frozen non-inferiority rule on looming dependence penalises that redundancy. Whether this is acceptable for safety is a design decision for you, not a re-analysis: a controller that can detect approach two ways is not necessarily less safe.

A cleaner next test would decouple the two signals: cases where looming and lateral motion disagree, or where looming is present but no edge motion is (such as a uniformly expanding, texture-less approach). That needs a new preregistration.

## Compute

- **Benchmark:** 280 candidate pairs simulated in 135 s on 12 workers.
- **Warmup replay:** 85 s.
- **Training:** 35 runs in 551 s on 12 CPU workers.
- **GPU:** not used. The training loop is CPU/NumPy only, and a GPU attempt failed on implicit host conversion. At this network size the GPU was also slower in the earlier benchmark.
