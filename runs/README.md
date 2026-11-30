# Experiment results

For the current navigation decision, start with the [P7.0 paired evaluation](p700-threat-loop/report.json). It compares controller variants on the same panels. The [bypass diagnostic](p700-threat-loop/bypass_check.json) records the separate simulator search for feasible maneuvers.

## Follow a P7.0 training run

| Stage | Files |
| --- | --- |
| Generate and split closed-loop examples | [Label generator](../VIGIL_NEURO_FINAL/p700_closed_loop_labels.py) · [Split manifest and arrays](p700-threat-loop/labels/) |
| Prepare Kaggle inputs | [Upload bundle](p700-threat-loop/upload/) · [File hashes](p700-threat-loop/upload_hashes.json) |
| Train the utility head | [Kaggle kernel and metadata](../VIGIL_NEURO_FINAL/kaggle-p700-utility/) · [Training log](p700-threat-loop/gpu/training.json) |
| Load the resulting parameters | [P7.0 weights](p700-threat-loop/gpu/p700_weights.npz) |
| Compare held-out trajectories | [Reference controller](p700-threat-loop/holdout_limit6_ref.json) · [Retrained candidate](p700-threat-loop/holdout_limit6_gpu.json) |

## Earlier evidence

| Question | Evidence |
| --- | --- |
| Which fly circuit was extracted and how did it respond? | [Connectome](connectome/) · [Circuit responses](circuit-response/) |
| How did vision and heading estimation perform in isolation? | [Vision benchmark](vision-benchmark/) · [Compass benchmark](compass-benchmark/) |
| What changed when controller components were removed? | [P5 causal ablation](p5-causal-ablation/) |
| How did the pilot perform in closed loop? | [P6 pilot](p6-pilot-closed-loop/) · [P6.9 matched evaluation](p69-closed-loop/) |
| Which weights preceded the P7.0 experiment? | [P6.9.9 utility pilot weights and training log](p699-pilot/gpu/) |
| Where can I inspect behavior visually? | [Research Studio](research-studio/index.html) · [Chicane replay](research-studio/chicane-75004.html) |
