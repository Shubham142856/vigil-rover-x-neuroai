# Phase E.2 paired observation audit

The historical claim of causally verified decision flips is withdrawn. See [the raw-row correction](PHASE_E1_CORRECTION.md). This experiment distinguishes gate pixels, physical crossing, replanning, action changes and simulator outcomes.

## Results

Each denominator counts world variants. Opposite variants share a nuisance seed. Each action change is measured against the same variant and controller with unmodified observations.

| Controller | Intervention | Goals / episodes | Contact episodes | Exposed to gate pixels | Actions changed |
|---|---|---:|---:|---:|---:|
| engineered | actual | 6/6 | 0 | 6 | 0 |
| engineered | repeat | 6/6 | 0 | 6 | 0 |
| engineered | withheld | 6/6 | 0 | 6 | 1 |
| engineered | sham | 6/6 | 0 | 6 | 1 |
| engineered | delayed | 4/6 | 0 | 6 | 3 |
| engineered | sustained_withheld | 3/6 | 0 | 0 | 3 |
| engineered | sustained_sham | 3/6 | 0 | 6 | 5 |
| generic | actual | 3/6 | 0 | 6 | 0 |
| generic | repeat | 3/6 | 0 | 6 | 0 |
| generic | withheld | 3/6 | 0 | 6 | 0 |
| generic | sham | 3/6 | 0 | 6 | 0 |
| generic | delayed | 3/6 | 0 | 6 | 3 |
| generic | sustained_withheld | 3/6 | 1 | 0 | 4 |
| generic | sustained_sham | 3/6 | 0 | 6 | 5 |
| learned | actual | 5/6 | 0 | 6 | 0 |
| learned | repeat | 5/6 | 0 | 6 | 0 |
| learned | withheld | 4/6 | 0 | 6 | 1 |
| learned | sham | 5/6 | 0 | 6 | 1 |
| learned | delayed | 4/6 | 0 | 6 | 3 |
| learned | sustained_withheld | 3/6 | 0 | 0 | 3 |
| learned | sustained_sham | 3/6 | 0 | 6 | 5 |
| protected | actual | 5/6 | 0 | 6 | 0 |
| sensing_disabled | actual | 0/6 | 0 | 0 | 0 |
| fixed | actual | 3/6 | 0 | 6 | 0 |
| conventional | actual | 6/6 | 0 | 6 | 0 |
| random_projection | actual | 5/6 | 0 | 6 | 0 |
| naive | actual | 0/6 | 0 | 0 | 0 |
| no_neural | actual | 6/6 | 0 | 6 | 0 |
| matched_ig | actual | 0/6 | 0 | 3 | 0 |
| random_encoder | actual | 0/6 | 0 | 3 | 0 |
| passive_geometry | actual | 0/6 | 0 | 3 | 0 |

## Interpretation

- engineered: actual and sham reached the goal while the single-frame targeted intervention failed in 0/6 restored comparisons. The reverse pattern occurred in 0/6.
- generic: actual and sham reached the goal while the single-frame targeted intervention failed in 0/6 restored comparisons. The reverse pattern occurred in 0/6.
- learned: actual and sham reached the goal while the single-frame targeted intervention failed in 1/6 restored comparisons. The reverse pattern occurred in 0/6.

The passive_geometry arm retains the engineered gates, motion library, cross-aisle reward and learned maneuver scorer with the recovery score withheld. The matched_ig arm changes only its information score. The sample supports case-specific intervention effects. A change after withholding alone does not isolate gate information when sham editing also changes behavior. The no-neural arm removes learned maneuver scoring from decisions; the baseline retains fly-inspired sensor processing. The generic arm removes the named cross-aisle reward, absolute-position gate and normal-progress trigger. Its contrast estimates their combined contribution. Authored motion primitives, physical checks and remaining controller thresholds still apply. The random projection baseline uses existing embeddings, and the separately scrambled encoder retains the trained downstream readouts. Neither tests biological topology superiority.

## Measurement and controls

All branches start immediately before the first delivery whose RGB differs from a matched no-gate render on gate-segmentation pixels. The segmentation mask and neutral renderer are evaluator-only. A visible pixel is an opportunity for observation, not proof that the controller interpreted it. Whole sensor histories are checked until the first such exposure in either variant. The recorded capture and delivery times remain intact. A delayed-content arm reuses the previous image with current delivery metadata. Sham applies the masked color deltas at a disjoint horizontal offset; clipping and background semantics can change its perceptual strength. Sustained interventions modify subsequent visible captures as well. Rank lists exist on replan ticks; queue continuation is recorded without inventing a new ranking.

Snapshot replay restores the PyBullet client, camera scheduler, sensor memory, estimator, neural history, candidate caches, planner queue and RNG. The repeat arm is compared tick by tick, including observations, occupancy, action and physical pose. Diagnostic runs use an unbounded planning-time budget to separate intervention effects from scheduler jitter. This experiment supplies no new operational timing claim. Paired geometries cover a narrow mirrored gate family. A sensing-disabled comparison tests whether the expanded behavior reaches exposing viewpoints; incidental exposure and successful detouring are possible. These controls do not establish that a learned policy deliberately values information or that it transfers to hardware.

## Replay

From D:\rover, run these commands in PowerShell.

~~~powershell
.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e2.py --pairs 3 --workers 6 --modes engineered generic learned protected sensing_disabled fixed conventional random_projection naive no_neural
.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e2.py --pairs 3 --workers 4 --modes matched_ig random_encoder --out runs\p712-phase-e2\extra-controls
.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e2.py --pairs 3 --workers 4 --modes passive_geometry --out runs\p712-phase-e2\passive-control
.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e1_report.py
.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_phase_e2_report.py
~~~

The manifest fixes nuisance seeds and gate geometry. Raw gzip files contain delivered observation hashes, visual features, map changes, candidate scores and controller reasons. The NPZ recordings contain the delivered RGB arrays. [Camera replay](paired-camera-replay.gif) and [decision ledger](decision_ledger.json).
