# Crossing recovery in two PyBullet development scenes

## Findings

The frozen G4.1 Arm A made its first physical contact with the moving pedestrian at tick 61 and with the moving forklift at tick 108. Both actions were forward. Each moving body was already represented in the delivered RGB camera view at tick zero. An evaluator-only segmentation witness counted 1,106 and 2,448 visible pixels respectively. These counts establish visibility. The first instant at which conflict direction or safe entry time could be inferred from noisy camera history remains unknown.

The 24 matched-prefix interventions started 5, 15, 30 or 45 ticks before first contact and held brake for 10, 30 or 60 ticks. On release the original planner replanned. Each intervention reproduced all baseline actions before its start. Three of twelve pedestrian schedules and two of twelve forklift schedules avoided all contact. None completed the goal. All interventions used the original 200-tick budget, tolerance, noisy sensors and physical whisker override.

In a separate feasibility sweep, the simulator received brake for 0 to 80 ticks in steps of five followed by forward until the goal or timeout. Each of the 34 trials started at the original initial state. Baseline-action replays also matched final distance and contacts in both scenes. The pedestrian goal was reached contact-free after a 75-tick wait, at tick count 150. Forklift successes followed waits of 15, 25, 30, 70 or 80 ticks, with first goal attainment at tick counts 101, 95, 107, 173 and 186, respectively. There was no common successful wait on this grid. The simulator's tactile override operated during these scripts. Tick count includes the wait.

These are existential results for two particular simulated layouts and seeds. They rule out physical impossibility in those runs. They establish neither an optimal wait nor a camera-based rule that can choose one. No model was trained or promoted. The intervention grid used first-contact time offline and must stay out of deployed control. Using physical segmentation as a model input would invalidate the sensor-only experiment.

## Evidence

- Baseline and intervention metadata, final outcomes and full action sequences are in results.json. The per-tick compressed traces include proposed and executed commands, capture freshness, actual feature presence, motion channels, heading, protection state, pose, contact count and offline segmentation witness. Baseline frame stacks record every other tick and goal-trigger frames using the frozen evaluator convention.
- physical_feasibility/results.json contains the separate sweep and physical contact-partner classifications. Its compressed replays retain pose, actions, contacts and distance for each tick. Reading both levels of results distinguishes a safe failure from a collision-free goal.
- Each experiment directory has its own source patch, base commit and SHA256 manifest. The corrected_runner subdirectory holds the updated G4.1 source patch and a 200-tick baseline replay after the logging change. The source patch requires the original repository and project data/environment. It was application-checked against a private index initialized from HEAD.

## Reproduction from D:\rover

PowerShell commands:

    .\rover-python.ps1 VIGIL_NEURO_FINAL\e4_crossing_recovery.py --workers 4
    .\rover-python.ps1 VIGIL_NEURO_FINAL\e4_crossing_feasibility.py <new-recovery-run-directory>
    .\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_e4_g41*.py" -v

## Frozen T4/T5 sensory result

The stationary-camera assay rendered the same moving-body model on leftward, stationary and rightward trajectories ending in the same pose. It used the two crossing scenes and five additional sensor seeds per scene. The predefined score was the mean of the three residual horizontal sectors averaged over the last three frames. In all ten scene/seed triplets the final RGB frame was byte-identical across conditions, both moving directions had the expected sign, and the stationary response lay between them. Inspect motion_probe/pairs.json and motion_probe/trials.json. Reproduce with e4_crossing_motion_probe.py followed by a new output directory.

This result isolates a directional representation of recent visual history in a frozen, bio-inspired pathway. Trajectories were scripted for the sensory assay; the camera did not rotate. These ten triplets reuse two geometries. The assay neither trained a model nor tested direction inference during autonomous motion. Direction alone does not determine time to conflict or clearance.

## Biological experiment enabled by these results

Vary the crossing phase independently of layout and appearance. Use observed histories with approaching and departing obstacles. Label the outcomes of physically executed wait, advance and resume alternatives from the same state. Split by independent layout and trajectory family before training. Compare full directional-motion inputs with a matched ablation and a conventional motion estimate on the same planner. Count collision-free goals, needless stops and delay after safe clearance. Keep evaluator masks and future contact times exclusively in evaluation and label generation. This experiment is needed to determine whether directional visual processing can identify the safe opportunity demonstrated here.
