# VIGIL-ROVER X development roadmap

**Status on 30 November 2026.** Development has reached P7.0. The simulator, fly-inspired circuits, GPU training pipeline and controller evaluation are working. The open milestone is autonomous navigation through a two-barrier chicane. On 16 held-out layouts the rover reached **0 goals**, recorded **0 body contacts**, and stalled permanently on **13 layouts**. Simulator replay found a local bypass on each layout. [Project record](VIGIL_NEURO_FINAL/PROJECT_RECORD.md) · [Bypass evidence](runs/p700-threat-loop/bypass_check.json)

## Development checklist

A checked experiment has a recorded implementation or result. Its measured outcome appears alongside the check. Open boxes identify work that still needs evidence.

### Foundation and biological benchmarks · G01–G10

- [ ] **G01 — Historical baseline.** The archive was audited. Reproducing the original 2D baseline depends on recovering its missing source revision.
- [x] **G02 — Connectome processing.** Audited FAFB v783 synapse tables, edge thresholds and sign coverage. Extracted a 316-neuron escape graph and a 151-neuron compass graph. [Graph artifacts](runs/connectome/)
- [x] **G03 — Rover physics and tactile sensing.** Implemented the PyBullet rover, braking, independent feelers and camera-outage recovery. Tested chassis contact separately from feeler contact. [Simulator](VIGIL_NEURO_FINAL/rover_sim.py)
- [x] **G04 — Looming vision.** Tested approach, recession, yaw and near misses. Reproduced the Octave reference response within a maximum difference of 7.11 × 10⁻¹⁵. [Parity result](runs/original-octave-v2/parity.json)
- [x] **G05 — Directional memory.** Tested blackout drift, conflicting visual cues and heading reacquisition against comparison models. [Compass benchmark](runs/compass-benchmark/)
- [x] **G06 — Blind spots and labels.** Implemented visibility memory and exact branch rollback so candidate actions begin from the same simulator and camera state. [Branch pilot](runs/branch-pilot/)
- [x] **G07 — First GPU training.** Trained biological, rewired, GRU and Neuro-COVER-L models on 840 samples split by world. [Kaggle training code](VIGIL_NEURO_FINAL/kaggle-training/)
- [x] **G08 — Closed-loop integration.** Compared recovery policies on matched scenarios and counted body collisions independently of tactile events. [Closed-loop evaluation](runs/closed-loop-eval/)
- [x] **G09 — Scientific validation.** Ran paired comparisons and ablations and documented BANC v888 mapping coverage. Cross-connectome transfer remains unverified. [Validation evidence](runs/scientific-validation/)
- [x] **G10 — Research Studio.** Packaged replayable telemetry, frames and decisions. [Saved Studio](runs/research-studio/index.html)

### Simulation realism and hardware · R01–R07

- [x] **R01 — Environment.** Added terrain, friction variation, motor lag, lighting changes and moving obstacles. [Environment](VIGIL_NEURO_FINAL/real_world_env.py)
- [x] **R02 — Sensors.** Added camera distortion and rolling shutter, IMU noise, encoder slip and whisker debounce. [Sensor model](VIGIL_NEURO_FINAL/real_sensor_model.py)
- [x] **R03 — Hardware interface.** Implemented the simulation interface and defined ROS and serial adapters for future hardware work. [Interfaces](VIGIL_NEURO_FINAL/hardware_interface.py)
- [x] **R04 — Controller wiring.** Loaded the portable M4 and M8 weights into the closed-loop policy. [Benchmark code](VIGIL_NEURO_FINAL/closed_loop_benchmark.py)
- [x] **R05 — Scenario expansion.** Added pedestrian, forklift, pothole, glass wall, ramp and night scenarios. [Scenario results](runs/closed-loop-r05/)
- [x] **R06 — Retraining.** Trained on 1,740 combined samples using Kaggle T4. The controller recorded zero collisions on the reported R05 comparison but travelled 31.2% less far than with recovery disabled. This result prompted the reconstruction audit. [Training artifacts](runs/kaggle-training-r06/)
- [ ] **R07 — Physical transfer.** Match the simulated chassis to a physical rover, calibrate the camera and motors, activate a hardware adapter and verify the physical response. This is a separate hardware milestone. [Acceptance criteria](VIGIL_NEURO_FINAL/Implementation_Acceptance_Gates.csv)

### Reconstruction and pilots · P0–P6.8

- [x] **P0–P2 — Freeze, parity check and failure audit.** Traced the prediction-to-control gap to blackout labels, color-dependent vision, missing motion telemetry, camera calibration, compass dynamics and ambiguous success scoring. [Audit summary](VIGIL_NEURO_FINAL/PROJECT_RECORD.md)
- [x] **P3 — Perception repair.** Calibrated focal length, exposed IMU and encoder observations, and implemented T4/T5 motion vision with compensation for the rover’s own movement. [Vision module](VIGIL_NEURO_FINAL/t4_t5_vision.py)
- [x] **P4 — Belief and recovery labels.** Built 15-sector spatial memory and measured whether each maneuver reduced or worsened uncertainty compared with braking. [Spatial belief](VIGIL_NEURO_FINAL/spatial_belief_v2.py) · [Branch rollout](VIGIL_NEURO_FINAL/branch_rollout.py)
- [x] **P5 — Safety arbitration and causal ablation.** Compared seven controller variants over 336 episodes. Visual fusion improved progress but introduced collisions. The full safety controller avoided collisions yet reached zero G08 goals. [Ablation report](runs/p5-causal-ablation/ablation_report.json)
- [x] **P6.1–P6.8 — Multi-horizon pilot.** Corrected the belief field of view. Implemented camera-based ground range and adaptive braking (P6.3–4), collected 285 branches from 19 worlds (P6.5–6), trained compact comparison models (P6.7), and ran the matched closed-loop pilot (P6.8). Permanent stalls fell to zero on its G08 and R05 panels, but collisions remained in 4/24 and 2/24 episodes respectively. [Pilot evaluation](runs/p6-pilot-closed-loop/)

### Safety, uncertainty and recovery · P6.9

- [x] **P6.9.1 — Audit.** Reconciled P5/P6 baselines, corrected per-suite confidence intervals and found that the earlier data had only one protected positive among 165 training examples.
- [x] **P6.9.2 — Heading uncertainty.** Implemented circular heading fusion that reduces confidence when visual and motion cues disagree.
- [x] **P6.9.3 — Ground clearance and exploration.** Required contiguous visible ground, invalidated stale range estimates and bounded exploratory movement.
- [x] **P6.9.4 — Dataset repair.** Built the 110-world targeted dataset, held out world families and masked the spurious clock feature.
- [x] **P6.9.5 — Kaggle diagnostics.** Tested saturation and interference between risk and utility predictions across three seeds. Separated their readouts.
- [x] **P6.9.6 — Offline comparisons.** Compared prediction horizons and training variants. The modular model reduced recovery-utility mean absolute error from 0.1047 to 0.0564.
- [x] **P6.9.7 — Matched closed loop.** The full biological model reached 12/24 R05 goals with zero collisions versus 8/24 for the comparison without recovery inference. Held-out goal completion remained zero in this evaluation. [Gate report and suite results](VIGIL_NEURO_FINAL/p69_gate_report.md)
- [x] **P6.9.8 — Frozen-policy replay and feasibility trials.** Replayed sustained braking and the chicane collision. Checked offset posts, substep contact labels, turning clearance, approach and stopping distance. [Replay artifacts](runs/p698-replay/) · [Development checks](runs/p698-development/)
- [x] **P6.9.9 — Utility pilot and forklift recovery.** Trained the Kaggle utility pilot, tested the footprint checker and refreshed visual memory. Recovered two lost forklift goals. The original panel finished at eight goals, zero contacts and eight permanent stalls across 18 episodes. [Weights and training log](runs/p699-pilot/gpu/)
- [x] **Interactive diagnosis.** Reproduced the seed 75004 contact and a contact-free first-barrier bypass from earlier states. [Interactive replay](runs/research-studio/chicane-75004.html)

### Current controller and GPU checkpoint · P7.0

- [x] **Controller trial.** Reproduced the repeated threat-triggered turns, swept the limit and selected six consecutive turns before returning to action scoring. [Trial code](VIGIL_NEURO_FINAL/p700_threat_loop_trial.py)
- [x] **Training data.** Generated closed-loop labels from 48 training worlds and 12 validation worlds. Chicane and blind-alcove families were excluded from this training. [Label manifest](runs/p700-threat-loop/labels/manifest.json)
- [x] **Kaggle GPU retraining.** Fine-tuned the utility parameters with the risk heads frozen. Closed-loop progress prediction improved for all three seeds, while error increased on earlier branch data. [Trainer](VIGIL_NEURO_FINAL/kaggle-p700-utility/train_p700.py) · [Weights](runs/p700-threat-loop/gpu/p700_weights.npz) · [Training log](runs/p700-threat-loop/gpu/training.json)
- [x] **Panel evaluation.** Original panel: 8/18 goals, zero contacts, six permanent stalls. Fresh forklift: 4/4 goals. Fresh chicane: 0/4 goals. Held-out chicane: 0/16 goals, zero contacts and 13 permanent stalls. The original-panel stall target of at most four and fresh-chicane target of at least three goals remain unmet. [Paired evaluation](runs/p700-threat-loop/report.json)
- [x] **Bypass diagnostic.** Counted 1,024 brake commands in 1,280 ticks. Replay found a first-barrier bypass with a contact-free follow-up at all 160 sampled states. Feasibility over the time left in the actual episode is the next measurement. [Per-layout ledger](runs/p700-threat-loop/bypass_check.json)
- [x] **Reproducibility and handoff.** Saved the Kaggle pipeline, weights, logs, evaluation outputs, research plan and source guides. The project record documents a historical 118/118 regression pass. [Pipeline](run_p700_pipeline.ps1) · [Results index](runs/README.md) · [Design specification](docs/design/NEURO_RESEARCH_PLAN.md) · [Development history, methods and tools](VIGIL_NEURO_FINAL/PROJECT_RECORD.md)

## Remaining work · navigation failure analysis, Tasks 1–10

- [ ] **1. Audit experimental validity and decisions.** Two questions are resolved: `first_move_matches` checks any usable branch, and the eight sampled startup decisions preceded learned scoring. Preserve the four-second baseline and evaluate longer episodes separately. Record every candidate’s duration, feasibility rejection, predictions and utility at sampled brake decisions. Only 3/160 displayed best branches fit the remaining budget including follow-up and braking. Measure both barrier clearances alongside the historical goal threshold. [Diagnostic code](VIGIL_NEURO_FINAL/p700_bypass_check.py) · [Audit findings](VIGIL_NEURO_FINAL/PROJECT_RECORD.md)
- [ ] **2. Test what the rover can observe.** Use mirrored, resized, repositioned and visually ambiguous barriers to measure when camera and heading history reveal a usable opening. Reserve simulator geometry for evaluation.
- [ ] **3. Compare spatial representations.** Compare the existing angular belief with a small sensor-derived occupancy map using the same observations and heading memory. Preserve free, occupied and unknown space, observation age and uncertainty.
- [ ] **4. Build a navigation reference.** Test a sensor-only motion-lattice planner using feasible turns and translations, swept-body clearance and room to brake. Execute a short movement, observe and replan.
- [ ] **5. Test the frozen biological predictions.** Compare the same planner with and without learned risk, progress and information-recovery scores. Test the value of the state reached after a maneuver once its prediction is validated. Retain independent tactile and braking protection.
- [ ] **6. Test maneuver persistence.** Let a detour continue across ticks while fresh observations support it. Test interruptions for an obstacle, tactile contact or an invalidated path, and verify that the rover can reacquire the goal direction.
- [ ] **7. Run matched comparisons.** Compare the current controller, sensor-only planner, biological scoring, terminal-state scoring and bounded active observation on identical layouts and time budgets. Record both barrier clearances, goals, contacts, stalls, braking, information recovery and latency, including unsuccessful runs.
- [ ] **8. Make the training decision.** Keep the checkpoint frozen for initial comparisons. If learned scoring rejects useful maneuvers, collect targeted examples and fine-tune the affected heads using Kaggle CLI on GPU. If the sensor-only planner also fails, investigate sensing and action feasibility first. Bulk training remains on hold. [Current weights and log](runs/p700-threat-loop/gpu/)
- [ ] **9. Deliver a live autonomous Studio run.** Show the rover traversing a full chicane using onboard observations. Display actual frames, heading, belief, candidate paths, selected actions and replanning decisions. Label evaluator-only replay separately.
- [ ] **10. Evaluate the development gate, then generalization.** Proposed development targets are at least 12/16 collision-free goals, at most two permanent stalls and zero body contacts. Check both barrier clearances and preserve original-panel and forklift performance. Measure missed 50 ms deadlines independently of rendering. Freeze the candidate before testing genuinely new geometries.

**Parallel research.** The proposed male CNS anatomical investigation is a separate research track. Its contribution to rover navigation remains untested.
