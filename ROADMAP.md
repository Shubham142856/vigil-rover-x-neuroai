# VIGIL-ROVER X development roadmap

**Status on 30 November 2026.** Development has completed **P7.10 (Sensor-Only 2D Occupancy + Persistent Motion Lattice + Task 1–10 Investigation)**. The frozen `lattice_sensor_only` candidate clears **16/16** held-out chicane goals (**16/16** B1, **15/16** B2, **0** body contacts, **0** stalls, **0.0** mean brake ticks, uncontended holdout p95 **36.8 ms**) at the 4.0 s (`80`-tick) baseline versus **0/16** goals (**64.0** mean brake ticks, **13** stalls) on P7.0. Matched `p710_weights.npz` Kaggle-GPU trajectory-calibrated biological retraining lifted `lattice_bio_raw_veto` from **3/16 → 16/16** and `lattice_bio_terminal` from **7/16 → 16/16** on held-out chicanes using strictly non-chicane training worlds. [Project record](VIGIL_NEURO_FINAL/PROJECT_RECORD.md) · [Autonomous Studio](runs/research-studio/chicane-autonomous.html) · [P7.10 matched evaluation](runs/p710-nav/matched_eval_final_80t.json)

## Active software research program · 1 December 2026

The primary question is whether a safe observation maneuver can reduce decision-relevant uncertainty compared with braking, and whether Drosophila-inspired memory improves that decision under the same sensor and compute budgets. All trials use simulation. P7.10 is the fixed operational comparison.

| Phase | Deliverable | Evidence required to advance |
| --- | --- | --- |
| P7.11 · In progress | Predict dynamic occupancy from sensor history and enforce emergency braking | Paired replays on the four known contacts, braking-tail tests, preserved static-panel clearance, measured 20 Hz deadlines |
| P7.12 · Planned | Interventional dataset and episode-level split | Disjoint episode IDs before action expansion, identical starting states for paired branches, actual simulator contact and observation outcomes |
| P7.13 · Planned | Causal recoverability intelligence | Compare safe action-conditioned uncertainty reduction against braking and an entropy-based policy under recoverable, persistent and hazardous uncertainty |
| P7.14 · Planned | Reliability-gated biological memory | Compare heading and spatial memory with matched Bayesian and recurrent baselines under cue conflicts and sensory faults |
| P7.15 · Planned | Compositional generalization | Hold out geometry, motion, combined faults and simulated-agent configurations; report each shift separately |
| P8 · Planned | VIGIL-Bench and Research Studio | Deterministic manifests, paired ablations, live sensor and belief traces, reproducible replay |
| P9 · Planned | Scientific validation | Report effect sizes, intervals, resource use and negative findings against conventional baselines |

Use local CPU runs for operational timing. Supervised training uses Kaggle GPU after dataset integrity checks. The proposed 2,000-episode benchmark size is provisional pending event-rate and power estimates.

**First P7.11 result.** A mandatory-brake supervisor passed its queue-interruption regression but never triggered across the four known contact replays. All four episodes still had contacts. Next, evaluate sensor-derived approach velocity and warning lead time on these same trajectories. [Paired traces](runs/p711-safety/contact_replay.json)

**P7.11 motion-confirmed warning.** Requiring current tracking evidence before acting on the retinal crossing warning produced zero contacts on the four previously failing development seeds. Three of four runs reached the historical goal. The candidate reproduced the exact P7.10 action sequence on all 16 static layouts (16 goals, 15 second-barrier clearances, zero contacts). Four targeted safety tests passed. Independent timing and generalization are separate gates. [Dynamic results](runs/p711-safety/MotionConfirmedPlanner-contacts.json) · [Static results](runs/p711-safety/MotionConfirmedPlanner-static.json)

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
**R07 — Retired from active scope.** The historical gate concerned physical transfer. All current development and validation use simulated agents.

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

## Navigation failure analysis & P7.10 solution · Tasks 1–10

- [x] **1. Audit experimental validity and decisions.** Confirmed `first_move_matches` checks any matching initial branch, **3/160** displayed best branches fit remaining `80 - step` budget with extra+tail (**20/160** tail-only), and P7.0 executed **1,024/1,280** brake ticks with **0/16** B1/B2 clearances at 80t and still **0/16** (**102.62** mean brakes) at 120t (`6.0 s`). [Audit script](VIGIL_NEURO_FINAL/p710_audit_observability.py) · [Task 1 audit](runs/p710-nav/task1_audit.json)
- [x] **2. Test what the rover can observe.** Measured red and dark-gray mirrored/shifted/wider chicane observability strictly from onboard pixels and odometry: B1 front-edge median range error **-0.0048 to -0.0081 m**, 10–12 B2 hits after 5-tick active scan, zero oracle leakage. [Observability results](runs/p710-nav/task2_observability.json)
- [x] **3. Compare spatial representations.** Implemented 2D metric `SensorLocalOccupancyMap` (`80×64` at `0.03 m`) tracking free/occupied/unknown, observation age (`8.0 s` stationary obstacle retention), entropy, and tactile injection; compared against 1D angular `FactorizedSpatialBelief` (which collapsed forklift `75000` into `8/9` blocked sectors and lost `glass_wall_74013`). [Occupancy map](VIGIL_NEURO_FINAL/sensor_occupancy_map.py) · [Representation comparison](runs/p710-nav/task3_representation_comparison.json)
- [x] **4. Build a navigation reference.** Built vectorized `MotionLatticePlanner` over `SensorLocalOccupancyMap` with `5×7` odd-symmetric swept footprint (`y=0` coverage), braking tails, and parallax-gated heading fusion. [Planner](VIGIL_NEURO_FINAL/motion_lattice_planner.py)
- [x] **5. Test the frozen biological predictions.** Measured matched contrast with P7.0 frozen weights: hard `bio_raw_veto` (`r > 0.55`) collapsed holdout from **16/16** to **2/16** (`b1=3, b2=0`), soft `bio_terminal` partially recovered to **7/16** (`b1=8, b2=2`), proving frozen myopic risk/utility distorted bypasses. [Frozen comparison](runs/p710-nav/matched_eval_all_80t.json)
- [x] **6. Test maneuver persistence.** Verified `67–76/80` persisted ticks (`1–2` action switches on held-out chicanes vs `10–13` replans), dynamic-looming and occupied-path invalidation interrupts, bilateral tactile stop, and goal-heading alignment. [Persistence check](runs/p710-nav/task6_persistence_check.json)
- [x] **7. Run matched comparisons.** Evaluated all 5 controller modes at `80t` (`4.0 s`) and `120t` (`6.0 s`) with uncontended `--workers 1` measuring `goal`, `b1`, `b2`, `body_collisions`, `permanent_stalls`, `mean_brake_ticks`, `info_recovery`, and separated compute deadlines (`ctrl_p95_ms_max`, `missed_50ms_deadlines`). [Matched evaluator](VIGIL_NEURO_FINAL/p710_matched_eval.py) · [80t final](runs/p710-nav/matched_eval_final_80t.json) · [120t final](runs/p710-nav/matched_eval_final_120t.json)
- [x] **8. Make the training decision.** Collected **7,570** multi-step trajectory-calibrated labels strictly from 60 **non-chicane** episodes (zero chicane/holdout leakage) and fine-tuned `Full_Bio_Modular` (3 seeds) on Kaggle T4 GPU (`p710_weights.npz`). Holdout chicane recovery jumped **2/16 → 16/16** (`bio_raw_veto`) and **7/16 → 16/16** (`bio_terminal`) at `80t`, while `lattice_sensor_only` remained faster (`hold16 p95 = 20.4–28.1 ms` vs `35.6–64.5 ms`) and safer across `120t` dynamic forklift runs (`col=1` vs `col=3`), so `lattice_sensor_only` is frozen operationally. [Dataset script](VIGIL_NEURO_FINAL/p710_collect_bio_dataset.py) · [Kaggle GPU trainer](VIGIL_NEURO_FINAL/kaggle-p710-lattice/train_p710.py) · [GPU eval](runs/p710-nav/matched_eval_gpu_retrained_80t.json)
- [x] **9. Deliver a live autonomous Studio run.** Built interactive autonomous Research Studio showcasing held-out chicanes `#3`/`#0`, unseen dark-gray chicane, `forklift_75000`, camera frames, 2D occupancy grid, candidate `J` scores, replan reasons, and separated evaluator toggle. [Autonomous Studio](runs/research-studio/chicane-autonomous.html) · [Generator](VIGIL_NEURO_FINAL/p710_studio.py)
- [x] **10. Evaluate the development gate, then generalization.** Frozen `lattice_sensor_only` beat all development targets (`80t`: **16/16** holdout, `b1=16, b2=15`, `0` col, `0` stalls, `p95=22.9 ms` (`miss=1/1280`); `orig18`: **16/18** `col=0`; `fork4`: **4/4**; `chic4`: **4/4**). On unseen OOD geometries: **5/6** chicanes (`col=0`, including gray double and red/gray triple-stagger chicanes; `p95=25.6 ms`; `1` stall on `tight_offset_chicane`), and `blocked_outage` `2/2` abstentions (`8/14` safety goals; `2/2` head-on moving `corridor_pedestrian` flank contacts noted as open dynamic-prediction boundary). [Generalization suite](VIGIL_NEURO_FINAL/p710_generalization_eval.py) · [Base OOD results](runs/p710-nav/task10_generalization_base.json) · [GPU OOD results](runs/p710-nav/task10_generalization_gpu.json)

**Parallel research.** The proposed male CNS anatomical investigation is a separate research track. Its contribution to rover navigation remains untested.

## Review follow-up · 1 December 2026

Use the P7.10 sensor-only lattice as the comparison controller for the next experiments. At 80 ticks it reached 16/16 historical goals and physically cleared barrier two on 15/16 layouts. At 120 ticks it cleared both barriers on all 16. The longer run also exposed forklift collisions, and the separate safety suite recorded two pedestrian contacts. [Four-second panel](runs/p710-nav/matched_eval_final_80t.json) · [Six-second panel](runs/p710-nav/matched_eval_final_120t.json) · [Generalization suite](runs/p710-nav/task10_generalization_base.json)

- [ ] **Protect emergency stops.** An emergency clearance signal currently requests replanning. Add a regression that measures stopping through the braking tail when the signal fires, including queued turns and short forward candidates. Replay the two pedestrian cases and the longer forklift episodes to identify the cause of each contact.
- [ ] **Repair neural validation.** Split by episode before expanding actions and overlapping histories. Store episode identifiers and verify disjoint groups. Of the 757 current test rows, 753 have a byte-identical observation history in training. Label planner-derived targets explicitly and evaluate actual simulated protected-action contacts separately before interpreting neural risk accuracy.
- [ ] **Strengthen the timing regression.** Advance the test clock by 50 ms and feed the selected command back into the next map update. Keep cold replans and full-controller deadline misses as separate measurements.
- [ ] **Recheck navigation after changes.** Preserve the four- and six-second results separately, record clearance of the last barrier, investigate the remaining tight-offset stall, and rerun the dynamic safety panel before promoting a controller change.
