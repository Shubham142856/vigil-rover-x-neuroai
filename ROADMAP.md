# VIGIL-ROVER X development roadmap

**Status on 30 November 2026.** Development has reached P7.0. The simulator, fly-inspired circuits, GPU training pipeline and controller evaluation are working. The open milestone is autonomous navigation through a two-barrier chicane. On 16 held-out layouts the rover reached **0 goals**, recorded **0 body contacts**, and stalled permanently on **13 layouts**. Simulator replay found a local bypass on each layout. [Project record](VIGIL_NEURO_FINAL/PROJECT_RECORD.md) · [Bypass evidence](runs/p700-threat-loop/bypass_check.json)

## Phase ledger

| Phase | Status | What was delivered or remains open |
| --- | --- | --- |
| G01 · Historical baseline | Unavailable | The original 2D source revision could not be recovered for comparison. |
| G02–G06 · Biological and simulation foundations | Complete | Audited the FAFB v783 wiring, built the PyBullet rover and feelers, checked looming and heading responses, and verified exact simulator rollback for comparing actions. |
| G07–G10 · First training and evaluation | Complete | Trained matched models on Kaggle GPU, ran closed-loop comparisons and scientific checks, and built the replay studio. |
| R01–R06 · More realistic simulation | Complete | Added sensor and motor imperfections, six scenarios, a simulation interface and Kaggle retraining. The closed-loop progress loss prompted the P-series audit. |
| P0–P5 · Audit and controller reconstruction | Complete | Audited the baseline, revised the vision and belief models, and tested the safety controller with individual components removed. |
| P6.1–P6.9.7 · Pilot experiments | Complete | Built and evaluated multi-horizon risk estimates, camera-based ground ranging, recovery utility and matched controller variants. Navigation weaknesses persisted. |
| P6.9.8–P6.9.9 · Clearance and memory refresh | Complete | Recovered two lost forklift goals. The refreshed GPU pilot reached 8/18 goals on the original panel, with zero contacts and eight permanent stalls. |
| P7.0 · Turn limit, utility retraining and bypass diagnostic | Experiments complete; navigation gate open | Kaggle retraining retained 8/18 original-panel goals and zero contacts while reducing permanent stalls to six. All four forklift goals were retained. The held-out chicane result is reported above. |
| R07 · Physical hardware transfer | Planned | Chassis and sensor calibration, motor measurements and activation of a physical control interface remain future work. |

The [acceptance tracker](VIGIL_NEURO_FINAL/Implementation_Acceptance_Gates.csv) gives the original G/R criteria. The [P6.9 gate report](VIGIL_NEURO_FINAL/p69_gate_report.md) and [P7.0 paired evaluation](runs/p700-threat-loop/report.json) give the controller results.

## Remaining work in order

1. **Check feasibility within the episode time.** Keep the four-second baseline. Compare each candidate bypass with the time remaining when the rover chose its action. Only 3 of the 160 displayed best branches fit that budget including the follow-up and braking tail. Record shorter feasible alternatives and evaluate longer episodes separately.
2. **Measure clearance of both barriers.** Keep the historical goal metric for comparison and record when the entire rover clears each barrier. The existing goal threshold can be reached before the second barrier.
3. **Test action selection from onboard sensors.** Compare a planner that searches short motion sequences using sensor data with the same planner augmented by frozen biological predictions. Give both the same time and action budgets. Use simulator geometry only for evaluation.
4. **Evaluate on new layouts.** The proposed development target is **at least 12/16 collision-free goals, at most two permanent stalls, and zero body contacts**. Report both barrier clearances and missed 50 ms control deadlines alongside those counts.
5. **Decide whether to scale.** Bulk training is on hold pending navigation evidence. The existing [Kaggle weights and training log](runs/p700-threat-loop/gpu/) are the starting point for comparison.
