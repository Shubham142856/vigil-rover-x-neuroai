# VIGIL-ROVER X development report · 1 December 2026

The working software deliverable is a PyBullet rover with camera-based navigation, fly-inspired vision and heading memory, saved Kaggle checkpoints, and a replay studio. P7.10 is the frozen operational reference. P7.11 is an experimental moving-obstacle controller.

| Milestone | State | Evidence and remaining work |
| --- | --- | --- |
| P7.10 static navigation | Demonstrated | 16/16 goals, 15/16 second-barrier clearances, zero contacts and zero permanent stalls in four seconds. [Evaluation](../runs/p710-nav/matched_eval_final_80t.json) |
| P7.11 moving-obstacle safety | Behavior demonstrated on four known failures | The candidate avoided all four contacts and reached three goals. It reproduced all 16 static reference action sequences. Five targeted tests passed after camera-frame caching. [Moving cases](../runs/p711-safety/MotionConfirmedPlanner-contacts.json) · [Static cases](../runs/p711-safety/MotionConfirmedPlanner-static.json) |
| P7.11 real-time performance | Gate failed | The first complete 20-episode run missed 107/1,760 deadlines. Worst episode p95 was 104.67 ms against a target below 50 ms. The completed cache-check run reproduced all 20 trajectories, missed 188/1,760 deadlines and recorded a worst episode p95 of 139.92 ms on forklift seed 74007. [Full prior run](../runs/p711-safety/MotionConfirmedPlanner-deadlines.json) · [Fresh run](../runs/p711-safety/MotionConfirmedPlanner-cache-check.json) |
| P7.12–P7.15 | Planned | Split training data by episode, verify risk labels against simulated contacts, test causal information recovery and adaptive memory against conventional baselines, then evaluate new combinations of faults and environments. |
| P8–P9 | Planned | Expand the existing replay studio into an experiment platform, run paired validation, package reproducible results and write the manuscript. [Phase checklist](../ROADMAP.md) |

## Completion forecast

Assuming regular development, daily access to the laptop for simulation, and Kaggle GPU access after the dataset split is repaired:

- **P7.11 review candidate:** allow 1–2 weeks (8–15 December 2026) if profiling isolates a tractable control-loop bottleneck. Acceptance requires preserved behavior and a passing fresh timing panel.
- **Full software research package and manuscript draft:** budget 8–14 weeks total from 1 December (26 January–9 March 2027). This is a planning estimate. Runtime on the laptop, redesign after failed gates, and the final benchmark size are the largest uncertainties.

The next engineering decision is to profile sensor processing, occupancy updates and planner replans inside the measured control interval on the same seed and machine load as P7.10. Simulator stepping dominates total replay duration but is outside the controller deadline measurement. Keep the acceptance threshold fixed.

## New-device verification and P7.12 audit ? 2 December 2026

On the Ryzen 7 7840HS, the P7.11 candidate reproduced all 20 saved trajectories and missed zero of 1,760 deadlines. Worst episode p95 was 11.893 ms on seed 75000. The four dynamic cases had zero contacts and three goals. All 16 static action sequences matched frozen P7.10, with 16 goals and 15 second-barrier clearances. [New-device panel](../runs/p711-new-device/MotionConfirmedPlanner-cache-check.json)

The P7.12 historical audit reproduced 753/757 test rows and 756/757 validation rows with exact training histories. Grouping all 7,570 rows by episode yielded 48/6/6 episodes and 6,160/595/815 rows in train/validation/test. All three pairs of partitions had zero shared episode IDs and zero duplicate histories across partitions. The historical labels are planner-derived estimates. [Historical audit](../runs/p712/historical/audit.json)

The interventional collector assigns episodes before simulation. It samples ticks 8, 32 and 56, including unhealthy-camera states, and compares five actions from each restored state. The protected branch commands six ticks of the action followed by 42 ticks of braking. The continuation branch holds the action for all 48 ticks. Camera health and brake-relative uncertainty use onboard observations and action commands. The smoke run covered 45 action rows from three episodes and saw zero protected contacts. A separate post scenario verifies that continuing forward can make protected contact while immediate braking avoids it. [Smoke audit](../runs/p712/smoke/audit.json)

The full panel produced 900 action rows across 60 episodes. All partitions were disjoint by episode and exact history. The 7 training contact rows came from pedestrian seed 70036 at ticks 32 and 56. Validation had zero contact rows. All 5 test contacts came from pedestrian seed 70039 at tick 56. At the 0.5 threshold the planner missed all 12 contacts and flagged 45 contact-free rows. Validation sensitivity is undefined, and the five test positives share a single starting state. Independent contact-positive episodes are needed for a meaningful risk evaluation. [Full-panel audit](../runs/p712/full/audit.json)

### What the experiments demonstrate

The moving-obstacle and chicane results are measurements in PyBullet. The sensor-to-action timing is measured on the host laptop. The ROS and serial hardware interfaces are stubs. Physical-rover performance remains unverified.

In fresh 120-tick P7.11 replays on seeds 74007 and 78009, the saved actions, contact counts, goals and stall flags reproduced with the trained ensemble prediction method set to raise on any call. It received zero calls. In the neural-enabled P7.10 terminal-scoring mode, seed 77000 made 72 prediction calls with each checkpoint. Switching from the P7.0 checkpoint to the P7.10 checkpoint changed the actions and recovered the goal. The stored sensor-only baseline also reached that goal. The historical 99.6% risk accuracy used planner-derived targets and a row split with overlapping histories. It cannot establish collision-prediction accuracy on unseen episodes.

A replay of both P7.12 contact-positive episodes reproduced all original array fields for their 30 rows. All 12 positive branches began clear; first contact occurred 0.30 to 1.85 seconds later. At seed 70036 tick 32, forward and slow made contact, while braking and both turns avoided contact. At tick 56 all five actions made contact in each positive episode. New collections now record contact at branch start and elapsed time to first protected contact so these distinctions can be audited directly.
