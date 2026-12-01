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
