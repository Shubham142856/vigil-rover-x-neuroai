# Stage 5 paired crossing pilot

One open-cart simulation family, 36 paired initial conditions, two directions, and two executed continuations produced 144 PyBullet rollouts. Seeds 961000–961023 were used for fitting and 961024–961035 for evaluation. Each history contained nine real camera captures during a stationary warmup. Opposite directions ended at byte-identical RGB frames within every pair. The two actions were immediate forward or a 45-tick brake followed by forward. Recorded success required arrival within 0.10 m without contact in 140 decision ticks. Both continuations used the simulator's tactile protection.

The pilot fits a single decision about an entire continuation. The learned arms used nine sequential masked MaleCNS inputs containing only the 13 T4/T5 features, action identity, a censored contact-hazard loss and terminal utility regression. Utility was -1 for failure and 1 minus elapsed fraction of the budget for success. The selection rule maximized predicted utility. Each arm used 15 epochs, the same minibatch order, one initialization seed and CUDA. The conventional control used a 64-unit dense recurrent core and the same output heads and update budget. The ablation removed the complete motion vector, leaving no scene-specific input. The frozen planner was separately executed with its normal observations and replanning after the same warmup. Learned outcomes were scored by looking up the physically executed branch for the selected action.

| Held-out decision method | Collision-free goals / 24 |
|---|---:|
| Intact Mode 3 V2 | 7 |
| Rewired V2 | 7 |
| Motion-input ablation | 7 |
| Dense recurrent control | 9 |
| Frozen planner | 11 |
| Immediate forward | 7 |
| Fixed wait then forward | 18 |
| Best physically executed continuation per history, using outcome knowledge | 19 |

All three connectome variants chose immediate forward on every evaluation history. Training gave each constant policy 20/48 goals, and the time penalty favored immediate forward. The threshold for a claim about conditional decisions was not reached. Seven training pairs and two evaluation pairs had opposite utility preferences across histories. Zero pairs in either split required opposite actions for success with exactly one winning action per history. A larger experiment needs a development-only generator feasibility check and independent frozen evaluation. These results support no topology advantage, physical-hardware inference, real-time performance claim or controller promotion.

Files include physics.json for both potential outcomes and input histories, evaluation.json for predictions, planner.json for independent planner rollouts, and four checkpoint archives. The pilot does not cover the full Stage 5 architecture protocol, tactical detours, or online repeated yield/resume decisions.
