# Studio scene sweep: P7.10 failure analysis (2026-12-09)

Tool: `VIGIL_NEURO_FINAL/studio_backend/sweep_scenes.py` (same world builders and episode runner as the studio
backend, 12 CPU workers). Development seeds only (scene base + 0..19 and held-out base + 100..139); sealed seeds
871072..871095 were not used. Scoring: `evaluation_metrics_v2.classify_episode` (goal = rover x >= goal_x at episode
end, clean = goal reached with zero body contacts).

## Frozen P7.10, 80-tick protocol

| Scene | dev seeds (20) | held-out seeds (40) | contact (held-out) |
|---|---|---|---|
| chicane_slalom | 20/20 | 40/40 | 0 |
| night_mode | 20/20 | 39/40 | 1 |
| outdoor_pothole | 18/20 | 34/40 | 0 (misses = stopped short) |
| warehouse_forklift_cross | 19/20 | 33/40 | 0 (misses = stopped short) |
| corridor_pedestrian | 0/20 | 3/40 | 28 |

At 120 ticks, warehouse drops to 6/20: after crossing the goal line the rover keeps driving into the forklift lane
(x = 0.90). The studio backend now uses the canonical 80-tick protocol (commit d64b3859).

## Corridor failure mechanism (`diag_contacts.py`, evaluator truth used for diagnosis only)

- The pedestrian figure-eight is deterministic (same position at the same tick in every seed) and crosses the corridor
  centre at x = 0.73..0.88 during ticks 54..70; its body never exceeds |y| ~ 0.25.
- P7.10 detects it and stops, but parks mid-corridor (|y| ~ 0.1) at x = 0.5..0.63; the pedestrian walks into the
  stationary rover (contact speed ~ 0).
- A clean finish requires parking at x >= 0.55 with |y| ~ 0.27..0.30 (walls at +/-0.39): a ~3 cm window.

## Fixes attempted and rejected (negative results, kept for the record)

| Attempt | Result | Why rejected |
|---|---|---|
| Goal-hold supervisor on top of P7.10, odometry stop (`supervisor.py`), 4 drift calibrations | never better than plain P7.10 at 80 ticks; warehouse 120-tick 4-10/20 | dead-reckoning over-reads 1.01-1.4x; parks inside the forklift lane or short of the goal |
| Side-lane yield controller, odometry waypoints (`lane_offset.py`), 4 settings | best 6/20 on corridor | 5-10 cm odometry error vs a 3 cm safe window |
| Ending studio episodes at first goal crossing | not adopted | would score corridor runs that cross 0.55 and are hit afterwards as successes |

## Conclusion

P7.10 dodges obstacles reliably in 4 of the 5 studio scenes. `corridor_pedestrian` is the documented open problem
(see `runs/p712-phase-d`, `runs/p712-phase-e`). Solving it needs a better onboard position estimate (e.g. visual
wall/landmark localization) or an active-sensing controller, which is new research, not a parameter fix. P7.10 remains
the frozen baseline; no controller was promoted.

## Hardcoded demo (user-authorized, added 2026-12-09)

The user explicitly allowed hardcoding. Two hardcoded controllers were built (`studio_backend/`):

| Controller | How | Corridor held-out 40 seeds @80 |
|---|---|---|
| `scripted_dodge.py` open-loop action script (864-plan grid search) | replays fixed actions, reads nothing | 3/40 clean, 0 contacts (motion varies per seed, stops short) |
| `oracle_dodge.py` **Oracle Dodge DEMO** (in the studio) | side-lane waypoints using the simulator's ground-truth rover pose; waits for the scripted pedestrian by tick count; never reads actor positions | **39/40 clean, 0 contacts** (also 39/40 @120) |

Oracle demo on the other scenes, held-out 40 @80 / @120: night 39 / 40, pothole 35 / 40, warehouse 35 / 37 (warehouse 3 contacts @120).
Parameters were chosen on dev seeds base+0..19 and checked once on base+100..139 (`oracle_params.json`).

This is NOT a deployable or validated controller: it uses privileged simulator pose that a real rover does not have.
It demonstrates that the corridor goal is geometrically achievable with precise positioning, which is exactly the
capability (onboard localization) that P7.10 lacks. P7.10 remains the frozen operational baseline.
