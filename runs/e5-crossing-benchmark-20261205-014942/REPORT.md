# E5 Paired Motion-History Crossing Benchmark Verification Report (Pre-Training Gate)

**Run Directory:** `runs/e5-crossing-benchmark-20261205-014942`  
**Generator:** `VIGIL_NEURO_FINAL/e5_crossing_benchmark_builder.py` (`sha256:8c0cf65da1e9a379`)  
**Acceptance Gate (`>=20` observable dev pairs, `>=2` families, both L & R):** **PASSED**

## 1. Benchmark Denominator & Decisive Pair Yields

| Split | Total Pairs Tested | Raw 2x2 Decisive | Observable Crossing Decisive | Leftward | Rightward | Rejected (Cutoff / Unseen / Reversal / LowSignal) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Development Pool | 172 | 62 | **58** | 31 | 27 | 0 / 0 / 4 / 0 |
| Fresh Disjoint Eval Pool | 128 | 39 | **34** | 22 | 12 | 0 / 0 / 5 / 0 |

### By Scenario Family (Development & Evaluation)

| Split | Scenario Family | Tested | Raw Decisive | Observable Decisive | L / R | Go=A / Go=B | Rejected (Cutoff / Unseen / Reversal) |
| --- | --- | ---: | ---: | ---: | :---: | :---: | --- |
| Dev | `patrol_reversal_rail` | 60 | 21 | **17** | 8/9 | 0/17 | 0 / 0 / 4 |
| Dev | `pedestrian_cart_corridor` | 48 | 25 | **25** | 10/15 | 25/0 | 0 / 0 / 0 |
| Dev | `two_actor_scissors` | 64 | 16 | **16** | 13/3 | 16/0 | 0 / 0 / 0 |
| Eval | `patrol_reversal_rail` | 44 | 14 | **9** | 6/3 | 0/9 | 0 / 0 / 5 |
| Eval | `pedestrian_cart_corridor` | 36 | 18 | **18** | 12/6 | 18/0 | 0 / 0 / 0 |
| Eval | `two_actor_scissors` | 48 | 7 | **7** | 4/3 | 7/0 | 0 / 0 / 0 |

## 2. Constant-Policy Headroom & Balanced Policy Contrast

- **Balanced Dev Manifest (`30` pairs = `60` histories):** `always_go = 30/60` (`50.0%`), `always_wait = 30/60` (`50.0%`), **`physical_oracle = 60/60` (`100.0%`, `100%` decisive headroom over both constant policies!)**.
- **Balanced Fresh Eval Manifest (`22` pairs = `44` histories):** `always_go = 22/44` (`50.0%`), `always_wait = 22/44` (`50.0%`), **`physical_oracle = 44/44` (`100.0%`)**.
- **Separate Unfiltered Navigation Panel (`48` uncurated histories):** `always_go = 25/48`, `always_wait = 16/48`, `oracle_either = 33/48`.

## 3. Extra-Time Timeout Diagnostic & Observability Flag Checks

- **Dev Branch Outcomes (`688` runs):** `{'collided': 343, 'none': 312, 'timed_out': 33}`
- **Dev Extra-Time Diagnoses on `timed_out` Runs:** `{'missed_opening': 25, 'pure_episode_cutoff': 6, 'stalled_blocked': 2}`
- **Intentional Uncertainty Probes Verified (`8` pairs):** `observable_decisive = 0` (flagged reasons verified in `uncertainty_flagged.json`).

## 4. Representative Synchronized Replays (Byte-Identical Endpoint Frames Verified)

| Replay Tag | Family | Mirror | Observable Decisive | Flags | Early Frame L1 Range | Endpoint L1 Diff | Strip & JSON |
| --- | --- | :---: | :---: | --- | :---: | :---: | --- |
| `rep_patrol_reversal_rail` | `patrol_reversal_rail` | left | True | `[]` | `7.91..51.95` | **`0.0000`** | [rep_patrol_reversal_rail](runs/e5-crossing-benchmark-20261205-014942/replays/rep_patrol_reversal_rail/replay.json) · [strip](runs/e5-crossing-benchmark-20261205-014942/replays/rep_patrol_reversal_rail/synchronized_strip.png) |
| `rep_two_actor_scissors` | `two_actor_scissors` | left | True | `[]` | `6.26..32.95` | **`0.0000`** | [rep_two_actor_scissors](runs/e5-crossing-benchmark-20261205-014942/replays/rep_two_actor_scissors/replay.json) · [strip](runs/e5-crossing-benchmark-20261205-014942/replays/rep_two_actor_scissors/synchronized_strip.png) |
| `rep_pedestrian_cart_corridor` | `pedestrian_cart_corridor` | left | True | `[]` | `2.95..19.17` | **`0.0000`** | [rep_pedestrian_cart_corridor](runs/e5-crossing-benchmark-20261205-014942/replays/rep_pedestrian_cart_corridor/replay.json) · [strip](runs/e5-crossing-benchmark-20261205-014942/replays/rep_pedestrian_cart_corridor/synchronized_strip.png) |
| `rep_flagged_uncertainty` | `two_actor_scissors` | left | False | `['unseen_actor_1']` | `7.98..74.14` | **`0.0000`** | [rep_flagged_uncertainty](runs/e5-crossing-benchmark-20261205-014942/replays/rep_flagged_uncertainty/replay.json) · [strip](runs/e5-crossing-benchmark-20261205-014942/replays/rep_flagged_uncertainty/synchronized_strip.png) |

---

**STOPPED AT PRE-TRAINING BENCHMARK GATE:** No CUDA training run executed. Await approval to run Stage 5 models against `decisive_pairs.json` and `unfiltered_panel.json`.