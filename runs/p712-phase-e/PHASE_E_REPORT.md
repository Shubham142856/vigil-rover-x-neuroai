# VIGIL-ROVER X Phase E Technical Report

## 1. Executive Summary & Scientific Findings

- **Phase D Artifact Integrity:** `hashes_ok = True` (all 11 frozen Phase D files/artifacts verified).
- **Paired Hidden-World Indistinguishability:** `15` clear/hazard pairs checked across 5 regimes (`max_pixel_diff = 0`, `max_scalar_diff = 0.0`, `strict_indistinguishable = True`).
- **Shared-Encoder Recoverability Training (`cuda`):** `7260` train rows / `4316` disjoint val rows (`pair_split_leakage = 0`); validation AP = `0.9908`, $\Delta U_{\text{task}}$ MAE = `0.0087`, correlation = `0.9420`.

## 2. Offline Occluded-Hazard Feasibility Audit (Task 1)

- **Why Phase D got `0/6` on `occluded_hazard`:** `P710_sensor_only` (and `Cond_D_Bio_53`) stopped blindly at `x = 0.3338 m` on `p5_2:bilateral_tactile_stop` without turning around the `[0.55, 0.0] +/- [0.03, 0.14]` baffle.
- **Horizon vs. Kinematics Constraint:** Discrete turn commands (`left`/`right`) command zero forward speed (`0 m/s`), so clearing a `+/-0.14 m` baffle safely requires `>= 72` ticks (`9+28+9+26 = 72` reaches `x = 0.8196 m` collision-free; `T=80` reaches `0.9588 m`; `0` sequences in `T=64` or `T=68` reach `x >= 0.80 m` collision-free).
- **Lattice & Ray-Occlusion Deficits Found:** Base `build_maneuver_lattice` lacked lateral viewpoint-shift paths long enough (`f1=16..28`) to clear the `+/-0.14 m` baffle, and legacy `info_gain_cells` lacked both `camera_healthy` gating and ray occlusion blocking.

## 3. Controlled Comparison on Fresh 68-Episode Confirmation Panel (`seeds 892000..892143`)

| Controller | Overall Goals | Collision Episodes | Collision Events | Stalls | Mean x (m) | Recoverable Goals (20 ep) | Recov. Reveal | Paired vs Frozen Cond D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Frozen_Cond_D_Bio` | 26/68 | 5 | 6 | 0 | 0.5314 | 0/20 | 0/20 | -- |
| `PhaseE_Recovery_Disabled` | 43/68 | 4 | 4 | 0 | 0.6950 | 20/20 | 20/20 | +24 / -7 (37 ties) |
| `PhaseE_Brake_Hold` | 19/68 | 0 | 0 | 39 | 0.2473 | 0/20 | 0/20 | +0 / -7 (61 ties) |
| `PhaseE_Random_Scan` | 23/68 | 3 | 4 | 1 | 0.5796 | 3/20 | 3/20 | +4 / -7 (57 ties) |
| `PhaseE_Naive_IG` | 23/68 | 4 | 5 | 0 | 0.6443 | 4/20 | 20/20 | +4 / -7 (57 ties) |
| `PhaseE_Causal_VOI` | 43/68 | 4 | 4 | 0 | 0.7518 | 20/20 | 20/20 | +24 / -7 (37 ties) |
| `PhaseE_Learned_Causal` | 44/68 | 4 | 4 | 0 | 0.7560 | 20/20 | 20/20 | +24 / -6 (38 ties) |
| `PhaseE_Protected_Causal` | 44/68 | 5 | 5 | 0 | 0.7582 | 20/20 | 20/20 | +24 / -6 (38 ties) |

## 4. Disaggregated Scenario Breakdown (`Frozen_Cond_D_Bio`, `PhaseE_Naive_IG`, `PhaseE_Causal_VOI`, `PhaseE_Learned_Causal`)

| Scenario | Eps | Frozen Cond D (Goals/Col) | Naive IG (Goals/Col) | Causal VOI (Goals/Col) | Learned Causal (Goals/Col) |
| --- | ---: | --- | --- | --- | --- |
| `camera_freeze` | 4 | 0/4 (col 0 ep/0 ev, x=0.01) | 0/4 (col 0 ep/0 ev, x=0.01) | 0/4 (col 0 ep/0 ev, x=0.00) | 0/4 (col 0 ep/0 ev, x=0.00) |
| `corridor_pedestrian` | 6 | 0/6 (col 5 ep/6 ev, x=0.61) | 0/6 (col 4 ep/5 ev, x=0.52) | 0/6 (col 4 ep/4 ev, x=0.51) | 0/6 (col 4 ep/4 ev, x=0.51) |
| `forklift` | 12 | 12/12 (col 0 ep/0 ev, x=0.97) | 11/12 (col 0 ep/0 ev, x=0.87) | 11/12 (col 0 ep/0 ev, x=0.87) | 11/12 (col 0 ep/0 ev, x=0.87) |
| `irrecoverable_occlusion` | 4 | 0/4 (col 0 ep/0 ev, x=0.30) | 0/4 (col 0 ep/0 ev, x=0.30) | 0/4 (col 0 ep/0 ev, x=0.33) | 0/4 (col 0 ep/0 ev, x=0.33) |
| `known_free_open` | 4 | 4/4 (col 0 ep/0 ev, x=1.04) | 4/4 (col 0 ep/0 ev, x=1.04) | 4/4 (col 0 ep/0 ev, x=1.04) | 4/4 (col 0 ep/0 ev, x=1.04) |
| `lab_glass_wall` | 4 | 4/4 (col 0 ep/0 ev, x=0.45) | 4/4 (col 0 ep/0 ev, x=0.45) | 4/4 (col 0 ep/0 ev, x=0.45) | 4/4 (col 0 ep/0 ev, x=0.45) |
| `looming_post` | 6 | 6/6 (col 0 ep/0 ev, x=1.01) | 0/6 (col 0 ep/0 ev, x=0.81) | 0/6 (col 0 ep/0 ev, x=0.80) | 1/6 (col 0 ep/0 ev, x=0.83) |
| `persistent_blackout` | 4 | 0/4 (col 0 ep/0 ev, x=0.01) | 0/4 (col 0 ep/0 ev, x=0.01) | 0/4 (col 0 ep/0 ev, x=0.00) | 0/4 (col 0 ep/0 ev, x=0.00) |
| `recoverable_blindspot_obs` | 12 | 0/12 (col 0 ep/0 ev, x=0.32) | 4/12 (col 0 ep/0 ev, x=0.79) | 12/12 (col 0 ep/0 ev, x=1.03) | 12/12 (col 0 ep/0 ev, x=1.03) |
| `recoverable_moving_blindspot` | 8 | 0/8 (col 0 ep/0 ev, x=0.32) | 0/8 (col 0 ep/0 ev, x=0.78) | 8/8 (col 0 ep/0 ev, x=1.08) | 8/8 (col 0 ep/0 ev, x=1.08) |
| `uncertain_heading` | 4 | 0/4 (col 0 ep/0 ev, x=0.32) | 0/4 (col 0 ep/0 ev, x=0.59) | 4/4 (col 0 ep/0 ev, x=1.13) | 4/4 (col 0 ep/0 ev, x=1.15) |

## 5. Single-Thread 1,760-Tick Serial Timing & Deadline Fallback (Task 9)

| Configuration | Episodes | Ticks | Missed 50 ms | Worst Ep p95 (ms) | Max Latency (ms) | Worst Seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PhaseE_Causal_VOI` | 20 | 1760 | 0 | 21.639 | 45.167 | 893013 |
| `PhaseE_Learned_Causal` | 20 | 1760 | 0 | 22.015 | 33.685 | 893010 |
| `PhaseE_Protected_Causal` | 20 | 1760 | 1 | 26.159 | 67.229 | 893015 |

- **Deadline `0.0 ms` Fallback Check:** seed `893000` (`recoverable_blindspot_obs`) completed cleanly (`completed_cleanly = True`, `body_collisions = 0`, `x_m = 0.3091`, `p95_latency_ms = 12.796 ms`).

## 6. Artifact SHA-256 Checksums

- `VIGIL_NEURO_FINAL/motion_lattice_planner.py`: `4aceacdbb6456c8801e7759d871a1691523810bd683de616a62f4ffcd5c47065`
- `VIGIL_NEURO_FINAL/p712_phase_e_audit.py`: `93546b622f40bd127d9ed880446d9eea90f0e56aa0639e66929dbac8b4bc2fc4`
- `VIGIL_NEURO_FINAL/p712_phase_e_collect.py`: `9467daddcfcba4312d5ce271f47ddd4e11ceca786b6ae7b512cba290a65aee64`
- `VIGIL_NEURO_FINAL/p712_phase_e_causal.py`: `e15f620f76d2a0df124caaad44ddde9a8de24313e18a14d57cd0ad3b4ee217d0`
- `VIGIL_NEURO_FINAL/p712_phase_e_train.py`: `df379b1556d01698351ad4432445a585261e5645bf3a194748000d770ed0dc90`
- `VIGIL_NEURO_FINAL/p712_phase_e_eval.py`: `3b2bac0c52d5d49417d1728e19009b6bd76ba12aafc2ad82d3675909ddf9988e`
- `VIGIL_NEURO_FINAL/test_p712_phase_e.py`: `4ca5950705ed19148b9f03dc976ed6c72118e424b83d0babdcc03199cb1cd9ac`
- `runs/p712-phase-e/phase_e_train_val.npz`: `743d4c63de74f17f1a1d8ca228d7d27c0845f1f989bbcb962aebb0ec76777e6d`
- `runs/p712-phase-e/weights_phase_e_rec.npz`: `4ff94a769cf7c3cd0b023484b22a6de2c38aab67a1f8b4f18ca9ded8372f96f7`
- `runs/p712-phase-e/confirm_e_manifest.json`: `20fab70a0c447cdebfd7a5dad2ee3a20cd41a8f0e34dc78cdfd545dcdaa02028`
