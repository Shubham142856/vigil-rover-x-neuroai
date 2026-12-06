# P0-2 Exploratory Occupancy Write-Provenance & Local Clearing Report

**Status:** Development-panel exploration closed cleanly (`P0-1 + P0_2b_LocalClear` retained as candidate observation substrate; frozen baseline controllers, checkpoints, and sealed seeds untouched).  
**Important Scope Notice:** Because these validation episodes (`val`, `controls`, and `veto_pixels.json`) have been inspected across `P0-1` and `P0-2`, **all 36 `val`, 12 `controls`, and 16 `funnel_veto` episodes are classified strictly as development data**, NOT independent confirmation evidence. All sealed final seeds (`871072..871095`) remain untouched.

---

## 1. Exact Manifest & Episode-Count Reconciliation (`Val32` vs `36`)

Inspection of [runs/e4-bio-crossing-20261203-020200/manifest.json](file:///D:/rover/runs/e4-bio-crossing-20261203-020200/manifest.json) reconciles why the validation table carried `n = 36` rows under historical `"val32"` shorthand:
- **`manifest["train"]` (`72` episodes):** Disjoint training scenes across crossing and static families.
- **`manifest["val"]` (`36` episodes):** **`32` dynamic crossing episodes** (`16` `va_funnel_cross` + `16` `va_alcove_ped`) **plus `4` static corridor control episodes** (`va_static_ctrl`), all sharing `"split": "val"`.
- **`manifest["controls"]` (`12` episodes):** `6` `ctrl_ego_rotation_static` + `6` `ctrl_stationary_detour`.
- **`manifest["test"]` (`48` held-out episodes, untouched here):** `16` `te_blind_bay_cross` + `16` `te_chicane_ped_cross` + `16` `te_open_dock_cross`.
- **P7.10 Static Chicane Holdout (`16` episodes, `80` ticks):** Separate static benchmark (`chicane_layout(0..15)`, `lattice_sensor_only`).

---

## 2. Exact Cell-State Semantics & Experimental Configurations

In `SensorLocalOccupancyMap.cell_states(now)` ([sensor_occupancy_map.py:116-126](file:///D:/rover/VIGIL_NEURO_FINAL/sensor_occupancy_map.py#L116-L126)):
- **`0` = `unknown / stale`:** Never observed, or `age > max_age_s` (`2.5 s` free / `8.0 s` occupied), or probability `0.35 <= p < 0.60`. Treated as unknown uncertainty `p = 0.50` in ROI/VOI calculations.
- **`1` = `observed_free`:** Fresh (`age <= 2.5 s`) with `p < 0.35` (`log_odds < -0.619`).
- **`2` = `occupied`:** Confirmed (`age <= 8.0 s`, or `0.90 s` / `3.0 s` in split dynamic tests) with `p >= 0.60` (`log_odds >= +0.4055`).

### Preregistered vs. Post-Hoc Configurations Tested ([e4_experiment_p02_occupancy.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_experiment_p02_occupancy.py))

1. **Initial 5-Arm Factorial (`runs/p02-occupancy-20261204-004144-910346`):**
   - `P0_1`: Camera-true flat pitch (`0.0 rad`) matching stabilized PyBullet render extrinsics.
   - `P0_2a_Dedup`: `P0_1` + single-frame `max(wh)` hit deduplication (`<= 1.8` close / `<= 1.1` far per cell/frame).
   - `P0_2b_LocalClear`: `P0_1` + removal of global `n_clip >= 35` free-ray cutout while preserving `+-3 px` column-local exclusion masks.
   - `P0_2ab_Sym`: `P0_1` + Factor A (`max(wh)` dedup) + Factor B (`LocalClear`).
   - `P0_2abd_Split`: `P0_1` + Factor A + Factor B + dual-array static/dynamic split (`tau_d=0.65 s, max_age_d=0.90 s`).
2. **Post-Hoc Exploratory Runs (Prompted After Intermediate Results — Labeled Explicitly as Exploratory):**
   - `P0_2_SightlineSplit` (`runs/p02-occupancy-20261204-005355-717209`): Added bounded cell cap `2.8`, extended `max_age_d=3.0 s`, `2.5x` clear on sightlines.
   - `P0_2_Cap35` (`runs/p02-occupancy-20261204-010058-582451`): Removed dynamic split; summed confirming multi-column hits per cell capped at `<= 3.5` + `LocalClear`.
   - `P0_2_BayesSplit` (`runs/p02-occupancy-20261204-010058-582451`): Prior-preserving `Cap 3.5` + `dynamic_flagged` `2.2x` clear + skipped `clipped_refresh` on flagged corridor cells.
   - *(Note: Run directory `runs/p02-occupancy-20261204-005921-280302` aborted at line 308 with `UnboundLocalError` before finishing; fixed in `010058-582451`.)*

---

## 3. Complete Results Across ALL 8 Attempted Configurations

### 3A. Snapshot Veto Replay (`16` Cases + `physical_rollout`) & Static Chicane Holdout (`16` Cases, 80t)

| Configuration | Arm Type | Vetoes Cleared (`/16`) | Newly Unsafe Approvals | Mean Occ Hits | Static `[36,52]` | Corridor `[41,49]` | Static Chicane (`16`, 80t) |
| --- | --- | :---: | :---: | ---: | :---: | :---: | --- |
| `P0_1` | Reference | `4 / 16` | `0` | `212.06` | `2` (occ) | `2` (occ) | `16/16 CF, 0 contacts` |
| `P0_2a_Dedup` | Factorial A | `7 / 16` | `0` | `147.56` | `2` (occ) | `2` (occ) | `16/16 CF, 0 contacts` |
| **`P0_2b_LocalClear`** | Factorial B | `4 / 16` | `0` | `199.25` | `2` (occ) | **`0` (unknown)** | `16/16 CF, 0 contacts` |
| `P0_2ab_Sym` | Factorial A+B | `7 / 16` | `0` | `134.75` | `2` (occ) | **`0` (unknown)** | `16/16 CF, 0 contacts` |
| `P0_2abd_Split` | Factorial A+B+D | `12 / 16` | `0` | `44.06` | `2` (occ) | `1` (free) | `16/16 CF, 0 contacts` |
| `P0_2_SightlineSplit` | Exploratory | `11 / 16` | `0` | `48.19` | `2` (occ) | `1` (free) | `16/16 CF, 0 contacts` |
| `P0_2_Cap35` | Exploratory | `5 / 16` | `0` | `186.25` | `2` (occ) | **`0` (unknown)** | `16/16 CF, 0 contacts` |
| `P0_2_BayesSplit` | Exploratory | `11 / 16` | `0` | `48.31` | `2` (occ) | `1` (free) | `16/16 CF, 0 contacts` |

### 3B. Closed-Loop Development Panel (`val n = 36`, `controls n = 12`)

Contact metrics distinguish **`Contact Eps` (distinct episodes with >=1 body contact)** vs **`Total Contacts` (total collision events)** and **`Static Eps` / `Moving Eps`**.

| Planner & Arm | Arm Type | Val36 CF Goals | Val36 Contact Eps (`Moving` / `Static`) | Val36 Total Contacts | Val36 Mean Delay / Stops | Ctrl12 CF Goals | Ctrl12 Contact Eps (`Total Contacts`) | Decision |
| --- | --- | :---: | :---: | ---: | :---: | :---: | :---: | --- |
| `Planner_Only` / `P0_1` | Reference | `4 / 36` | `21` (`20` / `4`) | `29` | `19.78 t` / `17.28` | `9 / 12` | `0` (`0`) | Baseline Ref |
| **`Planner_Only` / `P0_2b_LocalClear`** | Factorial B | **`4 / 36`** | **`21` (`20` / `2`)** | **`27`** | **`18.31 t` / `16.72`** | `9 / 12` | **`0` (`0`)** | **Preferred Dev Candidate** |
| `Planner_Only` / `P0_2a_Dedup` | Factorial A | `3 / 36` | `21` (`21` / `1`) | `44` | `23.81 t` / `20.42` | `8 / 12` | `1` (`1`, `ctrl_ego_rot_1`) | Rejected |
| `Planner_Only` / `P0_2ab_Sym` | Factorial A+B | `3 / 36` | `21` (`21` / `2`) | `42` | `22.94 t` / `19.64` | `8 / 12` | `1` (`1`, `ctrl_ego_rot_1`) | Rejected |
| `Planner_Only` / `P0_2abd_Split` | Factorial A+B+D | `2 / 36` | `20` (`19` / `1`) | `33` | `24.83 t` / `19.92` | `10 / 12` | `1` (`1`, `ctrl_ego_rot_0`) | Hold |
| `Planner_Only` / `P0_2_SightlineSplit` | Exploratory | `2 / 36` | `24` (`23` / `2`) | `44` | `21.19 t` / `17.31` | `9 / 12` | `1` (`1`, `ctrl_ego_rot_1`) | Hold |
| `Planner_Only` / `P0_2_Cap35` | Exploratory | `4 / 36` | `22` (`21` / `5`) | `35` | `18.78 t` / `16.44` | `9 / 12` | `0` (`0`) | Hold |
| `Planner_Only` / `P0_2_BayesSplit` | Exploratory | `1 / 36` | `20` (`19` / `1`) | `33` | `25.64 t` / `22.61` | `10 / 12` | `0` (`0`) | Hold |
| `Full_T4T5_rep0` / `P0_1` | Frozen Weights | `3 / 36` | `16` (`16` / `0`) | `25` | `18.94 t` / `14.81` | `7 / 12` | `1` (`1`) | Shift Ref |
| `Full_T4T5_rep0` / `P0_2abd_Split` | Frozen Weights | `1 / 36` | `20` (`18` / `2`) | `30` | `20.67 t` / `16.92` | `10 / 12` | `0` (`0`) | Exploratory |
| `Full_T4T5_rep0` / `P0_2_SightlineSplit` | Frozen Weights | `2 / 36` | `20` (`19` / `3`) | `28` | `19.56 t` / `17.56` | `8 / 12` | `1` (`1`) | Exploratory |
| `Full_T4T5_rep0` / `P0_2_Cap35` | Frozen Weights | `3 / 36` | `15` (`15` / `5`) | `22` | `15.17 t` / `10.42` | `7 / 12` | `1` (`1`) | Exploratory |
| `Full_T4T5_rep0` / `P0_2_BayesSplit` | Frozen Weights | `2 / 36` | `16` (`16` / `2`) | `26` | `19.03 t` / `15.81` | `7 / 12` | `1` (`1`) | Exploratory |

---

## 4. Exact Per-Episode Action & Outcome Audit: `P0_1` vs `P0_2b_LocalClear`

All **`64` episodes** (`36 val + 12 controls + 16 static chicane`) were checked action-for-action ([p01_vs_p02b_action_diffs.json](file:///D:/rover/runs/p02-occupancy-20261204-004144-910346/p01_vs_p02b_action_diffs.json)):
- **`16/16` static chicanes:** `0` outcome/timing differences (`16/16 CF, 0 contacts`).
- **`39/48` BIO-1 `val+controls`:** **Bit-exact identical action sequences across every tick** (`0` regressions on `controls12`, `0` changes on all `16 va_alcove_ped` or `4 va_static_ctrl`).
- **`9/48` diverged episodes** (all inside `va_funnel_cross`, diverging only at `t >= 67` when `n_clip >= 35` activated under `P0_1`):

| Episode (`va_funnel_cross__*`) | First Changed Action `(tick, P0_1 -> P0_2b)` | CF Goal (`P0_1 -> P0_2b`) | Contact Events | Post-Clear Delay (`t`) | Needless Stops | Episode Assessment |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| `approach_conflict__gray__mL` | `(75, slow -> right)` | `False -> False` | **`3 -> 1`** | **`26 -> 0`** | **`17 -> 0`** | Improved (`-2` contacts, `-26t`) |
| `approach_conflict__gray__mR` | `(83, slow -> left)` | `False -> False` | **`0 -> 1`** | `34 -> 0` | `24 -> 0` | **Mixed / Contact Regression (`+1` contact)** |
| `approach_conflict__high_vis_red__mL` | `(67, right -> left)` | `False -> False` | `0 -> 0` | **`47 -> 43`** | **`46 -> 42`** | Improved (`-4t` delay/stops) |
| `approach_conflict__high_vis_red__mR` | `(176, slow -> left)` | `False -> False` | `0 -> 0` | `39 -> 42` | `26 -> 26` | Slight delay regression (`+3t`) |
| `approach_mid__gray__mL` | `(91, forward -> left)` | `False -> False` | `1 -> 1` | `0 -> 15` | `0 -> 0` | Late-phase delay regression (`+15t`) |
| `depart_clear__gray__mL` | `(74, brake -> slow)` | `False -> False` | **`1 -> 0`** | `14 -> 39` | `0 -> 36` | Improved safety (`1 -> 0` contact), stops later |
| `depart_clear__high_vis_red__mR` | `(107, slow -> right)` | `False -> False` | `1 -> 1` | `18 -> 19` | `3 -> 3` | Near-neutral (`+1t`) |
| `depart_flank__gray__mL` | `(92, slow -> left)` | `False -> False` | `1 -> 1` | **`11 -> 0`** | **`5 -> 0`** | Improved (`-11t` delay, `-5` stops) |
| `depart_flank__high_vis_red__mL` | `(103, brake -> left)` | `False -> False` | `1 -> 1` | **`22 -> 0`** | **`6 -> 0`** | Improved (`-22t` delay, `-6` stops) |

**Balanced Claim:** `P0_2b_LocalClear` is *not* uniformly monotonic at every individual episode (`approach_conflict__gray__mR` introduced `+1` moving contact, and 3 episodes shifted wait/turn timing), so aggregate gains (`29 -> 27` contact events, `4 -> 2` static episodes, `19.78 -> 18.31 t` delay) justify retaining `P0-1 + P0_2b_LocalClear` as the **preferred experimental observation candidate** while clearly confirming that reactive static occupancy tuning alone cannot solve dynamic crossing (`4/36 = 11.1%` CF goal rate).

---

## 5. Untracked Source & Artifact Provenance (`SHA-256` Prefix Audit)

No existing tracked Python source or checkpoint files were modified (`git diff --name-only` contains only [.gitignore](file:///D:/rover/.gitignore)). Untracked new modules & reports verified on disk (`task-3794` tests `4/4` [test_p02_occupancy.py](file:///D:/rover/VIGIL_NEURO_FINAL/test_p02_occupancy.py), `7/7` [test_malecns.py](file:///D:/rover/VIGIL_NEURO_FINAL/test_malecns.py), `27/27` `test_e4_*.py`):
- `VIGIL_NEURO_FINAL/e4_p01_camera_geometry_audit.py`: `c458d599f173b3bd...`
- `VIGIL_NEURO_FINAL/e4_experiment_p01_camera_pitch.py`: `e9afff29b6ecbc52...`
- `VIGIL_NEURO_FINAL/e4_occupancy_write_provenance.py`: `613ea432ba9e8ceb...`
- `VIGIL_NEURO_FINAL/e4_experiment_p02_occupancy.py`: `3c8166cadd332e83...`
- `VIGIL_NEURO_FINAL/test_p02_occupancy.py`: `ad657c3d2bf3fd3c...`
- `VIGIL_NEURO_FINAL/e4_crossing_observability_studio.py`: `ae197c9bf31ffb2f...`
- `VIGIL_NEURO_FINAL/malecns_fetch.py` (`eb149f0587e65e21`), `malecns_data.py` (`499e8ea6bcdfe0f2`), `malecns_lif.py` (`dd029e290b32f07c`), `malecns_interface.py` (`25ecde951aad1fa1`), `malecns_batch_learn.py` (`2a300a1e829b12db`), `test_malecns.py` (`a8c0d923360928ee`).
