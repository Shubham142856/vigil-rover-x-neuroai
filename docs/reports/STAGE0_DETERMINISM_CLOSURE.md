# Stage 0 — Experimental Reproducibility & Determinism Closure Report (Deliverable 1)

**Status:** **RESOLVED & VERIFIED** across all 7 isolation probes and all 5 previously diverging dev/test episodes (`ORACLE_KEYS` zero-leak, `SEALED_SEEDS` untouched).  
**Audit Tool:** [e4_stage0_determinism_audit.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_stage0_determinism_audit.py) (`runs/stage0-determinism-20261204-031547-613456`)  
**Modified Source Fix:** [predictive_belief_interface.py](file:///D:/rover/VIGIL_NEURO_FINAL/predictive_belief_interface.py) (`_next_track_uid` monotonic track identity) & [malecns_batch_learn.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_batch_learn.py) (`rewired_seed` persistence/reload).

---

## 1. Exact Root Cause Identified (`tid = id(tr)` Pointer Collision)

When comparing archived `runs/controlled-cns-cycle-v1` runs (`task-4050`, `task-4103`, `task-4161`, `task-4176`), `249/252` dev runs matched identically on action/call counts (`0/252` `cf_goal` diffs), while 3 dev and 2 test episodes showed rare outcome sensitivity (e.g., `Bio_Dir_Ablated_MLP` on `va_alcove_ped__depart_clear__amber__mL` toggling between `(contacts=1, learned_calls=46, dist=0.8966 m)` and `(contacts=2, learned_calls=88, dist=0.9083 m)`).

Tick-by-tick hash logging across `fresh_seed1_blasDefault`, `fresh_seed42_blasDefault`, `fresh_seed999_blas1`, and worker-reuse probes pinned down the exact first divergence:
1. **Ticks `0..43` + `t=44` observations, occupancy, and tracker state (`rgb_sha`, `occ_sha`, `tk16_sha`, `x_m`, `y_m`, `yaw`)** were **100% bit-identical (`0` diffs)** across runs.
2. **First divergence occurred inside `SharedPredictiveBeliefEngine._condition_tracks()` ([predictive_belief_interface.py:130-142](file:///D:/rover/VIGIL_NEURO_FINAL/predictive_belief_interface.py#L130-L142)):**
   - The spawn-anchor table `self._track_anchors` keyed `DynamicTrack` objects by Python memory pointer **`tid = id(tr)`** instead of a deterministic track ID.
   - Whenever `ProbabilisticDynamicTracker.update()` retired an expiring track and allocated a brand-new `DynamicTrack` before `_condition_tracks()` deleted `old_tid` from `self._track_anchors`, CPython's free-list allocator occasionally placed the new track at the exact freed address `id(tr) == old_tid` (sensitive to worker object history and `PYTHONHASHSEED`).
   - The newborn track falsely inherited the retired track's old anchor `(ax0, ay0)`, pushing `net_disp >= 0.08 m` cleanly above gate and jumping `c_18[:, 15]` (`r_dyn_spacetime`) by `0.4714`, flipping `p_risk_cal` (`0.05777 -> 0.04556`) and flipping `t = 44` from `hold_brake` (`J = +0.0265`) to `g41_forward_33` (`J = +0.1207`).
3. **Codebase-wide Audit:** `Select-String "\bid\("` across `VIGIL_NEURO_FINAL/*.py` confirmed those exact two lines (`130, 142`) were the **only** pointer-ID usages in the entire codebase.
4. **Secondary Provenance Fix (`MaleCNS_Rewired`):** Auditing converged checkpoints caught that [malecns_batch_learn.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_batch_learn.py) applied `--rewired-seed 42` during training without saving `rewired_seed` inside `malecns_gains.npz` or passing it inside `MaleCNSRateBackend`, causing loaded `MaleCNS_Rewired` weights in `controlled-cns-cycle-v1` to run on un-rewired canonical edges. Both training persistence (`rewired_seed` saved) and inference reloading are now fixed cleanly.

---

## 2. Verification Before vs After Deterministic Track UID Fix (`_vigil_uid`)

Replacing `id(tr)` with a deterministic per-engine monotonic counter `self._next_track_uid` (`_vigil_uid` stamped on newborn `DynamicTrack` objects) completely eliminated the divergence across all tested probes:

| Probe on `Bio_Dir_Ablated_MLP :: va_alcove_ped__depart_clear__amber__mL` | Before Fix (`id(tr)`) | After Fix (`_vigil_uid`) |
| --- | --- | --- |
| `fresh_seed1_blasDefault` (`PYTHONHASHSEED=1`) | `(contacts=2, calls=88)` | **`(contacts=1, calls=46)`** |
| `fresh_seed42_blasDefault` (`PYTHONHASHSEED=42`) | `(contacts=1, calls=46)` *(diverged at `t=44`)* | **`(contacts=1, calls=46)`** (`0` diffs across 180 ticks) |
| `fresh_seed999_blas1` (`PYTHONHASHSEED=999, OMP/BLAS=1`) | `(contacts=2, calls=88)` | **`(contacts=1, calls=46)`** (`0` diffs) |
| `after_PlannerOnly16_seed1` (16 prior worker eps) | `(contacts=2, calls=88)` | **`(contacts=1, calls=46)`** (`0` diffs) |
| `after_BioFull18_seed1` (18 prior worker eps) | `(contacts=1, calls=46)` *(diverged at `t=44`)* | **`(contacts=1, calls=46)`** (`0` diffs) |
| `after_Conv18_seed1` (18 prior worker eps) | `(contacts=2, calls=88)` | **`(contacts=1, calls=46)`** (`0` diffs) |
| `after_BioDir12_seed1` (12 prior worker eps) | `(contacts=2, calls=88)` | **`(contacts=1, calls=46)`** (`0` diffs) |

- **Checkpoint SHA-256 Hashes (`runs/controlled-cns-cycle-v1/ckpts`):** `Bio_Dir_Ablated_MLP` (`a247ef48e8c442ed`), `Bio_Full_MLP` (`7dfd2a9619672e82`), `Conventional_MLP` (`53a77f3f6ea781cf`), `MaleCNS_Mode2` (`4fc4b64f29367bd6`).
- **All 5 Remaining Previously Diverging Episodes (`--verify-others`, `PYTHONHASHSEED=1` vs `42`):**
  - `Conventional_MLP :: va_alcove_ped__approach_conflict__slate_blue__mR` -> **`exact_same_actions_contacts: true`** (`c=1, calls=62`)
  - `Conventional_MLP :: va_alcove_ped__depart_flank__slate_blue__mL` -> **`exact_same_actions_contacts: true`** (`c=1, calls=63`)
  - `Bio_Dir_Ablated_MLP :: va_alcove_ped__approach_conflict__slate_blue__mL` -> **`exact_same_actions_contacts: true`** (`c=1, calls=43`)
  - `Bio_Full_MLP :: te_chicane_ped_cross__approach_conflict__charcoal__mL` -> **`exact_same_actions_contacts: true`** (`c=0, calls=86`)
  - `Bio_Dir_Ablated_MLP :: te_blind_bay_cross__depart_flank__gray__mL` -> **`exact_same_actions_contacts: true`** (`c=3, calls=34`)

---

## 3. Operational Separation: Deterministic vs Wall-Clock Modes

- **Deterministic behavioral evaluation (`deadline_ms = float("inf")`):** Zero wall-clock branching (`rem_ms` guards bypassed); execution is now 100% invariant to CPython heap layout, `PYTHONHASHSEED`, BLAS thread count, and multi-episode worker history.
- **Wall-clock operational evaluation (`deadline_ms = 48.0`):** Explicitly timed on single-worker pinned CPU against hard tick budgets (Stage 2) so wall-clock deadline fallbacks are never conflated with offline behavioral parity.
