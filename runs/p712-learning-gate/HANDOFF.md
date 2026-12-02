# VIGIL-ROVER X — P7.12 Learning Gate Handoff

**Date:** 2026-12-02  
**Workspace:** `D:\rover`  
**Base Git Revision:** `9cf5fddf88c2b2c3d37104d20ae334a25c4baa74` (`main...origin/main`)  
**Gate Decision:** **RETAIN `lattice_sensor_only` (P7.10) / `MotionConfirmedPlanner` (P7.11) as operational reference; KEEP `final` partition (`871072..871095`) SEALED.**

---

## 1. What Ran (Commands, Elapsed Times, Exit Codes, Artifacts)

| Step | Command (from `D:\rover`) | Exit | Elapsed | Primary Output |
|---|---|---|---|---|
| Baseline repo check | `git status --short --branch; git rev-parse HEAD` | `0` | `<1s` | Git `9cf5fddf88c2b2c3d37104d20ae334a25c4baa74` |
| Hour 1 integrity & 1-sample trace | `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_learning_gate.py hour1` | `0` | `5.984 s` | `runs\p712-learning-gate\hour1_integrity.json` |
| Hour 2 1-episode smoke test | `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_decision_audit.py collect-split --split validation --limit 1 --workers 1 --out runs/p712-learning-gate/smoke_val` | `0` | `~5 s` | `lab_glass_wall 871048` (`7` decisions) |
| Hour 2 `validation` + `calibration` collection | `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_decision_audit.py collect-split --split validation --workers 6` & `--split calibration --workers 6` | `0` | `81.65 s` | `runs\p712-learning-gate\partitions\val.npz`, `cal.npz` |
| Hour 2 cross-partition leakage audit | `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_learning_gate.py hour2` | `0` | `0.264 s` | `runs\p712-learning-gate\partition_audit.json` |
| Hour 3 offline baselines (5-fold OOF + `val` + `cal`) | `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_models.py baselines` | `0` | `1.868 s` | `runs\p712-learning-gate\baselines.json`, `baseline_predictions.npz` |
| Hour 3 CUDA smoke training (`s7`, 3 epochs) | `python VIGIL_NEURO_FINAL\p712_train_neuro.py --smoke` | `0` | `7.84 s` | `runs\p712-learning-gate\train_run\smoke_weights.npz`, `smoke_metrics.json` |
| Hour 3 formal CUDA training (5-fold CV + 3-seed, 45 epochs) | `python VIGIL_NEURO_FINAL\p712_train_neuro.py --epochs 45` | `0` | `281.514 s` | `runs\p712-learning-gate\train_run\p712_weights.npz`, `metrics.json`, `train_oof_neuro.npz` |
| Hour 3 `p712_weights` + untrained evaluation | `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_models.py evaluate-neuro` | `0` | `2.591 s` | `runs\p712-learning-gate\neuro_eval.json`, `untrained_weights.npz` |
| PyTorch-to-NumPy parity verification | `C:\Users\shiva\...\python.exe` + `.\rover-python.ps1` parity check (`10` rows) | `0` | `~6 s` | `pytorch_vs_numpy_max_abs_diff = 1.73e-9` |
| Hour 4 4-way closed-loop comparison (`104` eps, `6` workers) | `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_closed_loop.py --workers 6` | `0` | `48.264 s` | `runs\p712-learning-gate\closed_loop_comparison.json` |
| Hour 4 forensic failure trace (`871068` + `70036`) | `.\rover-python.ps1 VIGIL_NEURO_FINAL\p712_closed_loop.py trace-failure` | `0` | `~15 s` | `runs\p712-learning-gate\failure_trace.json` |
| Hour 5 P7.10/P7.11/P7.12 regression suite | `.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_p71*.py" -v` | `0` | `4.43 s` (`2.258s` test) | `21/21` tests passing (`0` skips, `0` failures) |

---

## 2. What Changed (Files, Partitions, Targets, Hashes)

### Code & Protocol Files
- Modified: `VIGIL_NEURO_FINAL/p712_decision_audit.py` (`sha256: ccede03c7a2b802b6a3ddc8d3eccd9f21f5502f2f8c5b10ee20e7f1ca7c4ef1e`) — added `collect_manifest_split` (`collect-split` CLI) keeping `final` sealed unless `allow_final=True`.
- Added: `VIGIL_NEURO_FINAL/p712_learning_gate.py` (`sha256: ace78b07e23760b3729839ea23d3a18fdafd177e517dcbee9c38dd5c5159e137`) — Hour 1 integrity/end-to-end trace & Hour 2 cross-partition audit.
- Added: `VIGIL_NEURO_FINAL/p712_models.py` (`sha256: 66ccef4b7c07968cddc408eaad8c113b73aabde6492e5640e47399786838093b`) — protocol metrics, 5-fold episode-grouped CV baselines, untrained export, and portable checkpoint evaluation.
- Added: `VIGIL_NEURO_FINAL/p712_train_neuro.py` (`sha256: e62d0c7ad9ca3000067e8a6949ff34616f664c7fade3bee974e86a94b5289f04`) — audited `BioModularCUDA` trainer on RTX 4050 (`torch 2.5.1+cu121`) with train-only normalization and physical targets.
- Added: `VIGIL_NEURO_FINAL/p712_closed_loop.py` (`sha256: 4f88ba4fa942033a61e5fdf728e3fad230a2b893c7901b950f9730d550380103`) — 4-mode matched closed-loop causal comparison and `trace-failure` forensics.
- Added: `VIGIL_NEURO_FINAL/test_p712_learning_gate.py` (`sha256: 6cce06419eece0f60f58dfff2cbdb7c9c8d992bbe1bc89913d78a752ba1b5a10`) — unit tests for train integrity, `final` seal, episode fold isolation, and zero-positive `undefined` metrics.
- Added: `runs/p712-learning-gate/protocol.md` — frozen evaluation protocol + planned `dev_v2` supplement spec.
- Pre-existing untouched local edits preserved: `VIGIL_NEURO_FINAL/p710_collect_bio_dataset.py`, `p711_crossing_eval.py`, `p711_tick_timing.py`, `pilot_dataset_v3.py`, `docs/development-status.md`, `runs/p712-fallback/*`, `runs/p711-new-device/*`.

### Data Partitions & Input/Checkpoint Hashes
- `train` (`runs/p712-fallback/train.npz`, `sha256: 00f603dd189aa701b03119790d02a6a8f876e17eb71555ca32665f0638d8209a`): `48` episodes, `336` decisions, `1,680` rows, `132` protected contacts (`5` at start, `127` from clear start), `42` mixed decisions across `15` episodes, `278` all-contact-free, `16` all-contact (`7` episodes).
- `validation` (`runs/p712-learning-gate/partitions/val.npz`, `sha256: 676420aa2fef06705e5f2ae7c56df06977521f997ffd7c64f861d684c530fe5f`): `12` `lab_glass_wall` episodes (`871048..871059`), `84` decisions, `420` rows, `0` contacts, `0` mixed decisions.
- `calibration` (`runs/p712-learning-gate/partitions/cal.npz`, `sha256: 6885fc0d4b356e6a18fb823e74959587da8ee2ac4a5b6846b9bdf899589b5ca8`): `12` `warehouse_forklift_cross` episodes (`871060..871071`), `84` decisions, `420` rows, `0` contacts, `0` mixed decisions.
- `final` (`871072..871095`): **sealed — uncollected and uninspected**.
- Cross-partition leakage (`train`, `validation`, `calibration`): `0` shared `episode_id`s, `0` shared scenario families, `0` byte-identical `(24, 24)` `X` histories, `feat_v3[14]` max abs = `0.0`.
- Checkpoints:
  - Historical `runs/p710-gpu/p710_weights.npz`: `615e13970a95036ff38569f34d1a85d6797fc9d01f170c12d09c28118f0a9305`
  - New `runs/p712-learning-gate/train_run/p712_weights.npz`: `3af451989c6e7bfc7e517d7fe3d9e471cd040d62cda15af4783128a2e6bfdb50`
  - Untrained `runs/p712-learning-gate/train_run/untrained_weights.npz`: `a9d9390451701a9d0b9a2cc19e96b09b8de81401ebdf2b6d6e3d16216f474546`

### Physical Target Mapping (`BioModularCUDA`, `142,816` trainable params, `0.0` non-edge `theta.grad`)
- `out_r[:, 5]` -> `protected_body_contact` (6+42 tick protected brake)
- `out_r[:, :5]` -> `continue_risk_bins` (48-tick continuation horizons)
- `out_u[:, 0]` -> `protected_progress_m`
- `out_u[:, 1]` -> `signed_info_gain`
- `future_maneuver_availability` -> **pending** (no multi-step subsequent-branch labels in `train.npz`)

---

## 3. What the Evidence Supports

### Offline Comparison (5-Fold Episode-Grouped `train_oof` + Unseen `validation` & `calibration`)
| Model | `train_oof` Mixed (`n=42`, `15` eps) | `train_oof` Brier / BSS | `train_oof` AP / Recall@0.5 / FP@0.5 | `validation` (`0` pos) Brier / FP@0.5 | `calibration` (`0` pos) Brier / FP@0.5 |
|---|---|---|---|---|---|
| `train_prevalence` (`0.0786`) | `0/42` (`0.0%`, brake-tie `40/42`) | `0.0725` / `-0.002` | `0.095` / `0.0%` / `0` | `0.0062` / `0` | `0.0062` / `0` |
| `planner_proxy_risk` | `40/42` (`95.2%`) | `0.0845` / `-0.167` | `0.349` / `25.8%` / `52` | `0.3726` / `169` | `0.0310` / `11` |
| `logistic_action_l2` | `40/42` (`95.2%`) | `0.0625` / `+0.137` | `0.341` / `10.6%` / `22` | `0.2886` / `126` | `0.0728` / `36` |
| `historical_p710_bio` | `40/42` (`95.2%`) | `0.0876` / `-0.210` | `0.308` / `28.8%` / `89` | `0.3480` / `162` | `0.0137` / `0` |
| **`p712_bio_modular`** | **`40/42` (`95.2%`, CI `[0.871, 1.000]`)** | **`0.0328` / `+0.547`** | **`0.695` / `69.7%` / `27`** | **`0.0637` / `5`** | **`0.0761` / `47`** |
| `untrained_bio_modular` | `39/42` (`92.9%`) | `0.3118` / `-3.307` | `0.106` / `54.5%` / `1417` | `0.3638` / `396` | `0.2851` / `289` |

Note: On `validation` and `calibration`, recall, precision (where 0 predicted), AP, and mixed-decision selection are `undefined` because both splits contain `0` contacts in `TICKS = (8..56)`.

### Closed-Loop Matched Evaluation (`validation` @ `80t`, `calibration` @ `120t`, `train_diagnostic` @ `80t`)
| Mode | `validation` (`12` eps): Goals / Col | `calibration` (`12` eps): Goals / Col | `validation` Rank / Act Δ | `calibration` Rank / Act Δ | `train_diagnostic` (`2` eps): Goals / Col |
|---|---|---|---|---|---|
| `lattice_sensor_only` | `10/12` / `0` | `2/12` / `10` | `0` / `0` | `0` / `0` | `0/2` / `2` |
| `lattice_bio_untrained` | `8/12` / `0` | `1/12` / `10` | `12` / `12` | `12` / `12` | `0/2` / `3` |
| `lattice_bio_historical` | `10/12` / `0` | `3/12` / `9` | `6` / `2` | `12` / `12` | `0/2` / `2` |
| `lattice_bio_p712` | `10/12` / `0` | `1/12` / `11` | `5` / `3` | `12` / `12` | `0/2` / `2` |

- **3-level separation (seed `871000` tick `32` & closed-loop):** Checkpoint loaded (`615e139` / `3af4519`), prediction calls made (`neural_calls > 0`), candidate scores/rankings changed (`5/12` `validation`, `12/12` `calibration`), and executed actions changed (`3/12` `validation`, `12/12` `calibration`), **yet closed-loop safety did not improve** (`11` collisions vs `10` for `lattice_sensor_only` on `calibration`).
- **Concrete unseen failure trace (`warehouse_forklift_cross`, seed `871068`):** `lattice_sensor_only` completed the episode collision-free (`x_m = 1.5049 m`). `lattice_bio_p712` first diverged at **tick `26`** (`forward -> right`, where both branches were contact-free), delaying arrival so the rover met the crossing forklift at **ticks `99–108`**. By **tick `100`**, all 5 counterfactual actions already led to protected contact (`all_contact`), while `p712_r_prot` under-predicted risk (`0.163–0.261` across ticks `100–108`, a missed warning under unseen forklift family shift) inside a persistent forward lattice (`p7_1:persist`), colliding at **tick `108`**.
- **Training diagnostic (`seed=70036`):** On the seen training episode, `p712_r_prot` cleanly separated `forward` (`0.6723` at tick `28`, `0.6878` at tick `32`) from `left` (`0.1253` / `0.3700`) before all 5 actions became fatal by tick `36`, confirming strong in-distribution fit (`train_oof AP = 0.695`) that did not transfer to unseen `warehouse_forklift_cross`.

---

## 4. What Failed or Remains Unknown
- **Zero-positive offline holdout splits:** `validation` (`lab_glass_wall`) and `calibration` (`warehouse_forklift_cross`) produced `0/840` contacts in `TICKS = (8..56)` because forklift encounters happen at ticks `70..115` and `lab_glass_wall` stayed clear.
- **Negative closed-loop transfer:** `lattice_bio_p712` scored worse than `lattice_sensor_only` on `calibration` (`1/12` goals, `11` collisions vs `2/12` goals, `10` collisions).
- **Pending targets & tooling notes:**
  - `future_maneuver_availability`: `pending` (no subsequent-branching labels).
  - Kaggle CLI wrapper `.tools/kaggle-pilot.ps1` references `D:/rover/.venv` and `C:/Users/HP/.kaggle/access_token`, which do not exist on this host; local `NVIDIA GeForce RTX 4050 Laptop GPU` (`torch 2.5.1+cu121`) ran the formal training instead.
  - Proposed 12 custom IDE skills and `VIGIL Research MCP` do not exist on disk in `D:\rover`; `Context7` and `Scientific Literature` plugins are available in Marketplace if desired, not pre-installed.
  - Single-worker `50 ms` latency timing was not run for `lattice_bio_p712` because it is **rejected** for operational promotion; P7.11's verified single-worker result (`11.893 ms` worst p95, `0/1,760` missed deadlines in `runs/p711-new-device/MotionConfirmedPlanner-cache-check.json`) remains preserved.

---

## 5. Next Decision
1. **Operational reference:** Retain `lattice_sensor_only` (P7.10) and `MotionConfirmedPlanner` (P7.11); do **not** promote `p712_weights.npz`.
2. **Hold `final` sealed:** Do not run `final` (`871072..871095`) until out-of-family development includes informative mixed decisions.
3. **Next data collection:** Collect the separately versioned `dev_v2` panel (`872000..872023`, specified in `runs/p712-learning-gate/protocol.md` — `warehouse_forklift_cross` at ticks `64..112` + `looming_post` at ticks `16..56`) to capture dynamic crossing mixed decisions before another training iteration.
