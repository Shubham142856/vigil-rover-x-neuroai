# VIGIL-ROVER X — P7.12 Evaluation Protocol

- **Date frozen:** 2026-12-02 (frozen prior to collecting or inspecting `validation` or `calibration` outcomes)
- **Git revision at freeze:** `9cf5fddf88c2b2c3d37104d20ae334a25c4baa74`
- **Operational reference preserved:** P7.11 (`MotionConfirmedPlanner`, `11.893 ms` worst episode p95, `0/1,760` missed deadlines on Ryzen 7 7840HS) and P7.10 (`lattice_sensor_only`).

## 1. Splits & Leakage Rules
1. Episode assignments are fixed upfront in [`runs/p712-fallback/manifest.json`](../p712-fallback/manifest.json):
   - `train`: `corridor_pedestrian`, `close_static`, `close_occluded_hazard`, `open_healthy` (48 episodes, seeds `871000..871047`)
   - `validation`: `lab_glass_wall` (12 episodes, seeds `871048..871059`)
   - `calibration`: `warehouse_forklift_cross` (12 episodes, seeds `871060..871071`)
   - `final`: `blind_alcove_emergence`, `ramp_descent` (24 episodes, seeds `871072..871095`) — **sealed** unless informative `validation`/`calibration` evidence justifies unsealing after candidate freeze.
2. Whole episodes and scenario families stay disjoint across splits. Never move episodes across splits.
3. Inputs are strictly sensor-accessible `(24, 24)` histories from `extract_features_v3` with `feat_v3[14] = 0.0` (`time_s` masked). Exclude `episode_id`, `scenario`, `split`, `contact_at_start`, and future outcomes from features.
4. Fit normalization (`feat_mean`, `feat_std`), class weights, and prevalence baselines strictly on `train`.

## 2. Target Definitions
- **Primary safety target (`protected_body_contact`):** Binary body contact during the 6-tick executed action followed by 42 ticks of `"brake"` (48 ticks = 2.40 s total).
- **Pre-existing danger separation:** Track `contact_at_start` separately from `protected_body_contact & ~contact_at_start` (contact first occurring after branch start) and validate `protected_time_to_contact_s` (`0.0` when `contact_at_start`, in `(0, 2.40]` when new contact occurs, `NaN` when contact-free).
- **Continuation horizon labels (`continue_risk_bins`):** 48-tick uninterrupted action horizons `{0.10, 0.30, 0.60, 1.20, 2.40} s` describing a different intervention than 6+42 protected braking; never conflate with `protected_body_contact`.
- **Observation ambiguity:** Evaluated separately via paired identical-history / differing-outcome probes; does not replace physical contact labels.

## 3. Offline Metrics & Tie-Break Rules
1. **Primary decision metric (Mixed-Outcome Selection):**
   - Evaluated exclusively on **mixed-outcome decisions** (decisions with `1..4` contact-producing actions and `1..4` contact-free alternatives).
   - Pick **one** action per decision by minimizing predicted `protected_body_contact` probability `p_hat(a)`.
   - **Fixed tie-break rule:** Minimize `(round(p_hat, 12), action_idx)` using the canonical `ACTIONS` index order `("forward", "slow", "brake", "left", "right")` so constant predictors cannot claim credit via a hidden brake bias; report `brake`-first tie-break separately as a diagnostic alongside constant baselines.
   - Report exact `numerator / denominator` and `distinct_episodes`.
2. **Stratified reporting:**
   - Score `all_contact_free` and `all_contact` decisions separately from `mixed` decisions.
3. **Row-level calibration & discrimination:**
   - Report `recall`, `precision`, `false_negatives` (`FN`), `average_precision` (`AP`), `brier`, and `brier_skill_score` (`BSS = 1 - brier / brier_train_prevalence`).
   - Explicitly mark any metric as `"undefined"` when its denominator is zero (e.g., `recall` or `AP` with `0` positives; `precision` with `0` predicted positives).
   - Report episode-clustered bootstrap 95% CIs where `distinct_episodes >= 6`; otherwise mark episode CI `"insufficient_episodes"`.

## 4. Closed-Loop & Reproducibility Requirements
1. Record separately for every neural-enabled run: (a) checkpoint loaded & SHA-256, (b) `neural_calls` and first tick where candidate rankings changed, and (c) first tick where executed action changed + restored-state branch comparison from that exact tick.
2. Independent simulations may use up to 8 workers; controller latency checks vs `50 ms` deadline must use `--workers 1`.

## 5. Planned `dev_v2` Informative Development Supplement (Pending Collection)
Because `validation` (`lab_glass_wall`, ticks `8..56`) and `calibration` (`warehouse_forklift_cross`, ticks `8..56`) yielded `0` protected contacts and `0` mixed-outcome decisions, future offline development must use a **separately versioned `dev_v2` panel** without moving episodes across `manifest.json` splits or unsealing `final`:
- **Reserved `dev_v2` seeds:** `872000..872023` (`24` episodes, strictly disjoint from `871000..871095`).
- **Sampling rules:**
  - `warehouse_forklift_cross` (`real_world`, `12` episodes `872000..872011`, `max_steps=120`, ticks `(64, 72, 80, 88, 96, 104, 112)`) — captures the actual forklift crossing encounter window.
  - `looming_post` (`rover_sim`, `12` episodes `872012..872023`, `max_steps=64`, ticks `(16, 24, 32, 40, 48, 56)`) — provides out-of-family static-post mixed-outcome decisions while leaving `final` (`blind_alcove_emergence`, `ramp_descent`) sealed.
