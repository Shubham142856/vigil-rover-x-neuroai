# Shared Physical & Motion-Conditioned Predictive Belief Specification (Gates 3 & 5)

**Status:** Implemented and unit-tested in [predictive_belief_interface.py](file:///D:/rover/VIGIL_NEURO_FINAL/predictive_belief_interface.py) and [test_predictive_belief.py](file:///D:/rover/VIGIL_NEURO_FINAL/test_predictive_belief.py); reusing existing `P0-1 + P0_2b_LocalClear`, Phase D `ProbabilisticDynamicTracker` ([p712_phase_d_belief.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_d_belief.py)), `DualPathwayT4T5Vision` ([t4_t5_vision.py](file:///D:/rover/VIGIL_NEURO_FINAL/t4_t5_vision.py)), and `FactorizedSpatialBelief` ([spatial_belief_v2.py](file:///D:/rover/VIGIL_NEURO_FINAL/spatial_belief_v2.py)) cleanly without duplicating algorithms.

---

## 1. Unified Architecture & Non-Oracle Boundary

1. **Physical Perception Base (`P0-1 + P0_2b_LocalClear`):**
   - `ExperimentalP02OccupancyMap(p02_cfg=P0_2b_LocalClear)` uses camera-true horizon-stabilized pitch `0.0 rad` and keeps local `+-3 px` protections around hit/clipped columns without the global `n_clip >= 35` free-ray freeze.
   - Cell states remain canonical `{0: unknown/stale, 1: observed_free, 2: occupied}`. Static protection is never weakened to permit forward approvals.
2. **Bug Fixed in Reuse of Phase D `ProbabilisticDynamicTracker`:**
   - Audited `p712_phase_d_belief.py:143` passed noisy `occ_map.pitch_rad` into `detect_column_ground_points(...)`; `SharedPredictiveBeliefEngine` wraps camera detections through flat-horizon extrinsic contract (`_detect_flat_cam_pitch`) and passes `gyro_y = 0.0` to `DualPathwayT4T5Vision` when `stabilized_horizon=True`.
3. **Matched Comparison Arms (`conventional_kalman` vs `bio_motion_conditioned`):**
   - Identical inputs (`rgb`, `IMU`, `encoder`, `whiskers`, zero `ORACLE_KEYS`), identical `ProbabilisticDynamicTracker` clustering/Kalman propagation (`q_pos = 0.004`, `q_acc = 0.16`, `r_meas = 0.008`), identical downstream `predict_spacetime_risk(actions)`.
   - `conventional_kalman` confirms moving tracks (`w >= 0.45`) only after sustained displacement (`hits >= 3`, spawn displacement `>= 0.12 m`, `speed >= 0.25 m/s`).
   - `bio_motion_conditioned` conditions track dynamic confidence on calibrated external biological T4/T5 channels above the stationary-corridor floor (`res_e >= 2.2`, `|res_h| >= 1.6`, or `residual_lplc2 >= 0.30`; lowered displacement gate `>= 0.05 m`), while damping stationary wall jitter (`vx *= 0.20, vy *= 0.20`).
   - Both arms project only active confirmed dynamic tracks (`w >= 0.30`) with bounded position uncertainty tube `sigma_k = min(0.24 m, sqrt(var_pos + (k dt)^2 min(var_vel, 0.25)))` (`p712_phase_d_belief` / `predictive_belief_interface.py`).

---

## 2. Space-Time Prediction Equations & Interfaces

- **Eq. 2 (Separated Spatial Belief Channels `belief_channels`):**  
  `b_t(c) = [p_s(c), p_d(c), u(c), a(c)]`, where `p_s` is `80 x 63` `P0_2b_LocalClear` occupancy probability, `p_d` is current probabilistic union over conditioned dynamic Gaussian tracks `w_i * exp(-0.5 * d^2 / (var_pos + r_actor^2))`, `u` preserves `1.0 bit` on unknown/stale cells (`state == 0`), and `a` records cell age `[s]`.
- **Eq. 5 (Action-Conditioned Future Collision Risk `predict_spacetime_risk`):**  
  Over future horizon `H = 20` ticks (`1.00 s` @ `20 Hz`):
  - Propagates candidate rover pose `q_{t+k}^a` via calibrated differential-drive kinematics (`0.35 / 0.12 m/s`, `+-1.0 rad/s`, `|dv| <= 0.04 m/s`).
  - Propagates each dynamic track `x_k = x + vx*(k dt)`, `y_k = y + vy*(k dt)` with covariance radius `sigma_k = sqrt(var_pos + (k dt)^2 var_vel + 0.25 q_acc (k dt)^4)`.
  - Computes trajectory intersection risk `R_dyn(a) = 1 - prod_tr (1 - max_k p_hit(k, tr))` alongside conservative static map hits (`R_static`).
- **Compatible Learning Dimensions:**  
  Preserves backward-compatible `[155] + [14]` inputs for legacy checkpoints AND defines clean `PRED_STATE_DIM = 171` (`155 + 16 tk16`) & `PRED_CAND_DIM = 18` (`14 + 4 space-time R(a)` features) for future predictive MaleCNS / matched training.
