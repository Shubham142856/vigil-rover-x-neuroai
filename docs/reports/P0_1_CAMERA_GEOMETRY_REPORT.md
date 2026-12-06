# P0-1 Camera Geometry Consistency & Coordinate-Contract Report

## 1. Audited Camera Extrinsic & Intrinsic Contract

Audited source implementations:
- Physics render: `RealWorldEnv.render()` (`VIGIL_NEURO_FINAL/real_world_env.py:557-572`) and `RoverSim.camera_image()` (`VIGIL_NEURO_FINAL/rover_sim.py:56-62`).
- Noise & lens distortion: `RealSensorModel.camera()` (`VIGIL_NEURO_FINAL/real_sensor_model.py:100-165`), applying Brown-Conrady barrel distortion (`k1=-0.30, k2=+0.10`), rolling-shutter horizontal smear, and sensor noise when `sensor_noise=True`.
- Ground projection: `detect_column_ground_points()` (`VIGIL_NEURO_FINAL/p710_audit_observability.py:24-115`) and `SensorLocalOccupancyMap.update()` (`VIGIL_NEURO_FINAL/sensor_occupancy_map.py:218-255`).

### Root Interface Mismatch
- Both `RealWorldEnv.render()` and `RoverSim.camera_image()` construct the PyBullet view matrix using `eye = [x + 0.09*cos(yaw), y + 0.09*sin(yaw), 0.14]`, `target = [eye_x + cos(yaw), eye_y + sin(yaw), 0.10]`, and `up = [0, 0, 1]`.
- Therefore, the simulated camera is **horizon-stabilized** with a fixed downward optical tilt `cam_tilt_down = atan2(0.04, 1.0) ≈ 0.039979 rad (2.29°)` regardless of chassis pitch or IMU `gyro_y` noise.
- Meanwhile, `SensorLocalOccupancyMap.update()` integrated noisy `imu_gyro_y` (`0.90 * pitch_rad + gy * dt`) into `self.pitch_rad` (reaching `+0.1145 rad` on flat tiles) and added it onto `cam_tilt_down`, foreshortening wall projections into open floor space.

### Formal `CameraExtrinsicContract` (No Universal `pitch=0` Hardcoding)
- `stabilized_horizon = True` (current PyBullet render): projection uses `cam_tilt_down` directly (`effective_pitch = 0.0`), while retaining the calibrated 2.29° downward tilt.
- `stabilized_horizon = False` (future chassis-bolted physical camera): projection adds legitimate estimated chassis pitch (`effective_pitch = imu_integrated_pitch_rad`).

---

## 2. Task 2 Mathematical Geometry Validation

### 2A. Synthetic Ray-Plane Intersection (`P_w = C_w + lambda * R_wc K^-1 [u, v, 1]^T` vs Trig)
- Max forward-depth formula discrepancy across `z∈[0.25..1.80]m`, `u∈[16..112]`, `h∈[0.12..0.18]m`: **`4.44e-16 m`**.
- Max lateral cosine-slant approximation residual (`detect_column_ground_points` uses `z_cam*(cx-u)/fx` instead of `(lam)*(cx-u)/fx`): **`0.0045 m`** (max at steep near-range corners).

| Spurious Pitch Added to Stabilized Render (rad) | Signed Mean Err (m) | Abs Median Err (m) | Abs p95 Err (m) | Abs Worst Err (m) |
| --- | --- | --- | --- | --- |
| `-0.1200` | `+0.7307` | `0.1800` | `4.6936` | `5.0288` |
| `+0.0000` | `-0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `+0.0800` | `-0.3285` | `0.2208` | `0.9735` | `0.9871` |
| `+0.1145` | `-0.3999` | `0.2843` | `1.1317` | `1.1445` |
| `+0.1600` | `-0.4687` | `0.3510` | `1.2679` | `1.2794` |

### 2B. Physical PyBullet Rendered Depth Validation (Pitch vs Distortion Separated)
| Condition | N | Signed Mean Err (m) | Abs Mean Err (m) | Abs Median Err (m) | Abs p95 Err (m) | Abs Worst Err (m) |
| --- | --- | --- | --- | --- | --- | --- |
| `clean_pinhole_pitch0` | 15 | `+0.0645` | `0.0645` | `0.0613` | `0.1344` | `0.1344` |
| `noisy_distorted_pitch0` | 15 | `+0.0423` | `0.0563` | `0.0361` | `0.1344` | `0.1344` |
| `noisy_distorted_pitch_pos01145` | 15 | `-0.2847` | `0.2847` | `0.2112` | `0.6098` | `0.6098` |
| `noisy_distorted_unwarped_pitch0` | 15 | `+0.0717` | `0.0717` | `0.0811` | `0.1414` | `0.1414` |

### 2C. Direct Reproduction of Audited Funnel Phantom Wall Placements
- **`va_funnel_cross__depart_clear__high_vis_red__mL` @ tick 20 (`[31, 48]`):**
  - `occ_pitch_rad = 0.114541` | Evaluator static-wall optical depth min/median = `0.3865 m` / `0.45735 m`.
  - Baseline phantom writes to `[31, 48]`: `[(27, 0.29925, 0.0), (29, 0.30928, 0.0), (30, 0.30928, 0.0), (31, 0.31995, 0.0)]` (foreshortened into open corridor); P0-1 contracted writes to `[31, 48]`: `[]`.
- **`va_funnel_cross__approach_mid__gray__mL` @ tick 22 (`[36, 50]`):**
  - `occ_pitch_rad = 0.045315` | Evaluator static-wall optical depth min/median = `0.48899 m` / `0.5235 m`.
  - Baseline phantom writes to `[36, 50]`: `[(9, 0.36271, 0.0), (10, 0.37668, 0.0), (11, 0.37668, 0.0), (12, 0.37668, 0.0), (13, 0.37668, 0.0), (7, 0.34971, 0.025), (8, 0.34971, 0.025), (9, 0.36271, 0.025)]`; P0-1 contracted writes to `[36, 50]`: `[]`.

---

## 3. Matched Closed-Loop Evaluation (`runs/p01-camera-pitch-20261203-201803-069323`)

| Split / Controller | Baseline | Exp P0-1 (`effective_pitch=0`) | Delta / Notes |
| --- | --- | --- | --- |
| Funnel Vetoes (16 cases) | `16` blocked | **`4/16` cleared** (`newly_unsafe=0`) | Mean occ hit delta `-12.56`; static wall `[36,52]` preserved `(2->2)`; `12/16` still blocked |
| Static Chicane Holdout (16 cases, 80t) | `16/16` CF, `0` contacts | `16/16` CF, `0` contacts | Exact preservation of static navigation (`b1=16/16`, `b2=15/16`) |
| `Planner_Only` Val36 (`32` cross + `4` static) | `1/36` CF, `39` contacts | **`4/36` CF**, **`29` contacts** | `+3` alcove goals, `-10` contacts, delay `22.86->19.78`t; controls12 flat `9/12` (`0` contacts) |
| `Full_T4T5_rep0` Val36 (Frozen Weights) | `3/36` CF, `22` contacts | `3/36` CF, **`25` contacts** | Honest distribution-shift regression without retraining (`+2` `-2` val goals, `ctrl_ego_rot_1__mL` static contact `0->1`) |

## 4. Causal Isolation Conclusion & Next Step (`P0-2` Prep)
- `P0-1` isolates and proves that phantom IMU pitch integration caused `[31, 48]` and `[36, 50]` false corridor walls and `4/16` funnel vetoes while leaving `12/16` vetoes (`np.add.at` single-capture pileups up to `+19.8` + global `n_clip >= 35` free-ray cutout) intact.
- Camera distortion correction (`k1=-0.30, k2=+0.10` unwarping) stays isolated as a separate experimental factor documented in Table 2B.
- Next physical-interface factor (`P0-2`, kept unbundled): factorial comparison of **(a)** correlation-aware per-capture hit deduplication vs **(b)** local angular free-ray gating (removing the global `n_clip >= 35` FOV cutout).
