# VIGIL Rover X — Shared Frontend / Backend Integration Contract (`v1.0.0`)

**Status:** Authoritative Interface Specification (P0)  
**Frontend Owner (Antigravity):** `C:\Users\shiva\Downloads\rover\rover\studio_web\`  
**Backend Owner (Claude Code):** `VIGIL_NEURO_FINAL/studio_backend/` (using `D:\rover` or isolated module/worktree)  
**Frozen Research Baseline:** `real_world_env.py`, P7.10 checkpoints, E.6 artifacts, MaleCNS checkpoints, and sealed seeds (`871072..871095`) MUST remain unmodified.

---

## 1. Fundamental Invariants & Separation Rules

1. **Physics Authority:** All authoritative entity transforms (`position_m`, `quaternion_xyzw`, velocities, wheel/joint states), collision events, controller actions, and biological/neural signals originate **exclusively from PyBullet (`RealWorldEnv` / server step loop)** on the Python backend.
2. **Evaluator Isolation (Zero Leakage):** Evaluator-only ground-truth objects (`evaluator_truth`) are strictly separated from `sensor_observation` and **MUST NEVER** enter autonomous controller inputs (`p710_baseline`, `ExperimentalE4G2Planner`, MaleCNS, etc.). Frontend rendering camera (`1280x720..3840x2160`) is purely presentation-only and MUST NEVER be described or fed as the onboard controller observation (`128x96` `ER_TINY_RENDERER` RGB).
3. **Missing vs. Fabricated Telemetry:** Any unsupported signal, offline sensor, or uncomputed neural pathway MUST be returned as `null` (or omitted with explicit `capabilities` / channel validity flags). Never synthesize random values, fake risk scores, or procedural brain spikes as scientific data.
4. **Mode Clarity:**
   - `live`: Connected to FastAPI + WebSocket backend over `ws://127.0.0.1:8765/ws/telemetry` & `http://127.0.0.1:8765/api/v1/...`.
   - `preview`: Standalone frontend visual preview provider (`VISUAL PREVIEW — PHYSICS BACKEND DISCONNECTED`). No biological/autonomous intelligence claims.
   - `replay`: Plays deterministic recorded session bundles (e.g., frozen E5/P7.10 JSON/NPZ exports) with verified step timestamps.

---

## 2. Coordinate Systems, Units, Quaternions & Camera Intrinsics

| Quantity | PyBullet Backend (`frame: "pybullet_z_up"`) | Three.js Frontend (`frame: "three_y_up"`) | Exact Mapping (`det = +1` proper rotation) |
| --- | --- | --- | --- |
| Axes | `+X` forward, `+Y` left, `+Z` up | `+X` forward, `+Y` up, `+Z` right | `(x, z, -y)_three = (x, y, z)_pb` |
| Position units | meters (`m`) | meters (`m`) | `[p.x, p.z, -p.y]` |
| Quaternion order | `[qx, qy, qz, qw]` (`xyzw`) | `[qx, qy, qz, qw]` (`xyzw`) | `[q[0], q[2], -q[1], q[3]]` |
| Linear velocity | `[vx, vy, vz]` (`m/s`) | `[vx, vz, -vy]` (`m/s`) | `[v[0], v[2], -v[1]]` |
| Angular velocity | `[wx, wy, wz]` (`rad/s`) | `[wx, wz, -wy]` (`rad/s`) | `[w[0], w[2], -w[1]]` |
| Heading (`yaw_rad`) | CCW around `+Z` (`0` = `+X`, `+pi/2` = `+Y`) | Rotation around `+Y` (`rotation.y = yaw_rad`) | Identity scalar value |
| Time | Simulation seconds `sim_time_s` (`tick / 20.0`), UTC epoch ms for latency | Monotonic sync | `CTRL_HZ = 20`, `PHYS_HZ = 120`, `CAM_HZ = 10` |

### Onboard Controller Camera & Rover Geometry (`real_world_env.py`)
- **Rover Chassis:** `0.20 m (L) x 0.16 m (W) x 0.10 m (H)` (`halfExtents = [0.10, 0.08, 0.05]`), center height `0.05 m`, mass `1.0 kg`, effective wheel radius `0.032 m`, wheelbase `0.14 m`.
- **Onboard Camera Mount:** Eye offset `[+0.09, 0.0, 0.14]` relative to rover pose, forward target `[+1.09, 0.0, 0.10]` (`~2.29 deg` pitch down).
- **Camera Intrinsics:** `width = 128`, `height = 96`, `vfov_deg = 66.0`, `aspect = 1.3333333` (`hfov_deg ≈ 81.8°`), `near_m = 0.015`, `far_m = 8.0`.
- **Front Whisker Rays:** Two lateral tactile rays at `y = ±0.07 m`, `z = 0.06 m`, spanning forward `x ∈ [0.101, 0.20] m`.
- **Action Space (`RoverAction`):** `"forward"` (`0.35 m/s`), `"slow"` (`0.12 m/s`), `"brake"` (`0.0 m/s`), `"left"` (`+1.0 rad/s`), `"right"` (`-1.0 rad/s`).

---

## 3. Transport & Endpoints

- **Base HTTP REST:** `http://127.0.0.1:8765/api/v1`
  - `GET /health` -> service liveness, supported protocol version, Python/PyBullet/PyTorch availability
  - `GET /capabilities` -> full `SimulationCapabilities` payload
  - `GET /scenes` -> available `EnvironmentManifest[]` definitions
  - `POST /commands` -> synchronous fallback for `CommandRequest` -> `CommandResponse`
- **WebSocket Stream:** `ws://127.0.0.1:8765/ws/telemetry`
  - **Server -> Client frames:** `handshake`, `environment_manifest`, `telemetry_frame`, `entity_delta`, `command_ack`, `command_error`, `heartbeat`
  - **Client -> Server frames:** `hello`, `command`

---

## 4. Versioned TypeScript Interfaces (`CONTRACT_VERSION = "1.0.0"`)

```ts
export const CONTRACT_VERSION = "1.0.0" as const;

export type Vec3 = [number, number, number];
export type QuatXYZW = [number, number, number, number];
export type RoverAction = "forward" | "slow" | "brake" | "left" | "right";
export type ControlMode = "autonomous" | "manual";
export type RunStatus = "idle" | "running" | "paused" | "completed" | "collided" | "error";

export interface SimulationCapabilities {
  contract_version: typeof CONTRACT_VERSION;
  pybullet_live: boolean;
  gpu_cuda_available: boolean;
  supported_scenes: string[];
  supported_controllers: ControllerDescriptor[];
  supports_manual_control: boolean;
  supports_goal_reposition: boolean;
  supports_obstacle_spawn: boolean;
  supports_dynamic_config: boolean;
  supports_occupancy_grid: boolean;
  supports_predicted_trajectories: boolean;
  supports_neural_telemetry: boolean;
  supports_malecns_activations: boolean;
  max_camera_fps: number;
}

export interface ControllerDescriptor {
  id: string; // e.g. "p710_baseline", "e4_g2_planner", "malecns_v2_mode3", "manual"
  label: string;
  validation_status: "frozen_validated" | "experimental" | "diagnostic_only";
  uses_biological_network: boolean;
  available: boolean;
  notes: string;
}

export interface ServerHandshake {
  type: "handshake";
  contract_version: typeof CONTRACT_VERSION;
  session_id: string;
  server_time_ms: number;
  git_commit: string;
  capabilities: SimulationCapabilities;
  active_scene_id: string;
  active_controller_id: string;
}

export type EntityKind = "rover" | "static_obstacle" | "pedestrian" | "cart" | "forklift" | "wall" | "goal_marker";

export interface StaticGeometryShape {
  shape: "box" | "cylinder" | "sphere";
  half_extents_m?: Vec3;
  radius_m?: number;
  height_m?: number;
  rgba?: [number, number, number, number];
  material_hint?: string;
}

export interface SceneEntitySpec {
  entity_id: string;
  kind: EntityKind;
  label: string;
  navigation_relevant: boolean; // true = collides/renders in PyBullet physics
  position_pb: Vec3;
  quaternion_pb: QuatXYZW;
  geometry: StaticGeometryShape;
  motion_spec?: {
    kind: "linear_patrol" | "lemniscate" | "hinge";
    axis?: "x" | "y";
    speed_m_s?: number;
    span_m?: number;
    direction?: 1 | -1;
  } | null;
}

export interface EnvironmentManifest {
  type: "environment_manifest";
  scene_id: string; // e.g. "urban_campus_crossing", "industrial_warehouse", "corridor", "night_mode"
  display_name: string;
  arena_bounds_pb: { x_min: number; x_max: number; y_min: number; y_max: number };
  terrain_bump_std_m: number;
  friction_mu: number;
  ambient_lux: number;
  goal_pb: [number, number];
  goal_tol_m: number;
  entities: SceneEntitySpec[];
}

export interface EntityDynamicState {
  entity_id: string;
  kind: EntityKind;
  position_pb: Vec3;
  quaternion_pb: QuatXYZW;
  linear_velocity_pb: Vec3;
  angular_velocity_pb: Vec3;
  wheel_angles_rad?: [number, number, number, number] | null; // FL, FR, RL, RR
  joint_angles_rad?: Record<string, number> | null;
  gait_phase_rad?: number | null;
}

export interface SensorObservationPacket {
  frame_index: number | null;
  capture_s: number | null;
  delivery_s: number | null;
  frame_valid: boolean;
  frame_age_s: number | null;
  camera_health: "healthy" | "dropped" | "delayed" | "frozen" | "unavailable";
  camera_width: 128;
  camera_height: 96;
  camera_vfov_deg: 66.0;
  rgb_jpeg_base64: string | null; // Raw 128x96 PyBullet observation frame ONLY
  whisker_left: boolean;
  whisker_right: boolean;
  brightness: number | null;
  contrast: number | null;
  imu_gyro_z_rad_s: number | null;
  imu_gyro_y_rad_s: number | null;
  imu_accel_x_m_s2: number | null;
  encoder_speed_m_s: number | null;
}

export interface CollisionEvent {
  tick: number;
  sim_time_s: number;
  body_a: string;
  body_b: string;
  contact_point_pb: Vec3 | null;
  normal_impulse: number | null;
}

export interface OccupancyGridTelemetry {
  x_min_m: number;
  x_max_m: number;
  y_min_m: number;
  y_max_m: number;
  resolution_m: number;
  rows: number;
  cols: number;
  // Quantized uint8 array base64 or flat numbers: 0=unknown, 1=free, 2=occupied_static, 3=occupied_dynamic
  cells_b64: string;
}

export interface CandidateTrajectory {
  id: string;
  action_sequence: RoverAction[];
  points_pb: [number, number][]; // world XY in rover/world frame
  score: number | null;
  predicted_risk: number | null;
  selected: boolean;
  feasible: boolean;
}

export interface NeuralTelemetry {
  model_id: string | null;
  validation_status: "frozen_validated" | "experimental" | "diagnostic_only" | null;
  t4_t5_spatial_13: number[] | null; // DualPathwayT4T5Vision spatial_bio_13
  lc4_raw_looming: number | null;
  lplc2_residual_looming: number | null;
  cx_heading_rad: number | null;
  cx_heading_uncertainty_rad: number | null;
  predictive_belief_threat: number | null;
  ipm_clearance_m: number | null;
  ipm_reliable: boolean | null;
  safety_arbitrator_override: boolean | null;
  safety_reason: string | null;
  malecns_summary: {
    graph_variant: "mode3" | "mode2" | "relay_restored_3147" | null;
    n_active_nodes: number | null;
    population_mean_rates: Record<string, number | null> | null;
    descending_readout: { go_logit: number | null; wait_logit: number | null; turn_bias: number | null } | null;
  } | null;
}

export interface TimingTelemetry {
  physics_step_ms: number | null;
  camera_render_ms: number | null;
  neural_inference_ms: number | null;
  planner_ms: number | null;
  total_control_loop_ms: number | null;
  deadline_budget_ms: number; // e.g. 50.0 ms @ 20 Hz
  deadline_missed: boolean | null;
}

export interface TelemetryFrame {
  type: "telemetry_frame";
  contract_version: typeof CONTRACT_VERSION;
  tick: number;
  sim_time_s: number;
  server_timestamp_ms: number;
  status: RunStatus;
  control_mode: ControlMode;
  controller_id: string;
  scene_id: string;
  rover: EntityDynamicState;
  goal_pb: [number, number];
  goal_distance_m: number;
  goal_reached: boolean;
  action_command: RoverAction;
  action_reason: string | null;
  body_contact_active: boolean;
  total_contact_events: number;
  recent_collisions: CollisionEvent[];
  entities: EntityDynamicState[];
  observation: SensorObservationPacket;
  occupancy: OccupancyGridTelemetry | null;
  predicted_trajectories: CandidateTrajectory[] | null;
  neural: NeuralTelemetry | null;
  timing: TimingTelemetry;
  // Strictly isolated evaluator telemetry — MUST NOT feed any controller
  evaluator_truth?: {
    true_yaw_rad: number;
    true_speed_m_s: number;
    min_actor_clearance_m: number | null;
  } | null;
}

export type CommandPayload =
  | { command: "start" }
  | { command: "pause" }
  | { command: "resume" }
  | { command: "reset"; seed?: number }
  | { command: "step"; count?: number }
  | { command: "select_scene"; scene_id: string; seed?: number }
  | { command: "reposition_goal"; goal_pb: [number, number] }
  | {
      command: "spawn_obstacle";
      kind: "static_obstacle" | "pedestrian" | "cart" | "forklift";
      position_pb: [number, number];
      half_extents_m?: Vec3;
      motion_spec?: SceneEntitySpec["motion_spec"];
    }
  | { command: "remove_obstacle"; entity_id: string }
  | {
      command: "configure_moving_obstacle";
      entity_id: string;
      speed_m_s?: number;
      direction?: 1 | -1;
      span_m?: number;
      position_pb?: [number, number];
    }
  | { command: "select_controller"; controller_id: string; mode: ControlMode }
  | { command: "manual_control"; action: RoverAction; hold_ticks?: number };

export interface CommandRequest {
  type: "command";
  request_id: string;
  timestamp_ms: number;
  payload: CommandPayload;
}

export interface CommandAck {
  type: "command_ack";
  request_id: string;
  command: CommandPayload["command"];
  ok: true;
  tick: number;
  message?: string;
}

export interface CommandError {
  type: "command_error";
  request_id: string;
  command: CommandPayload["command"];
  ok: false;
  code:
    | "UNSUPPORTED_CAPABILITY"
    | "INVALID_PAYLOAD"
    | "ENTITY_NOT_FOUND"
    | "CONTROLLER_UNAVAILABLE"
    | "BACKEND_BUSY"
    | "INTERNAL_ERROR";
  error: string;
}
```

---

## 5. Matching JSON Wire Examples

### 5.1 Server Handshake
```json
{
  "type": "handshake",
  "contract_version": "1.0.0",
  "session_id": "vigil-pybullet-20261208-001",
  "server_time_ms": 1796754000120,
  "git_commit": "4977e84",
  "active_scene_id": "corridor",
  "active_controller_id": "p710_baseline",
  "capabilities": {
    "contract_version": "1.0.0",
    "pybullet_live": true,
    "gpu_cuda_available": true,
    "supported_scenes": ["urban_campus_crossing", "industrial_warehouse", "corridor", "warehouse_forklift_cross", "outdoor_pothole", "night_mode"],
    "supported_controllers": [
      {
        "id": "p710_baseline",
        "label": "P7.10 Frozen Operational Baseline",
        "validation_status": "frozen_validated",
        "uses_biological_network": false,
        "available": true,
        "notes": "Operational baseline verified 16/16 static navigation."
      },
      {
        "id": "e4_g2_planner",
        "label": "Experimental E4-G2 Motion Planner",
        "validation_status": "experimental",
        "uses_biological_network": true,
        "available": true,
        "notes": "Uses DualPathwayT4T5Vision, FactorizedSpatialBelief, and SensorLocalOccupancyMap."
      },
      {
        "id": "malecns_v2_mode3",
        "label": "MaleCNS V2 Mode 3 (1,674 neurons)",
        "validation_status": "diagnostic_only",
        "uses_biological_network": true,
        "available": false,
        "notes": "Research diagnostic; unavailable in live mode unless checkpoint enabled."
      }
    ],
    "supports_manual_control": true,
    "supports_goal_reposition": true,
    "supports_obstacle_spawn": true,
    "supports_dynamic_config": true,
    "supports_occupancy_grid": true,
    "supports_predicted_trajectories": true,
    "supports_neural_telemetry": true,
    "supports_malecns_activations": false,
    "max_camera_fps": 10
  }
}
```

### 5.2 Command Request & Acknowledgment
```json
{
  "type": "command",
  "request_id": "req-0042",
  "timestamp_ms": 1796754012340,
  "payload": {
    "command": "configure_moving_obstacle",
    "entity_id": "actor_0",
    "speed_m_s": 0.48,
    "direction": -1
  }
}
```
```json
{
  "type": "command_ack",
  "request_id": "req-0042",
  "command": "configure_moving_obstacle",
  "ok": true,
  "tick": 36,
  "message": "Updated actor_0 velocity to 0.48 m/s (dir=-1)."
}
```

### 5.3 Telemetry Frame (Excerpt)
```json
{
  "type": "telemetry_frame",
  "contract_version": "1.0.0",
  "tick": 36,
  "sim_time_s": 1.8,
  "server_timestamp_ms": 1796754012500,
  "status": "running",
  "control_mode": "autonomous",
  "controller_id": "p710_baseline",
  "scene_id": "corridor",
  "rover": {
    "entity_id": "rover_0",
    "kind": "rover",
    "position_pb": [0.542, -0.011, 0.05],
    "quaternion_pb": [0.0, 0.0, 0.014, 0.9999],
    "linear_velocity_pb": [0.348, 0.009, 0.0],
    "angular_velocity_pb": [0.0, 0.0, 0.02],
    "wheel_angles_rad": [16.94, 16.94, 16.94, 16.94],
    "joint_angles_rad": null,
    "gait_phase_rad": null
  },
  "goal_pb": [1.25, 0.0],
  "goal_distance_m": 0.708,
  "goal_reached": false,
  "action_command": "forward",
  "action_reason": "lattice_clear_forward",
  "body_contact_active": false,
  "total_contact_events": 0,
  "recent_collisions": [],
  "entities": [
    {
      "entity_id": "actor_0",
      "kind": "pedestrian",
      "position_pb": [1.05, 0.142, 0.45],
      "quaternion_pb": [0.0, 0.0, 0.7071, 0.7071],
      "linear_velocity_pb": [0.0, -0.41, 0.0],
      "angular_velocity_pb": [0.0, 0.0, 0.0],
      "gait_phase_rad": 2.34
    }
  ],
  "observation": {
    "frame_index": 18,
    "capture_s": 1.8,
    "delivery_s": 1.8,
    "frame_valid": true,
    "frame_age_s": 0.0,
    "camera_health": "healthy",
    "camera_width": 128,
    "camera_height": 96,
    "camera_vfov_deg": 66.0,
    "rgb_jpeg_base64": "<base64-encoded 128x96 PyBullet frame>",
    "whisker_left": false,
    "whisker_right": false,
    "brightness": 0.46,
    "contrast": 0.18,
    "imu_gyro_z_rad_s": 0.018,
    "imu_gyro_y_rad_s": -0.004,
    "imu_accel_x_m_s2": 0.09,
    "encoder_speed_m_s": 0.346
  },
  "occupancy": null,
  "predicted_trajectories": null,
  "neural": {
    "model_id": "p710_baseline",
    "validation_status": "frozen_validated",
    "t4_t5_spatial_13": null,
    "lc4_raw_looming": 0.041,
    "lplc2_residual_looming": 0.038,
    "cx_heading_rad": 0.028,
    "cx_heading_uncertainty_rad": 0.015,
    "predictive_belief_threat": 0.12,
    "ipm_clearance_m": 0.88,
    "ipm_reliable": true,
    "safety_arbitrator_override": false,
    "safety_reason": null,
    "malecns_summary": null
  },
  "timing": {
    "physics_step_ms": 2.1,
    "camera_render_ms": 1.4,
    "neural_inference_ms": null,
    "planner_ms": 3.2,
    "total_control_loop_ms": 6.7,
    "deadline_budget_ms": 50.0,
    "deadline_missed": false
  }
}
```
