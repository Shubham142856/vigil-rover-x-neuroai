/**
 * VIGIL Rover X — Authoritative Shared Backend Integration Contract (v1.0.0)
 * Mirrors docs/BACKEND_INTEGRATION_CONTRACT.md strictly.
 */
export const CONTRACT_VERSION = "1.0.0" as const;

export type Vec3 = [number, number, number];
export type QuatXYZW = [number, number, number, number];
export type RoverAction = "forward" | "slow" | "brake" | "left" | "right";
export type ControlMode = "autonomous" | "manual";
export type RunStatus = "idle" | "running" | "paused" | "completed" | "collided" | "error";

export interface ControllerDescriptor {
  id: string;
  label: string;
  validation_status: "frozen_validated" | "experimental" | "diagnostic_only";
  uses_biological_network: boolean;
  available: boolean;
  notes: string;
}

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

export type EntityKind =
  | "rover"
  | "static_obstacle"
  | "pedestrian"
  | "cart"
  | "forklift"
  | "wall"
  | "goal_marker";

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
  navigation_relevant: boolean;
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
  scene_id: string;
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
  wheel_angles_rad?: [number, number, number, number] | null;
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
  rgb_jpeg_base64: string | null;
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
  cells_b64: string;
}

export interface CandidateTrajectory {
  id: string;
  action_sequence: RoverAction[];
  points_pb: [number, number][];
  score: number | null;
  predicted_risk: number | null;
  selected: boolean;
  feasible: boolean;
}

export interface NeuralTelemetry {
  model_id: string | null;
  validation_status: "frozen_validated" | "experimental" | "diagnostic_only" | null;
  t4_t5_spatial_13: number[] | null;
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
    descending_readout: {
      go_logit: number | null;
      wait_logit: number | null;
      turn_bias: number | null;
    } | null;
  } | null;
}

export interface TimingTelemetry {
  physics_step_ms: number | null;
  camera_render_ms: number | null;
  neural_inference_ms: number | null;
  planner_ms: number | null;
  total_control_loop_ms: number | null;
  deadline_budget_ms: number;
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

export type SimulationMode = "live" | "preview" | "replay";
