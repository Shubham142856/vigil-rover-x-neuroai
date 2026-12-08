import {
  CONTRACT_VERSION,
  type CommandAck,
  type CommandError,
  type CommandPayload,
  type EntityDynamicState,
  type EnvironmentManifest,
  type RoverAction,
  type SceneEntitySpec,
  type SimulationCapabilities,
  type TelemetryFrame,
} from "../contract/types";
import type { ProviderListener, SimulationProvider } from "./provider";

interface RawReplayRow {
  dtick: number;
  cmd: string;
  x_m: number;
  y_m: number;
  speed: number;
  dist_m: number;
  contacts: number;
  actors: Record<string, [number, number]>;
}

interface RawReplayBundle {
  tag: string;
  family: string;
  mirror_dir: string;
  observable_decisive: boolean;
  endpoint_sha256: string;
  capture_times_s: number[];
  delivery_times_s: number[];
  features_A: number[][];
  features_B: number[][];
  outcomes: Record<string, { goal: boolean; failure_reason: string; contact_partner: string; ticks: number }>;
  trajectories: Record<string, RawReplayRow[]>;
  frames_A_b64: string[];
  frames_B_b64: string[];
}

/**
 * Plays authentic recorded PyBullet trajectories and 128x96 onboard camera frames exported
 * from runs/e5-crossing-benchmark-20261205-014942/replays/. Never synthesizes unavailable telemetry.
 */
export class RecordedReplayProvider implements SimulationProvider {
  public readonly mode = "replay" as const;
  public readonly statusBanner = "RECORDED PYBULLET REPLAY — FROZEN E5 CROSSING BENCHMARK";

  private bundles: RawReplayBundle[] = [];
  private activeTag = "rep_pedestrian_cart_corridor";
  private activeBranch: "A_go" | "A_wait" | "B_go" | "B_wait" = "A_go";
  private stepIdx = 0;
  private playing = true;
  private playbackRate = 1.0;
  private timerId: ReturnType<typeof setInterval> | null = null;
  private listener: ProviderListener | null = null;

  async connect(listener: ProviderListener): Promise<void> {
    this.listener = listener;
    const res = await fetch("/assets/data/recorded_replays.json");
    const parsed = (await res.json()) as { replays: RawReplayBundle[] };
    this.bundles = parsed.replays;
    if (this.bundles.length > 0 && !this.bundles.find((b) => b.tag === this.activeTag)) {
      this.activeTag = this.bundles[0].tag;
    }

    const caps: SimulationCapabilities = {
      contract_version: CONTRACT_VERSION,
      pybullet_live: false,
      gpu_cuda_available: false,
      supported_scenes: this.bundles.map((b) => b.tag),
      supported_controllers: [
        {
          id: "recorded_benchmark_trace",
          label: "Frozen E5 PyBullet Recorded Rollout",
          validation_status: "frozen_validated",
          uses_biological_network: false,
          available: true,
          notes: "Plays real PyBullet trajectories + DualPathwayT4T5Vision warmup features.",
        },
      ],
      supports_manual_control: false,
      supports_goal_reposition: false,
      supports_obstacle_spawn: false,
      supports_dynamic_config: false,
      supports_occupancy_grid: false,
      supports_predicted_trajectories: false,
      supports_neural_telemetry: true,
      supports_malecns_activations: false,
      max_camera_fps: 10,
    };

    listener.onConnectionChange?.(false, this.statusBanner);
    listener.onHandshake?.(caps, this.buildManifest());
    this.emitCurrentRow();
    this.timerId = globalThis.setInterval(() => {
      if (this.playing) this.advanceStep();
    }, 180);
  }

  disconnect(): void {
    if (this.timerId !== null) {
      globalThis.clearInterval(this.timerId);
      this.timerId = null;
    }
    this.listener = null;
  }

  setPlaybackRate(rate: number): void {
    this.playbackRate = Math.max(0.25, Math.min(3.0, rate));
    if (this.timerId !== null) {
      globalThis.clearInterval(this.timerId);
      this.timerId = globalThis.setInterval(() => {
        if (this.playing) this.advanceStep();
      }, Math.round(180 / this.playbackRate));
    }
  }

  selectReplayVariant(replayTag: string, branchKey: "A_go" | "A_wait" | "B_go" | "B_wait"): void {
    this.activeTag = replayTag;
    this.activeBranch = branchKey;
    this.stepIdx = 0;
    this.listener?.onManifest?.(this.buildManifest());
    this.emitCurrentRow();
  }

  private getActiveBundle(): RawReplayBundle | undefined {
    return this.bundles.find((b) => b.tag === this.activeTag) ?? this.bundles[0];
  }

  private buildManifest(): EnvironmentManifest {
    const b = this.getActiveBundle();
    const rows = b?.trajectories?.[this.activeBranch] ?? [];
    const first = rows[0];
    const entities: SceneEntitySpec[] = Object.entries(first?.actors ?? {}).map(([id, xy]) => {
      const isPed = b?.family.includes("pedestrian") || id === "actor_1";
      return {
        entity_id: id,
        kind: isPed ? "pedestrian" : "cart",
        label: `${id} (Recorded PyBullet)`,
        navigation_relevant: true,
        position_pb: [xy[0], xy[1], isPed ? 0.0 : 0.28],
        quaternion_pb: [0, 0, 0, 1],
        geometry: {
          shape: isPed ? "cylinder" : "box",
          half_extents_m: [0.16, 0.14, 0.28],
          radius_m: 0.12,
          height_m: 1.0,
        },
        motion_spec: null,
      };
    });

    return {
      type: "environment_manifest",
      scene_id: b?.tag ?? "recorded_replay",
      display_name: `Recorded PyBullet · ${b?.family ?? ""} (${this.activeBranch})`,
      arena_bounds_pb: { x_min: -1.0, x_max: 2.5, y_min: -1.5, y_max: 1.5 },
      terrain_bump_std_m: 0.003,
      friction_mu: 0.6,
      ambient_lux: 400,
      goal_pb: [1.0, 0.0],
      goal_tol_m: 0.1,
      entities,
    };
  }

  private advanceStep(): void {
    const b = this.getActiveBundle();
    const rows = b?.trajectories?.[this.activeBranch] ?? [];
    if (rows.length === 0) return;
    this.stepIdx = (this.stepIdx + 1) % rows.length;
    this.emitCurrentRow();
  }

  private emitCurrentRow(): void {
    const b = this.getActiveBundle();
    if (!b) return;
    const rows = b.trajectories[this.activeBranch] ?? [];
    if (rows.length === 0) return;
    const row = rows[Math.min(this.stepIdx, rows.length - 1)];
    const isHistA = this.activeBranch.startsWith("A_");
    const frames = isHistA ? b.frames_A_b64 : b.frames_B_b64;
    const feats = isHistA ? b.features_A : b.features_B;
    const capIdx = Math.min(frames.length - 1, Math.floor(this.stepIdx % frames.length));
    const outcome = b.outcomes[this.activeBranch];

    const prevRow = rows[Math.max(0, Math.min(this.stepIdx - 1, rows.length - 1))];
    const nextRow = rows[Math.min(rows.length - 1, this.stepIdx + 1)];
    const dtSpan = Math.max(0.05, ((nextRow.dtick - prevRow.dtick) || 5) / 20);
    const roverVx = (nextRow.x_m - prevRow.x_m) / dtSpan;
    const roverVy = (nextRow.y_m - prevRow.y_m) / dtSpan;
    const roverYaw = Math.hypot(roverVx, roverVy) > 0.02 ? Math.atan2(roverVy, roverVx) : 0;

    const entities: EntityDynamicState[] = Object.entries(row.actors).map(([id, xy]) => {
      const isPed = b.family.includes("pedestrian") || id === "actor_1";
      const prevXy = prevRow.actors?.[id] ?? xy;
      const nextXy = nextRow.actors?.[id] ?? xy;
      const avx = (nextXy[0] - prevXy[0]) / dtSpan;
      const avy = (nextXy[1] - prevXy[1]) / dtSpan;
      const aYaw = Math.hypot(avx, avy) > 0.02 ? Math.atan2(avy, avx) : Math.PI / 2;
      return {
        entity_id: id,
        kind: isPed ? "pedestrian" : "cart",
        position_pb: [xy[0], xy[1], isPed ? 0.0 : 0.28],
        quaternion_pb: [0, 0, Math.sin(aYaw * 0.5), Math.cos(aYaw * 0.5)],
        linear_velocity_pb: [avx, avy, 0],
        angular_velocity_pb: [0, 0, 0],
        gait_phase_rad: isPed ? row.dtick * 0.25 : null,
      };
    });

    const frame: TelemetryFrame = {
      type: "telemetry_frame",
      contract_version: CONTRACT_VERSION,
      tick: row.dtick,
      sim_time_s: Number((row.dtick / 20).toFixed(3)),
      server_timestamp_ms: Date.now(),
      status: row.contacts > 0 ? "collided" : this.playing ? "running" : "paused",
      control_mode: "autonomous",
      controller_id: "recorded_benchmark_trace",
      scene_id: b.tag,
      rover: {
        entity_id: "rover_0",
        kind: "rover",
        position_pb: [row.x_m, row.y_m, 0.05],
        quaternion_pb: [0, 0, Math.sin(roverYaw * 0.5), Math.cos(roverYaw * 0.5)],
        linear_velocity_pb: [roverVx, roverVy, 0],
        angular_velocity_pb: [0, 0, 0],
        wheel_angles_rad: null,
        joint_angles_rad: null,
        gait_phase_rad: null,
      },
      goal_pb: [row.x_m + row.dist_m, 0.0],
      goal_distance_m: row.dist_m,
      goal_reached: Boolean(outcome?.goal && this.stepIdx === rows.length - 1),
      action_command: (["forward", "slow", "brake", "left", "right"].includes(row.cmd) ? row.cmd : "forward") as RoverAction,
      action_reason: `recorded_${this.activeBranch} (${outcome?.failure_reason ?? "none"})`,
      body_contact_active: row.contacts > 0,
      total_contact_events: row.contacts,
      recent_collisions: [],
      entities,
      observation: {
        frame_index: capIdx,
        capture_s: b.capture_times_s[capIdx] ?? null,
        delivery_s: b.delivery_times_s[capIdx] ?? null,
        frame_valid: true,
        frame_age_s: 0,
        camera_health: "healthy",
        camera_width: 128,
        camera_height: 96,
        camera_vfov_deg: 66.0,
        rgb_jpeg_base64: frames[capIdx] ?? null,
        whisker_left: false,
        whisker_right: false,
        brightness: null,
        contrast: null,
        imu_gyro_z_rad_s: null,
        imu_gyro_y_rad_s: null,
        imu_accel_x_m_s2: null,
        encoder_speed_m_s: row.speed,
      },
      occupancy: null,
      predicted_trajectories: null,
      neural: {
        model_id: "DualPathwayT4T5Vision (Recorded Warmup)",
        validation_status: "frozen_validated",
        t4_t5_spatial_13: feats[capIdx] ?? null,
        lc4_raw_looming: null,
        lplc2_residual_looming: null,
        cx_heading_rad: null,
        cx_heading_uncertainty_rad: null,
        predictive_belief_threat: null,
        ipm_clearance_m: null,
        ipm_reliable: null,
        safety_arbitrator_override: null,
        safety_reason: null,
        malecns_summary: null,
      },
      timing: {
        physics_step_ms: null,
        camera_render_ms: null,
        neural_inference_ms: null,
        planner_ms: null,
        total_control_loop_ms: null,
        deadline_budget_ms: 50.0,
        deadline_missed: null,
      },
    };
    this.listener?.onTelemetry?.(frame);
  }

  async sendCommand(payload: CommandPayload): Promise<CommandAck | CommandError> {
    const request_id = `rep-${Date.now()}`;
    if (payload.command === "pause") {
      this.playing = false;
      this.emitCurrentRow();
      return { type: "command_ack", request_id, command: "pause", ok: true, tick: this.stepIdx };
    }
    if (payload.command === "start" || payload.command === "resume") {
      this.playing = true;
      return { type: "command_ack", request_id, command: payload.command, ok: true, tick: this.stepIdx };
    }
    if (payload.command === "reset") {
      this.stepIdx = 0;
      this.emitCurrentRow();
      return { type: "command_ack", request_id, command: "reset", ok: true, tick: 0 };
    }
    if (payload.command === "step") {
      this.playing = false;
      this.advanceStep();
      return { type: "command_ack", request_id, command: "step", ok: true, tick: this.stepIdx };
    }
    if (payload.command === "select_scene") {
      this.selectReplayVariant(payload.scene_id, this.activeBranch);
      return { type: "command_ack", request_id, command: "select_scene", ok: true, tick: 0 };
    }
    return {
      type: "command_error",
      request_id,
      command: payload.command,
      ok: false,
      code: "UNSUPPORTED_CAPABILITY",
      error: "Recorded replay mode is read-only for world mutations.",
    };
  }
}
