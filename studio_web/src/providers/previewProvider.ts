import {
  CONTRACT_VERSION,
  type CommandAck,
  type CommandError,
  type CommandPayload,
  type ControlMode,
  type EntityDynamicState,
  type EnvironmentManifest,
  type RoverAction,
  type RunStatus,
  type SceneEntitySpec,
  type SimulationCapabilities,
  type TelemetryFrame,
} from "../contract/types";
import type { ProviderListener, SimulationProvider } from "./provider";

interface PreviewObstacleRuntime {
  spec: SceneEntitySpec;
  pos: [number, number, number];
  vel: [number, number, number];
  yaw: number;
  phase: number;
  dir: 1 | -1;
}

const PREVIEW_SCENES: Record<string, EnvironmentManifest> = {
  urban_campus_crossing: {
    type: "environment_manifest",
    scene_id: "urban_campus_crossing",
    display_name: "Urban Campus Quad Crossing (Visual Preview)",
    arena_bounds_pb: { x_min: -3.5, x_max: 4.5, y_min: -3.5, y_max: 3.5 },
    terrain_bump_std_m: 0.003,
    friction_mu: 0.65,
    ambient_lux: 10000,
    goal_pb: [1.45, 0.0],
    goal_tol_m: 0.1,
    entities: [
      {
        entity_id: "ped_0",
        kind: "pedestrian",
        label: "Crossing Pedestrian A",
        navigation_relevant: true,
        position_pb: [0.95, 0.35, 0.0],
        quaternion_pb: [0, 0, -0.7071, 0.7071],
        geometry: { shape: "cylinder", radius_m: 0.12, height_m: 1.08, material_hint: "pedestrian_navy" },
        motion_spec: { kind: "linear_patrol", axis: "y", speed_m_s: 0.42, span_m: 0.85, direction: -1 },
      },
      {
        entity_id: "cart_0",
        kind: "cart",
        label: "Campus Utility Cart",
        navigation_relevant: true,
        position_pb: [1.65, -0.55, 0.28],
        quaternion_pb: [0, 0, 0.7071, 0.7071],
        geometry: { shape: "box", half_extents_m: [0.16, 0.14, 0.28], material_hint: "cart_amber" },
        motion_spec: { kind: "linear_patrol", axis: "y", speed_m_s: 0.26, span_m: 0.75, direction: 1 },
      },
      {
        entity_id: "bollard_static_0",
        kind: "static_obstacle",
        label: "Crosswalk Barrier Block",
        navigation_relevant: true,
        position_pb: [0.68, 0.24, 0.12],
        quaternion_pb: [0, 0, 0, 1],
        geometry: { shape: "box", half_extents_m: [0.05, 0.05, 0.12], rgba: [0.85, 0.28, 0.12, 1] },
        motion_spec: null,
      },
    ],
  },
  active_escape_threat: {
    type: "environment_manifest",
    scene_id: "active_escape_threat",
    display_name: "Active Escape Approaching-Threat Arena (Visual Preview)",
    arena_bounds_pb: { x_min: -3.5, x_max: 4.5, y_min: -3.5, y_max: 3.5 },
    terrain_bump_std_m: 0.003,
    friction_mu: 0.65,
    ambient_lux: 10000,
    goal_pb: [1.35, 0.0],
    goal_tol_m: 0.1,
    entities: [
      {
        entity_id: "threat_0",
        kind: "cart",
        label: "Approaching Threat Cart",
        navigation_relevant: true,
        position_pb: [1.15, 0.55, 0.28],
        quaternion_pb: [0, 0, -0.7071, 0.7071],
        geometry: { shape: "box", half_extents_m: [0.16, 0.14, 0.28], rgba: [0.92, 0.2, 0.16, 1] },
        motion_spec: { kind: "linear_patrol", axis: "y", speed_m_s: 0.52, span_m: 0.75, direction: -1 },
      },
    ],
  },
  industrial_warehouse: {
    type: "environment_manifest",
    scene_id: "industrial_warehouse",
    display_name: "Industrial Warehouse Forklift Passage (Visual Preview)",
    arena_bounds_pb: { x_min: -3.5, x_max: 4.5, y_min: -3.5, y_max: 3.5 },
    terrain_bump_std_m: 0.004,
    friction_mu: 0.55,
    ambient_lux: 250,
    goal_pb: [1.55, 0.0],
    goal_tol_m: 0.1,
    entities: [
      {
        entity_id: "forklift_0",
        kind: "forklift",
        label: "Crossing Warehouse Forklift",
        navigation_relevant: true,
        position_pb: [1.05, -0.45, 0.0],
        quaternion_pb: [0, 0, 0.7071, 0.7071],
        geometry: { shape: "box", half_extents_m: [0.24, 0.18, 0.38] },
        motion_spec: { kind: "linear_patrol", axis: "y", speed_m_s: 0.36, span_m: 0.75, direction: 1 },
      },
      {
        entity_id: "pallet_static_0",
        kind: "static_obstacle",
        label: "Occluded Crate Stack",
        navigation_relevant: true,
        position_pb: [0.75, -0.26, 0.18],
        quaternion_pb: [0, 0, 0, 1],
        geometry: { shape: "box", half_extents_m: [0.14, 0.14, 0.18], material_hint: "crate" },
        motion_spec: null,
      },
    ],
  },
};

/**
 * Standalone Preview Provider implements the typed contract without inventing biological/neural signals.
 * All neural, occupancy, and inference latencies remain strictly null so preview visuals cannot be
 * misread as live autonomous computation.
 */
export class StandalonePreviewProvider implements SimulationProvider {
  public readonly mode = "preview" as const;
  public readonly statusBanner = "VISUAL PREVIEW — PHYSICS BACKEND DISCONNECTED";

  private listener: ProviderListener | null = null;
  private timerId: ReturnType<typeof setInterval> | null = null;
  private playbackRate = 1.0;

  private activeSceneId = "urban_campus_crossing";
  private controlMode: ControlMode = "autonomous";
  private controllerId = "preview_demo_patrol";
  private status: RunStatus = "running";

  private tick = 0;
  private simTime = 0;
  private roverPos: [number, number, number] = [0, 0, 0.05];
  private roverYaw = 0;
  private roverSpeed = 0;
  private roverTurn = 0;
  private goalPb: [number, number] = [1.45, 0.0];
  private manualAction: RoverAction = "forward";
  private manualHoldTicks = 0;
  private goalDwellTicks = 0;
  private contacts = 0;
  private obsCounter = 1;
  private obstacles: PreviewObstacleRuntime[] = [];

  private getCapabilities(): SimulationCapabilities {
    return {
      contract_version: CONTRACT_VERSION,
      pybullet_live: false,
      gpu_cuda_available: false,
      supported_scenes: Object.keys(PREVIEW_SCENES),
      supported_controllers: [
        {
          id: "preview_demo_patrol",
          label: "Visual Demo Cruise (Preview Only — No AI)",
          validation_status: "diagnostic_only",
          uses_biological_network: false,
          available: true,
          notes: "Presentation waypoint cruise while PyBullet backend is disconnected. Neural signals remain null.",
        },
        {
          id: "preview_manual_drive",
          label: "Visual Preview Manual Drive (WASD)",
          validation_status: "diagnostic_only",
          uses_biological_network: false,
          available: true,
          notes: "Client-side manual drive preview only. Neural and PyBullet physics channels remain null.",
        },
        {
          id: "p710_baseline",
          label: "P7.10 Frozen Operational Baseline (Requires Backend)",
          validation_status: "frozen_validated",
          uses_biological_network: false,
          available: false,
          notes: "Requires live PyBullet Python server.",
        },
        {
          id: "malecns_v2_mode3",
          label: "MaleCNS V2 Mode 3 (Requires Backend)",
          validation_status: "diagnostic_only",
          uses_biological_network: true,
          available: false,
          notes: "Requires live PyBullet + PyTorch backend.",
        },
      ],
      supports_manual_control: true,
      supports_goal_reposition: true,
      supports_obstacle_spawn: true,
      supports_dynamic_config: true,
      supports_occupancy_grid: false,
      supports_predicted_trajectories: false,
      supports_neural_telemetry: false,
      supports_malecns_activations: false,
      max_camera_fps: 0,
    };
  }

  async connect(listener: ProviderListener): Promise<void> {
    this.listener = listener;
    this.loadScene(this.activeSceneId);
    listener.onConnectionChange?.(false, this.statusBanner);
    listener.onHandshake?.(this.getCapabilities(), this.buildManifest());
    this.startLoop();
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
  }

  private loadScene(sceneId: string): void {
    const base = PREVIEW_SCENES[sceneId] ?? PREVIEW_SCENES.urban_campus_crossing;
    this.activeSceneId = base.scene_id;
    this.tick = 0;
    this.simTime = 0;
    this.roverPos = [0, 0, 0.05];
    this.roverYaw = 0;
    this.roverSpeed = 0;
    this.roverTurn = 0;
    this.goalPb = [...base.goal_pb];
    this.manualAction = this.controlMode === "autonomous" ? "forward" : "brake";
    this.goalDwellTicks = 0;
    this.contacts = 0;
    this.status = "running";
    this.obstacles = base.entities.map((spec) => ({
      spec: structuredClone(spec),
      pos: [...spec.position_pb],
      vel: [0, 0, 0],
      yaw: 0,
      phase: 0,
      dir: spec.motion_spec?.direction ?? 1,
    }));
  }

  private buildManifest(): EnvironmentManifest {
    const base = PREVIEW_SCENES[this.activeSceneId] ?? PREVIEW_SCENES.urban_campus_crossing;
    return {
      ...base,
      goal_pb: [...this.goalPb],
      entities: this.obstacles.map((o) => structuredClone(o.spec)),
    };
  }

  private startLoop(): void {
    if (this.timerId !== null) globalThis.clearInterval(this.timerId);
    this.timerId = globalThis.setInterval(() => {
      if (this.status === "running") {
        this.stepSimulation();
      } else {
        this.emitFrame();
      }
    }, 50);
  }

  private stepSimulation(): void {
    const dt = 0.05 * this.playbackRate;
    this.tick += 1;
    this.simTime += dt;

    let targetSpeed = 0;
    let targetTurn = 0;

    if (this.controlMode === "manual") {
      const targets: Record<RoverAction, [number, number]> = {
        forward: [0.35, 0],
        slow: [0.12, 0],
        brake: [0, 0],
        left: [0, 1.0],
        right: [0, -1.0],
      };
      if (this.manualHoldTicks > 0) {
        this.manualHoldTicks -= 1;
      } else {
        this.manualAction = "brake";
      }
      [targetSpeed, targetTurn] = targets[this.manualAction];
    } else {
      // Visual Demo Cruise (non-neural): drives smoothly toward goal & yields for crossing actors in preview
      const dx = this.goalPb[0] - this.roverPos[0];
      const dy = this.goalPb[1] - this.roverPos[1];
      const distToGoal = Math.hypot(dx, dy);

      if (distToGoal <= 0.12) {
        this.manualAction = "brake";
        this.goalDwellTicks += 1;
        if (this.goalDwellTicks >= 24) {
          // Reset cleanly to start of showcase lane for continuous 3D demo loop
          this.goalDwellTicks = 0;
          this.roverPos = [0, 0, 0.05];
          this.roverYaw = 0;
          this.roverSpeed = 0;
          this.roverTurn = 0;
        }
      } else {
        this.goalDwellTicks = 0;
        let blockedAhead = false;
        let steerAvoid = 0;
        for (const ob of this.obstacles) {
          const rx = ob.pos[0] - this.roverPos[0];
          const ry = ob.pos[1] - this.roverPos[1];
          const fwdProj = rx * Math.cos(this.roverYaw) + ry * Math.sin(this.roverYaw);
          const latProj = -rx * Math.sin(this.roverYaw) + ry * Math.cos(this.roverYaw);
          if (fwdProj > 0.08 && fwdProj < 0.62 && Math.abs(latProj) < 0.34) {
            if (fwdProj < 0.36 && Math.abs(latProj) < 0.22) blockedAhead = true;
            else steerAvoid = latProj >= 0 ? -0.65 : 0.65;
          }
        }
        const desiredYaw = Math.atan2(dy, dx);
        const yawErr = Math.atan2(Math.sin(desiredYaw - this.roverYaw), Math.cos(desiredYaw - this.roverYaw));
        if (blockedAhead) {
          this.manualAction = "slow";
          targetSpeed = 0.08;
          targetTurn = steerAvoid;
        } else if (Math.abs(yawErr) > 0.35) {
          this.manualAction = yawErr > 0 ? "left" : "right";
          targetSpeed = 0.14;
          targetTurn = Math.sign(yawErr) * 0.95;
        } else {
          this.manualAction = "forward";
          targetSpeed = 0.34;
          targetTurn = Math.max(-0.9, Math.min(0.9, yawErr * 1.4 + steerAvoid));
        }
      }
    }

    this.roverSpeed += (targetSpeed - this.roverSpeed) * Math.min(1, dt * 12);
    this.roverTurn = targetTurn;
    this.roverYaw += this.roverTurn * dt;
    this.roverPos[0] = Math.max(-3.2, Math.min(4.2, this.roverPos[0] + this.roverSpeed * Math.cos(this.roverYaw) * dt));
    this.roverPos[1] = Math.max(-3.2, Math.min(3.2, this.roverPos[1] + this.roverSpeed * Math.sin(this.roverYaw) * dt));

    // Animate preview dynamic actors smoothly without asserting biological reasoning
    for (const ob of this.obstacles) {
      const ms = ob.spec.motion_spec;
      if (!ms) continue;
      const spd = ms.speed_m_s ?? 0.35;
      const span = ms.span_m ?? 0.75;
      if (ms.kind === "linear_patrol") {
        const axis = ms.axis === "x" ? 0 : 1;
        const anchor = ob.spec.position_pb[axis];
        ob.pos[axis] += ob.dir * spd * dt;
        if (ob.pos[axis] >= anchor + span) {
          ob.pos[axis] = anchor + span;
          ob.dir = -1;
        } else if (ob.pos[axis] <= anchor - span) {
          ob.pos[axis] = anchor - span;
          ob.dir = 1;
        }
        ob.vel = axis === 0 ? [ob.dir * spd, 0, 0] : [0, ob.dir * spd, 0];
        ob.yaw = axis === 0 ? (ob.dir > 0 ? 0 : Math.PI) : (ob.dir > 0 ? Math.PI / 2 : -Math.PI / 2);
      } else if (ms.kind === "lemniscate") {
        ob.phase += spd * dt;
        const th = ob.phase;
        const r = span;
        const denom = 1 + Math.sin(th) ** 2;
        const nx = ob.spec.position_pb[0] + (r * Math.cos(th)) / denom;
        const ny = ob.spec.position_pb[1] + (r * Math.sin(th) * Math.cos(th)) / denom;
        ob.vel = [(nx - ob.pos[0]) / Math.max(dt, 1e-4), (ny - ob.pos[1]) / Math.max(dt, 1e-4), 0];
        ob.pos[0] = nx;
        ob.pos[1] = ny;
        ob.yaw = Math.atan2(ob.vel[1], ob.vel[0]);
      }
    }

    this.emitFrame();
  }

  private emitFrame(): void {
    const halfYaw = this.roverYaw * 0.5;
    const goalDist = Math.hypot(this.goalPb[0] - this.roverPos[0], this.goalPb[1] - this.roverPos[1]);
    const entities: EntityDynamicState[] = this.obstacles.map((o) => {
      const hy = o.yaw * 0.5;
      return {
        entity_id: o.spec.entity_id,
        kind: o.spec.kind,
        position_pb: [...o.pos],
        quaternion_pb: [0, 0, Math.sin(hy), Math.cos(hy)],
        linear_velocity_pb: [...o.vel],
        angular_velocity_pb: [0, 0, 0],
        gait_phase_rad: o.spec.kind === "pedestrian" ? this.simTime * 5.0 : null,
      };
    });

    const frame: TelemetryFrame = {
      type: "telemetry_frame",
      contract_version: CONTRACT_VERSION,
      tick: this.tick,
      sim_time_s: Number(this.simTime.toFixed(3)),
      server_timestamp_ms: Date.now(),
      status: this.status,
      control_mode: this.controlMode,
      controller_id: this.controllerId,
      scene_id: this.activeSceneId,
      rover: {
        entity_id: "rover_0",
        kind: "rover",
        position_pb: [...this.roverPos],
        quaternion_pb: [0, 0, Math.sin(halfYaw), Math.cos(halfYaw)],
        linear_velocity_pb: [this.roverSpeed * Math.cos(this.roverYaw), this.roverSpeed * Math.sin(this.roverYaw), 0],
        angular_velocity_pb: [0, 0, this.roverTurn],
        wheel_angles_rad: null,
        joint_angles_rad: null,
        gait_phase_rad: null,
      },
      goal_pb: [...this.goalPb],
      goal_distance_m: Number(goalDist.toFixed(4)),
      goal_reached: goalDist <= 0.1,
      action_command: this.manualAction,
      action_reason: "visual_preview_no_backend",
      body_contact_active: false,
      total_contact_events: this.contacts,
      recent_collisions: [],
      entities,
      observation: {
        frame_index: null,
        capture_s: null,
        delivery_s: null,
        frame_valid: false,
        frame_age_s: null,
        camera_health: "unavailable",
        camera_width: 128,
        camera_height: 96,
        camera_vfov_deg: 66.0,
        rgb_jpeg_base64: null,
        whisker_left: false,
        whisker_right: false,
        brightness: null,
        contrast: null,
        imu_gyro_z_rad_s: null,
        imu_gyro_y_rad_s: null,
        imu_accel_x_m_s2: null,
        encoder_speed_m_s: null,
      },
      occupancy: null,
      predicted_trajectories: null,
      neural: null,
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
    const request_id = `preview-${Date.now()}-${Math.random().toString(16).slice(2, 6)}`;
    const ack = (message: string): CommandAck => ({
      type: "command_ack",
      request_id,
      command: payload.command,
      ok: true,
      tick: this.tick,
      message,
    });

    switch (payload.command) {
      case "start":
      case "resume":
        this.status = "running";
        this.emitFrame();
        return ack("Preview simulation running.");
      case "pause":
        this.status = "paused";
        this.emitFrame();
        return ack("Preview simulation paused.");
      case "reset":
        this.loadScene(this.activeSceneId);
        this.listener?.onManifest?.(this.buildManifest());
        this.emitFrame();
        return ack("Preview scene reset.");
      case "step": {
        const n = Math.max(1, payload.count ?? 1);
        for (let i = 0; i < n; i++) this.stepSimulation();
        return ack(`Stepped preview ${n} tick(s).`);
      }
      case "select_scene":
        this.loadScene(payload.scene_id);
        this.listener?.onManifest?.(this.buildManifest());
        this.emitFrame();
        return ack(`Selected scene ${this.activeSceneId}.`);
      case "reposition_goal":
        this.goalPb = [payload.goal_pb[0], payload.goal_pb[1]];
        this.listener?.onManifest?.(this.buildManifest());
        this.emitFrame();
        return ack(`Goal set to (${this.goalPb[0].toFixed(2)}, ${this.goalPb[1].toFixed(2)}) m.`);
      case "spawn_obstacle": {
        const id = `custom_${payload.kind}_${this.obsCounter++}`;
        const spec: SceneEntitySpec = {
          entity_id: id,
          kind: payload.kind,
          label: `Custom ${payload.kind} #${this.obsCounter - 1}`,
          navigation_relevant: true,
          position_pb: [payload.position_pb[0], payload.position_pb[1], payload.kind === "pedestrian" ? 0 : 0.14],
          quaternion_pb: [0, 0, 0, 1],
          geometry: {
            shape: payload.kind === "pedestrian" ? "cylinder" : "box",
            half_extents_m: payload.half_extents_m ?? [0.12, 0.12, 0.14],
            radius_m: 0.12,
            height_m: 1.05,
            rgba: [0.9, 0.45, 0.12, 1],
          },
          motion_spec:
            payload.motion_spec ??
            (payload.kind === "static_obstacle"
              ? null
              : { kind: "linear_patrol", axis: "y", speed_m_s: 0.4, span_m: 0.75, direction: -1 }),
        };
        this.obstacles.push({
          spec,
          pos: [...spec.position_pb],
          vel: [0, 0, 0],
          yaw: 0,
          phase: 0,
          dir: spec.motion_spec?.direction ?? 1,
        });
        this.listener?.onManifest?.(this.buildManifest());
        this.emitFrame();
        return ack(`Spawned ${id}.`);
      }
      case "remove_obstacle":
        this.obstacles = this.obstacles.filter((o) => o.spec.entity_id !== payload.entity_id);
        this.listener?.onManifest?.(this.buildManifest());
        this.emitFrame();
        return ack(`Removed ${payload.entity_id}.`);
      case "configure_moving_obstacle": {
        const ob = this.obstacles.find((o) => o.spec.entity_id === payload.entity_id);
        if (!ob) {
          return {
            type: "command_error",
            request_id,
            command: payload.command,
            ok: false,
            code: "ENTITY_NOT_FOUND",
            error: `Entity ${payload.entity_id} not found.`,
          };
        }
        if (payload.position_pb) {
          ob.spec.position_pb[0] = payload.position_pb[0];
          ob.spec.position_pb[1] = payload.position_pb[1];
          ob.pos[0] = payload.position_pb[0];
          ob.pos[1] = payload.position_pb[1];
        }
        if (ob.spec.motion_spec) {
          if (payload.speed_m_s !== undefined) ob.spec.motion_spec.speed_m_s = payload.speed_m_s;
          if (payload.direction !== undefined) {
            ob.spec.motion_spec.direction = payload.direction;
            ob.dir = payload.direction;
          }
          if (payload.span_m !== undefined) ob.spec.motion_spec.span_m = payload.span_m;
        }
        this.listener?.onManifest?.(this.buildManifest());
        this.emitFrame();
        return ack(`Configured ${payload.entity_id}.`);
      }
      case "select_controller":
        if (payload.controller_id !== "preview_manual_drive" && payload.controller_id !== "preview_demo_patrol") {
          return {
            type: "command_error",
            request_id,
            command: payload.command,
            ok: false,
            code: "CONTROLLER_UNAVAILABLE",
            error: "Autonomous PyBullet/MaleCNS controllers require live backend connection.",
          };
        }
        this.controllerId = payload.controller_id;
        this.controlMode = payload.controller_id === "preview_demo_patrol" ? "autonomous" : payload.mode;
        return ack(`Preview mode: ${payload.controller_id}.`);
      case "manual_control":
        this.controllerId = "preview_manual_drive";
        this.controlMode = "manual";
        this.manualAction = payload.action;
        this.manualHoldTicks = payload.hold_ticks ?? 8;
        this.emitFrame();
        return ack(`Manual action: ${payload.action}`);
    }
  }
}
