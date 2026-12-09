export type ScenarioId =
  | 'habitat-outpost'
  | 'jezero-chicane'
  | 'olympus-threat-loop'
  | 'gale-crater-survey';

export type DriveMode = 'autonomous' | 'manual';

export type CameraMode = 'orbit' | 'chase' | 'mast' | 'aerial';

export type EnvironmentCondition = 'daylight' | 'night' | 'glare' | 'dust';

export type InteractionTool =
  | 'navigate'
  | 'drop_boulder'
  | 'drop_barrier'
  | 'spawn_looming';

export type ObstacleKind =
  | 'boulder'
  | 'ridge'
  | 'habitat'
  | 'solar_array'
  | 'relay_dish'
  | 'cargo_module'
  | 'landing_pad'
  | 'moving_hazard';

export interface Vec2 {
  x: number;
  z: number;
}

export interface CraterDef {
  id: string;
  x: number;
  z: number;
  radius: number;
  depth: number;
  rimHeight: number;
}

export interface ObstacleDef {
  id: string;
  label: string;
  kind: ObstacleKind;
  x: number;
  z: number;
  radius: number;
  height: number;
  rotationY?: number;
  /** Optional patrol waypoints for dynamic moving hazards */
  patrol?: Vec2[];
  patrolSpeed?: number;
}

export interface WaypointDef {
  id: string;
  label: string;
  x: number;
  z: number;
  type: 'science' | 'relay' | 'chicane_gate' | 'landing_pad';
}

export interface ScenarioConfig {
  id: ScenarioId;
  name: string;
  region: string;
  description: string;
  difficulty: 'Standard' | 'Precision' | 'Dynamic' | 'Survey';
  arenaRadius: number;
  startPosition: Vec2;
  startHeadingRad: number;
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  fogColor: string;
  skyTopColor: string;
  skyHorizonColor: string;
  terrainTint: string;
  terrainRoughnessScale: number;
  craters: CraterDef[];
  obstacles: ObstacleDef[];
  waypoints: WaypointDef[];
}

export type CandidateActionName =
  | 'forward'
  | 'arc_left'
  | 'arc_right'
  | 'pivot_left'
  | 'pivot_right'
  | 'reverse';

export interface FootprintCandidateDiagnostic {
  action: CandidateActionName;
  allowed: boolean;
  sweptFree: boolean;
  estimatedClearanceM: number;
  score: number;
  rejectedBy: string | null;
}

export interface DetectedObject {
  id: string;
  label: string;
  kind: ObstacleKind | 'waypoint_beacon';
  worldX: number;
  worldY: number;
  worldZ: number;
  radius: number;
  height: number;
  distanceM: number;
  bearingDeg: number;
  confidence: number;
  lplc2Threat: number;
  closingSpeedMps: number;
  threatLevel: 'clear' | 'caution' | 'critical';
  inCameraFov: boolean;
  screenX?: number;
  screenY?: number;
  screenW?: number;
  screenH?: number;
}

export interface LidarRaySample {
  angleRad: number;
  distanceM: number;
  hit: boolean;
  hitKind: ObstacleKind | 'terrain' | 'none';
}

export interface TelemetryFrame {
  timestampMs: number;
  simTimeSec: number;
  scenarioId: ScenarioId;
  driveMode: DriveMode;
  navState:
    | 'autonomous_cruise'
    | 'evading_looming_threat'
    | 'chicane_precision'
    | 'replanning_path'
    | 'manual_override'
    | 'mission_complete'
    | 'paused';
  selectedAction: CandidateActionName;
  x: number;
  y: number;
  z: number;
  headingDeg: number;
  pitchDeg: number;
  rollDeg: number;
  speedMps: number;
  steeringDeg: number;
  minClearanceM: number;
  lplc2PeakThreat: number;
  powerDrawW: number;
  batteryPct: number;
  distanceTraveledM: number;
  waypointsCompleted: number;
  totalWaypoints: number;
  activeWaypointLabel: string;
  detectedCount: number;
  criticalThreatCount: number;
  goalDistanceM: number;
  whiskerLeft: boolean;
  whiskerRight: boolean;
  t4t5MotionActivity: number;
  loomingActivity: number;
  cxHeadingActivity: number;
  dnReadoutActivity: number;
  environmentCondition: EnvironmentCondition;
  opticalConfidence: number;
  customHurdleCount: number;
  /** 16x16 flattened ego-centric spatial memory cells: -1=unknown, 0=free, 0..1=occupied, 1..2=threat */
  spatialMemoryGrid: number[];
  candidates: FootprintCandidateDiagnostic[];
  detections: DetectedObject[];
  lidarSamples: LidarRaySample[];
}

export interface TelemetryHistoryPoint {
  t: number;
  speed: number;
  clearance: number;
  threat: number;
  powerW: number;
  t4t5: number;
  looming: number;
  cxHeading: number;
  dnReadout: number;
}

export interface MissionRunSummary {
  id: string;
  name: string;
  scenarioId: ScenarioId;
  scenarioName: string;
  createdAt: string;
  durationSec: number;
  distanceM: number;
  avgSpeedMps: number;
  minClearanceM: number;
  peakLplc2Threat: number;
  detectionsLogged: number;
  waypointsCompleted: number;
  totalWaypoints: number;
  status: 'Completed' | 'Active Snapshot' | 'Benchmark';
  notes: string;
  frames?: Array<{
    t: number;
    x: number;
    z: number;
    speed: number;
    clearance: number;
    threat: number;
    action: CandidateActionName;
  }>;
}

export interface PlannerEvaluateRequest {
  scenarioId: ScenarioId;
  roverX: number;
  roverZ: number;
  headingRad: number;
  targetX: number;
  targetZ: number;
  dynamicObstacles?: Array<{
    id: string;
    x: number;
    z: number;
    vx: number;
    vz: number;
    radius: number;
  }>;
}

export interface PlannerEvaluateResponse {
  scenarioId: ScenarioId;
  computedAt: string;
  computeTimeMs: number;
  recommendedAction: CandidateActionName;
  path: Vec2[];
  candidates: FootprintCandidateDiagnostic[];
  lplc2PeakThreat: number;
  pathLengthM: number;
}

// === Real Trained NeuroAI Model & PyBullet Replay Contracts ===

export type NeuroModelId =
  | 'p710_bio_modular'
  | 'e3_relational'
  | 'e3_conventional'
  | 'e3_random_enc';

export interface NeuroActionScore {
  action: string;
  pRisk: number;
  predProg: number;
  predGain: number;
  utility: number;
  horizons?: number[];
  vetoed: boolean;
}

export interface NeuroInferRequest {
  modelId: NeuroModelId;
  featHistory24: number[][];
  state73: number[];
  candidates11: Array<{ action: string; features: number[] }>;
}

export interface NeuroInferResponse {
  modelId: NeuroModelId;
  weightFile: string;
  inferenceMs: number;
  recommendedAction: string;
  actions: NeuroActionScore[];
  connectomeActivity?: {
    lc4Mean: number;
    lplc2Mean: number;
    dnp01Mean: number;
    peakActivation: number;
    topSample: number[];
  };
  latentNorm?: number;
  latentSample?: number[];
}

export interface PyBulletTraceFrame {
  tick: number;
  action: string;
  reason: string;
  pose: [number, number, number];
  u_roi: number;
  bio13: number[];
  plan: string;
}

export interface PyBulletReplaySummary {
  id: string;
  model: string;
  family: string;
  pair_id: string;
  variant: string;
  seed: number;
  cf_arm: string;
  goal: boolean;
  collisions: number;
  along_goal_m: number;
  dist_to_goal_m: number;
  ticks_used: number;
  observed_reveal: boolean;
  first_reveal_tick: number | null;
  delta_u_roi: number;
  p95_ms: number;
  mean_ms: number;
  missed_50ms: number;
  traceFrames: number;
}

export interface PyBulletReplayDetail {
  id: string;
  summary: Omit<PyBulletReplaySummary, 'id' | 'traceFrames'>;
  trace: PyBulletTraceFrame[];
}

export interface NeuroModelCard {
  id: NeuroModelId;
  name: string;
  weightFile: string;
  architecture: string;
  deviceTrained: string;
  headlineMetric: string;
}

export interface NeuroBenchmarksPayload {
  repoUrl: string;
  loadedModels: NeuroModelCard[];
  connectome: {
    escape: {
      cell_types: Record<string, number>;
      version: string;
      selected_nodes: number;
      retained_edges: number;
      connection_sha256: string;
    };
    compass: {
      cell_types: Record<string, number>;
      version: string;
      selected_nodes: number;
      retained_edges: number;
      connection_sha256: string;
    };
  };
  p710Metrics: {
    device: string;
    cuda_name: string;
    elapsed_s: number;
    train_n: number;
    val_n: number;
    test_n: number;
    seeds: Record<
      string,
      {
        best_val_loss: number;
        test_risk_acc: number;
        test_risk_brier: number;
        test_cum04_mae: number;
        test_prog_mae: number;
        test_du_mae: number;
      }
    >;
  };
  p710MatchedEval: Record<
    string,
    {
      n: number;
      body_collisions: number;
      collision_free_goals: number;
      permanent_stalls: number;
      mean_dist_m: number;
      ctrl_p95_ms_max: number;
    }
  >;
  p700ReportDev: Record<string, Record<string, { body_collisions: number; collision_free_goal_completion: number; permanent_stall: number; mean_dist_m: number; n: number }>>;
  p700Training: {
    device: string;
    epochs: number;
    trainRows: Record<string, number>;
    valRows: Record<string, number>;
  };
  e3TrainSummary: {
    device_name: string;
    elapsed_s: number;
    models: Array<{
      mode: string;
      val_loss: number;
      val_risk_ap: number;
      val_prog_pearson: number;
      val_gain_pearson: number;
      val_util_pearson: number;
      mirror_mean_abs_diff_util: number;
    }>;
  };
}

export type MaleCnsVariantKey = 'mode3' | 'mode2' | 'relay_restored_3147';

export interface MaleCnsGraphNode {
  id: number;
  g: string;
  p: [number, number, number];
}

export interface MaleCnsGraphVariant {
  key: MaleCnsVariantKey;
  label: string;
  name: string;
  n_nodes: number;
  n_edges: number;
  n_sensory: number;
  n_readout: number;
  min_syn: number;
  group_counts: Record<string, number>;
  best_val_loss: number;
  val_brier_cal: number;
  val_ece_cal: number;
  g_ij_mean: number;
  nodes: MaleCnsGraphNode[];
  edges_sampled: Array<[number, number, number, number]>;
}

export interface MaleCnsPayload {
  source: string;
  fullTraced: {
    total_traced_neurons: number;
    directed_edges_min1: number;
    pathways: Record<string, { total_traced_nodes: number; known_sign_fraction: number }>;
    e6_findings: {
      variant_path_gain_ratio_t4t5: number;
      variant_path_gain_ratio_lc4: number;
      directional_readability_variant: number;
      directional_readability_mode3: number;
      disclaimer: string;
    };
  };
  groupMeta: Record<string, { label: string; color: string; center: [number, number, number] }>;
  anatomicalDatasets: Array<{
    id: string;
    network: string;
    neurons: number;
    directedEdges: number;
    note: string;
  }>;
  mode3: MaleCnsGraphVariant;
  variants: Record<MaleCnsVariantKey, MaleCnsGraphVariant>;
  v2Ablations: Array<{
    arm: string;
    seed: number;
    best_epoch: number;
    train_seconds: number;
    best_sel_goal_rate: number;
    best_sel_pair_rate: number;
  }>;
}


