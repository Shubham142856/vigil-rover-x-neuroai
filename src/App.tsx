import { useCallback, useEffect, useRef, useState } from 'react';
import {
  RotateCcw,
  Play,
  Pause,
  Square,
  Maximize2,
  Minimize2,
  Activity,
  Network,
  BarChart3,
  Compass,
  SlidersHorizontal,
  Cpu,
  Eye,
  Mountain,
  Sun,
  Moon,
  Sparkles,
  Wind,
  Plus,
  Trash2,
  AlertTriangle,
} from 'lucide-react';
import { SCENARIOS, SCENARIO_LIST } from './shared/scenarios.ts';
import type {
  CameraMode,
  DriveMode,
  EnvironmentCondition,
  InteractionTool,
  MaleCnsPayload,
  MissionRunSummary,
  NeuroBenchmarksPayload,
  NeuroInferResponse,
  NeuroModelId,
  PlannerEvaluateResponse,
  PyBulletReplayDetail,
  PyBulletReplaySummary,
  PyBulletTraceFrame,
  ScenarioId,
  TelemetryFrame,
  TelemetryHistoryPoint,
  Vec2,
} from './shared/types.ts';
import { RoverSimulationCanvas } from './sim/RoverSimulationCanvas.tsx';
import type { OverlayVisibility } from './sim/perceptionAndOverlays.ts';
import { DetectionOverlay } from './components/DetectionOverlay.tsx';
import { TelemetryDrawer } from './components/TelemetryDrawer.tsx';
import { MissionsDrawer } from './components/MissionsDrawer.tsx';
import { NeuralActivityPanel } from './components/NeuralActivityPanel.tsx';
import { MaleCnsPanel, MaleCnsDrawer } from './components/MaleCnsPanel.tsx';
import { SpatialMemoryPanel } from './components/SpatialMemoryPanel.tsx';
import { RightInstrumentRail } from './components/RightInstrumentRail.tsx';
import { SynapseLogo } from './components/SynapseLogo.tsx';

type ActiveSection = 'simulation' | 'neural' | 'connectome' | 'analysis';

const SCENARIO_LABELS: Record<ScenarioId, { title: string; subtitle: string }> = {
  'olympus-threat-loop': { title: 'Looming Threat Loop', subtitle: 'Moving Drones (LC4/LPLC2)' },
  'habitat-outpost': { title: 'Ares Outpost', subtitle: 'Habitat & Base Obstacles' },
  'jezero-chicane': { title: 'Narrow Chicane', subtitle: 'Swept-Footprint Gates' },
  'gale-crater-survey': { title: 'Crater Survey', subtitle: 'Long-Range Waypoints' },
};

const MODEL_OPTIONS: Array<{ id: NeuroModelId; label: string; desc: string }> = [
  { id: 'p710_bio_modular', label: 'P7.10 Connectome (316n)', desc: 'FAFB-v783 3-seed RNN' },
  { id: 'e3_relational', label: 'P7.12 Relational Memory', desc: 'T4/T5 + Ego-Polar Memory' },
  { id: 'e3_conventional', label: 'P7.12 Conventional Control', desc: 'Ablated baseline' },
  { id: 'e3_random_enc', label: 'P7.12 Random Encoder', desc: 'Frozen random encoder' },
];

export function App() {
  const [activeSection, setActiveSection] = useState<ActiveSection>('simulation');
  const [scenarioId, setScenarioId] = useState<ScenarioId>('olympus-threat-loop');
  const [driveMode, setDriveMode] = useState<DriveMode>('autonomous');
  const [cameraMode, setCameraMode] = useState<CameraMode>('chase');
  const [environmentCondition, setEnvironmentCondition] =
    useState<EnvironmentCondition>('daylight');
  const [interactionTool, setInteractionTool] = useState<InteractionTool>('navigate');
  const [spawnAheadRequest, setSpawnAheadRequest] = useState<{
    tool: 'drop_boulder' | 'drop_barrier' | 'spawn_looming';
    nonce: number;
  } | null>(null);
  const [clearHurdlesNonce, setClearHurdlesNonce] = useState(0);
  const [customHurdleCount, setCustomHurdleCount] = useState(0);
  const [running, setRunning] = useState(true);
  const [simSpeed, setSimSpeed] = useState<number>(1);
  const [resetCounter, setResetCounter] = useState(0);
  const [zenMode, setZenMode] = useState(false);

  const [overlays, setOverlays] = useState<OverlayVisibility>({
    lidar: true,
    detections: true,
    path: true,
    footprint: true,
    whiskers: true,
    visionCone: true,
  });

  // Real Trained NeuroAI Model, MaleCNS v1.0 Graph & PyBullet Replay State
  const [activeNeuroModel, setActiveNeuroModel] = useState<NeuroModelId>('p710_bio_modular');
  const [neuroInference, setNeuroInference] = useState<NeuroInferResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<NeuroBenchmarksPayload | null>(null);
  const [maleCns, setMaleCns] = useState<MaleCnsPayload | null>(null);
  const [replays, setReplays] = useState<PyBulletReplaySummary[]>([]);
  const [activeReplay, setActiveReplay] = useState<PyBulletReplayDetail | null>(null);
  const [replayCursor, setReplayCursor] = useState<{
    index: number;
    total: number;
    frame: PyBulletTraceFrame;
  } | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetryFrame | null>(null);
  const [history, setHistory] = useState<TelemetryHistoryPoint[]>([]);
  const [customTarget, setCustomTarget] = useState<Vec2 | null>(null);

  // Backend mission & planner state
  const [missions, setMissions] = useState<MissionRunSummary[]>([]);
  const [missionsLoading, setMissionsLoading] = useState(false);
  const [missionsError, setMissionsError] = useState<string | null>(null);
  const [backendPlan, setBackendPlan] = useState<PlannerEvaluateResponse | null>(null);
  const [plannerLoading, setPlannerLoading] = useState(false);

  const sessionStatsRef = useRef({
    minClearance: 99,
    peakThreat: 0,
    speedSum: 0,
    speedSamples: 0,
    maxDetections: 0,
    lastLiveSyncMs: 0,
  });

  const latestTelemetryRef = useRef<TelemetryFrame | null>(null);

  const fetchMissions = useCallback(async () => {
    setMissionsLoading(true);
    setMissionsError(null);
    try {
      const res = await fetch('/api/missions');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as { missions: MissionRunSummary[] };
      setMissions(data.missions);
    } catch {
      setMissionsError('Unable to reach backend mission archive.');
    } finally {
      setMissionsLoading(false);
    }
  }, []);

  // Load real trained benchmarks, real MaleCNS v1.0 graph, and real PyBullet replay catalog on mount
  useEffect(() => {
    fetchMissions();

    fetch('/api/neuroai/summary')
      .then((r) => (r.ok ? (r.json() as Promise<NeuroBenchmarksPayload>) : null))
      .then((data) => {
        if (data) setBenchmarks(data);
      })
      .catch(() => {});

    fetch('/api/neuroai/malecns')
      .then((r) => (r.ok ? (r.json() as Promise<MaleCnsPayload>) : null))
      .then((data) => {
        if (data) setMaleCns(data);
      })
      .catch(() => {});

    fetch('/api/neuroai/replays')
      .then((r) => (r.ok ? (r.json() as Promise<{ replays: PyBulletReplaySummary[] }>) : null))
      .then((data) => {
        if (data?.replays) setReplays(data.replays);
      })
      .catch(() => {});
  }, [fetchMissions]);

  // Keyboard shortcuts: H toggles Full 3D (Zen) mode; Esc returns to Simulation
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        document.activeElement?.tagName === 'INPUT' ||
        document.activeElement?.tagName === 'TEXTAREA' ||
        document.activeElement?.tagName === 'SELECT'
      ) {
        return;
      }
      if (e.key.toLowerCase() === 'h') {
        setZenMode((prev) => !prev);
      } else if (e.key === 'Escape' && activeSection !== 'simulation') {
        setActiveSection('simulation');
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [activeSection]);

  const handleResetSessionStats = useCallback(() => {
    sessionStatsRef.current = {
      minClearance: 99,
      peakThreat: 0,
      speedSum: 0,
      speedSamples: 0,
      maxDetections: 0,
      lastLiveSyncMs: 0,
    };
    setHistory([]);
    setCustomTarget(null);
  }, []);

  const handleSelectScenario = useCallback(
    (nextId: ScenarioId) => {
      setActiveReplay(null);
      setReplayCursor(null);
      setScenarioId(nextId);
      handleResetSessionStats();
    },
    [handleResetSessionStats],
  );

  const handleResetSimulation = useCallback(() => {
    setActiveReplay(null);
    setReplayCursor(null);
    setResetCounter((c) => c + 1);
    handleResetSessionStats();
  }, [handleResetSessionStats]);

  const handlePlayReplay = useCallback(async (replayId: string) => {
    try {
      const res = await fetch(`/api/neuroai/replays/${encodeURIComponent(replayId)}`);
      if (!res.ok) return;
      const detail = (await res.json()) as PyBulletReplayDetail;
      setActiveReplay(detail);
      setReplayCursor(
        detail.trace.length > 0
          ? { index: 0, total: detail.trace.length, frame: detail.trace[0] }
          : null,
      );
      setRunning(true);
    } catch {
      // Non-fatal
    }
  }, []);

  const handleStopReplay = useCallback(() => {
    setActiveReplay(null);
    setReplayCursor(null);
  }, []);

  const handleTelemetry = useCallback((frame: TelemetryFrame) => {
    latestTelemetryRef.current = frame;
    setTelemetry(frame);

    const stats = sessionStatsRef.current;
    if (frame.minClearanceM < stats.minClearance) stats.minClearance = frame.minClearanceM;
    if (frame.lplc2PeakThreat > stats.peakThreat) stats.peakThreat = frame.lplc2PeakThreat;
    stats.speedSum += Math.abs(frame.speedMps);
    stats.speedSamples += 1;
    if (frame.detectedCount > stats.maxDetections) stats.maxDetections = frame.detectedCount;

    setHistory((prev) => {
      const next: TelemetryHistoryPoint = {
        t: frame.simTimeSec,
        speed: frame.speedMps,
        clearance: frame.minClearanceM,
        threat: frame.lplc2PeakThreat,
        powerW: frame.powerDrawW,
        t4t5: frame.t4t5MotionActivity,
        looming: frame.loomingActivity,
        cxHeading: frame.cxHeadingActivity,
        dnReadout: frame.dnReadoutActivity,
      };
      if (prev.length >= 90) {
        return [...prev.slice(1), next];
      }
      return [...prev, next];
    });

    const now = Date.now();
    if (now - stats.lastLiveSyncMs > 2500) {
      stats.lastLiveSyncMs = now;
      fetch('/api/telemetry/live', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          timestampMs: frame.timestampMs,
          simTimeSec: frame.simTimeSec,
          scenarioId: frame.scenarioId,
          driveMode: frame.driveMode,
          navState: frame.navState,
          selectedAction: frame.selectedAction,
          x: frame.x,
          y: frame.y,
          z: frame.z,
          headingDeg: frame.headingDeg,
          speedMps: frame.speedMps,
          minClearanceM: frame.minClearanceM,
          lplc2PeakThreat: frame.lplc2PeakThreat,
          waypointsCompleted: frame.waypointsCompleted,
          totalWaypoints: frame.totalWaypoints,
        }),
      }).catch(() => {});
    }
  }, []);

  const callBackendPlanner = useCallback(
    async (params: {
      scenarioId: ScenarioId;
      roverX: number;
      roverZ: number;
      headingRad: number;
      targetX: number;
      targetZ: number;
    }) => {
      setPlannerLoading(true);
      try {
        const res = await fetch('/api/planner/evaluate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(params),
        });
        if (res.ok) {
          const data = (await res.json()) as PlannerEvaluateResponse;
          setBackendPlan(data);
        }
      } catch {
        // Non-fatal
      } finally {
        setPlannerLoading(false);
      }
    },
    [],
  );

  const handleManualBackendVerify = useCallback(() => {
    const t = latestTelemetryRef.current;
    if (!t) return;
    const scenario = SCENARIOS[t.scenarioId];
    const target =
      customTarget ??
      scenario.waypoints[t.waypointsCompleted % scenario.waypoints.length] ??
      scenario.waypoints[0];
    if (!target) return;
    callBackendPlanner({
      scenarioId: t.scenarioId,
      roverX: t.x,
      roverZ: t.z,
      headingRad: (t.headingDeg * Math.PI) / 180,
      targetX: target.x,
      targetZ: target.z,
    });
  }, [callBackendPlanner, customTarget]);

  const handleSaveCurrentMission = useCallback(
    async (name: string, notes: string) => {
      const t = latestTelemetryRef.current;
      if (!t) return;
      const stats = sessionStatsRef.current;
      const avgSpeed = stats.speedSamples > 0 ? stats.speedSum / stats.speedSamples : Math.abs(t.speedMps);

      const res = await fetch('/api/missions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name,
          notes,
          scenarioId: t.scenarioId,
          durationSec: t.simTimeSec,
          distanceM: t.distanceTraveledM,
          avgSpeedMps: Number(avgSpeed.toFixed(2)),
          minClearanceM: stats.minClearance < 90 ? stats.minClearance : t.minClearanceM,
          peakLplc2Threat: Math.max(stats.peakThreat, t.lplc2PeakThreat),
          detectionsLogged: stats.maxDetections,
          waypointsCompleted: t.waypointsCompleted,
          status:
            t.waypointsCompleted >= t.totalWaypoints ? 'Completed' : 'Active Snapshot',
        }),
      });
      if (!res.ok) {
        setMissionsError('Failed to save mission snapshot to backend.');
        return;
      }
      await fetchMissions();
    },
    [fetchMissions],
  );

  const handleDeleteMission = useCallback(
    async (id: string) => {
      const res = await fetch(`/api/missions/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (res.ok) {
        await fetchMissions();
      }
    },
    [fetchMissions],
  );

  const toggleOverlay = (key: keyof OverlayVisibility) => {
    setOverlays((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#070a10] text-slate-100">
      {/* === TOP SCIENTIFIC WORKSTATION HEADER (Strict 3-Zone) === */}
      <header className="z-40 flex h-12 shrink-0 items-center justify-between border-b border-slate-800/90 bg-[#0a0f18] px-4">
        {/* Zone 1: SYNAPSE Brand Wordmark & Vector Logo */}
        <button
          type="button"
          onClick={() => setActiveSection('simulation')}
          className="flex items-center text-left shrink-0 hover:opacity-90 transition-opacity"
        >
          <SynapseLogo />
        </button>

        {/* Zone 2: Ordered Workspace Navigation Tabs */}
        <nav className="flex items-center gap-1 sm:gap-2 text-xs font-medium">
          {(
            [
              { id: 'simulation', label: 'Simulation', icon: Compass },
              { id: 'neural', label: 'Circuit Activity', icon: Activity },
              { id: 'connectome', label: 'Connectome', icon: Network },
              { id: 'analysis', label: 'Analysis & Replays', icon: BarChart3 },
            ] as const
          ).map((item) => {
            const Icon = item.icon;
            const active = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveSection(item.id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                  active
                    ? 'border-cyan-400 bg-cyan-950/35 text-cyan-300'
                    : 'border-transparent text-slate-400 hover:text-slate-100'
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Viewport Mode & Primary Run Toggle */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setZenMode((z) => !z)}
            title="Toggle Full 3D Viewport (H)"
            className="inline-flex items-center gap-1.5 border border-slate-700/90 bg-slate-900/90 px-2.5 py-1.5 text-[11px] font-medium text-slate-300 hover:border-slate-500 hover:text-white whitespace-nowrap"
          >
            {zenMode ? (
              <>
                <Minimize2 className="h-3.5 w-3.5" />
                Panels
              </>
            ) : (
              <>
                <Maximize2 className="h-3.5 w-3.5" />
                Full 3D
              </>
            )}
          </button>
          <button
            type="button"
            onClick={() => setRunning((r) => !r)}
            className="inline-flex items-center gap-1.5 bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 whitespace-nowrap"
          >
            {running ? (
              <>
                <Pause className="h-3.5 w-3.5" />
                Pause
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" />
                Run
              </>
            )}
          </button>
        </div>
      </header>

      {/* === MIDDLE WORKSTATION ROW: LEFT RAIL | CENTER 3D STAGE | RIGHT INSTRUMENT RAIL === */}
      <div className="relative flex flex-1 min-h-0 overflow-hidden">
        {/* LEFT CONTROL RAIL (Ordered Scenario / Controls / Controller / Perception) */}
        {!zenMode && (
          <aside className="flex h-full w-[228px] shrink-0 flex-col gap-2.5 border-r border-slate-800/90 bg-[#0a0e16] p-2.5 overflow-y-auto">
            {/* 1. Scenario Selector */}
            <section className="border border-slate-800/90 bg-[#0b1018] p-2.5">
              <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
                <Mountain className="h-3.5 w-3.5 text-cyan-400" />
                <span>Scenario</span>
              </div>
              <div className="space-y-1">
                {SCENARIO_LIST.map((sc) => {
                  const active = !activeReplay && scenarioId === sc.id;
                  const meta = SCENARIO_LABELS[sc.id];
                  return (
                    <button
                      key={sc.id}
                      type="button"
                      onClick={() => handleSelectScenario(sc.id)}
                      className={`w-full text-left px-2.5 py-1.5 border transition-colors ${
                        active
                          ? 'border-cyan-500/70 bg-cyan-950/50 text-cyan-200'
                          : 'border-slate-800/70 bg-[#080c13] text-slate-300 hover:border-slate-700 hover:text-white'
                      }`}
                    >
                      <div className="text-[11px] font-medium leading-tight">{meta.title}</div>
                      <div className="text-[10px] text-slate-500 leading-tight mt-0.5">
                        {meta.subtitle}
                      </div>
                    </button>
                  );
                })}
              </div>
              {replays.length > 0 && (
                <button
                  type="button"
                  onClick={() => setActiveSection('analysis')}
                  className="mt-2 w-full border border-slate-700/80 bg-slate-900/70 px-2 py-1 text-[10px] font-medium text-cyan-300 hover:border-cyan-500/70 transition-colors"
                >
                  Load PyBullet Trace ({replays.length} recorded)
                </button>
              )}
            </section>

            {/* 2. Simulation Control */}
            <section className="border border-slate-800/90 bg-[#0b1018] p-2.5">
              <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
                <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
                <span>Simulation Control</span>
              </div>

              <div className="grid grid-cols-3 gap-1">
                <button
                  type="button"
                  onClick={() => setRunning(true)}
                  title="Play"
                  className={`flex items-center justify-center border py-1.5 text-xs ${
                    running
                      ? 'border-cyan-500/70 bg-cyan-950/50 text-cyan-300'
                      : 'border-slate-800 bg-[#080c13] text-slate-400 hover:text-white'
                  }`}
                >
                  <Play className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setRunning(false)}
                  title="Pause"
                  className={`flex items-center justify-center border py-1.5 text-xs ${
                    !running
                      ? 'border-amber-500/70 bg-amber-950/50 text-amber-300'
                      : 'border-slate-800 bg-[#080c13] text-slate-400 hover:text-white'
                  }`}
                >
                  <Pause className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={handleResetSimulation}
                  title="Reset Rover"
                  className="flex items-center justify-center border border-slate-800 bg-[#080c13] py-1.5 text-slate-300 hover:border-slate-600 hover:text-white"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </div>

              {/* Speed Slider */}
              <div className="mt-2.5">
                <div className="flex items-center justify-between text-[10px] text-slate-400">
                  <span>Speed</span>
                  <span className="font-mono-tabular text-cyan-300">{simSpeed.toFixed(1)}×</span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={2}
                  step={0.25}
                  value={simSpeed}
                  onChange={(e) => setSimSpeed(Number(e.target.value))}
                  className="mt-1 w-full accent-cyan-400 cursor-pointer"
                />
              </div>

              {/* Drive Mode & Camera */}
              <div className="mt-2.5 grid grid-cols-2 gap-1 text-[10px]">
                <button
                  type="button"
                  onClick={() => setDriveMode('autonomous')}
                  className={`border py-1 font-medium ${
                    driveMode === 'autonomous'
                      ? 'border-cyan-500/60 bg-cyan-950/50 text-cyan-300'
                      : 'border-slate-800 bg-[#080c13] text-slate-400 hover:text-white'
                  }`}
                >
                  Autonomous
                </button>
                <button
                  type="button"
                  onClick={() => setDriveMode('manual')}
                  className={`border py-1 font-medium ${
                    driveMode === 'manual'
                      ? 'border-amber-500/60 bg-amber-950/50 text-amber-300'
                      : 'border-slate-800 bg-[#080c13] text-slate-400 hover:text-white'
                  }`}
                >
                  Manual (WASD)
                </button>
              </div>

              <div className="mt-2 grid grid-cols-4 gap-1 text-[10px]">
                {(
                  [
                    { id: 'chase', label: 'Chase' },
                    { id: 'orbit', label: 'Orbit' },
                    { id: 'mast', label: 'Mast' },
                    { id: 'aerial', label: 'Top' },
                  ] as const
                ).map((cam) => (
                  <button
                    key={cam.id}
                    type="button"
                    onClick={() => setCameraMode(cam.id)}
                    className={`border py-1 ${
                      cameraMode === cam.id
                        ? 'border-slate-500 bg-slate-800 text-slate-100'
                        : 'border-slate-800 bg-[#080c13] text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {cam.label}
                  </button>
                ))}
              </div>
            </section>

            {/* 3. Lighting & Adverse Visibility Conditions */}
            <section className="border border-slate-800/90 bg-[#0b1018] p-2.5">
              <div className="mb-2 flex items-center justify-between text-[11px] font-semibold text-slate-200">
                <span className="inline-flex items-center gap-1.5">
                  <Sun className="h-3.5 w-3.5 text-cyan-400" />
                  <span>Environment</span>
                </span>
                <span className="text-[9px] font-normal text-slate-400">Optical Stress</span>
              </div>
              <div className="grid grid-cols-2 gap-1 text-[10px]">
                {(
                  [
                    { id: 'daylight', label: 'Daylight', icon: Sun },
                    { id: 'night', label: 'Night Ops', icon: Moon },
                    { id: 'glare', label: 'Solar Glare', icon: Sparkles },
                    { id: 'dust', label: 'Dust Storm', icon: Wind },
                  ] as const
                ).map((env) => {
                  const Icon = env.icon;
                  const active = environmentCondition === env.id;
                  return (
                    <button
                      key={env.id}
                      type="button"
                      onClick={() => setEnvironmentCondition(env.id)}
                      className={`inline-flex items-center justify-center gap-1 border py-1.5 font-medium transition-colors ${
                        active
                          ? 'border-cyan-500/70 bg-cyan-950/50 text-cyan-200'
                          : 'border-slate-800 bg-[#080c13] text-slate-400 hover:border-slate-700 hover:text-slate-200'
                      }`}
                    >
                      <Icon className="h-3 w-3 shrink-0" />
                      <span>{env.label}</span>
                    </button>
                  );
                })}
              </div>
            </section>

            {/* 4. Interactive Hurdles & Looming Test */}
            <section className="border border-slate-800/90 bg-[#0b1018] p-2.5">
              <div className="mb-2 flex items-center justify-between text-[11px] font-semibold text-slate-200">
                <span className="inline-flex items-center gap-1.5">
                  <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                  <span>Obstacle Injector</span>
                </span>
                {customHurdleCount > 0 && (
                  <button
                    type="button"
                    onClick={() => setClearHurdlesNonce((n) => n + 1)}
                    className="inline-flex items-center gap-0.5 text-[10px] font-normal text-slate-400 hover:text-red-300"
                    title="Clear all user-placed obstacles"
                  >
                    <Trash2 className="h-2.5 w-2.5" />
                    Clear ({customHurdleCount})
                  </button>
                )}
              </div>

              {/* Quick 1-click spawn directly in rover path */}
              <div className="grid grid-cols-1 gap-1.5 text-[10px]">
                <button
                  type="button"
                  onClick={() =>
                    setSpawnAheadRequest({ tool: 'drop_barrier', nonce: Date.now() })
                  }
                  className="inline-flex items-center justify-center gap-1.5 border border-amber-500/60 bg-amber-950/35 py-1.5 font-medium text-amber-200 hover:bg-amber-900/45 transition-colors"
                >
                  <Plus className="h-3 w-3" />
                  Drop Barrier in Path
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setSpawnAheadRequest({ tool: 'spawn_looming', nonce: Date.now() })
                  }
                  className="inline-flex items-center justify-center gap-1.5 border border-red-500/60 bg-red-950/35 py-1.5 font-medium text-red-200 hover:bg-red-900/45 transition-colors"
                >
                  <AlertTriangle className="h-3 w-3" />
                  Launch Looming Threat
                </button>
              </div>

              {/* Terrain Click Tool Selector */}
              <div className="mt-2">
                <div className="mb-1 text-[10px] text-slate-400">Terrain Click Action</div>
                <div className="grid grid-cols-2 gap-1 text-[10px]">
                  {(
                    [
                      { id: 'navigate', label: 'Set Goal' },
                      { id: 'drop_boulder', label: 'Place Rock' },
                      { id: 'drop_barrier', label: 'Place Wall' },
                      { id: 'spawn_looming', label: 'Loom Drone' },
                    ] as const
                  ).map((tool) => (
                    <button
                      key={tool.id}
                      type="button"
                      onClick={() => setInteractionTool(tool.id)}
                      className={`border py-1 font-medium transition-colors ${
                        interactionTool === tool.id
                          ? 'border-cyan-500/70 bg-cyan-950/50 text-cyan-200'
                          : 'border-slate-800 bg-[#080c13] text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {tool.label}
                    </button>
                  ))}
                </div>
              </div>
            </section>

            {/* 5. Trained Policy Controller */}
            <section className="border border-slate-800/90 bg-[#0b1018] p-2.5">
              <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
                <Cpu className="h-3.5 w-3.5 text-cyan-400" />
                <span>Policy Controller</span>
              </div>
              <select
                aria-label="Active Policy Controller"
                value={activeNeuroModel}
                onChange={(e) => {
                  if (activeReplay) handleStopReplay();
                  setActiveNeuroModel(e.target.value as NeuroModelId);
                }}
                className="w-full border border-slate-700 bg-[#080c13] px-2 py-1.5 text-[11px] text-slate-100 focus:border-cyan-500 focus:outline-none"
              >
                {MODEL_OPTIONS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
              <div className="mt-1.5 font-mono-tabular text-[10px] text-slate-400 truncate">
                {neuroInference?.weightFile ?? 'runs/p710-gpu/p710_weights.npz'}
              </div>
            </section>

            {/* 6. Perception & Sensory Overlays */}
            <section className="border border-slate-800/90 bg-[#0b1018] p-2.5">
              <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
                <Eye className="h-3.5 w-3.5 text-cyan-400" />
                <span>Sensory Overlays</span>
              </div>
              <div className="space-y-1.5 text-[11px]">
                {(
                  [
                    { key: 'visionCone', label: 'Looming Vision Cone' },
                    { key: 'whiskers', label: 'Tactile Whiskers (L/R)' },
                    { key: 'path', label: 'Chevron Trajectory' },
                    { key: 'detections', label: 'Object Risk Boxes' },
                    { key: 'lidar', label: '360° LiDAR Rays' },
                    { key: 'footprint', label: 'Swept-Footprint Arcs' },
                  ] as const
                ).map((item) => (
                  <label
                    key={item.key}
                    className="flex items-center gap-2 text-slate-300 hover:text-white cursor-pointer select-none"
                  >
                    <input
                      type="checkbox"
                      checked={overlays[item.key]}
                      onChange={() => toggleOverlay(item.key)}
                      className="h-3.5 w-3.5 accent-cyan-400"
                    />
                    <span>{item.label}</span>
                  </label>
                ))}
              </div>
            </section>
          </aside>
        )}

        {/* CENTER 3D VIEWPORT (Clean, Unobstructed, Zero Floating Text Box Clutter) */}
        <main className="relative flex-1 min-w-0 overflow-hidden bg-[#070a10]">
          <RoverSimulationCanvas
            scenarioId={scenarioId}
            driveMode={driveMode}
            cameraMode={cameraMode}
            environmentCondition={environmentCondition}
            interactionTool={interactionTool}
            running={running}
            simSpeed={simSpeed}
            resetCounter={resetCounter}
            spawnAheadRequest={spawnAheadRequest}
            clearHurdlesNonce={clearHurdlesNonce}
            overlays={overlays}
            activeNeuroModel={activeNeuroModel}
            activeReplay={activeReplay}
            onTelemetry={handleTelemetry}
            onNeuroInference={setNeuroInference}
            onCustomHurdleCountChange={setCustomHurdleCount}
            onReplayFrameUpdate={setReplayCursor}
            onCustomWaypointSet={setCustomTarget}
            onBackendPlannerSync={callBackendPlanner}
          />

          {/* Projected 3D Object Detection & Looming Risk Brackets */}
          {activeSection === 'simulation' && (
            <DetectionOverlay
              detections={telemetry?.detections ?? []}
              visible={overlays.detections}
            />
          )}

          {/* Compact PyBullet Trace Transport Strip (Only shown while replaying a recorded PyBullet run) */}
          {activeSection === 'simulation' && activeReplay && replayCursor && (
            <div
              className="absolute bottom-3 left-1/2 z-20 w-[min(740px,94%)] -translate-x-1/2 border border-cyan-600/80 px-3.5 py-2"
              style={{ backgroundColor: 'rgba(10, 14, 22, 0.92)' }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono-tabular">
                  <span className="font-sans font-semibold text-cyan-300">
                    PyBullet {activeReplay.summary.family} · Tick {replayCursor.frame.tick} ({replayCursor.index + 1}/{replayCursor.total})
                  </span>
                  <span className="text-slate-300">
                    plan: <strong className="text-white">{replayCursor.frame.plan}</strong>
                  </span>
                  <span className="text-slate-300">
                    act: <strong className="text-emerald-400">{replayCursor.frame.action}</strong>
                  </span>
                  <span className="text-slate-300">
                    u_roi: <strong className="text-amber-300">{replayCursor.frame.u_roi.toFixed(3)}</strong>
                  </span>
                </div>
                <button
                  type="button"
                  onClick={handleStopReplay}
                  className="inline-flex items-center gap-1 border border-amber-600/80 bg-amber-950/60 px-2 py-0.5 text-[10px] font-medium text-amber-200 hover:bg-amber-900/60"
                >
                  <Square className="h-2.5 w-2.5" />
                  Exit Replay
                </button>
              </div>
              <div className="mt-1.5 flex items-center gap-2">
                <span className="text-[10px] text-slate-400 whitespace-nowrap">T4/T5 bio13</span>
                <div className="flex h-5 flex-1 items-center gap-0.5 bg-[#070a10] px-1 border border-slate-800">
                  {replayCursor.frame.bio13.map((val, i) => {
                    const pct = Math.min(48, Math.max(6, Math.abs(val) * 90));
                    return (
                      <div key={i} className="relative flex-1 h-full">
                        <div
                          className={`absolute inset-x-0 ${val >= 0 ? 'bg-cyan-400/90' : 'bg-amber-400/90'}`}
                          style={
                            val >= 0
                              ? { bottom: '50%', height: `${pct}%` }
                              : { top: '50%', height: `${pct}%` }
                          }
                        />
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </main>

        {/* RIGHT INSTRUMENT RAIL (Occupancy Map | Predicted Trajectories | State & Telemetry) */}
        {!zenMode && (
          <RightInstrumentRail
            telemetry={telemetry}
            neuroInference={neuroInference}
            activeNeuroModel={activeNeuroModel}
            activeReplay={activeReplay}
          />
        )}
      </div>

      {/* === BOTTOM SCIENTIFIC TELEMETRY STRIP: 4 CIRCUIT METERS | MALECNS MODE 3 | SPATIAL MEMORY === */}
      {!zenMode && (
        <section className="grid h-[196px] shrink-0 grid-cols-12 gap-2 border-t border-slate-800/90 bg-[#080c13] p-2">
          <div className="col-span-4 min-h-0">
            <NeuralActivityPanel history={history} telemetry={telemetry} />
          </div>
          <div className="col-span-4 min-h-0">
            <MaleCnsPanel
              maleCns={maleCns}
              telemetry={telemetry}
              onExpandConnectome={() => setActiveSection('connectome')}
            />
          </div>
          <div className="col-span-4 min-h-0">
            <SpatialMemoryPanel telemetry={telemetry} />
          </div>
        </section>
      )}

      {/* === SECONDARY WORKSPACE OVERLAYS === */}
      {activeSection === 'neural' && (
        <TelemetryDrawer
          telemetry={telemetry}
          history={history}
          backendPlan={backendPlan}
          plannerLoading={plannerLoading}
          neuroInference={neuroInference}
          activeNeuroModel={activeNeuroModel}
          benchmarks={benchmarks}
          onSelectNeuroModel={setActiveNeuroModel}
          onRequestBackendPlan={handleManualBackendVerify}
          onClose={() => setActiveSection('simulation')}
        />
      )}

      {activeSection === 'connectome' && (
        <MaleCnsDrawer
          maleCns={maleCns}
          telemetry={telemetry}
          onClose={() => setActiveSection('simulation')}
        />
      )}

      {activeSection === 'analysis' && (
        <MissionsDrawer
          missions={missions}
          loading={missionsLoading}
          error={missionsError}
          telemetry={telemetry}
          benchmarks={benchmarks}
          replays={replays}
          activeReplayId={activeReplay?.id ?? null}
          onPlayReplay={handlePlayReplay}
          onStopReplay={handleStopReplay}
          onSaveCurrentMission={handleSaveCurrentMission}
          onDeleteMission={handleDeleteMission}
          onSelectScenario={handleSelectScenario}
          onClose={() => setActiveSection('simulation')}
        />
      )}
    </div>
  );
}

export default App;
