import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  RotateCcw,
  Play,
  Pause,
  Camera,
  Navigation,
  Radar,
  Square,
  Cpu,
} from 'lucide-react';
import { SCENARIOS, SCENARIO_LIST } from './shared/scenarios.ts';
import type {
  CameraMode,
  DriveMode,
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
import { PerceptionDrawer } from './components/PerceptionDrawer.tsx';
import { TelemetryDrawer } from './components/TelemetryDrawer.tsx';
import { MissionsDrawer } from './components/MissionsDrawer.tsx';

type ActiveSection = 'simulation' | 'perception' | 'telemetry' | 'missions';

const NAV_STATE_LABELS: Record<TelemetryFrame['navState'], { text: string; tone: string }> = {
  autonomous_cruise: { text: 'Autonomous Cruise', tone: 'text-emerald-400' },
  evading_looming_threat: { text: 'LPLC2 Threat Evasion', tone: 'text-red-400' },
  chicane_precision: { text: 'Chicane Precision', tone: 'text-amber-300' },
  replanning_path: { text: 'Replanning Route', tone: 'text-cyan-300' },
  manual_override: { text: 'Manual Teleop (WASD)', tone: 'text-cyan-300' },
  mission_complete: { text: 'Mission Complete', tone: 'text-emerald-400' },
  paused: { text: 'Simulation Paused', tone: 'text-slate-400' },
};

const SCENARIO_SHORT_NAMES: Record<ScenarioId, string> = {
  'habitat-outpost': 'Ares Outpost',
  'jezero-chicane': 'Jezero Chicane',
  'olympus-threat-loop': 'Threat Loop',
  'gale-crater-survey': 'Gale Crater',
};

const MODEL_SHORT_LABELS: Record<NeuroModelId, string> = {
  p710_bio_modular: 'P7.10 316n',
  e3_relational: 'E3 Rel.',
  e3_conventional: 'E3 Conv.',
  e3_random_enc: 'E3 Rand',
};

export function App() {
  const [activeSection, setActiveSection] = useState<ActiveSection>('simulation');
  const [scenarioId, setScenarioId] = useState<ScenarioId>('habitat-outpost');
  const [driveMode, setDriveMode] = useState<DriveMode>('autonomous');
  const [cameraMode, setCameraMode] = useState<CameraMode>('orbit');
  const [running, setRunning] = useState(true);
  const [simSpeed, setSimSpeed] = useState<number>(1);
  const [resetCounter, setResetCounter] = useState(0);
  const [dockCollapsed, setDockCollapsed] = useState(false);

  const [overlays, setOverlays] = useState<OverlayVisibility>({
    lidar: true,
    detections: true,
    path: true,
    footprint: true,
  });

  // Real Trained NeuroAI Model & PyBullet Replay State
  const [activeNeuroModel, setActiveNeuroModel] = useState<NeuroModelId>('p710_bio_modular');
  const [neuroInference, setNeuroInference] = useState<NeuroInferResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<NeuroBenchmarksPayload | null>(null);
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

  // Load saved missions + real trained NeuroAI benchmarks + real PyBullet replay catalog on mount
  useEffect(() => {
    fetchMissions();

    fetch('/api/neuroai/summary')
      .then((r) => (r.ok ? (r.json() as Promise<NeuroBenchmarksPayload>) : null))
      .then((data) => {
        if (data) setBenchmarks(data);
      })
      .catch(() => {
        // Non-fatal
      });

    fetch('/api/neuroai/replays')
      .then((r) => (r.ok ? (r.json() as Promise<{ replays: PyBulletReplaySummary[] }>) : null))
      .then((data) => {
        if (data?.replays) setReplays(data.replays);
      })
      .catch(() => {
        // Non-fatal
      });
  }, [fetchMissions]);

  // Keyboard shortcut H to toggle Cinema / Zen mode (collapse bottom dock)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        document.activeElement?.tagName === 'INPUT' ||
        document.activeElement?.tagName === 'TEXTAREA'
      ) {
        return;
      }
      if (e.key.toLowerCase() === 'h') {
        setDockCollapsed((prev) => !prev);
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
      }).catch(() => {
        // Ignore transient sync interruptions
      });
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

  const navInfo = telemetry
    ? NAV_STATE_LABELS[telemetry.navState]
    : { text: 'Initializing Simulation', tone: 'text-slate-300' };

  const activeScenario = SCENARIOS[scenarioId];
  const recommendedNeuroScore = neuroInference?.actions.find(
    (a) => a.action === neuroInference.recommendedAction,
  );

  return (
    <div className="relative flex h-screen w-screen flex-col overflow-hidden bg-[#090C12] text-slate-100">
      {/* Strict 3-Zone Top Navigation Bar */}
      <header className="z-40 flex h-12 shrink-0 items-center justify-between gap-8 border-b border-slate-800 bg-[#0b0f17] px-5">
        {/* Zone 1: Single-Element Brand Wordmark */}
        <button
          type="button"
          onClick={() => setActiveSection('simulation')}
          className="font-display text-base font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0 hover:text-cyan-300 transition-colors"
        >
          VIGIL Rover-X
        </button>

        {/* Zone 2: 4 Clean Single-Line Navigation Links */}
        <nav className="flex items-center gap-6 text-xs font-medium">
          {(
            [
              { id: 'simulation', label: 'Simulation' },
              { id: 'perception', label: 'Perception' },
              { id: 'telemetry', label: 'NeuroAI & Telemetry' },
              { id: 'missions', label: 'Replays & Benchmarks' },
            ] as const
          ).map((item) => {
            const active = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveSection(item.id)}
                className={`relative py-3.5 transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'text-cyan-300 after:absolute after:inset-x-0 after:bottom-0 after:h-0.5 after:bg-cyan-400'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single Primary Action CTA */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={() => setRunning((r) => !r)}
            className="inline-flex items-center gap-1.5 bg-cyan-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 whitespace-nowrap shrink-0"
          >
            {running ? (
              <>
                <Pause className="h-3.5 w-3.5" />
                Pause Mission
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" />
                Resume Mission
              </>
            )}
          </button>
        </div>
      </header>

      {/* Main 100% Full-Viewport 3D Stage */}
      <main className="relative flex-1 overflow-hidden">
        <RoverSimulationCanvas
          scenarioId={scenarioId}
          driveMode={driveMode}
          cameraMode={cameraMode}
          running={running}
          simSpeed={simSpeed}
          resetCounter={resetCounter}
          overlays={overlays}
          activeNeuroModel={activeNeuroModel}
          activeReplay={activeReplay}
          onTelemetry={handleTelemetry}
          onNeuroInference={setNeuroInference}
          onReplayFrameUpdate={setReplayCursor}
          onCustomWaypointSet={setCustomTarget}
          onBackendPlannerSync={callBackendPlanner}
        />

        {/* Projected 3D Object Detection Brackets (only when viewing 3D scene) */}
        {activeSection === 'simulation' && (
          <DetectionOverlay
            detections={telemetry?.detections ?? []}
            visible={overlays.detections}
          />
        )}

        {/* Quiet Top-Left Unboxed Telemetry & Live Trained Model Readout (Zero Pills, Zero Pulsing Dots) */}
        <div
          className="pointer-events-none absolute top-3.5 left-4 z-20 max-w-[min(920px,94vw)] border border-slate-800/90 px-3.5 py-2"
          style={{ backgroundColor: 'rgba(11, 15, 23, 0.88)' }}
        >
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs">
            <span className="font-display font-semibold text-slate-100">
              {activeReplay ? `PyBullet: ${activeReplay.summary.family}` : activeScenario.name}
            </span>
            <span className="text-slate-600" aria-hidden="true">·</span>
            <span className={`font-medium ${navInfo.tone}`}>{navInfo.text}</span>
            <span className="text-slate-600" aria-hidden="true">·</span>
            <span className="font-mono-tabular text-cyan-300">
              {activeReplay
                ? `${activeReplay.summary.model} (${activeReplay.summary.cf_arm})`
                : MODEL_SHORT_LABELS[activeNeuroModel]}
            </span>
            {!activeReplay && neuroInference && (
              <>
                <span className="text-slate-600" aria-hidden="true">·</span>
                <span className="font-mono-tabular text-slate-200">
                  Policy <strong className="text-cyan-300">{neuroInference.recommendedAction}</strong>
                </span>
                <span className="text-slate-600" aria-hidden="true">·</span>
                <span className="font-mono-tabular text-slate-300">
                  p_risk{' '}
                  <strong
                    className={
                      (recommendedNeuroScore?.pRisk ?? 0) >= 0.45
                        ? 'text-red-400'
                        : (recommendedNeuroScore?.pRisk ?? 0) >= 0.2
                          ? 'text-amber-300'
                          : 'text-emerald-400'
                    }
                  >
                    {(recommendedNeuroScore?.pRisk ?? 0).toFixed(3)}
                  </strong>
                </span>
                <span className="text-slate-600" aria-hidden="true">·</span>
                <span className="font-mono-tabular text-slate-400">
                  {neuroInference.inferenceMs.toFixed(1)} ms
                </span>
              </>
            )}
            <span className="text-slate-600" aria-hidden="true">·</span>
            <span className="font-mono-tabular text-slate-200">
              {telemetry ? `${telemetry.speedMps.toFixed(2)} m/s` : '0.00 m/s'}
            </span>
            <span className="text-slate-600" aria-hidden="true">·</span>
            <span className="font-mono-tabular text-slate-300">
              Clearance{' '}
              <strong
                className={
                  telemetry && telemetry.minClearanceM < 1.0
                    ? 'text-red-400'
                    : telemetry && telemetry.minClearanceM < 2.0
                      ? 'text-amber-300'
                      : 'text-emerald-400'
                }
              >
                {telemetry ? `${telemetry.minClearanceM.toFixed(2)}m` : '—'}
              </strong>
            </span>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-x-2.5 text-[11px] text-slate-400">
            <span>
              {activeReplay
                ? `Recorded Trace seed ${activeReplay.summary.seed} · collisions: ${activeReplay.summary.collisions} · along_goal: ${activeReplay.summary.along_goal_m.toFixed(3)}m`
                : `Weights: ${neuroInference?.weightFile ?? 'p710_weights.npz'} · ${activeScenario.region}`}
            </span>
            <span className="text-slate-600" aria-hidden="true">·</span>
            <span>
              {activeReplay
                ? 'Live 3D playback of recorded PyBullet Phase E.3 run'
                : driveMode === 'manual'
                  ? 'Use W A S D or Arrow keys to drive'
                  : 'Click terrain anywhere to set a custom autonomous waypoint · Drag to orbit'}
            </span>
          </div>
        </div>

        {/* Live PyBullet Replay Transport & 13-Channel T4/T5 bio13 Strip (Only when replay is active) */}
        {activeSection === 'simulation' && activeReplay && replayCursor && (
          <div
            className="fixed bottom-24 left-1/2 z-20 w-[min(860px,94vw)] -translate-x-1/2 border border-cyan-700/70 px-4 py-2.5"
            style={{ backgroundColor: 'rgba(11, 15, 23, 0.92)' }}
          >
            <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono-tabular">
                <span className="font-sans font-semibold text-cyan-300">
                  PyBullet Trace Tick {replayCursor.frame.tick} ({replayCursor.index + 1}/{replayCursor.total})
                </span>
                <span className="text-slate-300">
                  plan: <strong className="text-slate-100">{replayCursor.frame.plan}</strong>
                </span>
                <span className="text-slate-300">
                  action: <strong className="text-emerald-400">{replayCursor.frame.action}</strong>
                </span>
                <span className="text-slate-300">
                  u_roi: <strong className="text-amber-300">{replayCursor.frame.u_roi.toFixed(3)}</strong>
                </span>
                <span className="font-sans text-[11px] text-slate-400">
                  {replayCursor.frame.reason}
                </span>
              </div>
              <button
                type="button"
                onClick={handleStopReplay}
                className="inline-flex items-center gap-1 border border-amber-600/80 bg-amber-950/60 px-2.5 py-1 text-[11px] font-medium text-amber-200 hover:bg-amber-900/60 whitespace-nowrap"
              >
                <Square className="h-3 w-3" />
                Exit Replay
              </button>
            </div>
            <div className="mt-2 flex items-center gap-3">
              <span className="text-[11px] text-slate-400 whitespace-nowrap">
                T4/T5 bio13
              </span>
              <div className="flex h-7 flex-1 items-center gap-1 bg-[#090d14] px-1.5 border border-slate-800">
                {replayCursor.frame.bio13.map((val, i) => {
                  const pct = Math.min(48, Math.max(6, Math.abs(val) * 90));
                  return (
                    <div
                      key={i}
                      title={`bio13[${i}] = ${val.toFixed(4)}`}
                      className="relative flex-1 h-full"
                    >
                      <div
                        className={`absolute inset-x-0 ${
                          val >= 0 ? 'bg-cyan-400/90' : 'bg-amber-400/90'
                        }`}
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

        {/* Active Secondary Console Overlays */}
        {activeSection === 'perception' && (
          <PerceptionDrawer
            telemetry={telemetry}
            onClose={() => setActiveSection('simulation')}
          />
        )}

        {activeSection === 'telemetry' && (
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

        {activeSection === 'missions' && (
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

        {/* Unified Collapsible Bottom Control Dock (Zero Viewport Occlusion) */}
        <div
          className="fixed bottom-4 left-1/2 z-20 w-[min(1080px,96vw)] -translate-x-1/2 transition-transform duration-200"
          style={{
            transform: dockCollapsed
              ? 'translate3d(-50%, calc(100% - 14px), 0)'
              : 'translate3d(-50%, 0, 0)',
          }}
        >
          {/* Collapse / Expand Tab */}
          <div className="flex justify-center">
            <button
              type="button"
              onClick={() => setDockCollapsed((c) => !c)}
              className="inline-flex items-center gap-1.5 border border-b-0 border-slate-700/90 px-3 py-1 text-[11px] font-medium text-slate-300 transition-colors hover:text-white whitespace-nowrap"
              style={{ backgroundColor: 'rgba(11, 15, 23, 0.92)' }}
            >
              {dockCollapsed ? (
                <>
                  <ChevronUp className="h-3.5 w-3.5" />
                  Show Controls (H)
                </>
              ) : (
                <>
                  <ChevronDown className="h-3.5 w-3.5" />
                  Hide Controls (H)
                </>
              )}
            </button>
          </div>

          {/* Main Dock Bar (No backdrop-blur over WebGL) */}
          <div
            className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border border-slate-700/90 px-3.5 py-2"
            style={{ backgroundColor: 'rgba(11, 15, 23, 0.92)' }}
          >
            {/* Scenario Selector */}
            <div className="flex items-center gap-1">
              {SCENARIO_LIST.map((sc) => {
                const active = !activeReplay && scenarioId === sc.id;
                return (
                  <button
                    key={sc.id}
                    type="button"
                    onClick={() => handleSelectScenario(sc.id)}
                    className={`px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      active
                        ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/50'
                        : 'border border-transparent text-slate-400 hover:bg-slate-800/80 hover:text-slate-100'
                    }`}
                  >
                    {SCENARIO_SHORT_NAMES[sc.id]}
                  </button>
                );
              })}
            </div>

            {/* Trained NeuroAI Model Switcher */}
            <div className="flex items-center gap-1 bg-slate-900/90 p-0.5 border border-slate-800">
              <Cpu className="ml-1.5 h-3.5 w-3.5 text-cyan-400 shrink-0" aria-hidden="true" />
              {(
                [
                  { id: 'p710_bio_modular', label: 'P7.10 316n' },
                  { id: 'e3_relational', label: 'E3 Rel' },
                  { id: 'e3_conventional', label: 'E3 Conv' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => {
                    if (activeReplay) handleStopReplay();
                    setActiveNeuroModel(m.id);
                  }}
                  className={`px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                    !activeReplay && activeNeuroModel === m.id
                      ? 'bg-slate-800 text-cyan-300'
                      : 'text-slate-400 hover:text-slate-100'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {/* Drive Mode Segmented Control */}
            <div className="flex items-center gap-1 bg-slate-900/90 p-0.5 border border-slate-800">
              <button
                type="button"
                onClick={() => setDriveMode('autonomous')}
                className={`inline-flex items-center gap-1 px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  driveMode === 'autonomous'
                    ? 'bg-slate-800 text-cyan-300'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                <Navigation className="h-3 w-3" />
                Auto
              </button>
              <button
                type="button"
                onClick={() => setDriveMode('manual')}
                className={`px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  driveMode === 'manual'
                    ? 'bg-slate-800 text-amber-300'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                Manual
              </button>
            </div>

            {/* Camera View Selector */}
            <div className="flex items-center gap-1 bg-slate-900/90 p-0.5 border border-slate-800">
              <Camera className="ml-1.5 h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
              {(
                [
                  { id: 'orbit', label: 'Orbit' },
                  { id: 'chase', label: 'Chase' },
                  { id: 'mast', label: 'Mast' },
                  { id: 'aerial', label: 'Aerial' },
                ] as const
              ).map((cam) => (
                <button
                  key={cam.id}
                  type="button"
                  onClick={() => setCameraMode(cam.id)}
                  className={`px-2 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    cameraMode === cam.id
                      ? 'bg-slate-800 text-slate-100'
                      : 'text-slate-400 hover:text-slate-100'
                  }`}
                >
                  {cam.label}
                </button>
              ))}
            </div>

            {/* Perception & Navigation Visual Overlays */}
            <div className="flex items-center gap-1">
              <Radar className="mr-0.5 h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
              {(
                [
                  { key: 'lidar', label: 'LiDAR' },
                  { key: 'detections', label: 'Detect' },
                  { key: 'path', label: 'Path' },
                  { key: 'footprint', label: 'Arcs' },
                ] as const
              ).map((layer) => (
                <button
                  key={layer.key}
                  type="button"
                  onClick={() => toggleOverlay(layer.key)}
                  className={`px-2 py-1 text-xs font-medium border transition-colors whitespace-nowrap shrink-0 ${
                    overlays[layer.key]
                      ? 'border-cyan-600/60 bg-cyan-950/50 text-cyan-300'
                      : 'border-slate-800 bg-slate-900/70 text-slate-500 hover:text-slate-200'
                  }`}
                >
                  {layer.label}
                </button>
              ))}
            </div>

            {/* Speed Multiplier & Reset */}
            <div className="flex items-center gap-1.5">
              <div className="flex items-center border border-slate-800 bg-slate-900/90 p-0.5 font-mono-tabular">
                {[0.5, 1, 2].map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => setSimSpeed(spd)}
                    className={`px-1.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                      simSpeed === spd
                        ? 'bg-slate-800 text-slate-100'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {spd}×
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={handleResetSimulation}
                title="Reset rover to start pad"
                className="inline-flex items-center gap-1 border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs font-medium text-slate-300 transition-colors hover:border-slate-500 hover:text-white whitespace-nowrap shrink-0"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
