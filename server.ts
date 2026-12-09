import express, { type Request, type Response, type NextFunction } from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { SCENARIOS, SCENARIO_LIST } from './src/shared/scenarios.ts';
import {
  computeAStarPath,
  computeLplc2Threat,
  evaluateFootprintCandidates,
  type ActiveObstacle,
} from './src/shared/navigation.ts';
import { NeuroAiEngine } from './src/server/neuroAiEngine.ts';
import type {
  MissionRunSummary,
  NeuroInferRequest,
  NeuroModelId,
  PlannerEvaluateRequest,
  PlannerEvaluateResponse,
  ScenarioId,
  TelemetryFrame,
} from './src/shared/types.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT) || 3000;
const IS_PROD =
  process.env.NODE_ENV === 'production' || process.argv.includes('--prod');

// Load real trained weights (.npz), PyBullet replays, and benchmark JSONs from shubham142856/vigil-rover-x-neuroai
const neuroEngine = new NeuroAiEngine();

// Live mission snapshots saved by the user from actual simulation sessions (no hardcoded seed rows)
const missionStore = new Map<string, MissionRunSummary>();

let latestLiveTelemetry: TelemetryFrame | null = null;
let serverStartTime = Date.now();

function isValidScenarioId(val: unknown): val is ScenarioId {
  return typeof val === 'string' && val in SCENARIOS;
}

function isValidNeuroModelId(val: unknown): val is NeuroModelId {
  return (
    val === 'p710_bio_modular' ||
    val === 'e3_relational' ||
    val === 'e3_conventional' ||
    val === 'e3_random_enc'
  );
}

function isFiniteNumber(val: unknown): val is number {
  return typeof val === 'number' && Number.isFinite(val);
}

async function createApp() {
  const app = express();

  app.disable('x-powered-by');
  app.use(express.json({ limit: '256kb' }));

  // Basic security headers (iframe-compatible: no X-Frame-Options)
  app.use((_req: Request, res: Response, next: NextFunction) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });

  // 1. Health & runtime diagnostics
  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      status: 'ok',
      service: 'synapse-rover-backend',
      uptimeSec: Math.round((Date.now() - serverStartTime) / 1000),
      scenarioCount: SCENARIO_LIST.length,
      storedMissions: missionStore.size,
      loadedNeuroModels: neuroEngine.getBenchmarks().loadedModels.length,
      loadedPyBulletReplays: neuroEngine.listReplays().length,
      liveTelemetryActive: latestLiveTelemetry !== null,
    });
  });

  // 1b. Real Trained NeuroAI Benchmarks, Connectome Audit & Loaded Weights Provenance
  app.get('/api/neuroai/summary', (_req: Request, res: Response) => {
    return res.json(neuroEngine.getBenchmarks());
  });

  // 1b2. Real MaleCNS v1.0 Mode 3 Connectome Graph (1,674 nodes, 3,000 top synapses) & V2 Ablations
  app.get('/api/neuroai/malecns', (_req: Request, res: Response) => {
    return res.json(neuroEngine.getMaleCns());
  });

  // 1c. Real Recorded PyBullet Phase E.3 Replay Traces
  app.get('/api/neuroai/replays', (_req: Request, res: Response) => {
    return res.json({ replays: neuroEngine.listReplays() });
  });

  app.get('/api/neuroai/replays/:id', (req: Request, res: Response) => {
    const id = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
    const replay = neuroEngine.getReplay(id);
    if (!replay) {
      return res.status(404).json({ error: 'PyBullet replay trace not found' });
    }
    return res.json(replay);
  });

  // 1d. Live Trained Neural Network Forward Pass (P7.10 Bio-Modular 316n FAFB-v783 & Phase E.3 Relational)
  app.post('/api/neuroai/infer', (req: Request, res: Response) => {
    const body = req.body as Partial<NeuroInferRequest>;
    if (
      !isValidNeuroModelId(body.modelId) ||
      !Array.isArray(body.featHistory24) ||
      body.featHistory24.length === 0 ||
      body.featHistory24.length > 24 ||
      !Array.isArray(body.state73) ||
      body.state73.length !== 73 ||
      !Array.isArray(body.candidates11) ||
      body.candidates11.length === 0 ||
      body.candidates11.length > 16
    ) {
      return res.status(400).json({ error: 'Invalid NeuroAI inference tensor payload' });
    }

    // Validate finite bounds on input vectors
    const safeFeatHistory: number[][] = body.featHistory24.map((row) =>
      Array.isArray(row) && row.length === 24
        ? row.map((v) => (isFiniteNumber(v) ? Math.max(-50, Math.min(50, v)) : 0))
        : new Array<number>(24).fill(0),
    );
    const safeState73 = body.state73.map((v) =>
      isFiniteNumber(v) ? Math.max(-50, Math.min(50, v)) : 0,
    );
    const safeCands = body.candidates11.map((c) => ({
      action: typeof c?.action === 'string' ? c.action.slice(0, 32) : 'forward',
      features:
        Array.isArray(c?.features) && c.features.length === 11
          ? c.features.map((v) => (isFiniteNumber(v) ? Math.max(-50, Math.min(50, v)) : 0))
          : new Array<number>(11).fill(0),
    }));

    const out = neuroEngine.infer({
      modelId: body.modelId,
      featHistory24: safeFeatHistory,
      state73: safeState73,
      candidates11: safeCands,
    });
    return res.json(out);
  });

  // 2. Scenario catalog
  app.get('/api/scenarios', (_req: Request, res: Response) => {
    res.json({ scenarios: SCENARIO_LIST });
  });

  app.get('/api/scenarios/:id', (req: Request, res: Response) => {
    const id = req.params.id;
    if (!isValidScenarioId(id)) {
      return res.status(404).json({ error: 'Scenario not found' });
    }
    return res.json({ scenario: SCENARIOS[id] });
  });

  // 3. Server-side Autonomous Path Planner & Footprint Clearance Evaluator
  app.post('/api/planner/evaluate', (req: Request, res: Response) => {
    const started = performance.now();
    const body = req.body as Partial<PlannerEvaluateRequest>;

    if (
      !isValidScenarioId(body.scenarioId) ||
      !isFiniteNumber(body.roverX) ||
      !isFiniteNumber(body.roverZ) ||
      !isFiniteNumber(body.headingRad) ||
      !isFiniteNumber(body.targetX) ||
      !isFiniteNumber(body.targetZ)
    ) {
      return res.status(400).json({ error: 'Invalid planner evaluation parameters' });
    }

    const scenario = SCENARIOS[body.scenarioId];
    const clampCoord = (v: number) => Math.max(-100, Math.min(100, v));
    const roverX = clampCoord(body.roverX);
    const roverZ = clampCoord(body.roverZ);
    const targetX = clampCoord(body.targetX);
    const targetZ = clampCoord(body.targetZ);

    // Merge static scenario obstacles with optional dynamic obstacle velocities
    const dynamicMap = new Map<string, { x: number; z: number; vx: number; vz: number; radius: number }>();
    if (Array.isArray(body.dynamicObstacles)) {
      for (const d of body.dynamicObstacles.slice(0, 32)) {
        if (
          d &&
          typeof d.id === 'string' &&
          isFiniteNumber(d.x) &&
          isFiniteNumber(d.z) &&
          isFiniteNumber(d.vx) &&
          isFiniteNumber(d.vz) &&
          isFiniteNumber(d.radius)
        ) {
          dynamicMap.set(d.id, {
            x: clampCoord(d.x),
            z: clampCoord(d.z),
            vx: Math.max(-20, Math.min(20, d.vx)),
            vz: Math.max(-20, Math.min(20, d.vz)),
            radius: Math.max(0.2, Math.min(12, d.radius)),
          });
        }
      }
    }

    const activeObstacles: ActiveObstacle[] = scenario.obstacles.map((o) => {
      const dyn = dynamicMap.get(o.id);
      return {
        id: o.id,
        label: o.label,
        kind: o.kind,
        x: dyn ? dyn.x : o.x,
        z: dyn ? dyn.z : o.z,
        vx: dyn ? dyn.vx : 0,
        vz: dyn ? dyn.vz : 0,
        radius: dyn ? dyn.radius : o.radius,
        height: o.height,
      };
    });

    const pathPoints = computeAStarPath(
      { x: roverX, z: roverZ },
      { x: targetX, z: targetZ },
      activeObstacles,
      scenario,
    );

    // Aim local footprint evaluator at the next lookahead point along the A* path
    const lookahead = pathPoints.length > 2 ? pathPoints[Math.min(2, pathPoints.length - 1)] : { x: targetX, z: targetZ };
    const { candidates, bestAction } = evaluateFootprintCandidates(
      roverX,
      roverZ,
      body.headingRad,
      lookahead.x,
      lookahead.z,
      activeObstacles,
      scenario,
    );

    let peakThreat = 0;
    for (const obs of activeObstacles) {
      if (obs.kind === 'landing_pad') continue;
      const { threat } = computeLplc2Threat(roverX, roverZ, 0, 0, obs);
      if (threat > peakThreat) peakThreat = threat;
    }

    let pathLengthM = 0;
    for (let i = 1; i < pathPoints.length; i++) {
      pathLengthM += Math.hypot(
        pathPoints[i].x - pathPoints[i - 1].x,
        pathPoints[i].z - pathPoints[i - 1].z,
      );
    }

    const response: PlannerEvaluateResponse = {
      scenarioId: scenario.id,
      computedAt: new Date().toISOString(),
      computeTimeMs: Number((performance.now() - started).toFixed(2)),
      recommendedAction: bestAction,
      path: pathPoints,
      candidates,
      lplc2PeakThreat: Number(peakThreat.toFixed(3)),
      pathLengthM: Number(pathLengthM.toFixed(2)),
    };

    return res.json(response);
  });

  // 4. Live Telemetry Ingest & Query
  app.post('/api/telemetry/live', (req: Request, res: Response) => {
    const frame = req.body as Partial<TelemetryFrame>;
    if (
      !isValidScenarioId(frame.scenarioId) ||
      !isFiniteNumber(frame.x) ||
      !isFiniteNumber(frame.z) ||
      !isFiniteNumber(frame.speedMps)
    ) {
      return res.status(400).json({ error: 'Invalid telemetry frame' });
    }
    latestLiveTelemetry = frame as TelemetryFrame;
    return res.json({ received: true, serverTimestampMs: Date.now() });
  });

  app.get('/api/telemetry/live', (_req: Request, res: Response) => {
    return res.json({ telemetry: latestLiveTelemetry });
  });

  // 5. Mission Run Persistence (CRUD)
  app.get('/api/missions', (_req: Request, res: Response) => {
    const missions = Array.from(missionStore.values()).sort((a, b) =>
      b.createdAt.localeCompare(a.createdAt),
    );
    return res.json({ missions });
  });

  app.get('/api/missions/:id', (req: Request, res: Response) => {
    const id = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
    const mission = missionStore.get(id);
    if (!mission) {
      return res.status(404).json({ error: 'Mission run not found' });
    }
    return res.json({ mission });
  });

  app.post('/api/missions', (req: Request, res: Response) => {
    const body = req.body as Partial<MissionRunSummary>;

    if (
      !isValidScenarioId(body.scenarioId) ||
      !isFiniteNumber(body.durationSec) ||
      !isFiniteNumber(body.distanceM) ||
      !isFiniteNumber(body.minClearanceM)
    ) {
      return res.status(400).json({ error: 'Invalid mission payload' });
    }

    // Cap stored runs to prevent unbounded memory growth
    if (missionStore.size >= 40) {
      const oldestKey = Array.from(missionStore.keys()).find(
        (k) => !k.startsWith('run-chicane') && !k.startsWith('run-lplc2'),
      );
      if (oldestKey) missionStore.delete(oldestKey);
    }

    const scenario = SCENARIOS[body.scenarioId];
    const id = `run-${crypto.randomBytes(4).toString('hex')}`;
    const rawName = typeof body.name === 'string' ? body.name.trim().slice(0, 80) : '';
    const rawNotes = typeof body.notes === 'string' ? body.notes.trim().slice(0, 280) : '';

    const run: MissionRunSummary = {
      id,
      name: rawName || `${scenario.name} Snapshot`,
      scenarioId: scenario.id,
      scenarioName: scenario.name,
      createdAt: new Date().toISOString(),
      durationSec: Number(Math.max(0, body.durationSec).toFixed(1)),
      distanceM: Number(Math.max(0, body.distanceM).toFixed(1)),
      avgSpeedMps: isFiniteNumber(body.avgSpeedMps)
        ? Number(Math.max(0, Math.min(20, body.avgSpeedMps)).toFixed(2))
        : 0,
      minClearanceM: Number(Math.max(0, body.minClearanceM).toFixed(2)),
      peakLplc2Threat: isFiniteNumber(body.peakLplc2Threat)
        ? Number(Math.max(0, Math.min(1, body.peakLplc2Threat)).toFixed(3))
        : 0,
      detectionsLogged: isFiniteNumber(body.detectionsLogged)
        ? Math.max(0, Math.round(body.detectionsLogged))
        : 0,
      waypointsCompleted: isFiniteNumber(body.waypointsCompleted)
        ? Math.max(0, Math.round(body.waypointsCompleted))
        : 0,
      totalWaypoints: scenario.waypoints.length,
      status:
        body.status === 'Completed' || body.status === 'Benchmark'
          ? body.status
          : 'Active Snapshot',
      notes: rawNotes || 'Recorded from live autonomous rover telemetry.',
      frames: Array.isArray(body.frames) ? body.frames.slice(-240) : undefined,
    };

    missionStore.set(id, run);
    return res.status(201).json({ mission: run });
  });

  app.delete('/api/missions/:id', (req: Request, res: Response) => {
    const id = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
    if (!missionStore.has(id)) {
      return res.status(404).json({ error: 'Mission run not found' });
    }
    missionStore.delete(id);
    return res.json({ deleted: true, id });
  });

  // Frontend middleware / static serving
  if (!IS_PROD) {
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    const publicDir = path.resolve(__dirname, 'public');
    const distIndex = path.join(distDir, 'index.html');
    if (!fs.existsSync(distIndex)) {
      console.error('Production bundle not found in dist/. Run "npm run build" first, or use "npm run dev".');
      process.exit(1);
    }
    app.use(express.static(distDir));
    app.use(express.static(publicDir));
    app.use((_req: Request, res: Response) => {
      res.sendFile(distIndex);
    });
  }

  // Fallback JSON error handler
  app.use((err: Error, _req: Request, res: Response, _next: NextFunction) => {
    console.error('[Server Error]', err.message);
    res.status(500).json({ error: 'Internal server error' });
  });

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SYNAPSE Rover Simulation running on http://localhost:${PORT}`);
  });
}

createApp().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
