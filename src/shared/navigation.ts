import { groundNormalAt } from './scenarios.ts';
import type {
  CandidateActionName,
  FootprintCandidateDiagnostic,
  ObstacleKind,
  ScenarioConfig,
  Vec2,
} from './types.ts';

export interface ActiveObstacle {
  id: string;
  label: string;
  kind: ObstacleKind;
  x: number;
  z: number;
  vx: number;
  vz: number;
  radius: number;
  height: number;
}

export const ROVER_FOOTPRINT_RADIUS = 1.18;
export const SAFETY_MARGIN_M = 0.42;

/**
 * Evaluates bio-inspired EMD-LPLC2 looming threat potential (0..1) from an approaching
 * obstacle based on its angular size expansion rate d(theta)/dt and time-to-collision.
 */
export function computeLplc2Threat(
  roverX: number,
  roverZ: number,
  roverVx: number,
  roverVz: number,
  obs: ActiveObstacle,
): { threat: number; closingSpeed: number; distance: number } {
  const dx = obs.x - roverX;
  const dz = obs.z - roverZ;
  const centerDist = Math.hypot(dx, dz);
  const surfaceDist = Math.max(0.05, centerDist - obs.radius - ROVER_FOOTPRINT_RADIUS);

  if (centerDist < 0.001) {
    return { threat: 1, closingSpeed: 0, distance: 0 };
  }

  const ux = dx / centerDist;
  const uz = dz / centerDist;

  // Relative velocity along line of sight (positive = closing)
  const relVx = roverVx - obs.vx;
  const relVz = roverVz - obs.vz;
  const closingSpeed = relVx * ux + relVz * uz;

  if (closingSpeed <= 0.08 && surfaceDist > 3.5) {
    return { threat: 0, closingSpeed, distance: surfaceDist };
  }

  // Optical angular expansion rate theta_dot = (2 * R * v_closing) / (d^2 + R^2)
  const effectiveR = Math.max(0.7, obs.radius);
  const angularExpansion =
    Math.max(0, closingSpeed) * (2 * effectiveR) / (centerDist * centerDist + effectiveR * effectiveR);

  // Proximity amplification for moving hazards vs static obstacles
  const moverBoost = obs.kind === 'moving_hazard' ? 1.45 : 0.72;
  const proximityTerm = surfaceDist < 5.0 ? Math.pow(1 - surfaceDist / 5.0, 1.6) * (obs.kind === 'moving_hazard' ? 0.62 : 0.28) : 0;

  const rawThreat = Math.min(1, angularExpansion * 2.1 * moverBoost + proximityTerm);
  return {
    threat: Number(rawThreat.toFixed(3)),
    closingSpeed: Number(closingSpeed.toFixed(2)),
    distance: Number(surfaceDist.toFixed(2)),
  };
}

/**
 * Evaluates the minimum edge-to-edge clearance from a rover position to all solid obstacles.
 */
export function computeMinClearance(
  x: number,
  z: number,
  obstacles: ActiveObstacle[],
  arenaRadius: number,
): { clearance: number; blockingId: string | null } {
  let minClearance = Math.max(0, arenaRadius * 0.86 - Math.hypot(x, z) - ROVER_FOOTPRINT_RADIUS);
  let blockingId: string | null = minClearance < 0.5 ? 'arena_rim' : null;

  for (let i = 0; i < obstacles.length; i++) {
    const o = obstacles[i];
    if (o.kind === 'landing_pad') continue; // Traversable foundation pad
    const d = Math.hypot(x - o.x, z - o.z) - (o.radius + ROVER_FOOTPRINT_RADIUS);
    if (d < minClearance) {
      minClearance = d;
      blockingId = o.id;
    }
  }

  return { clearance: minClearance, blockingId };
}

/**
 * Swept-Footprint Turn Checker evaluating 6 candidate rover maneuvers.
 * Projects the rover's physical footprint along each arc over a 1.6s horizon
 * accounting for obstacle motion, slope limits, and goal alignment.
 */
export function evaluateFootprintCandidates(
  roverX: number,
  roverZ: number,
  headingRad: number,
  targetX: number,
  targetZ: number,
  obstacles: ActiveObstacle[],
  scenario: ScenarioConfig,
): { candidates: FootprintCandidateDiagnostic[]; bestAction: CandidateActionName } {
  const specs: Array<{
    action: CandidateActionName;
    speed: number;
    yawRate: number;
    horizonSec: number;
  }> = [
    { action: 'forward', speed: 3.4, yawRate: 0, horizonSec: 1.5 },
    { action: 'arc_left', speed: 2.8, yawRate: 0.72, horizonSec: 1.5 },
    { action: 'arc_right', speed: 2.8, yawRate: -0.72, horizonSec: 1.5 },
    { action: 'pivot_left', speed: 0.55, yawRate: 1.35, horizonSec: 1.1 },
    { action: 'pivot_right', speed: 0.55, yawRate: -1.35, horizonSec: 1.1 },
    { action: 'reverse', speed: -1.6, yawRate: 0.25, horizonSec: 1.1 },
  ];

  const baseDistToTarget = Math.hypot(targetX - roverX, targetZ - roverZ);
  const desiredHeading = Math.atan2(targetX - roverX, targetZ - roverZ);

  const candidates: FootprintCandidateDiagnostic[] = [];

  for (const spec of specs) {
    const steps = 6;
    const dt = spec.horizonSec / steps;
    let simX = roverX;
    let simZ = roverZ;
    let simHeading = headingRad;
    let minSweptClearance = 99;
    let rejectedBy: string | null = null;
    let maxSlopeViolation = false;

    for (let s = 1; s <= steps; s++) {
      simHeading += spec.yawRate * dt;
      simX += Math.sin(simHeading) * spec.speed * dt;
      simZ += Math.cos(simHeading) * spec.speed * dt;

      // Predict dynamic obstacle positions at t = s * dt
      const tFuture = s * dt;
      for (let i = 0; i < obstacles.length; i++) {
        const o = obstacles[i];
        if (o.kind === 'landing_pad') continue;
        const ox = o.x + o.vx * tFuture * 0.85;
        const oz = o.z + o.vz * tFuture * 0.85;
        const marginBoost = o.kind === 'moving_hazard' ? 0.65 : 0;
        const c = Math.hypot(simX - ox, simZ - oz) - (o.radius + ROVER_FOOTPRINT_RADIUS + marginBoost);
        if (c < minSweptClearance) {
          minSweptClearance = c;
          if (c < SAFETY_MARGIN_M) {
            rejectedBy = o.kind === 'moving_hazard' ? `lplc2:${o.id}` : `footprint:${o.id}`;
          }
        }
      }

      const rimClearance = scenario.arenaRadius * 0.88 - Math.hypot(simX, simZ) - ROVER_FOOTPRINT_RADIUS;
      if (rimClearance < minSweptClearance) {
        minSweptClearance = rimClearance;
        if (rimClearance < SAFETY_MARGIN_M) {
          rejectedBy = 'perimeter_rim';
        }
      }

      const norm = groundNormalAt(simX, simZ, scenario);
      if (norm.ny < 0.86) {
        maxSlopeViolation = true;
        if (!rejectedBy) rejectedBy = 'steep_slope';
      }
    }

    const sweptFree = minSweptClearance >= SAFETY_MARGIN_M && !maxSlopeViolation;
    const endDistToTarget = Math.hypot(targetX - simX, targetZ - simZ);
    const progressGain = baseDistToTarget - endDistToTarget;

    let headingErr = desiredHeading - simHeading;
    while (headingErr > Math.PI) headingErr -= Math.PI * 2;
    while (headingErr < -Math.PI) headingErr += Math.PI * 2;
    const alignmentScore = Math.cos(headingErr) * 2.2;

    const clearanceScore = Math.min(4.5, Math.max(-4.0, minSweptClearance)) * 0.72;
    const actionPenalty =
      spec.action === 'reverse'
        ? -2.8
        : spec.action === 'pivot_left' || spec.action === 'pivot_right'
          ? -0.9
          : spec.action === 'forward'
            ? 0.25
            : 0;

    const score = (sweptFree ? 5.0 : -8.0) + progressGain * 1.15 + alignmentScore + clearanceScore + actionPenalty;

    candidates.push({
      action: spec.action,
      allowed: sweptFree,
      sweptFree,
      estimatedClearanceM: Number(Math.max(0, minSweptClearance).toFixed(2)),
      score: Number(score.toFixed(2)),
      rejectedBy: sweptFree ? null : rejectedBy,
    });
  }

  candidates.sort((a, b) => b.score - a.score);
  const bestAction = candidates[0]?.action ?? 'forward';

  // Return in canonical order for deterministic UI table display
  const order: CandidateActionName[] = [
    'forward',
    'arc_left',
    'arc_right',
    'pivot_left',
    'pivot_right',
    'reverse',
  ];
  const ordered = order.map(
    (name) => candidates.find((c) => c.action === name) as FootprintCandidateDiagnostic,
  );

  return { candidates: ordered, bestAction };
}

/**
 * 2D Grid A* pathfinder with inflated rover footprint clearance and path smoothing.
 * Runs quickly (< 3ms) on both server and client.
 */
export function computeAStarPath(
  start: Vec2,
  goal: Vec2,
  obstacles: ActiveObstacle[],
  scenario: ScenarioConfig,
): Vec2[] {
  const cellSize = 2.0;
  const halfExtent = Math.ceil(scenario.arenaRadius * 0.9);
  const gridDim = Math.floor((halfExtent * 2) / cellSize) + 1;

  const toGrid = (v: number) =>
    Math.max(0, Math.min(gridDim - 1, Math.round((v + halfExtent) / cellSize)));
  const toWorld = (i: number) => i * cellSize - halfExtent;

  const sx = toGrid(start.x);
  const sz = toGrid(start.z);
  const gx = toGrid(goal.x);
  const gz = toGrid(goal.z);

  if (sx === gx && sz === gz) {
    return [start, goal];
  }

  // Build blocked/cost grid
  const totalCells = gridDim * gridDim;
  const blocked = new Uint8Array(totalCells);
  const proxCost = new Float32Array(totalCells);

  for (let iz = 0; iz < gridDim; iz++) {
    const wz = toWorld(iz);
    for (let ix = 0; ix < gridDim; ix++) {
      const wx = toWorld(ix);
      const idx = iz * gridDim + ix;

      if (Math.hypot(wx, wz) > scenario.arenaRadius * 0.88) {
        blocked[idx] = 1;
        continue;
      }

      let minC = 99;
      for (let k = 0; k < obstacles.length; k++) {
        const o = obstacles[k];
        if (o.kind === 'landing_pad') continue;
        // Treat moving hazards as soft repulsion in global planner, static as hard obstacles
        const d = Math.hypot(wx - o.x, wz - o.z) - (o.radius + ROVER_FOOTPRINT_RADIUS + 0.55);
        if (o.kind !== 'moving_hazard' && d < 0) {
          blocked[idx] = 1;
          break;
        }
        if (d < minC) minC = d;
      }
      if (!blocked[idx] && minC < 3.5) {
        proxCost[idx] = (3.5 - minC) * 1.4;
      }
    }
  }

  // Ensure start and goal cells are reachable
  blocked[sz * gridDim + sx] = 0;
  blocked[gz * gridDim + gx] = 0;

  const gScore = new Float32Array(totalCells).fill(Infinity);
  const fScore = new Float32Array(totalCells).fill(Infinity);
  const cameFrom = new Int32Array(totalCells).fill(-1);
  const closed = new Uint8Array(totalCells);
  const inOpen = new Uint8Array(totalCells);

  const startIdx = sz * gridDim + sx;
  const goalIdx = gz * gridDim + gx;
  gScore[startIdx] = 0;
  fScore[startIdx] = Math.hypot(gx - sx, gz - sz);

  const openList: number[] = [startIdx];
  inOpen[startIdx] = 1;

  const dirs = [
    [1, 0, 1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, 1],
    [1, 1, 1.414],
    [1, -1, 1.414],
    [-1, 1, 1.414],
    [-1, -1, 1.414],
  ];

  let found = false;
  let iterations = 0;
  const maxIterations = 4500;

  while (openList.length > 0 && iterations < maxIterations) {
    iterations++;
    // Pop lowest fScore
    let bestPos = 0;
    let bestF = fScore[openList[0]];
    for (let i = 1; i < openList.length; i++) {
      const f = fScore[openList[i]];
      if (f < bestF) {
        bestF = f;
        bestPos = i;
      }
    }

    const current = openList[bestPos];
    openList[bestPos] = openList[openList.length - 1];
    openList.pop();
    inOpen[current] = 0;

    if (current === goalIdx) {
      found = true;
      break;
    }

    closed[current] = 1;
    const cx = current % gridDim;
    const cz = (current - cx) / gridDim;

    for (let d = 0; d < dirs.length; d++) {
      const nx = cx + dirs[d][0];
      const nz = cz + dirs[d][1];
      if (nx < 0 || nx >= gridDim || nz < 0 || nz >= gridDim) continue;
      const nIdx = nz * gridDim + nx;
      if (closed[nIdx] || blocked[nIdx]) continue;

      const tentativeG = gScore[current] + dirs[d][2] + proxCost[nIdx];
      if (tentativeG < gScore[nIdx]) {
        cameFrom[nIdx] = current;
        gScore[nIdx] = tentativeG;
        fScore[nIdx] = tentativeG + Math.hypot(gx - nx, gz - nz);
        if (!inOpen[nIdx]) {
          openList.push(nIdx);
          inOpen[nIdx] = 1;
        }
      }
    }
  }

  if (!found) {
    return [start, goal];
  }

  // Reconstruct raw path
  const raw: Vec2[] = [];
  let cur = goalIdx;
  while (cur !== -1 && cur !== startIdx) {
    const cx = cur % gridDim;
    const cz = (cur - cx) / gridDim;
    raw.push({ x: toWorld(cx), z: toWorld(cz) });
    cur = cameFrom[cur];
  }
  raw.push(start);
  raw.reverse();
  raw[raw.length - 1] = goal;

  // Lightweight path decimation + Laplacian smoothing (preserving endpoints)
  if (raw.length <= 3) return raw;
  const smoothed: Vec2[] = raw.map((p) => ({ ...p }));
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 1; i < smoothed.length - 1; i++) {
      const mx = (smoothed[i - 1].x + smoothed[i].x * 2 + smoothed[i + 1].x) * 0.25;
      const mz = (smoothed[i - 1].z + smoothed[i].z * 2 + smoothed[i + 1].z) * 0.25;
      const { clearance } = computeMinClearance(mx, mz, obstacles, scenario.arenaRadius);
      if (clearance > SAFETY_MARGIN_M + 0.15) {
        smoothed[i].x = mx;
        smoothed[i].z = mz;
      }
    }
  }

  return smoothed;
}
