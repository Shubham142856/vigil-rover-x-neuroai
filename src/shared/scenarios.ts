import type { ScenarioConfig, ScenarioId } from './types.ts';

export const SCENARIOS: Record<ScenarioId, ScenarioConfig> = {
  'habitat-outpost': {
    id: 'habitat-outpost',
    name: 'Ares Base Outpost',
    region: 'Arcadia Planitia · 46.7°N 188.0°E',
    description:
      'Full planetary base infrastructure featuring pressurized habitat domes, deep-space comms array, photovoltaic farm, landing pad, and live patrol drones.',
    difficulty: 'Standard',
    arenaRadius: 68,
    startPosition: { x: -24, z: 22 },
    startHeadingRad: -0.65,
    sunElevationDeg: 31,
    sunAzimuthDeg: 42,
    fogColor: '#1b1514',
    skyTopColor: '#0e1320',
    skyHorizonColor: '#3a261f',
    terrainTint: '#a65c42',
    terrainRoughnessScale: 0.72,
    craters: [
      { id: 'c1', x: -34, z: -26, radius: 11, depth: 2.0, rimHeight: 0.9 },
      { id: 'c2', x: 34, z: 28, radius: 13, depth: 2.3, rimHeight: 1.0 },
      { id: 'c3', x: 38, z: -28, radius: 9.5, depth: 1.7, rimHeight: 0.75 },
    ],
    obstacles: [
      { id: 'pad-1', label: 'Landing Pad Alpha', kind: 'landing_pad', x: -24, z: 22, radius: 4.8, height: 0.25 },
      { id: 'hab-1', label: 'Habitat Dome Alpha', kind: 'habitat', x: -16, z: -12, radius: 5.4, height: 5.2, rotationY: 0.4 },
      { id: 'hab-2', label: 'Hydroponics Module', kind: 'habitat', x: -5, z: -19, radius: 4.3, height: 4.2, rotationY: -0.2 },
      { id: 'dish-1', label: 'Deep-Space Relay Dish', kind: 'relay_dish', x: 20, z: -15, radius: 3.1, height: 7.4, rotationY: -0.7 },
      { id: 'solar-1', label: 'Solar Array North', kind: 'solar_array', x: 14, z: 12, radius: 3.6, height: 2.4, rotationY: 0.25 },
      { id: 'solar-2', label: 'Solar Array South', kind: 'solar_array', x: 22, z: 17, radius: 3.6, height: 2.4, rotationY: 0.25 },
      { id: 'cargo-1', label: 'ISRU Cargo Depot', kind: 'cargo_module', x: -22, z: 2, radius: 2.8, height: 2.6, rotationY: 0.6 },
      { id: 'rock-1', label: 'Basalt Monolith A', kind: 'boulder', x: -2, z: 6, radius: 2.3, height: 2.5 },
      { id: 'rock-2', label: 'Basalt Outcrop B', kind: 'boulder', x: 7, z: -3, radius: 2.1, height: 2.1 },
      { id: 'rock-3', label: 'Regolith Spire C', kind: 'boulder', x: -9, z: 15, radius: 1.8, height: 1.9 },
      { id: 'rock-4', label: 'Olivine Boulder D', kind: 'boulder', x: 28, z: 2, radius: 2.6, height: 2.7 },
      { id: 'rock-5', label: 'Breccia Cluster E', kind: 'boulder', x: 4, z: 24, radius: 2.2, height: 2.0 },
      { id: 'rock-6', label: 'Crater Ejecta F', kind: 'boulder', x: -28, z: -6, radius: 2.4, height: 2.2 },
      {
        id: 'drone-1',
        label: 'Patrol Recon Drone 01',
        kind: 'moving_hazard',
        x: 2,
        z: -6,
        radius: 1.35,
        height: 2.1,
        patrol: [
          { x: -3, z: -6 },
          { x: 11, z: -9 },
          { x: 10, z: 4 },
          { x: -3, z: 1 },
        ],
        patrolSpeed: 2.9,
      },
      {
        id: 'drone-2',
        label: 'Dust-Vortex Hazard 02',
        kind: 'moving_hazard',
        x: 17,
        z: 2,
        radius: 1.45,
        height: 2.4,
        patrol: [
          { x: 16, z: -4 },
          { x: 24, z: 6 },
          { x: 6, z: 16 },
        ],
        patrolSpeed: 2.5,
      },
    ],
    waypoints: [
      { id: 'wp-1', label: 'Cargo Transfer Gate', x: -12, z: 6, type: 'science' },
      { id: 'wp-2', label: 'Habitat Airlock Check', x: -5, z: -8, type: 'relay' },
      { id: 'wp-3', label: 'Deep-Space Relay Link', x: 14, z: -10, type: 'relay' },
      { id: 'wp-4', label: 'Solar Farm Inspection', x: 12, z: 20, type: 'science' },
      { id: 'wp-5', label: 'Return to Landing Pad', x: -19, z: 19, type: 'landing_pad' },
    ],
  },

  'jezero-chicane': {
    id: 'jezero-chicane',
    name: 'Jezero Chicane Trial',
    region: 'Jezero Delta · 18.4°N 77.5°E',
    description:
      'High-precision boulder corridor inspired by swept-footprint turn verification. Tests tight clearance estimation and non-holonomic arc selection.',
    difficulty: 'Precision',
    arenaRadius: 64,
    startPosition: { x: -30, z: 12 },
    startHeadingRad: -0.15,
    sunElevationDeg: 26,
    sunAzimuthDeg: 62,
    fogColor: '#1d1613',
    skyTopColor: '#101420',
    skyHorizonColor: '#482c1f',
    terrainTint: '#b56a46',
    terrainRoughnessScale: 0.85,
    craters: [
      { id: 'jc1', x: -18, z: -24, radius: 10, depth: 1.9, rimHeight: 0.85 },
      { id: 'jc2', x: 24, z: 24, radius: 12, depth: 2.1, rimHeight: 0.95 },
    ],
    obstacles: [
      { id: 'pad-jc', label: 'Start Calibration Pad', kind: 'landing_pad', x: -30, z: 12, radius: 4.2, height: 0.2 },
      // Chicane Gate 1 walls
      { id: 'ch-1a', label: 'Chicane Pillar N1', kind: 'boulder', x: -15, z: 3, radius: 2.6, height: 3.1 },
      { id: 'ch-1b', label: 'Chicane Pillar S1', kind: 'boulder', x: -15, z: 15, radius: 2.6, height: 2.9 },
      // Chicane Gate 2 staggered
      { id: 'ch-2a', label: 'Chicane Pillar N2', kind: 'boulder', x: -3, z: -4, radius: 2.8, height: 3.4 },
      { id: 'ch-2b', label: 'Chicane Pillar S2', kind: 'boulder', x: -2, z: 8.5, radius: 2.5, height: 2.8 },
      // Chicane Gate 3 staggered
      { id: 'ch-3a', label: 'Chicane Pillar N3', kind: 'boulder', x: 10, z: 3, radius: 2.7, height: 3.3 },
      { id: 'ch-3b', label: 'Chicane Pillar S3', kind: 'boulder', x: 10, z: -9.5, radius: 2.7, height: 3.0 },
      // Chicane Exit & Relay
      { id: 'ch-4a', label: 'Delta Monolith A', kind: 'boulder', x: 22, z: -1, radius: 2.5, height: 2.8 },
      { id: 'ch-4b', label: 'Delta Monolith B', kind: 'boulder', x: 23, z: 11, radius: 2.3, height: 2.5 },
      { id: 'dish-jc', label: 'Telemetry Relay Mast', kind: 'relay_dish', x: 30, z: -12, radius: 3.0, height: 7.2, rotationY: 0.5 },
      { id: 'solar-jc', label: 'Delta Power Skid', kind: 'solar_array', x: -8, z: -16, radius: 3.4, height: 2.3, rotationY: -0.4 },
      {
        id: 'jc-mover',
        label: 'Cross-Corridor Drone',
        kind: 'moving_hazard',
        x: 4,
        z: 10,
        radius: 1.3,
        height: 2.0,
        patrol: [
          { x: 4, z: 14 },
          { x: 4, z: -12 },
        ],
        patrolSpeed: 2.6,
      },
    ],
    waypoints: [
      { id: 'jwp-1', label: 'Chicane Gate 01', x: -15, z: 9, type: 'chicane_gate' },
      { id: 'jwp-2', label: 'Chicane Gate 02', x: -2.5, z: 2.2, type: 'chicane_gate' },
      { id: 'jwp-3', label: 'Chicane Gate 03', x: 10, z: -3.2, type: 'chicane_gate' },
      { id: 'jwp-4', label: 'Delta Relay Finish', x: 27, z: -4, type: 'relay' },
    ],
  },

  'olympus-threat-loop': {
    id: 'olympus-threat-loop',
    name: 'Olympus Threat Loop',
    region: 'Tharsis Rise · 18.6°N 226.2°E',
    description:
      'Closed-loop dynamic evasion course with converging autonomous hazards engineered to exercise bio-inspired EMD-LPLC2 looming-threat reflexes.',
    difficulty: 'Dynamic',
    arenaRadius: 68,
    startPosition: { x: 0, z: 26 },
    startHeadingRad: -Math.PI * 0.5,
    sunElevationDeg: 22,
    sunAzimuthDeg: 115,
    fogColor: '#16141a',
    skyTopColor: '#090d19',
    skyHorizonColor: '#2d2334',
    terrainTint: '#8e5a4f',
    terrainRoughnessScale: 0.68,
    craters: [
      { id: 'ot1', x: 0, z: 0, radius: 8.5, depth: 1.5, rimHeight: 0.7 },
      { id: 'ot2', x: -32, z: 18, radius: 11, depth: 2.0, rimHeight: 0.9 },
      { id: 'ot3', x: 32, z: -20, radius: 10, depth: 1.8, rimHeight: 0.8 },
    ],
    obstacles: [
      { id: 'hab-ot', label: 'Central Command Dome', kind: 'habitat', x: 0, z: 0, radius: 4.8, height: 4.9 },
      { id: 'dish-ot', label: 'LPLC2 Beacon Dish', kind: 'relay_dish', x: -24, z: -22, radius: 3.1, height: 7.4, rotationY: 0.3 },
      { id: 'solar-ot', label: 'Tharsis Solar Bank', kind: 'solar_array', x: 24, z: 22, radius: 3.5, height: 2.4, rotationY: -0.5 },
      { id: 'ot-r1', label: 'Lava Tube Spire 1', kind: 'boulder', x: -16, z: 8, radius: 2.4, height: 2.8 },
      { id: 'ot-r2', label: 'Lava Tube Spire 2', kind: 'boulder', x: 16, z: -8, radius: 2.4, height: 2.6 },
      { id: 'ot-r3', label: 'Basalt Ridge 3', kind: 'boulder', x: -8, z: -18, radius: 2.2, height: 2.3 },
      { id: 'ot-r4', label: 'Basalt Ridge 4', kind: 'boulder', x: 10, z: 17, radius: 2.2, height: 2.2 },
      {
        id: 'threat-1',
        label: 'Looming Interceptor 01',
        kind: 'moving_hazard',
        x: -18,
        z: 18,
        radius: 1.45,
        height: 2.2,
        patrol: [
          { x: -20, z: 20 },
          { x: -12, z: -14 },
          { x: 14, z: -18 },
        ],
        patrolSpeed: 3.7,
      },
      {
        id: 'threat-2',
        label: 'Looming Interceptor 02',
        kind: 'moving_hazard',
        x: 20,
        z: -16,
        radius: 1.45,
        height: 2.2,
        patrol: [
          { x: 20, z: -16 },
          { x: 18, z: 14 },
          { x: -12, z: 20 },
        ],
        patrolSpeed: 3.4,
      },
      {
        id: 'threat-3',
        label: 'Sweep Hazard 03',
        kind: 'moving_hazard',
        x: 0,
        z: -24,
        radius: 1.35,
        height: 2.1,
        patrol: [
          { x: -18, z: -22 },
          { x: 18, z: -22 },
          { x: 22, z: 4 },
          { x: -22, z: 4 },
        ],
        patrolSpeed: 3.2,
      },
    ],
    waypoints: [
      { id: 'owp-1', label: 'West Quadrant Loop', x: -22, z: 14, type: 'science' },
      { id: 'owp-2', label: 'North Ridge Checkpoint', x: -14, z: -22, type: 'relay' },
      { id: 'owp-3', label: 'East Flank Gate', x: 22, z: -12, type: 'chicane_gate' },
      { id: 'owp-4', label: 'South Loop Closing', x: 18, z: 20, type: 'science' },
      { id: 'owp-5', label: 'Origin Pad', x: 0, z: 26, type: 'landing_pad' },
    ],
  },

  'gale-crater-survey': {
    id: 'gale-crater-survey',
    name: 'Gale Crater Survey',
    region: 'Aeolis Mons · 5.4°S 137.8°E',
    description:
      'Deep crater basin geological survey with pronounced elevation relief, scattered basalt ejecta fields, and long-range autonomous route planning.',
    difficulty: 'Survey',
    arenaRadius: 72,
    startPosition: { x: -28, z: -22 },
    startHeadingRad: 0.72,
    sunElevationDeg: 36,
    sunAzimuthDeg: 25,
    fogColor: '#1f1814',
    skyTopColor: '#121826',
    skyHorizonColor: '#523626',
    terrainTint: '#bc754e',
    terrainRoughnessScale: 1.15,
    craters: [
      { id: 'gc1', x: 0, z: 2, radius: 16, depth: 2.8, rimHeight: 1.25 },
      { id: 'gc2', x: -26, z: 20, radius: 11, depth: 2.0, rimHeight: 0.9 },
      { id: 'gc3', x: 28, z: -18, radius: 12, depth: 2.2, rimHeight: 1.0 },
    ],
    obstacles: [
      { id: 'pad-gc', label: 'Skycrane Drop Zone', kind: 'landing_pad', x: -28, z: -22, radius: 4.5, height: 0.2 },
      { id: 'cargo-gc', label: 'Core Sample Cache', kind: 'cargo_module', x: 26, z: 20, radius: 2.9, height: 2.6, rotationY: -0.3 },
      { id: 'dish-gc', label: 'Rim Comm Relay', kind: 'relay_dish', x: -20, z: 24, radius: 3.0, height: 7.1, rotationY: 0.9 },
      { id: 'gc-r1', label: 'Sedimentary Slab 01', kind: 'boulder', x: -12, z: -8, radius: 2.5, height: 2.6 },
      { id: 'gc-r2', label: 'Sedimentary Slab 02', kind: 'boulder', x: 8, z: -14, radius: 2.7, height: 3.1 },
      { id: 'gc-r3', label: 'Central Peak Rock', kind: 'boulder', x: 1, z: 2, radius: 3.0, height: 3.5 },
      { id: 'gc-r4', label: 'Ejecta Boulder 04', kind: 'boulder', x: 16, z: 6, radius: 2.4, height: 2.5 },
      { id: 'gc-r5', label: 'Ejecta Boulder 05', kind: 'boulder', x: -10, z: 14, radius: 2.3, height: 2.3 },
      { id: 'gc-r6', label: 'Rim Outcrop 06', kind: 'boulder', x: 6, z: 22, radius: 2.6, height: 2.9 },
      { id: 'gc-r7', label: 'North Ejecta 07', kind: 'boulder', x: -4, z: -24, radius: 2.2, height: 2.4 },
      {
        id: 'gc-drone',
        label: 'Ingenuity Scout Craft',
        kind: 'moving_hazard',
        x: 12,
        z: -4,
        radius: 1.35,
        height: 2.2,
        patrol: [
          { x: 14, z: -10 },
          { x: -12, z: 4 },
          { x: 10, z: 16 },
        ],
        patrolSpeed: 2.8,
      },
    ],
    waypoints: [
      { id: 'gwp-1', label: 'North Rim Overlook', x: -6, z: -16, type: 'science' },
      { id: 'gwp-2', label: 'Crater Floor Sample', x: 12, z: -2, type: 'science' },
      { id: 'gwp-3', label: 'South Core Cache', x: 20, z: 16, type: 'relay' },
      { id: 'gwp-4', label: 'West Relay Ridge', x: -12, z: 20, type: 'relay' },
    ],
  },
};

export const SCENARIO_LIST: ScenarioConfig[] = Object.values(SCENARIOS);

/**
 * Deterministic analytical planetary terrain height function shared between
 * the Three.js terrain mesh, rover wheel suspension kinematics, and backend path planner.
 */
export function groundHeightAt(x: number, z: number, scenario: ScenarioConfig): number {
  const s = scenario.terrainRoughnessScale;

  // Smooth multi-frequency undulating Martian dunes & ridges
  let h =
    Math.sin(x * 0.048) * Math.cos(z * 0.044) * 0.85 * s +
    Math.sin(x * 0.11 + z * 0.085) * 0.32 * s +
    Math.cos(x * 0.025 - z * 0.032) * 0.65 * s;

  // Distant natural canyon rim rising gently outside playable radius (no rectangular walls!)
  const distFromCenter = Math.hypot(x, z);
  const rimStart = scenario.arenaRadius * 0.82;
  if (distFromCenter > rimStart) {
    const t = Math.min(1, (distFromCenter - rimStart) / 36);
    const angle = Math.atan2(z, x);
    const mesaMod = 0.72 + 0.28 * Math.sin(angle * 5 + 0.7) + 0.18 * Math.cos(angle * 9 - 0.4);
    h += t * t * 14.5 * mesaMod;
  }

  // Analytical impact craters (bowl depression + raised ejecta rim)
  for (let i = 0; i < scenario.craters.length; i++) {
    const c = scenario.craters[i];
    const d = Math.hypot(x - c.x, z - c.z);
    if (d < c.radius * 1.65) {
      const rNorm = d / c.radius;
      if (rNorm < 1.0) {
        // Parabolic bowl
        const bowl = (1 - rNorm * rNorm) * c.depth;
        h -= bowl;
      }
      // Gaussian raised rim peaked at rNorm = 1.02
      const rimDelta = rNorm - 1.02;
      const rim = Math.exp(-(rimDelta * rimDelta) / 0.055) * c.rimHeight;
      h += rim;
    }
  }

  // Flatten around landing pads and habitat structures for realistic engineered foundations
  for (let i = 0; i < scenario.obstacles.length; i++) {
    const o = scenario.obstacles[i];
    if (o.kind === 'landing_pad' || o.kind === 'habitat' || o.kind === 'solar_array') {
      const d = Math.hypot(x - o.x, z - o.z);
      const flatR = o.radius + 2.8;
      if (d < flatR) {
        const blend = Math.max(0, Math.min(1, (d - o.radius) / 2.8));
        const smooth = blend * blend * (3 - 2 * blend);
        const padTarget = 0.05;
        h = padTarget * (1 - smooth) + h * smooth;
      }
    }
  }

  return h;
}

/**
 * Computes unit surface normal at (x, z) via central finite differences.
 */
export function groundNormalAt(
  x: number,
  z: number,
  scenario: ScenarioConfig,
): { nx: number; ny: number; nz: number } {
  const eps = 0.35;
  const hL = groundHeightAt(x - eps, z, scenario);
  const hR = groundHeightAt(x + eps, z, scenario);
  const hD = groundHeightAt(x, z - eps, scenario);
  const hU = groundHeightAt(x, z + eps, scenario);

  const dx = (hR - hL) / (2 * eps);
  const dz = (hU - hD) / (2 * eps);
  const len = Math.hypot(-dx, 1, -dz) || 1;
  return {
    nx: -dx / len,
    ny: 1 / len,
    nz: -dz / len,
  };
}
