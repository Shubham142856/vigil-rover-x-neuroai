import type { ScenarioConfig, ScenarioId } from './types.ts';

export const SCENARIOS: Record<ScenarioId, ScenarioConfig> = {
  'olympus-threat-loop': {
    id: 'olympus-threat-loop',
    name: 'Olympus Looming Threat Loop',
    region: 'Olympus Mons Foothills · Sector 03',
    description:
      'High-speed autonomous test ring with converging aerial patrol drones and basalt outcroppings exercising LC4/LPLC2 looming escape and whisker reflexes.',
    difficulty: 'Dynamic',
    arenaRadius: 68,
    startPosition: { x: 0, z: 26 },
    startHeadingRad: -Math.PI * 0.5,
    sunElevationDeg: 26,
    sunAzimuthDeg: 118,
    fogColor: '#3a2219',
    skyTopColor: '#0e1320',
    skyHorizonColor: '#5c3322',
    terrainTint: '#8e4c32',
    terrainRoughnessScale: 0.72,
    craters: [
      { id: 'ot-c1', x: -20, z: -12, radius: 7.5, depth: 0.9, rimHeight: 0.42 },
      { id: 'ot-c2', x: 22, z: 10, radius: 6.8, depth: 0.85, rimHeight: 0.38 },
      { id: 'ot-c3', x: 4, z: -26, radius: 6.2, depth: 0.78, rimHeight: 0.35 },
    ],
    obstacles: [
      { id: 'hab-ot', label: 'Olympus Relay Dome', kind: 'habitat', x: 0, z: 0, radius: 5.0, height: 5.4 },
      { id: 'dish-ot', label: 'Deep-Space Array W', kind: 'relay_dish', x: -24, z: -22, radius: 2.8, height: 7.2, rotationY: 0.3 },
      { id: 'solar-ot', label: 'Solar Wing East', kind: 'solar_array', x: 24, z: 22, radius: 3.6, height: 2.9, rotationY: -0.5 },
      { id: 'ot-r1', label: 'Basalt Monolith 01', kind: 'boulder', x: -16, z: 8, radius: 2.1, height: 2.4 },
      { id: 'ot-r2', label: 'Basalt Monolith 02', kind: 'boulder', x: 16, z: -8, radius: 2.1, height: 2.3 },
      { id: 'ot-r3', label: 'Regolith Ridge Rock 03', kind: 'boulder', x: -8, z: -18, radius: 2.0, height: 2.1 },
      { id: 'ot-r4', label: 'Regolith Ridge Rock 04', kind: 'boulder', x: 10, z: 17, radius: 2.0, height: 2.2 },
      {
        id: 'threat-1',
        label: 'Looming Patrol Drone 01',
        kind: 'moving_hazard',
        x: -18,
        z: 18,
        radius: 1.35,
        height: 2.1,
        patrol: [
          { x: -20, z: 20 },
          { x: -12, z: -14 },
          { x: 14, z: -18 },
        ],
        patrolSpeed: 3.0,
      },
      {
        id: 'threat-2',
        label: 'Looming Patrol Drone 02',
        kind: 'moving_hazard',
        x: 20,
        z: -16,
        radius: 1.4,
        height: 2.1,
        patrol: [
          { x: 20, z: -16 },
          { x: 18, z: 14 },
          { x: -12, z: 20 },
        ],
        patrolSpeed: 3.3,
      },
      {
        id: 'threat-3',
        label: 'Looming Patrol Drone 03',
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
        patrolSpeed: 2.9,
      },
    ],
    waypoints: [
      { id: 'owp-1', label: 'West Core Beacon', x: -22, z: 14, type: 'science' },
      { id: 'owp-2', label: 'North Relay Node', x: -14, z: -22, type: 'relay' },
      { id: 'owp-3', label: 'East Ridge Gate', x: 22, z: -12, type: 'chicane_gate' },
      { id: 'owp-4', label: 'South Regolith Cache', x: 18, z: 20, type: 'science' },
      { id: 'owp-5', label: 'Landing Pad 01', x: 0, z: 26, type: 'landing_pad' },
    ],
  },

  'habitat-outpost': {
    id: 'habitat-outpost',
    name: 'Ares Habitat Outpost',
    region: 'Arcadia Planitia · Base Alpha',
    description:
      'Pressurized planetary research outpost with habitat domes, solar wings, deep-space comms dishes, basalt boulder fields, and hovering perimeter drones.',
    difficulty: 'Standard',
    arenaRadius: 68,
    startPosition: { x: -24, z: 22 },
    startHeadingRad: -0.65,
    sunElevationDeg: 28,
    sunAzimuthDeg: 45,
    fogColor: '#3c251c',
    skyTopColor: '#101524',
    skyHorizonColor: '#663a27',
    terrainTint: '#9a5437',
    terrainRoughnessScale: 0.65,
    craters: [
      { id: 'ho-c1', x: 12, z: -22, radius: 7.0, depth: 0.85, rimHeight: 0.36 },
      { id: 'ho-c2', x: -26, z: -18, radius: 6.4, depth: 0.78, rimHeight: 0.32 },
    ],
    obstacles: [
      { id: 'pad-1', label: 'Landing Pad Alpha', kind: 'landing_pad', x: -24, z: 22, radius: 4.8, height: 0.2 },
      { id: 'hab-1', label: 'Habitat Dome Alpha', kind: 'habitat', x: -16, z: -12, radius: 5.2, height: 5.8, rotationY: 0.4 },
      { id: 'hab-2', label: 'Bio-Lab Dome Beta', kind: 'habitat', x: -5, z: -19, radius: 4.4, height: 4.9, rotationY: -0.2 },
      { id: 'dish-1', label: 'High-Gain Relay Dish', kind: 'relay_dish', x: 20, z: -15, radius: 2.8, height: 7.4, rotationY: -0.7 },
      { id: 'solar-1', label: 'Solar Array North', kind: 'solar_array', x: 14, z: 12, radius: 3.6, height: 2.9, rotationY: 0.25 },
      { id: 'solar-2', label: 'Solar Array South', kind: 'solar_array', x: 22, z: 17, radius: 3.6, height: 2.9, rotationY: 0.25 },
      { id: 'cargo-1', label: 'Supply Cargo Module', kind: 'cargo_module', x: -22, z: 2, radius: 2.8, height: 2.6, rotationY: 0.6 },
      { id: 'rock-1', label: 'Basalt Boulder A', kind: 'boulder', x: -2, z: 6, radius: 2.1, height: 2.3 },
      { id: 'rock-2', label: 'Basalt Boulder B', kind: 'boulder', x: 7, z: -3, radius: 2.0, height: 2.2 },
      { id: 'rock-3', label: 'Ejecta Rock C', kind: 'boulder', x: -9, z: 15, radius: 1.8, height: 1.9 },
      { id: 'rock-4', label: 'East Outcrop D', kind: 'boulder', x: 28, z: 2, radius: 2.4, height: 2.6 },
      { id: 'rock-5', label: 'South Ridge Rock E', kind: 'boulder', x: 4, z: 24, radius: 2.1, height: 2.2 },
      { id: 'rock-6', label: 'West Scree Rock F', kind: 'boulder', x: -28, z: -6, radius: 2.2, height: 2.4 },
      {
        id: 'drone-1',
        label: 'Scout Drone 01',
        kind: 'moving_hazard',
        x: 2,
        z: -6,
        radius: 1.3,
        height: 2.1,
        patrol: [
          { x: -3, z: -6 },
          { x: 11, z: -9 },
          { x: 10, z: 4 },
          { x: -3, z: 1 },
        ],
        patrolSpeed: 2.5,
      },
      {
        id: 'drone-2',
        label: 'Perimeter Drone 02',
        kind: 'moving_hazard',
        x: 17,
        z: 2,
        radius: 1.35,
        height: 2.1,
        patrol: [
          { x: 16, z: -4 },
          { x: 24, z: 6 },
          { x: 6, z: 16 },
        ],
        patrolSpeed: 2.9,
      },
    ],
    waypoints: [
      { id: 'wp-1', label: 'Cargo Supply Check', x: -12, z: 6, type: 'science' },
      { id: 'wp-2', label: 'Habitat Airlock', x: -5, z: -8, type: 'relay' },
      { id: 'wp-3', label: 'Comms Dish Telemetry', x: 14, z: -10, type: 'relay' },
      { id: 'wp-4', label: 'Solar Farm Inspection', x: 12, z: 20, type: 'science' },
      { id: 'wp-5', label: 'Return to Pad Alpha', x: -19, z: 19, type: 'landing_pad' },
    ],
  },

  'jezero-chicane': {
    id: 'jezero-chicane',
    name: 'Jezero Narrow Chicane',
    region: 'Jezero Delta · Corridor 07',
    description:
      'Tight cargo-module and basalt gate slalom engineered to stress swept-footprint turn checking and non-holonomic arc selection.',
    difficulty: 'Precision',
    arenaRadius: 64,
    startPosition: { x: -30, z: 12 },
    startHeadingRad: -0.15,
    sunElevationDeg: 24,
    sunAzimuthDeg: 62,
    fogColor: '#362119',
    skyTopColor: '#0c111d',
    skyHorizonColor: '#563122',
    terrainTint: '#87482f',
    terrainRoughnessScale: 0.55,
    craters: [
      { id: 'jc-c1', x: -6, z: 22, radius: 6.2, depth: 0.72, rimHeight: 0.34 },
      { id: 'jc-c2', x: 18, z: -22, radius: 6.5, depth: 0.8, rimHeight: 0.36 },
    ],
    obstacles: [
      { id: 'pad-jc', label: 'Drop Pad 01', kind: 'landing_pad', x: -30, z: 12, radius: 4.2, height: 0.2 },
      { id: 'ch-1a', label: 'Cargo Gate N1', kind: 'cargo_module', x: -15, z: 3, radius: 2.6, height: 2.6 },
      { id: 'ch-1b', label: 'Cargo Gate S1', kind: 'cargo_module', x: -15, z: 15, radius: 2.6, height: 2.6 },
      { id: 'ch-2a', label: 'Basalt Pillar N2', kind: 'boulder', x: -3, z: -4, radius: 2.8, height: 2.9 },
      { id: 'ch-2b', label: 'Basalt Pillar S2', kind: 'boulder', x: -2, z: 8.5, radius: 2.5, height: 2.7 },
      { id: 'ch-3a', label: 'Cargo Gate N3', kind: 'cargo_module', x: 10, z: 3, radius: 2.7, height: 2.6 },
      { id: 'ch-3b', label: 'Cargo Gate S3', kind: 'cargo_module', x: 10, z: -9.5, radius: 2.7, height: 2.6 },
      { id: 'ch-4a', label: 'Ridge Rock A', kind: 'boulder', x: 22, z: -1, radius: 2.5, height: 2.6 },
      { id: 'ch-4b', label: 'Ridge Rock B', kind: 'boulder', x: 23, z: 11, radius: 2.3, height: 2.5 },
      { id: 'dish-jc', label: 'Delta Relay Dish', kind: 'relay_dish', x: 30, z: -12, radius: 2.8, height: 7.2, rotationY: 0.5 },
      { id: 'solar-jc', label: 'Outpost Solar Wing', kind: 'solar_array', x: -8, z: -16, radius: 3.4, height: 2.9, rotationY: -0.4 },
      {
        id: 'jc-mover',
        label: 'Chicane Patrol Drone',
        kind: 'moving_hazard',
        x: 4,
        z: 10,
        radius: 1.35,
        height: 2.1,
        patrol: [
          { x: 4, z: 14 },
          { x: 4, z: -12 },
        ],
        patrolSpeed: 2.7,
      },
    ],
    waypoints: [
      { id: 'jwp-1', label: 'Chicane Gate 01', x: -15, z: 9, type: 'chicane_gate' },
      { id: 'jwp-2', label: 'Chicane Gate 02', x: -2.5, z: 2.2, type: 'chicane_gate' },
      { id: 'jwp-3', label: 'Chicane Gate 03', x: 10, z: -3.2, type: 'chicane_gate' },
      { id: 'jwp-4', label: 'Delta Relay Beacon', x: 27, z: -4, type: 'relay' },
    ],
  },

  'gale-crater-survey': {
    id: 'gale-crater-survey',
    name: 'Gale Crater Survey',
    region: 'Mount Sharp Basin · Sector 09',
    description:
      'Long-range geological crater traverse across terraced regolith basins, basalt fields, and perimeter relay beacons.',
    difficulty: 'Survey',
    arenaRadius: 72,
    startPosition: { x: -28, z: -22 },
    startHeadingRad: 0.72,
    sunElevationDeg: 30,
    sunAzimuthDeg: 32,
    fogColor: '#3f281d',
    skyTopColor: '#111626',
    skyHorizonColor: '#6d3e28',
    terrainTint: '#a15b3c',
    terrainRoughnessScale: 0.88,
    craters: [
      { id: 'gc-c1', x: -14, z: 4, radius: 8.2, depth: 1.05, rimHeight: 0.48 },
      { id: 'gc-c2', x: 14, z: -14, radius: 7.4, depth: 0.92, rimHeight: 0.42 },
      { id: 'gc-c3', x: 8, z: 18, radius: 6.5, depth: 0.85, rimHeight: 0.38 },
    ],
    obstacles: [
      { id: 'pad-gc', label: 'Survey Drop Pad', kind: 'landing_pad', x: -28, z: -22, radius: 4.5, height: 0.2 },
      { id: 'cargo-gc', label: 'Core Sample Depot', kind: 'cargo_module', x: 26, z: 20, radius: 2.9, height: 2.6, rotationY: -0.3 },
      { id: 'dish-gc', label: 'Basin Relay Dish', kind: 'relay_dish', x: -20, z: 24, radius: 2.8, height: 7.1, rotationY: 0.9 },
      { id: 'gc-r1', label: 'Crater Rim Rock 01', kind: 'boulder', x: -12, z: -8, radius: 2.2, height: 2.5 },
      { id: 'gc-r2', label: 'Crater Rim Rock 02', kind: 'boulder', x: 8, z: -14, radius: 2.3, height: 2.6 },
      { id: 'gc-r3', label: 'Central Outpost Dome', kind: 'habitat', x: 1, z: 2, radius: 4.4, height: 5.0 },
      { id: 'gc-r4', label: 'Basalt Cluster 04', kind: 'boulder', x: 16, z: 6, radius: 2.2, height: 2.3 },
      { id: 'gc-r5', label: 'Basalt Cluster 05', kind: 'boulder', x: -10, z: 14, radius: 2.1, height: 2.2 },
      { id: 'gc-r6', label: 'South Rim Boulder 06', kind: 'boulder', x: 6, z: 22, radius: 2.3, height: 2.5 },
      { id: 'gc-r7', label: 'North Ejecta Rock 07', kind: 'boulder', x: -4, z: -24, radius: 2.1, height: 2.3 },
      {
        id: 'gc-drone',
        label: 'Survey Recon Drone',
        kind: 'moving_hazard',
        x: 12,
        z: -4,
        radius: 1.35,
        height: 2.1,
        patrol: [
          { x: 14, z: -10 },
          { x: -12, z: 4 },
          { x: 10, z: 16 },
        ],
        patrolSpeed: 3.0,
      },
    ],
    waypoints: [
      { id: 'gwp-1', label: 'North Rim Core Site', x: -6, z: -16, type: 'science' },
      { id: 'gwp-2', label: 'Basin Floor Sample', x: 12, z: -2, type: 'science' },
      { id: 'gwp-3', label: 'Sample Depot Drop', x: 20, z: 16, type: 'relay' },
      { id: 'gwp-4', label: 'West Relay Uplink', x: -12, z: 20, type: 'relay' },
    ],
  },
};

export const SCENARIO_LIST: ScenarioConfig[] = Object.values(SCENARIOS);

/**
 * Deterministic Martian planetary terrain elevation function:
 * undulating wind-sculpted regolith dunes + impact crater bowls/rims + outer caldera mesa wall.
 */
export function groundHeightAt(x: number, z: number, scenario: ScenarioConfig): number {
  const s = scenario.terrainRoughnessScale;
  const distFromCenter = Math.hypot(x, z);
  const rimStart = scenario.arenaRadius * 0.82;

  // Multi-octave planetary dune undulation
  let h =
    (Math.sin(x * 0.065) * Math.cos(z * 0.055) * 0.52 +
      Math.sin(x * 0.14 + z * 0.11) * 0.18 +
      Math.cos(x * 0.03 - z * 0.038) * 0.35) *
    s;

  // Impact crater depressions with raised ejecta rims
  for (let i = 0; i < scenario.craters.length; i++) {
    const c = scenario.craters[i];
    const d = Math.hypot(x - c.x, z - c.z);
    if (d < c.radius * 1.45) {
      const u = d / c.radius;
      if (u < 1.0) {
        h -= c.depth * Math.cos(u * Math.PI * 0.5) * Math.cos(u * Math.PI * 0.5);
      }
      const rimDist = Math.abs(u - 1.05);
      if (rimDist < 0.4) {
        const rimT = 1 - rimDist / 0.4;
        h += c.rimHeight * rimT * rimT;
      }
    }
  }

  // Dramatic outer Martian caldera / canyon ridge beyond arena boundary
  if (distFromCenter > rimStart) {
    const t = Math.min(1, (distFromCenter - rimStart) / 36);
    const angle = Math.atan2(z, x);
    const mesaMod = 0.72 + 0.32 * Math.sin(angle * 5 + 0.6) + 0.18 * Math.cos(angle * 9 - 0.4);
    h += t * t * 14.5 * mesaMod;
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
