import * as THREE from 'three';
import { groundHeightAt } from '../shared/scenarios.ts';
import type { ObstacleKind, ScenarioConfig, Vec2 } from '../shared/types.ts';

export interface CustomHurdleActor {
  id: string;
  label: string;
  kind: ObstacleKind;
  mesh: THREE.Group;
  rotor?: THREE.Object3D;
  x: number;
  z: number;
  vx: number;
  vz: number;
  radius: number;
  height: number;
  patrolStart?: Vec2;
  patrolEnd?: Vec2;
  patrolSpeed?: number;
  patrolForward?: boolean;
  dispose: () => void;
}

export function createCustomHurdleActor(params: {
  id: string;
  tool: 'drop_boulder' | 'drop_barrier' | 'spawn_looming';
  x: number;
  z: number;
  roverX: number;
  roverZ: number;
  roverHeadingRad: number;
  scenario: ScenarioConfig;
}): CustomHurdleActor {
  const { id, tool, x, z, roverX, roverZ, roverHeadingRad, scenario } = params;
  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];
  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    materials.push(m);
    return m;
  };

  const group = new THREE.Group();
  const y = groundHeightAt(x, z, scenario);
  group.position.set(x, y, z);

  if (tool === 'drop_boulder') {
    const basaltMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x624236, roughness: 0.9, metalness: 0.08 }),
    );
    const screeMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x7c5646, roughness: 0.88, metalness: 0.05 }),
    );
    const beaconMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xf59e0b,
        emissiveIntensity: 1.8,
        roughness: 0.25,
      }),
    );

    const core = new THREE.Mesh(trackGeo(new THREE.DodecahedronGeometry(1.18, 1)), basaltMat);
    core.scale.set(1.12, 0.82, 0.96);
    core.position.y = 0.72;
    core.rotation.set(0.3, x * 0.4, 0.2);
    core.castShadow = true;
    core.receiveShadow = true;
    group.add(core);

    const shoulder = new THREE.Mesh(trackGeo(new THREE.DodecahedronGeometry(0.68, 0)), screeMat);
    shoulder.position.set(0.72, 0.36, 0.32);
    shoulder.scale.set(1.1, 0.7, 0.9);
    shoulder.castShadow = true;
    group.add(shoulder);

    const scree2 = new THREE.Mesh(trackGeo(new THREE.DodecahedronGeometry(0.52, 0)), screeMat);
    scree2.position.set(-0.68, 0.26, -0.35);
    scree2.castShadow = true;
    group.add(scree2);

    // Reflective survey marker pin so user can spot dropped rocks at night
    const pin = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.03, 0.03, 0.55, 8)), screeMat);
    pin.position.set(0, 1.48, 0);
    group.add(pin);
    const beacon = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.08, 10, 10)), beaconMat);
    beacon.position.set(0, 1.78, 0);
    group.add(beacon);

    return {
      id,
      label: 'Dropped Boulder',
      kind: 'boulder',
      mesh: group,
      x,
      z,
      vx: 0,
      vz: 0,
      radius: 1.45,
      height: 1.8,
      dispose: () => {
        geometries.forEach((g) => g.dispose());
        materials.forEach((m) => m.dispose());
      },
    };
  }

  if (tool === 'drop_barrier') {
    const steelMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0x2a3444, roughness: 0.46, metalness: 0.75 }),
    );
    const amberMat = trackMat(
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.38, metalness: 0.25 }),
    );
    const lampMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xf97316,
        emissive: 0xf97316,
        emissiveIntensity: 2.2,
        roughness: 0.2,
      }),
    );

    // Align barrier broadside to rover heading so it acts as a roadblock hurdle
    group.rotation.y = roverHeadingRad;

    for (const side of [-1, 1]) {
      const foot = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.28, 0.14, 0.95)), steelMat);
      foot.position.set(side * 1.15, 0.07, 0);
      foot.castShadow = true;
      group.add(foot);

      const post = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.14, 1.38, 0.14)), steelMat);
      post.position.set(side * 1.15, 0.72, 0);
      post.castShadow = true;
      group.add(post);

      const lamp = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.09, 10, 10)), lampMat);
      lamp.position.set(side * 1.15, 1.48, 0);
      group.add(lamp);
    }

    const upperRail = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.55, 0.28, 0.12)), amberMat);
    upperRail.position.set(0, 1.05, 0);
    upperRail.castShadow = true;
    group.add(upperRail);

    const lowerRail = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.55, 0.22, 0.12)), steelMat);
    lowerRail.position.set(0, 0.52, 0);
    lowerRail.castShadow = true;
    group.add(lowerRail);

    return {
      id,
      label: 'Safety Barrier',
      kind: 'cargo_module',
      mesh: group,
      x,
      z,
      vx: 0,
      vz: 0,
      radius: 1.55,
      height: 1.55,
      dispose: () => {
        geometries.forEach((g) => g.dispose());
        materials.forEach((m) => m.dispose());
      },
    };
  }

  // 'spawn_looming' — Dynamic approaching looming drone heading toward the rover
  const hullMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x1f2937, roughness: 0.42, metalness: 0.78 }),
  );
  const crimsonMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xef4444,
      emissiveIntensity: 2.6,
      roughness: 0.2,
    }),
  );
  const metalMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.28, metalness: 0.88 }),
  );

  const body = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.68, 0.82, 0.56, 14)), hullMat);
  body.position.y = 1.25;
  body.castShadow = true;
  group.add(body);

  const ring = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.84, 0.065, 10, 24)), crimsonMat);
  ring.rotation.x = Math.PI / 2;
  ring.position.y = 1.25;
  group.add(ring);

  const coreEye = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.24, 12, 12)), crimsonMat);
  coreEye.position.y = 1.58;
  group.add(coreEye);

  const rotor = new THREE.Group();
  rotor.position.y = 1.84;
  const blade1 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.1, 0.035, 0.14)), metalMat);
  const blade2 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.14, 0.035, 2.1)), metalMat);
  rotor.add(blade1, blade2);
  group.add(rotor);

  // Set patrol vector passing across/toward the rover's position so LC4/LPLC2 triggers immediately
  const dx = roverX - x;
  const dz = roverZ - z;
  const dist = Math.max(0.1, Math.hypot(dx, dz));
  const ux = dx / dist;
  const uz = dz / dist;
  const targetX = x + ux * Math.min(18, dist + 6);
  const targetZ = z + uz * Math.min(18, dist + 6);

  return {
    id,
    label: 'Looming Drone',
    kind: 'moving_hazard',
    mesh: group,
    rotor,
    x,
    z,
    vx: ux * 3.1,
    vz: uz * 3.1,
    radius: 1.25,
    height: 2.0,
    patrolStart: { x, z },
    patrolEnd: { x: targetX, z: targetZ },
    patrolSpeed: 3.1,
    patrolForward: true,
    dispose: () => {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
    },
  };
}
