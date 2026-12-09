import * as THREE from 'three';
import { groundHeightAt } from '../shared/scenarios.ts';
import type { ObstacleDef, ScenarioConfig, WaypointDef } from '../shared/types.ts';
import type { ProceduralTextureSet } from './textures.ts';

export interface MovingHazardActor {
  def: ObstacleDef;
  mesh: THREE.Group;
  rotor: THREE.Object3D;
  x: number;
  z: number;
  vx: number;
  vz: number;
  patrolIdx: number;
}

export interface WaypointActor {
  def: WaypointDef;
  group: THREE.Group;
  ring: THREE.Mesh;
  beacon: THREE.Mesh;
  completed: boolean;
}

export interface EnvironmentBuild {
  group: THREE.Group;
  terrainMesh: THREE.Mesh;
  movingHazards: MovingHazardActor[];
  waypointActors: WaypointActor[];
  rotatingDishes: THREE.Object3D[];
  update: (dt: number, elapsedSec: number) => void;
  dispose: () => void;
}

function seededRand(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

export function buildEnvironment(
  scenario: ScenarioConfig,
  textures: ProceduralTextureSet,
): EnvironmentBuild {
  const group = new THREE.Group();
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

  // === 1. MARTIAN CRATERED REGOLITH TERRAIN MESH ===
  const terrainSize = scenario.arenaRadius * 3.1;
  const terrainSegs = 136;
  const terrainGeo = trackGeo(
    new THREE.PlaneGeometry(terrainSize, terrainSize, terrainSegs, terrainSegs),
  );
  terrainGeo.rotateX(-Math.PI / 2);

  const posAttr = terrainGeo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(posAttr.count * 3);
  const baseCol = new THREE.Color(scenario.terrainTint);
  const craterDarkCol = baseCol.clone().multiplyScalar(0.68);
  const rimDustCol = baseCol.clone().lerp(new THREE.Color('#d2895b'), 0.35);

  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const z = posAttr.getZ(i);
    const y = groundHeightAt(x, z, scenario);
    posAttr.setY(i, y);

    const c = baseCol.clone();
    if (y < -0.25) {
      c.lerp(craterDarkCol, Math.min(0.8, Math.abs(y) * 0.55));
    } else if (y > 0.65) {
      c.lerp(rimDustCol, Math.min(0.75, (y - 0.65) * 0.14));
    }
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }
  terrainGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  terrainGeo.computeVertexNormals();

  const terrainMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: textures.terrainAlbedo,
      bumpMap: textures.terrainBump,
      bumpScale: 0.24,
      vertexColors: true,
      roughness: 0.92,
      metalness: 0.04,
    }),
  );

  const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
  terrainMesh.receiveShadow = true;
  terrainMesh.name = 'planetary_terrain';
  group.add(terrainMesh);

  // === 2. SHARED PLANETARY MATERIALS ===
  const whiteShellMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.42, metalness: 0.18 }),
  );
  const darkMetalMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x2a3342, roughness: 0.44, metalness: 0.78 }),
  );
  const titaniumMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.34, metalness: 0.82 }),
  );
  const solarMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: textures.solarPanelAlbedo,
      roughness: 0.22,
      metalness: 0.62,
    }),
  );
  const cargoAmberMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.48, metalness: 0.32 }),
  );
  const basaltMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x5c3c31, roughness: 0.92, metalness: 0.06 }),
  );
  const basaltLightMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x7a5243, roughness: 0.88, metalness: 0.05 }),
  );
  const warmGlowMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xfde68a,
      emissive: 0xf59e0b,
      emissiveIntensity: 1.8,
      roughness: 0.25,
    }),
  );
  const cyanGlowMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x22d3ee,
      emissive: 0x06b6d4,
      emissiveIntensity: 1.9,
      roughness: 0.2,
    }),
  );
  const crimsonGlowMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xf87171,
      emissive: 0xef4444,
      emissiveIntensity: 2.3,
      roughness: 0.2,
    }),
  );
  const padMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: textures.landingPadAlbedo,
      roughness: 0.72,
      metalness: 0.22,
    }),
  );

  // === 3. SCENARIO OBSTACLES & OUTPOST STRUCTURES ===
  const movingHazards: MovingHazardActor[] = [];
  const rotatingDishes: THREE.Object3D[] = [];

  for (const obs of scenario.obstacles) {
    const gy = groundHeightAt(obs.x, obs.z, scenario);
    const holder = new THREE.Group();
    holder.position.set(obs.x, gy, obs.z);
    if (obs.rotationY) holder.rotation.y = obs.rotationY;

    if (obs.kind === 'landing_pad') {
      const padBase = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(obs.radius, obs.radius * 1.06, 0.24, 16)),
        darkMetalMat,
      );
      padBase.position.y = 0.08;
      padBase.receiveShadow = true;
      holder.add(padBase);

      const padTop = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(obs.radius * 0.94, obs.radius * 0.94, 0.06, 24)),
        padMat,
      );
      padTop.position.y = 0.22;
      padTop.receiveShadow = true;
      holder.add(padTop);

      for (let k = 0; k < 4; k++) {
        const a = (k / 4) * Math.PI * 2 + Math.PI * 0.25;
        const post = new THREE.Mesh(
          trackGeo(new THREE.CylinderGeometry(0.08, 0.1, 0.45, 8)),
          darkMetalMat,
        );
        post.position.set(Math.cos(a) * obs.radius * 0.96, 0.28, Math.sin(a) * obs.radius * 0.96);
        holder.add(post);

        const strobe = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.11, 8, 8)), cyanGlowMat);
        strobe.position.set(Math.cos(a) * obs.radius * 0.96, 0.56, Math.sin(a) * obs.radius * 0.96);
        holder.add(strobe);
      }
      group.add(holder);
    } else if (obs.kind === 'habitat') {
      // Pressurized Planetary Habitat Dome with Structural Ribs & Airlock
      const plinth = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(obs.radius * 0.96, obs.radius * 1.04, 0.72, 20)),
        darkMetalMat,
      );
      plinth.position.y = 0.36;
      plinth.castShadow = true;
      plinth.receiveShadow = true;
      holder.add(plinth);

      const dome = new THREE.Mesh(
        trackGeo(new THREE.SphereGeometry(obs.radius * 0.88, 22, 14, 0, Math.PI * 2, 0, Math.PI * 0.56)),
        whiteShellMat,
      );
      dome.position.y = 0.52;
      dome.castShadow = true;
      dome.receiveShadow = true;
      holder.add(dome);

      // Structural titanium meridian ribs
      for (let r = 0; r < 6; r++) {
        const rib = new THREE.Mesh(
          trackGeo(new THREE.TorusGeometry(obs.radius * 0.89, 0.08, 6, 24, Math.PI)),
          titaniumMat,
        );
        rib.position.y = 0.52;
        rib.rotation.y = (r / 6) * Math.PI;
        holder.add(rib);
      }

      // Pressurized Airlock Vestibule + Warm Viewport Strip
      const airlock = new THREE.Mesh(
        trackGeo(new THREE.BoxGeometry(obs.radius * 0.62, 2.2, obs.radius * 0.65)),
        titaniumMat,
      );
      airlock.position.set(0, 1.15, obs.radius * 0.78);
      airlock.castShadow = true;
      holder.add(airlock);

      const hatchGlow = new THREE.Mesh(
        trackGeo(new THREE.BoxGeometry(obs.radius * 0.36, 0.52, 0.08)),
        warmGlowMat,
      );
      hatchGlow.position.set(0, 1.55, obs.radius * 1.11);
      holder.add(hatchGlow);

      // Top environmental comms spire
      const spire = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.06, 0.12, 1.8, 8)),
        titaniumMat,
      );
      spire.position.y = obs.radius * 0.88 + 1.25;
      holder.add(spire);
      const beacon = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.14, 10, 10)), cyanGlowMat);
      beacon.position.y = obs.radius * 0.88 + 2.15;
      holder.add(beacon);

      group.add(holder);
    } else if (obs.kind === 'relay_dish') {
      // Deep-Space Parabolic Telemetry Dish on Lattice Tripod
      const basePad = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(obs.radius * 0.78, obs.radius * 0.92, 0.5, 12)),
        darkMetalMat,
      );
      basePad.position.y = 0.25;
      basePad.castShadow = true;
      holder.add(basePad);

      const mast = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.32, 0.56, 3.8, 10)),
        titaniumMat,
      );
      mast.position.y = 2.2;
      mast.castShadow = true;
      holder.add(mast);

      const dishPivot = new THREE.Group();
      dishPivot.position.y = 4.25;

      const dishProfile = [
        new THREE.Vector2(0.05, 0),
        new THREE.Vector2(0.85, 0.14),
        new THREE.Vector2(1.75, 0.52),
        new THREE.Vector2(2.45, 1.08),
      ];
      const dishMesh = new THREE.Mesh(
        trackGeo(new THREE.LatheGeometry(dishProfile, 22)),
        whiteShellMat,
      );
      dishMesh.rotation.x = Math.PI * 0.34;
      dishMesh.castShadow = true;
      dishPivot.add(dishMesh);

      const feedHorn = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.12, 0.18, 1.35, 8)),
        darkMetalMat,
      );
      feedHorn.rotation.x = Math.PI * 0.34;
      feedHorn.position.set(0, 0.68, 0.92);
      dishPivot.add(feedHorn);

      const tip = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.15, 10, 10)), cyanGlowMat);
      tip.position.set(0, 1.05, 1.44);
      dishPivot.add(tip);

      holder.add(dishPivot);
      rotatingDishes.push(dishPivot);
      group.add(holder);
    } else if (obs.kind === 'solar_array') {
      // Angled Photovoltaic Wing Farm
      for (const zOff of [-1.25, 1.25]) {
        const post = new THREE.Mesh(
          trackGeo(new THREE.CylinderGeometry(0.12, 0.16, 1.65, 8)),
          darkMetalMat,
        );
        post.position.set(0, 0.82, zOff);
        post.castShadow = true;
        holder.add(post);

        const panelFrame = new THREE.Mesh(
          trackGeo(new THREE.BoxGeometry(5.6, 0.08, 1.75)),
          titaniumMat,
        );
        panelFrame.position.set(0, 1.68, zOff);
        panelFrame.rotation.x = 0.38;
        panelFrame.castShadow = true;
        holder.add(panelFrame);

        const cellFace = new THREE.Mesh(
          trackGeo(new THREE.BoxGeometry(5.38, 0.09, 1.56)),
          solarMat,
        );
        cellFace.position.set(0, 1.71, zOff);
        cellFace.rotation.x = 0.38;
        holder.add(cellFace);
      }
      group.add(holder);
    } else if (obs.kind === 'cargo_module') {
      // Armored Planetary Cargo Container with Hazard Trim
      const body = new THREE.Mesh(
        trackGeo(new THREE.BoxGeometry(obs.radius * 1.48, obs.height * 0.88, obs.radius * 1.08)),
        darkMetalMat,
      );
      body.position.y = obs.height * 0.44 + 0.14;
      body.castShadow = true;
      body.receiveShadow = true;
      holder.add(body);

      const stripe = new THREE.Mesh(
        trackGeo(new THREE.BoxGeometry(obs.radius * 1.52, 0.32, obs.radius * 1.12)),
        cargoAmberMat,
      );
      stripe.position.y = obs.height * 0.62;
      holder.add(stripe);

      const lamp = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.28, 0.14, 0.28)), warmGlowMat);
      lamp.position.y = obs.height * 0.88 + 0.22;
      holder.add(lamp);

      group.add(holder);
    } else if (obs.kind === 'moving_hazard') {
      // Hovering Autonomous Patrol Looming Drone (triggers LC4/LPLC2)
      const body = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.68, 0.84, 0.56, 14)),
        darkMetalMat,
      );
      body.position.y = 1.28;
      body.castShadow = true;
      holder.add(body);

      const ring = new THREE.Mesh(
        trackGeo(new THREE.TorusGeometry(0.86, 0.068, 10, 24)),
        crimsonGlowMat,
      );
      ring.rotation.x = Math.PI / 2;
      ring.position.y = 1.28;
      holder.add(ring);

      const eye = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.24, 12, 12)), crimsonGlowMat);
      eye.position.y = 1.62;
      holder.add(eye);

      const rotor = new THREE.Group();
      rotor.position.y = 1.88;
      const b1 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.15, 0.036, 0.14)), titaniumMat);
      const b2 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.14, 0.036, 2.15)), titaniumMat);
      rotor.add(b1, b2);
      holder.add(rotor);

      group.add(holder);
      movingHazards.push({
        def: obs,
        mesh: holder,
        rotor,
        x: obs.x,
        z: obs.z,
        vx: 0,
        vz: 0,
        patrolIdx: 1,
      });
    } else {
      // Faceted Martian Basalt Boulder Cluster
      const core = new THREE.Mesh(
        trackGeo(new THREE.DodecahedronGeometry(obs.radius * 0.78, 1)),
        basaltMat,
      );
      core.scale.set(1.12, obs.height / Math.max(1.2, obs.radius * 1.45), 0.94);
      core.position.y = obs.height * 0.34;
      core.rotation.set(0.25, obs.x * 0.3, 0.18);
      core.castShadow = true;
      core.receiveShadow = true;
      holder.add(core);

      const sub = new THREE.Mesh(
        trackGeo(new THREE.DodecahedronGeometry(obs.radius * 0.46, 0)),
        basaltLightMat,
      );
      sub.position.set(obs.radius * 0.45, obs.height * 0.18, obs.radius * 0.24);
      sub.scale.set(1.1, 0.75, 0.9);
      sub.castShadow = true;
      holder.add(sub);

      group.add(holder);
    }
  }

  // === 4. INSTANCED PLANETARY REGOLITH BOULDERS & RIM SCREE ===
  const rockRand = seededRand(1337 + scenario.id.length * 91);
  const rockCount = 210;
  const rockGeo = trackGeo(new THREE.DodecahedronGeometry(0.42, 0));
  const rockInst = new THREE.InstancedMesh(rockGeo, basaltLightMat, rockCount);
  rockInst.receiveShadow = true;
  const dummy = new THREE.Object3D();

  let placed = 0;
  let attempts = 0;
  while (placed < rockCount && attempts < 1400) {
    attempts++;
    const angle = rockRand() * Math.PI * 2;
    const dist = 6 + rockRand() * (scenario.arenaRadius * 1.18);
    const rx = Math.cos(angle) * dist;
    const rz = Math.sin(angle) * dist;

    // Keep immediate start pad & waypoints clear of decorative rocks
    if (Math.hypot(rx - scenario.startPosition.x, rz - scenario.startPosition.z) < 6.5) continue;
    let blocked = false;
    for (const wp of scenario.waypoints) {
      if (Math.hypot(rx - wp.x, rz - wp.z) < 4.2) {
        blocked = true;
        break;
      }
    }
    if (blocked) continue;

    const ry = groundHeightAt(rx, rz, scenario);
    const sc = dist > scenario.arenaRadius * 0.78 ? 1.4 + rockRand() * 2.8 : 0.35 + rockRand() * 0.75;
    dummy.position.set(rx, ry + sc * 0.16, rz);
    dummy.rotation.set(rockRand() * 3, rockRand() * 3, rockRand() * 3);
    dummy.scale.set(sc * (0.9 + rockRand() * 0.5), sc * (0.55 + rockRand() * 0.45), sc);
    dummy.updateMatrix();
    rockInst.setMatrixAt(placed, dummy.matrix);
    placed++;
  }
  rockInst.count = placed;
  rockInst.instanceMatrix.needsUpdate = true;
  group.add(rockInst);

  // === 5. ANIMATED MISSION WAYPOINT BEACONS ===
  const waypointActors: WaypointActor[] = [];
  for (const wp of scenario.waypoints) {
    const wy = groundHeightAt(wp.x, wp.z, scenario);
    const wpGroup = new THREE.Group();
    wpGroup.position.set(wp.x, wy, wp.z);

    const ringMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.72,
        side: THREE.DoubleSide,
      }),
    );
    const ring = new THREE.Mesh(trackGeo(new THREE.RingGeometry(1.15, 1.48, 28)), ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.08;
    wpGroup.add(ring);

    const beaconMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x22d3ee,
        emissive: 0x06b6d4,
        emissiveIntensity: 1.9,
        roughness: 0.25,
      }),
    );
    const beacon = new THREE.Mesh(trackGeo(new THREE.OctahedronGeometry(0.32, 0)), beaconMat);
    beacon.position.y = 1.65;
    wpGroup.add(beacon);

    group.add(wpGroup);
    waypointActors.push({
      def: wp,
      group: wpGroup,
      ring,
      beacon,
      completed: false,
    });
  }

  // === 6. CONTINUOUS ANIMATION TICK ===
  const update = (dt: number, elapsedSec: number) => {
    // Rotate comms dishes slowly
    for (let i = 0; i < rotatingDishes.length; i++) {
      rotatingDishes[i].rotation.y = Math.sin(elapsedSec * 0.28 + i) * 0.75;
    }

    // Pulse & spin waypoint beacons
    for (let i = 0; i < waypointActors.length; i++) {
      const a = waypointActors[i];
      a.beacon.rotation.y += dt * 1.9;
      a.beacon.position.y = 1.55 + Math.sin(elapsedSec * 2.8 + i) * 0.16;
      const ringMat = a.ring.material as THREE.MeshBasicMaterial;
      const beaconMat = a.beacon.material as THREE.MeshStandardMaterial;
      if (a.completed) {
        ringMat.color.setHex(0x10b981);
        ringMat.opacity = 0.35;
        beaconMat.color.setHex(0x10b981);
        beaconMat.emissive.setHex(0x059669);
      } else {
        ringMat.color.setHex(0x22d3ee);
        ringMat.opacity = 0.55 + 0.25 * Math.sin(elapsedSec * 3.5 + i);
        beaconMat.color.setHex(0x22d3ee);
        beaconMat.emissive.setHex(0x06b6d4);
      }
    }

    // Move hovering looming patrol drones along waypoint patrols
    for (let i = 0; i < movingHazards.length; i++) {
      const h = movingHazards[i];
      h.rotor.rotation.y += dt * 16;

      const patrol = h.def.patrol;
      if (!patrol || patrol.length < 2) continue;

      const target = patrol[h.patrolIdx % patrol.length];
      const dx = target.x - h.x;
      const dz = target.z - h.z;
      const dist = Math.hypot(dx, dz);
      const speed = h.def.patrolSpeed ?? 2.8;

      if (dist < 0.55) {
        h.patrolIdx = (h.patrolIdx + 1) % patrol.length;
      } else {
        const ux = dx / dist;
        const uz = dz / dist;
        h.vx = ux * speed;
        h.vz = uz * speed;
        h.x += h.vx * dt;
        h.z += h.vz * dt;
        const hy = groundHeightAt(h.x, h.z, scenario);
        h.mesh.position.set(h.x, hy + Math.sin(elapsedSec * 3.8 + i) * 0.14, h.z);
      }
    }
  };

  return {
    group,
    terrainMesh,
    movingHazards,
    waypointActors,
    rotatingDishes,
    update,
    dispose: () => {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
    },
  };
}
