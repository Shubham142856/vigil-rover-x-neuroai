import * as THREE from 'three';
import { groundHeightAt } from '../shared/scenarios.ts';
import type { ObstacleDef, ScenarioConfig, WaypointDef } from '../shared/types.ts';
import type { ProceduralTextureSet } from './textures.ts';

export interface MovingHazardActor {
  def: ObstacleDef;
  mesh: THREE.Group;
  x: number;
  z: number;
  vx: number;
  vz: number;
  patrolIndex: number;
  rotorGroup: THREE.Object3D;
}

export interface WaypointActor {
  def: WaypointDef;
  group: THREE.Group;
  ringMesh: THREE.Mesh;
  ringMat: THREE.MeshStandardMaterial;
  completed: boolean;
}

export interface EnvironmentBuild {
  group: THREE.Group;
  terrainMesh: THREE.Mesh;
  movingHazards: MovingHazardActor[];
  waypointActors: WaypointActor[];
  animatedDishes: THREE.Object3D[];
  obstacleGroups: Map<string, THREE.Group>;
  update: (dt: number, elapsed: number) => void;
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

/**
 * Builds the full continuous planetary terrain, canyon horizon perimeter,
 * instanced regolith rock scatter, base infrastructure modules, moving hazards,
 * and scientific waypoint beacons.
 */
export function buildEnvironment(
  scenario: ScenarioConfig,
  textures: ProceduralTextureSet,
): EnvironmentBuild {
  const group = new THREE.Group();
  group.name = `env-${scenario.id}`;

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

  // === 1. CONTINUOUS PLANETARY TERRAIN HEIGHTFIELD (NO RECTANGULAR BOX WALLS) ===
  const terrainSize = 230;
  const segments = 148;
  const terrainGeo = trackGeo(new THREE.PlaneGeometry(terrainSize, terrainSize, segments, segments));
  terrainGeo.rotateX(-Math.PI / 2);

  const posAttr = terrainGeo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(posAttr.count * 3);
  const baseColor = new THREE.Color(scenario.terrainTint);
  const darkRock = new THREE.Color(0x472d25);
  const paleDust = new THREE.Color(0xd79b76);
  const tmpColor = new THREE.Color();

  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const z = posAttr.getZ(i);
    const y = groundHeightAt(x, z, scenario);
    posAttr.setY(i, y);

    // Stratify vertex color by elevation (crater floor dark, rim sunlit, mesa stratified)
    const hNorm = THREE.MathUtils.clamp((y + 2.5) / 8.5, 0, 1);
    tmpColor.copy(baseColor);
    if (y < -0.4) {
      tmpColor.lerp(darkRock, Math.min(0.45, Math.abs(y + 0.4) * 0.22));
    } else if (y > 2.0) {
      const band = Math.sin(y * 2.1) * 0.5 + 0.5;
      tmpColor.lerp(darkRock, band * 0.35);
      tmpColor.lerp(paleDust, (1 - band) * 0.2);
    } else {
      tmpColor.lerp(paleDust, hNorm * 0.16);
    }

    colors[i * 3] = tmpColor.r;
    colors[i * 3 + 1] = tmpColor.g;
    colors[i * 3 + 2] = tmpColor.b;
  }

  terrainGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  terrainGeo.computeVertexNormals();

  const terrainMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: textures.terrainAlbedo,
      bumpMap: textures.terrainBump,
      bumpScale: 0.12,
      vertexColors: true,
      roughness: 0.92,
      metalness: 0.04,
    }),
  );

  const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
  terrainMesh.name = 'planetary-terrain';
  terrainMesh.receiveShadow = true;
  group.add(terrainMesh);

  // Subtle Coordinate Survey Grid Decal Ring centered on arena
  const gridRingGeo = trackGeo(new THREE.RingGeometry(scenario.arenaRadius * 0.78, scenario.arenaRadius * 0.785, 96));
  gridRingGeo.rotateX(-Math.PI / 2);
  const gridRingMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.18,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    }),
  );
  const perimeterRing = new THREE.Mesh(gridRingGeo, gridRingMat);
  perimeterRing.position.y = 0.08;
  group.add(perimeterRing);

  // === 2. SHARED INFRASTRUCTURE PBR MATERIALS ===
  const whiteCompositeMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.52, metalness: 0.14 }),
  );
  const darkSteelMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0x263040, roughness: 0.48, metalness: 0.72 }),
  );
  const brushedAlumMat = trackMat(
    new THREE.MeshPhysicalMaterial({ color: 0x94a3b8, roughness: 0.25, metalness: 0.88, clearcoat: 0.2 }),
  );
  const warmWindowMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xfde68a,
      emissive: 0xf59e0b,
      emissiveIntensity: 1.15,
      roughness: 0.15,
      metalness: 0.1,
    }),
  );
  const hazardAccentMat = trackMat(
    new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.45, metalness: 0.2 }),
  );
  const solarMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      map: textures.solarPanelAlbedo,
      roughness: 0.16,
      metalness: 0.55,
      clearcoat: 0.9,
      clearcoatRoughness: 0.12,
    }),
  );
  const basaltMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x5c3e32,
      roughness: 0.9,
      metalness: 0.08,
    }),
  );
  const basaltHighlightMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x765140,
      roughness: 0.86,
      metalness: 0.06,
    }),
  );
  const padTopMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: textures.landingPadAlbedo,
      roughness: 0.78,
      metalness: 0.12,
    }),
  );
  const beaconAmberMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0xf59e0b,
      emissiveIntensity: 1.9,
      roughness: 0.2,
    }),
  );
  const hazardCrimsonMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xef4444,
      emissiveIntensity: 2.1,
      roughness: 0.2,
    }),
  );
  const shadowDiscMat = trackMat(
    new THREE.MeshBasicMaterial({
      map: textures.contactShadowAlpha,
      transparent: true,
      depthWrite: false,
      opacity: 0.42,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    }),
  );

  // === 3. INSTANCED REGOLITH COBBLES & PEBBLES (PER-INSTANCE SCALE + TINT) ===
  const rand = seededRand(scenario.id.length * 1337 + 91);
  const scatterCount = 220;
  const pebbleGeo = trackGeo(new THREE.DodecahedronGeometry(0.42, 0));
  const pebbleMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.92,
      metalness: 0.05,
    }),
  );
  const pebbles = new THREE.InstancedMesh(pebbleGeo, pebbleMat, scatterCount);
  pebbles.castShadow = false;
  pebbles.receiveShadow = true;

  const dummy = new THREE.Object3D();
  const rockPalette = [0x6e4738, 0x825542, 0x56392e, 0x926149, 0x4b332b];
  const instColor = new THREE.Color();

  let placed = 0;
  let attempts = 0;
  while (placed < scatterCount && attempts < 1400) {
    attempts++;
    const angle = rand() * Math.PI * 2;
    const dist = 5 + Math.sqrt(rand()) * (scenario.arenaRadius * 1.05);
    const rx = Math.cos(angle) * dist;
    const rz = Math.sin(angle) * dist;

    // Keep clear of landing pads and rover start
    if (Math.hypot(rx - scenario.startPosition.x, rz - scenario.startPosition.z) < 5.5) continue;
    let tooClose = false;
    for (const o of scenario.obstacles) {
      if (Math.hypot(rx - o.x, rz - o.z) < o.radius + 1.2) {
        tooClose = true;
        break;
      }
    }
    if (tooClose) continue;

    const sx = 0.45 + rand() * 1.1;
    const sy = 0.3 + rand() * 0.55;
    const sz = 0.45 + rand() * 1.1;
    const gy = groundHeightAt(rx, rz, scenario);

    dummy.position.set(rx, gy + sy * 0.22, rz);
    dummy.rotation.set(rand() * 0.4, rand() * Math.PI * 2, rand() * 0.4);
    dummy.scale.set(sx, sy, sz);
    dummy.updateMatrix();
    pebbles.setMatrixAt(placed, dummy.matrix);

    instColor.setHex(rockPalette[Math.floor(rand() * rockPalette.length)]);
    instColor.offsetHSL((rand() - 0.5) * 0.03, (rand() - 0.5) * 0.08, (rand() - 0.5) * 0.08);
    pebbles.setColorAt(placed, instColor);
    placed++;
  }
  pebbles.count = placed;
  pebbles.instanceMatrix.needsUpdate = true;
  if (pebbles.instanceColor) pebbles.instanceColor.needsUpdate = true;
  pebbles.computeBoundingSphere();
  group.add(pebbles);

  // === 4. INFRASTRUCTURE & OBSTACLE COMPOSITE BUILDERS ===
  const movingHazards: MovingHazardActor[] = [];
  const animatedDishes: THREE.Object3D[] = [];
  const obstacleGroups = new Map<string, THREE.Group>();

  for (const obs of scenario.obstacles) {
    const gy = groundHeightAt(obs.x, obs.z, scenario);
    const itemGroup = new THREE.Group();
    itemGroup.position.set(obs.x, gy, obs.z);
    if (obs.rotationY) itemGroup.rotation.y = obs.rotationY;
    itemGroup.name = obs.id;

    if (obs.kind === 'landing_pad') {
      // Octagonal composite landing pad + 4 perimeter guidance pylons
      const baseSlab = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(obs.radius, obs.radius * 1.07, 0.28, 8)),
        darkSteelMat,
      );
      baseSlab.position.y = 0.14;
      baseSlab.receiveShadow = true;
      itemGroup.add(baseSlab);

      const deck = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(obs.radius * 0.94, obs.radius * 0.94, 0.04, 24)),
        padTopMat,
      );
      deck.position.y = 0.29;
      deck.receiveShadow = true;
      itemGroup.add(deck);

      for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
        const px = Math.cos(a) * (obs.radius * 0.94);
        const pz = Math.sin(a) * (obs.radius * 0.94);
        const pylon = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.08, 0.12, 0.65, 8)), brushedAlumMat);
        pylon.position.set(px, 0.44, pz);
        pylon.castShadow = true;
        itemGroup.add(pylon);

        const lightCap = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.11, 10, 10)), beaconAmberMat);
        lightCap.position.set(px, 0.8, pz);
        itemGroup.add(lightCap);
      }
    } else if (obs.kind === 'habitat') {
      // Multi-part Pressurized Planetary Habitat Dome
      const r = obs.radius * 0.88;
      const foundation = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(r * 1.05, r * 1.12, 0.65, 16)),
        darkSteelMat,
      );
      foundation.position.y = 0.32;
      foundation.castShadow = true;
      foundation.receiveShadow = true;
      itemGroup.add(foundation);

      const lowerRing = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(r, r * 1.02, 1.35, 24)),
        whiteCompositeMat,
      );
      lowerRing.position.y = 1.3;
      lowerRing.castShadow = true;
      lowerRing.receiveShadow = true;
      itemGroup.add(lowerRing);

      const dome = new THREE.Mesh(
        trackGeo(new THREE.SphereGeometry(r, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.5)),
        whiteCompositeMat,
      );
      dome.position.y = 1.96;
      dome.scale.y = 0.72;
      dome.castShadow = true;
      dome.receiveShadow = true;
      itemGroup.add(dome);

      // Warm lit observation window band
      const windowBand = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(r * 1.015, r * 1.015, 0.34, 24, 1, true)),
        warmWindowMat,
      );
      windowBand.position.y = 1.48;
      itemGroup.add(windowBand);

      // 6 External Structural Titanium Ribs
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        const rib = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.18, 1.65, 0.24)), brushedAlumMat);
        rib.position.set(Math.cos(a) * r, 1.35, Math.sin(a) * r);
        rib.rotation.y = -a;
        rib.castShadow = true;
        itemGroup.add(rib);
      }

      // Pressurized Airlock Tunnel + Door
      const airlock = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.75, 1.85, 2.2)), darkSteelMat);
      airlock.position.set(0, 1.05, r + 0.65);
      airlock.castShadow = true;
      airlock.receiveShadow = true;
      itemGroup.add(airlock);

      const airlockFrame = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.1, 1.35, 0.14)), hazardAccentMat);
      airlockFrame.position.set(0, 0.95, r + 1.75);
      itemGroup.add(airlockFrame);

      // Roof Environmental Spire
      const spire = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.12, 0.2, 1.4, 10)), brushedAlumMat);
      spire.position.y = 1.96 + r * 0.72 + 0.45;
      itemGroup.add(spire);
    } else if (obs.kind === 'relay_dish') {
      // Deep-Space Articulated Parabolic Comms Dish
      const plinth = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(1.6, 1.95, 0.9, 8)), darkSteelMat);
      plinth.position.y = 0.45;
      plinth.castShadow = true;
      plinth.receiveShadow = true;
      itemGroup.add(plinth);

      const tower = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.55, 0.85, 3.2, 10)), brushedAlumMat);
      tower.position.y = 2.4;
      tower.castShadow = true;
      itemGroup.add(tower);

      const gimbal = new THREE.Group();
      gimbal.position.y = 4.25;
      itemGroup.add(gimbal);

      const dishProfile = [
        new THREE.Vector2(0.0, 0.0),
        new THREE.Vector2(0.7, 0.14),
        new THREE.Vector2(1.5, 0.52),
        new THREE.Vector2(2.3, 1.15),
        new THREE.Vector2(2.42, 1.24),
      ];
      const parabolicGeo = trackGeo(new THREE.LatheGeometry(dishProfile, 26));
      const dishTilt = new THREE.Group();
      dishTilt.rotation.x = 0.78;
      gimbal.add(dishTilt);

      const dishBody = new THREE.Mesh(parabolicGeo, whiteCompositeMat);
      dishBody.castShadow = true;
      dishTilt.add(dishBody);

      const feedHorn = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.12, 0.22, 1.7, 12)), darkSteelMat);
      feedHorn.position.y = 1.25;
      dishTilt.add(feedHorn);

      const beaconTip = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.16, 12, 12)), beaconAmberMat);
      beaconTip.position.y = 2.15;
      dishTilt.add(beaconTip);

      animatedDishes.push(gimbal);
    } else if (obs.kind === 'solar_array') {
      // Dual-Wing Photovoltaic Power Array
      for (const sx of [-1.45, 1.45]) {
        const post = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.14, 0.2, 1.45, 10)), darkSteelMat);
        post.position.set(sx, 0.72, 0);
        post.castShadow = true;
        itemGroup.add(post);

        const footing = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.7, 0.25, 0.7)), brushedAlumMat);
        footing.position.set(sx, 0.12, 0);
        itemGroup.add(footing);
      }

      const torqueTube = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.1, 0.1, 5.2, 10)), brushedAlumMat);
      torqueTube.rotation.z = Math.PI / 2;
      torqueTube.position.y = 1.48;
      itemGroup.add(torqueTube);

      const panelFrame = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(5.6, 0.12, 2.8)), brushedAlumMat);
      panelFrame.position.y = 1.62;
      panelFrame.rotation.x = 0.36;
      panelFrame.castShadow = true;
      panelFrame.receiveShadow = true;
      itemGroup.add(panelFrame);

      const solarSurface = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(5.38, 0.04, 2.58)), solarMat);
      solarSurface.position.set(0, 1.68, 0.02);
      solarSurface.rotation.x = 0.36;
      itemGroup.add(solarSurface);
    } else if (obs.kind === 'cargo_module') {
      // Ribbed ISRU Propellant & Cargo Skid
      const skid = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(3.8, 0.3, 2.4)), darkSteelMat);
      skid.position.y = 0.15;
      skid.castShadow = true;
      skid.receiveShadow = true;
      itemGroup.add(skid);

      const tank = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.82, 0.82, 3.2, 18)), whiteCompositeMat);
      tank.rotation.z = Math.PI / 2;
      tank.position.set(0, 1.25, -0.2);
      tank.castShadow = true;
      itemGroup.add(tank);

      for (const rx of [-1.0, 0, 1.0]) {
        const band = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.84, 0.05, 8, 20)), hazardAccentMat);
        band.rotation.y = Math.PI / 2;
        band.position.set(rx, 1.25, -0.2);
        itemGroup.add(band);
      }

      const crate = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.4, 0.9, 0.85)), brushedAlumMat);
      crate.position.set(0.7, 0.72, 0.72);
      crate.castShadow = true;
      itemGroup.add(crate);
    } else if (obs.kind === 'moving_hazard') {
      // Dynamic Hovering Patrol Recon / Interceptor Hazard (triggers LPLC2 looming reflex)
      const hoverHeight = 1.15;
      const droneCore = new THREE.Group();
      droneCore.position.y = hoverHeight;
      itemGroup.add(droneCore);

      const body = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.62, 0.48, 0.44, 14)), darkSteelMat);
      body.castShadow = true;
      droneCore.add(body);

      const domeTop = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.55, 16, 12, 0, Math.PI * 2, 0, Math.PI * 0.5)), brushedAlumMat);
      domeTop.position.y = 0.18;
      droneCore.add(domeTop);

      const warningRing = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.72, 0.06, 10, 24)), hazardCrimsonMat);
      warningRing.rotation.x = Math.PI / 2;
      droneCore.add(warningRing);

      // Spinning Twin Rotor Blades
      const rotorGroup = new THREE.Group();
      rotorGroup.position.y = 0.56;
      droneCore.add(rotorGroup);

      const rotorMast = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.05, 0.06, 0.28, 8)), brushedAlumMat);
      rotorGroup.add(rotorMast);

      const blade1 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.1, 0.03, 0.14)), darkSteelMat);
      blade1.position.y = 0.1;
      rotorGroup.add(blade1);

      const blade2 = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.14, 0.03, 2.1)), darkSteelMat);
      blade2.position.y = 0.1;
      rotorGroup.add(blade2);

      // Ground contact shadow beneath hover drone
      const droneShadow = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(2.3, 2.3)), shadowDiscMat);
      droneShadow.rotation.x = -Math.PI / 2;
      droneShadow.position.y = 0.04;
      itemGroup.add(droneShadow);

      movingHazards.push({
        def: obs,
        mesh: itemGroup,
        x: obs.x,
        z: obs.z,
        vx: 0,
        vz: 0,
        patrolIndex: 1,
        rotorGroup,
      });
    } else {
      // Multi-lobe Geological Basalt Boulder Outcrop (3-5 distinct faceted parts)
      const rSeed = seededRand(obs.x * 31 + obs.z * 17 + 101);
      const mainGeo = trackGeo(new THREE.DodecahedronGeometry(obs.radius * 0.86, 1));
      const pAttr = mainGeo.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < pAttr.count; i++) {
        const vx = pAttr.getX(i);
        const vy = pAttr.getY(i);
        const vz = pAttr.getZ(i);
        const jitter = 0.84 + 0.28 * Math.sin(vx * 1.9 + vz * 1.4) * Math.cos(vy * 2.1);
        pAttr.setXYZ(i, vx * jitter, vy * (obs.height / (obs.radius * 1.45)) * jitter, vz * jitter);
      }
      mainGeo.computeVertexNormals();

      const mainRock = new THREE.Mesh(mainGeo, basaltMat);
      mainRock.position.y = obs.height * 0.36;
      mainRock.castShadow = true;
      mainRock.receiveShadow = true;
      itemGroup.add(mainRock);

      // 3 Companion Basal Rubble Stones grounded around the main outcrop
      for (let k = 0; k < 3; k++) {
        const a = (k / 3) * Math.PI * 2 + rSeed() * 0.8;
        const subR = obs.radius * (0.28 + rSeed() * 0.18);
        const subRock = new THREE.Mesh(
          trackGeo(new THREE.DodecahedronGeometry(subR, 0)),
          k % 2 === 0 ? basaltHighlightMat : basaltMat,
        );
        subRock.position.set(
          Math.cos(a) * obs.radius * 0.65,
          subR * 0.42,
          Math.sin(a) * obs.radius * 0.65,
        );
        subRock.scale.set(1.15, 0.72, 1.0);
        subRock.rotation.set(rSeed(), rSeed() * 3, rSeed());
        subRock.castShadow = true;
        subRock.receiveShadow = true;
        itemGroup.add(subRock);
      }
    }

    group.add(itemGroup);
    obstacleGroups.set(obs.id, itemGroup);
  }

  // === 5. SCIENTIFIC WAYPOINT BEACONS ===
  const waypointActors: WaypointActor[] = [];
  for (const wp of scenario.waypoints) {
    const wy = groundHeightAt(wp.x, wp.z, scenario);
    const wpGroup = new THREE.Group();
    wpGroup.position.set(wp.x, wy, wp.z);
    wpGroup.name = wp.id;

    // Ground holographic target ring
    const ringMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x06b6d4,
        emissive: 0x06b6d4,
        emissiveIntensity: 1.5,
        roughness: 0.25,
        transparent: true,
        opacity: 0.88,
      }),
    );
    const ringMesh = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(1.55, 0.06, 10, 32)), ringMat);
    ringMesh.rotation.x = Math.PI / 2;
    ringMesh.position.y = 0.18;
    wpGroup.add(ringMesh);

    // Tall Scientific Telemetry Marker Pole
    const pole = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.05, 0.07, 2.6, 10)), brushedAlumMat);
    pole.position.set(1.45, 1.3, 0);
    pole.castShadow = true;
    wpGroup.add(pole);

    const headBeacon = new THREE.Mesh(trackGeo(new THREE.OctahedronGeometry(0.22, 0)), ringMat);
    headBeacon.position.set(1.45, 2.75, 0);
    wpGroup.add(headBeacon);

    group.add(wpGroup);
    waypointActors.push({
      def: wp,
      group: wpGroup,
      ringMesh,
      ringMat,
      completed: false,
    });
  }

  return {
    group,
    terrainMesh,
    movingHazards,
    waypointActors,
    animatedDishes,
    obstacleGroups,
    update(dt: number, elapsed: number) {
      // Slowly track deep-space relay dishes across the sky
      for (let i = 0; i < animatedDishes.length; i++) {
        animatedDishes[i].rotation.y = Math.sin(elapsed * 0.22 + i) * 0.65;
      }

      // Advance dynamic patrol hazards along their routes
      for (const h of movingHazards) {
        h.rotorGroup.rotation.y += dt * 22;

        const patrol = h.def.patrol;
        if (!patrol || patrol.length < 2) continue;

        const target = patrol[h.patrolIndex % patrol.length];
        const dx = target.x - h.x;
        const dz = target.z - h.z;
        const dist = Math.hypot(dx, dz);
        const speed = h.def.patrolSpeed ?? 2.6;

        if (dist < 0.45) {
          h.patrolIndex = (h.patrolIndex + 1) % patrol.length;
        } else {
          h.vx = (dx / dist) * speed;
          h.vz = (dz / dist) * speed;
          h.x += h.vx * dt;
          h.z += h.vz * dt;
        }

        const gy = groundHeightAt(h.x, h.z, scenario);
        const bob = Math.sin(elapsed * 3.4 + h.patrolIndex) * 0.14;
        h.mesh.position.set(h.x, gy + bob, h.z);
        h.mesh.rotation.y = Math.atan2(h.vx, h.vz);
      }

      // Gently animate waypoint rings (subtle vertical float & color state)
      for (let i = 0; i < waypointActors.length; i++) {
        const wa = waypointActors[i];
        wa.ringMesh.position.y = 0.22 + Math.sin(elapsed * 2.2 + i) * 0.08;
        if (wa.completed) {
          wa.ringMat.color.setHex(0x10b981);
          wa.ringMat.emissive.setHex(0x10b981);
        } else {
          wa.ringMat.color.setHex(0x06b6d4);
          wa.ringMat.emissive.setHex(0x06b6d4);
        }
      }
    },
    dispose() {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
    },
  };
}
