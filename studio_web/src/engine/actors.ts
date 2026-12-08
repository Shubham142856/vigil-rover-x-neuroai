import * as THREE from "three";
import type { AssetLibrary, PbrTextureSet } from "./assets";

export interface ArticulatedHumanRig {
  group: THREE.Group;
  visualRoot: THREE.Object3D;
  mixer: THREE.AnimationMixer | null;
  walkAction: THREE.AnimationAction | null;
  idleAction: THREE.AnimationAction | null;
  trackingBox: THREE.LineSegments;
  // Fallback procedural joints when GLTF character is still loading
  fallbackJoints?: {
    leftArm: THREE.Group;
    rightArm: THREE.Group;
    leftLeg: THREE.Group;
    rightLeg: THREE.Group;
    leftShin: THREE.Group;
    rightShin: THREE.Group;
    torso: THREE.Group;
    basePhase: number;
  };
}

function createTrackingWireframe(w: number, h: number, d: number): THREE.LineSegments {
  const geo = new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d));
  const mat = new THREE.LineBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.85 });
  const lines = new THREE.LineSegments(geo, mat);
  lines.position.y = h / 2;
  lines.visible = false; // Enabled only when controller/telemetry tracks an active threat
  return lines;
}

/**
 * Loads a genuine skeletally rigged GLB character (Michelle.glb / Soldier.glb / CesiumMan.glb)
 * synchronized via THREE.AnimationMixer. Provides immediate clean geometry on frame 0 and upgrades
 * seamlessly to the rigged character without mutating physics positions.
 */
export function buildPedestrianActor(
  assets: AssetLibrary,
  characterFile: "Michelle.glb" | "Soldier.glb" | "CesiumMan.glb" = "CesiumMan.glb",
  targetHeightM = 1.65
): ArticulatedHumanRig {
  const group = new THREE.Group();
  const fallback = buildFallbackProceduralHuman(0x274060, targetHeightM);
  group.add(fallback.visualRoot);

  const trackingBox = createTrackingWireframe(0.46, targetHeightM + 0.08, 0.46);
  group.add(trackingBox);

  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.11, 0.132, 32),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.55 })
  );
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.004;
  group.add(ring);

  const rig: ArticulatedHumanRig = {
    group,
    visualRoot: fallback.visualRoot,
    mixer: null,
    walkAction: null,
    idleAction: null,
    trackingBox,
    fallbackJoints: fallback.joints,
  };

  void assets
    .instantiateCharacter(characterFile)
    .then(({ root, clips }) => {
      // Orient each character GLB's anatomical forward direction onto +X in Three.js Y-up space
      if (characterFile === "Soldier.glb") {
        root.rotation.y = -Math.PI / 2;
      } else if (characterFile === "CesiumMan.glb") {
        // CesiumMan's Z_UP transform already leaves feet/nose pointing along +X
        root.rotation.y = 0;
      } else {
        root.rotation.y = Math.PI / 2;
      }

      const mixer = new THREE.AnimationMixer(root);
      let walkClip = clips.find((c) => /walk/i.test(c.name)) ?? clips[0] ?? null;
      let idleClip = clips.find((c) => /idle/i.test(c.name)) ?? null;
      if (characterFile === "Soldier.glb") {
        walkClip = clips.find((c) => c.name === "Walk") ?? clips[3] ?? walkClip;
        idleClip = clips.find((c) => c.name === "Idle") ?? clips[0] ?? idleClip;
      }

      const walkAction = walkClip ? mixer.clipAction(walkClip) : null;
      const idleAction = idleClip ? mixer.clipAction(idleClip) : null;
      walkAction?.play();
      if (idleAction && idleAction !== walkAction) {
        idleAction.play();
        idleAction.setEffectiveWeight(0);
      }

      // Advance pose & world matrices before measuring bounds so SkinnedMesh feet seat cleanly on y = 0
      mixer.update(0);
      root.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(root);
      const rawH = Math.max(0.5, box.max.y - box.min.y);
      const s = targetHeightM / rawH;
      root.scale.setScalar(s);
      root.updateMatrixWorld(true);
      const scaledBox = new THREE.Box3().setFromObject(root);
      if (Number.isFinite(scaledBox.min.y) && Math.abs(scaledBox.min.y) < 1.5) {
        root.position.y -= scaledBox.min.y;
      }

      group.remove(rig.visualRoot);
      group.add(root);
      rig.visualRoot = root;
      rig.mixer = mixer;
      rig.walkAction = walkAction;
      rig.idleAction = idleAction;
      rig.fallbackJoints = undefined;
    })
    .catch((err) => {
      console.warn(`Character GLB load fallback active for ${characterFile}:`, err);
    });

  return rig;
}

export function updatePedestrianAnimation(
  rig: ArticulatedHumanRig,
  speedMps: number,
  dtSec: number,
  _timeSec: number,
  showTrackingBox: boolean
): void {
  rig.trackingBox.visible = showTrackingBox;

  if (rig.mixer) {
    const moving = speedMps > 0.03;
    const movingWeight = THREE.MathUtils.clamp(speedMps / 0.25, 0, 1);
    if (rig.walkAction && rig.idleAction && rig.walkAction !== rig.idleAction) {
      rig.walkAction.setEffectiveWeight(movingWeight);
      rig.idleAction.setEffectiveWeight(1 - movingWeight);
      rig.walkAction.timeScale = moving ? THREE.MathUtils.clamp(speedMps / 0.48, 0.7, 1.7) : 1.0;
    } else if (rig.walkAction) {
      rig.walkAction.setEffectiveWeight(1.0);
      rig.walkAction.timeScale = moving ? THREE.MathUtils.clamp(speedMps / 0.45, 0.55, 1.7) : 0.0;
    }
    rig.mixer.update(dtSec);
    return;
  }

  // Fallback skeletal loop while GLB initializes (integrates phase smoothly with speed)
  const j = rig.fallbackJoints;
  if (!j) return;
  const cadence = speedMps > 0.04 ? THREE.MathUtils.clamp(speedMps * 7.5, 2.5, 9.5) : 0;
  j.basePhase = (j.basePhase + dtSec * cadence) % (Math.PI * 2);
  const phase = j.basePhase;
  const amp = THREE.MathUtils.clamp(speedMps / 0.45, 0, 1);
  const swing = Math.sin(phase) * 0.5 * amp;
  j.leftLeg.rotation.z = swing;
  j.rightLeg.rotation.z = -swing;
  j.leftShin.rotation.z = -Math.max(0, -Math.sin(phase)) * 0.55 * amp;
  j.rightShin.rotation.z = -Math.max(0, Math.sin(phase)) * 0.55 * amp;
  j.leftArm.rotation.z = -swing * 0.7;
  j.rightArm.rotation.z = swing * 0.7;
  j.torso.position.y = 0.92 + Math.abs(Math.cos(phase)) * 0.015 * amp;
}

function buildFallbackProceduralHuman(coatColor: number, scaleHeightM: number) {
  const visualRoot = new THREE.Group();
  const s = scaleHeightM / 1.68;
  visualRoot.scale.setScalar(s);

  const skinMat = new THREE.MeshStandardMaterial({ color: 0xc99c7c, roughness: 0.65 });
  const coatMat = new THREE.MeshStandardMaterial({ color: coatColor, roughness: 0.78 });
  const pantsMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85 });
  const shoeMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.72 });

  const torso = new THREE.Group();
  torso.position.set(0, 0.92, 0);
  const chest = new THREE.Mesh(new THREE.CylinderGeometry(0.155, 0.13, 0.48, 16), coatMat);
  chest.position.set(0, 0.3, 0);
  chest.scale.set(0.78, 1, 1.15);
  chest.castShadow = true;
  torso.add(chest);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.1, 16, 14), skinMat);
  head.position.set(0, 0.68, 0);
  head.castShadow = true;
  torso.add(head);

  const makeArm = (sideZ: number) => {
    const p = new THREE.Group();
    p.position.set(0, 0.5, sideZ * 0.19);
    const u = new THREE.Mesh(new THREE.CylinderGeometry(0.044, 0.036, 0.48, 10), coatMat);
    u.position.y = -0.22;
    u.castShadow = true;
    p.add(u);
    torso.add(p);
    return p;
  };
  const leftArm = makeArm(-1);
  const rightArm = makeArm(1);

  const makeLeg = (sideZ: number) => {
    const hip = new THREE.Group();
    hip.position.set(0, 0.88, sideZ * 0.09);
    const thigh = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.054, 0.42, 12), pantsMat);
    thigh.position.y = -0.21;
    thigh.castShadow = true;
    hip.add(thigh);
    const shinPivot = new THREE.Group();
    shinPivot.position.y = -0.42;
    const calf = new THREE.Mesh(new THREE.CylinderGeometry(0.052, 0.04, 0.4, 12), pantsMat);
    calf.position.y = -0.2;
    calf.castShadow = true;
    shinPivot.add(calf);
    const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.21, 0.07, 0.09), shoeMat);
    shoe.position.set(0.04, -0.42, 0);
    shoe.castShadow = true;
    shinPivot.add(shoe);
    hip.add(shinPivot);
    visualRoot.add(hip);
    return { hip, shinPivot };
  };
  const left = makeLeg(-1);
  const right = makeLeg(1);
  visualRoot.add(torso);

  return {
    visualRoot,
    joints: {
      leftArm,
      rightArm,
      leftLeg: left.hip,
      rightLeg: right.hip,
      leftShin: left.shinPivot,
      rightShin: right.shinPivot,
      torso,
      basePhase: Math.random() * Math.PI * 2,
    },
  };
}

export interface WheeledActorRig {
  group: THREE.Group;
  wheels: THREE.Group[];
}

/** Wraps a tire cylinder inside a Z-axle wheel group so rotation.z rolls along ground cleanly. */
function makeRollingWheelGroup(
  radius: number,
  width: number,
  tireMat: THREE.Material,
  hubMat: THREE.Material,
  wx: number,
  wz: number
): THREE.Group {
  const wheelGroup = new THREE.Group();
  wheelGroup.position.set(wx, radius, wz);

  const tire = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, width, 16), tireMat);
  tire.rotation.x = Math.PI / 2;
  tire.castShadow = true;
  wheelGroup.add(tire);

  const spoke = new THREE.Mesh(new THREE.BoxGeometry(radius * 1.45, 0.01, width + 0.004), hubMat);
  wheelGroup.add(spoke);
  return wheelGroup;
}

export function buildUtilityCart(
  halfExtents: [number, number, number],
  woodPbr: PbrTextureSet | null,
  paintColor = 0xc2410c
): WheeledActorRig {
  const group = new THREE.Group();
  const [hx, hy, hz] = [halfExtents[0], halfExtents[2], halfExtents[1]];
  const len = hx * 2;
  const hgt = hy * 2;
  const wid = hz * 2;

  const frameMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.78, roughness: 0.38 });
  const bodyMat = new THREE.MeshStandardMaterial({ color: paintColor, metalness: 0.35, roughness: 0.48 });
  const woodMat = new THREE.MeshStandardMaterial({
    color: 0xd6d3d1,
    roughness: 0.85,
    map: woodPbr?.map ?? null,
    normalMap: woodPbr?.normalMap ?? null,
    roughnessMap: woodPbr?.roughnessMap ?? null,
  });
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.88, metalness: 0.1 });

  const deckY = 0.068;
  const deck = new THREE.Mesh(new THREE.BoxGeometry(len, 0.036, wid), woodMat);
  deck.position.y = deckY;
  deck.castShadow = true;
  deck.receiveShadow = true;
  group.add(deck);

  const cargoH = Math.max(0.14, hgt - deckY - 0.04);
  const cargo = new THREE.Mesh(new THREE.BoxGeometry(len * 0.88, cargoH, wid * 0.88), bodyMat);
  cargo.position.y = deckY + 0.018 + cargoH / 2;
  cargo.castShadow = true;
  cargo.receiveShadow = true;
  group.add(cargo);

  const handleBar = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, wid * 0.85, 10), frameMat);
  handleBar.rotation.x = Math.PI / 2;
  handleBar.position.set(-len * 0.45, Math.min(hgt + 0.06, 0.65), 0);
  group.add(handleBar);

  const wheels: THREE.Group[] = [];
  for (const wx of [-len * 0.36, len * 0.36]) {
    for (const wz of [-wid * 0.42, wid * 0.42]) {
      const wg = makeRollingWheelGroup(0.034, 0.024, wheelMat, frameMat, wx, wz);
      group.add(wg);
      wheels.push(wg);
    }
  }
  return { group, wheels };
}

export function buildIndustrialForklift(): WheeledActorRig {
  const group = new THREE.Group();
  const yellowMat = new THREE.MeshStandardMaterial({ color: 0xeab308, metalness: 0.35, roughness: 0.42 });
  const steelMat = new THREE.MeshStandardMaterial({ color: 0x1f2937, metalness: 0.82, roughness: 0.36 });
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.9, metalness: 0.08 });

  const counterweight = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.28, 0.34), yellowMat);
  counterweight.position.set(-0.08, 0.21, 0);
  counterweight.castShadow = true;
  counterweight.receiveShadow = true;
  group.add(counterweight);

  for (const px of [-0.24, 0.08]) {
    for (const pz of [-0.14, 0.14]) {
      const pillar = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.36, 0.022), steelMat);
      pillar.position.set(px, 0.51, pz);
      pillar.castShadow = true;
      group.add(pillar);
    }
  }
  const roof = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.02, 0.32), steelMat);
  roof.position.set(-0.08, 0.69, 0);
  roof.castShadow = true;
  group.add(roof);

  for (const mz of [-0.09, 0.09]) {
    const mastRail = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.66, 0.028), steelMat);
    mastRail.position.set(0.16, 0.39, mz);
    mastRail.castShadow = true;
    group.add(mastRail);
    const fork = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.014, 0.036), steelMat);
    fork.position.set(0.31, 0.08, mz * 0.9);
    fork.castShadow = true;
    group.add(fork);
  }

  const wheels: THREE.Group[] = [];
  for (const [wx, r] of [
    [-0.22, 0.068],
    [0.1, 0.082],
  ] as const) {
    for (const wz of [-0.17, 0.17]) {
      const wg = makeRollingWheelGroup(r, 0.045, tireMat, yellowMat, wx, wz);
      group.add(wg);
      wheels.push(wg);
    }
  }
  return { group, wheels };
}
