import * as THREE from 'three';
import type { ProceduralTextureSet } from './textures.ts';

import type { EnvironmentCondition } from '../shared/types.ts';

export interface RoverRig {
  root: THREE.Group;
  bodyGroup: THREE.Group;
  wheels: THREE.Object3D[];
  frontSteerPivots: THREE.Object3D[];
  rearSteerPivots: THREE.Object3D[];
  lidarTurret: THREE.Object3D;
  mastHead: THREE.Object3D;
  mastCameraAnchor: THREE.Object3D;
  statusBeaconMat: THREE.MeshStandardMaterial;
  headlightConeMat: THREE.MeshBasicMaterial;
  update: (params: {
    dt: number;
    speedMps: number;
    steeringRad: number;
    targetYawLocalRad: number;
    threatLevel: number;
    isEvading: boolean;
    whiskerLeft?: boolean;
    whiskerRight?: boolean;
    showWhiskers?: boolean;
    showVisionCone?: boolean;
    environmentCondition?: EnvironmentCondition;
  }) => void;
  dispose: () => void;
}

/**
 * Builds the composite 6-wheel Rocker-Bogie VIGIL Rover-X model (>35 articulated parts).
 * Grounded with bottom-center pivot at y = 0 (wheel contact plane).
 * Local +Z is forward, +Y is up, +X is rover-left.
 */
export function buildRoverRig(textures: ProceduralTextureSet): RoverRig {
  const root = new THREE.Group();
  root.name = 'vigil-rover-root';

  const bodyGroup = new THREE.Group();
  root.add(bodyGroup);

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

  // Calibrated PBR Material Palette (varied metalness & roughness >= 0.25 delta)
  const ceramicDeckMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xe6eaf0,
      roughness: 0.58,
      metalness: 0.12,
    }),
  );
  const kaptonFoilMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: textures.kaptonAlbedo,
      bumpMap: textures.kaptonBump,
      bumpScale: 0.04,
      color: 0xf0be4a,
      roughness: 0.28,
      metalness: 0.88,
    }),
  );
  const darkCarbonMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x1e2430,
      roughness: 0.72,
      metalness: 0.25,
    }),
  );
  const titaniumMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: 0xa4b0bf,
      roughness: 0.26,
      metalness: 0.9,
      clearcoat: 0.25,
    }),
  );
  const wheelRubberMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x1b1e24,
      roughness: 0.88,
      metalness: 0.15,
    }),
  );
  const wheelAlloyMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x7b8798,
      roughness: 0.32,
      metalness: 0.85,
    }),
  );
  const accentOrangeMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xea6a1f,
      roughness: 0.42,
      metalness: 0.25,
    }),
  );
  const opticGlassMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: 0x164e63,
      roughness: 0.08,
      metalness: 0.1,
      clearcoat: 1.0,
      clearcoatRoughness: 0.05,
      emissive: 0x083344,
      emissiveIntensity: 0.55,
    }),
  );
  const lidarRingMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x06b6d4,
      emissive: 0x06b6d4,
      emissiveIntensity: 1.8,
      roughness: 0.2,
      metalness: 0.2,
    }),
  );
  const statusBeaconMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x10b981,
      emissiveIntensity: 1.6,
      roughness: 0.2,
    }),
  );
  const headlightLensMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xfff7ed,
      emissive: 0xfef3c7,
      emissiveIntensity: 2.2,
      roughness: 0.1,
    }),
  );
  const rtgGlowMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0xd97706,
      emissive: 0xb45309,
      emissiveIntensity: 0.9,
      roughness: 0.45,
      metalness: 0.5,
    }),
  );

  // Soft Ground Contact Shadow Plane (prevents floating appearance)
  const shadowPlane = new THREE.Mesh(
    trackGeo(new THREE.PlaneGeometry(2.7, 3.2)),
    trackMat(
      new THREE.MeshBasicMaterial({
        map: textures.contactShadowAlpha,
        transparent: true,
        depthWrite: false,
        opacity: 0.52,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      }),
    ),
  );
  shadowPlane.rotation.x = -Math.PI / 2;
  shadowPlane.position.y = 0.03;
  root.add(shadowPlane);

  // === 1. PRIMARY CHASSIS (Warm Electronics Box + Thermal Deck) ===
  // Lower carbon-fiber skid tray
  const skidMesh = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.16, 0.14, 1.82)), darkCarbonMat);
  skidMesh.position.set(0, 0.56, 0);
  skidMesh.castShadow = true;
  skidMesh.receiveShadow = true;
  bodyGroup.add(skidMesh);

  // Main Gold-Kapton Warm Electronics Box (WEB)
  const webHull = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.08, 0.44, 1.56)), kaptonFoilMat);
  webHull.position.set(0, 0.82, -0.02);
  webHull.castShadow = true;
  webHull.receiveShadow = true;
  bodyGroup.add(webHull);

  // Matte White Ceramic Top Thermal Deck (beveled feel via layered plate + nose chamfer)
  const topDeck = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.24, 0.1, 1.72)), ceramicDeckMat);
  topDeck.position.set(0, 1.08, 0.02);
  topDeck.castShadow = true;
  topDeck.receiveShadow = true;
  bodyGroup.add(topDeck);

  // Angled Front Avionics Nose Cowling
  const noseCowl = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(1.02, 0.24, 0.36)), ceramicDeckMat);
  noseCowl.position.set(0, 0.92, 0.88);
  noseCowl.rotation.x = 0.28;
  noseCowl.castShadow = true;
  bodyGroup.add(noseCowl);

  // Accent Aerospace Telemetry Trim Rails (Left & Right)
  for (const side of [-1, 1]) {
    const rail = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.06, 0.09, 1.48)), accentOrangeMat);
    rail.position.set(side * 0.61, 1.07, 0.0);
    rail.castShadow = true;
    bodyGroup.add(rail);
  }

  // Forward Hazard Avoidance Stereo Cameras + Dual LED Headlights
  for (const side of [-1, 1]) {
    const lampHousing = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.18, 0.11, 0.14)), darkCarbonMat);
    lampHousing.position.set(side * 0.38, 0.9, 1.02);
    bodyGroup.add(lampHousing);

    const lens = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.042, 0.042, 0.04, 14)), headlightLensMat);
    lens.rotation.x = Math.PI / 2;
    lens.position.set(side * 0.38, 0.9, 1.09);
    bodyGroup.add(lens);

    // Front Hazcam Optic
    const hazcam = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.036, 0.042, 0.06, 12)), opticGlassMat);
    hazcam.rotation.x = Math.PI / 2;
    hazcam.position.set(side * 0.16, 0.84, 1.03);
    bodyGroup.add(hazcam);
  }

  // Real Forward SpotLights + Volumetric Headlight Cones (intensify in Night Ops & Dust Storm)
  const headlightConeMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0xfef3c7,
      transparent: true,
      opacity: 0.06,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    }),
  );
  const coneGeo = trackGeo(new THREE.ConeGeometry(1.15, 6.2, 14, 1, true));
  const headSpotLights: THREE.SpotLight[] = [];
  for (const side of [-1, 1]) {
    const cone = new THREE.Mesh(coneGeo, headlightConeMat);
    cone.rotation.x = -Math.PI / 2 + 0.16;
    cone.position.set(side * 0.38, 0.48, 4.1);
    bodyGroup.add(cone);

    const spot = new THREE.SpotLight(0xfff5d6, 0.8, 28, Math.PI * 0.24, 0.45, 1.4);
    spot.position.set(side * 0.38, 0.92, 1.12);
    spot.castShadow = false;
    const spotTarget = new THREE.Object3D();
    spotTarget.position.set(side * 0.6, -0.3, 12.5);
    bodyGroup.add(spotTarget);
    spot.target = spotTarget;
    bodyGroup.add(spot);
    headSpotLights.push(spot);
  }

  // === 1B. DUAL TACTILE / OPTICAL WHISKERS (feat_v3[6] whisker_left & feat_v3[7] whisker_right) ===
  const whiskerLeftTipMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x22d3ee,
      emissive: 0x22d3ee,
      emissiveIntensity: 1.8,
      roughness: 0.2,
    }),
  );
  const whiskerRightTipMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: 0x22d3ee,
      emissive: 0x22d3ee,
      emissiveIntensity: 1.8,
      roughness: 0.2,
    }),
  );
  const whiskerLeftBeamMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.65,
    }),
  );
  const whiskerRightBeamMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.65,
    }),
  );

  const buildWhisker = (
    side: 1 | -1,
    tipMat: THREE.MeshStandardMaterial,
    beamMat: THREE.MeshBasicMaterial,
  ): THREE.Group => {
    const wg = new THREE.Group();
    wg.position.set(side * 0.56, 0.62, 0.94);

    // Flexible spring mount hub
    const hub = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.04, 0.048, 0.08, 10)), titaniumMat);
    hub.rotation.z = Math.PI / 2;
    wg.add(hub);

    // Primary tactile feeler filament angled outward + forward
    const rod = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.011, 0.018, 1.15, 8)), darkCarbonMat);
    rod.rotation.x = Math.PI / 2;
    rod.rotation.z = -side * 0.38;
    rod.position.set(side * 0.21, -0.06, 0.52);
    wg.add(rod);

    // Secondary lower feeler bristle
    const rod2 = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.008, 0.013, 0.88, 8)), beamMat);
    rod2.rotation.x = Math.PI / 2;
    rod2.rotation.z = -side * 0.54;
    rod2.position.set(side * 0.23, -0.14, 0.37);
    wg.add(rod2);

    // Glowing tactile contact sensor tip
    const tip = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.036, 10, 10)), tipMat);
    tip.position.set(side * 0.42, -0.09, 1.04);
    wg.add(tip);

    return wg;
  };

  // Note: Local +X is rover-left, -X is rover-right
  const whiskerLeftGroup = buildWhisker(1, whiskerLeftTipMat, whiskerLeftBeamMat);
  const whiskerRightGroup = buildWhisker(-1, whiskerRightTipMat, whiskerRightBeamMat);
  bodyGroup.add(whiskerLeftGroup);
  bodyGroup.add(whiskerRightGroup);

  // === 1C. STEREO / LPLC2 LOOMING VISION FRUSTUM CONE ===
  const visionConeMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.13,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    }),
  );
  const visionConeWireMat = trackMat(
    new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    }),
  );
  const visionFrustumGeo = trackGeo(new THREE.ConeGeometry(3.4, 8.2, 4, 1, true));
  visionFrustumGeo.rotateY(Math.PI / 4);
  const visionConeGroup = new THREE.Group();
  visionConeGroup.position.set(0, 1.42, 0.72);
  const visionConeMesh = new THREE.Mesh(visionFrustumGeo, visionConeMat);
  visionConeMesh.rotation.x = -Math.PI / 2 + 0.18;
  visionConeMesh.scale.set(1.25, 1.0, 0.48);
  visionConeMesh.position.set(0, -0.45, 4.1);
  visionConeGroup.add(visionConeMesh);

  const visionEdgesGeo = trackGeo(new THREE.EdgesGeometry(visionFrustumGeo));
  const visionWire = new THREE.LineSegments(visionEdgesGeo, visionConeWireMat);
  visionWire.rotation.copy(visionConeMesh.rotation);
  visionWire.scale.copy(visionConeMesh.scale);
  visionWire.position.copy(visionConeMesh.position);
  visionConeGroup.add(visionWire);
  bodyGroup.add(visionConeGroup);

  // === 2. REAR MMRTG RADIOISOTOPE POWER GENERATOR ===
  const rtgGroup = new THREE.Group();
  rtgGroup.position.set(0, 0.96, -1.04);
  rtgGroup.rotation.x = -0.34;
  bodyGroup.add(rtgGroup);

  const rtgCore = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.18, 0.22, 0.72, 16)), darkCarbonMat);
  rtgCore.rotation.x = Math.PI / 2;
  rtgCore.castShadow = true;
  rtgGroup.add(rtgCore);

  const rtgGlowRing = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.195, 0.195, 0.12, 16)), rtgGlowMat);
  rtgGlowRing.rotation.x = Math.PI / 2;
  rtgGlowRing.position.z = -0.18;
  rtgGroup.add(rtgGlowRing);

  // 8 Radial Cooling Fins on MMRTG
  const finGeo = trackGeo(new THREE.BoxGeometry(0.03, 0.18, 0.62));
  for (let i = 0; i < 8; i++) {
    const fin = new THREE.Mesh(finGeo, titaniumMat);
    const angle = (i / 8) * Math.PI * 2;
    fin.position.set(Math.cos(angle) * 0.24, Math.sin(angle) * 0.24, 0);
    fin.rotation.z = angle + Math.PI / 2;
    fin.castShadow = true;
    rtgGroup.add(fin);
  }

  // === 3. HIGH-GAIN PARABOLIC DISH + UHF ANTENNA ===
  const dishPoints = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.1, 0.015),
    new THREE.Vector2(0.22, 0.055),
    new THREE.Vector2(0.32, 0.12),
  ];
  const dishGeo = trackGeo(new THREE.LatheGeometry(dishPoints, 20));
  const dishGroup = new THREE.Group();
  dishGroup.position.set(-0.36, 1.32, -0.45);
  dishGroup.rotation.x = -0.45;
  dishGroup.rotation.z = 0.25;
  bodyGroup.add(dishGroup);

  const dishMesh = new THREE.Mesh(dishGeo, ceramicDeckMat);
  dishMesh.castShadow = true;
  dishGroup.add(dishMesh);

  const dishFeed = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.015, 0.02, 0.22, 10)), titaniumMat);
  dishFeed.position.y = 0.11;
  dishGroup.add(dishFeed);

  const dishStem = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.03, 0.04, 0.26, 10)), titaniumMat);
  dishStem.position.set(-0.36, 1.2, -0.45);
  bodyGroup.add(dishStem);

  // UHF Whip Antenna
  const uhfWhip = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.012, 0.016, 0.78, 8)), titaniumMat);
  uhfWhip.position.set(0.42, 1.48, -0.62);
  bodyGroup.add(uhfWhip);

  const statusBeacon = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.045, 12, 12)), statusBeaconMat);
  statusBeacon.position.set(0.42, 1.89, -0.62);
  bodyGroup.add(statusBeacon);

  // === 4. SENSOR MAST, STEREO NAV-CAM HEAD & SPINNING 360° LIDAR TURRET ===
  const mastBase = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.09, 0.11, 0.12, 14)), darkCarbonMat);
  mastBase.position.set(0.24, 1.18, 0.44);
  bodyGroup.add(mastBase);

  const mastPost = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.045, 0.055, 0.68, 12)), titaniumMat);
  mastPost.position.set(0.24, 1.54, 0.44);
  mastPost.castShadow = true;
  bodyGroup.add(mastPost);

  // Articulated Pan-Tilt Stereo Vision Head
  const mastHead = new THREE.Group();
  mastHead.position.set(0.24, 1.92, 0.44);
  bodyGroup.add(mastHead);

  const headHousing = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.46, 0.18, 0.24)), ceramicDeckMat);
  headHousing.castShadow = true;
  mastHead.add(headHousing);

  const headVisor = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.42, 0.12, 0.04)), darkCarbonMat);
  headVisor.position.set(0, 0, 0.12);
  mastHead.add(headVisor);

  // Dual Stereo Navigation Lenses + Central ChemCam Laser Optic
  for (const side of [-1, 1]) {
    const bezel = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.048, 0.048, 0.05, 14)), titaniumMat);
    bezel.rotation.x = Math.PI / 2;
    bezel.position.set(side * 0.13, 0.0, 0.14);
    mastHead.add(bezel);

    const glass = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.036, 0.036, 0.055, 14)), opticGlassMat);
    glass.rotation.x = Math.PI / 2;
    glass.position.set(side * 0.13, 0.0, 0.145);
    mastHead.add(glass);
  }

  const centralLaser = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.032, 0.032, 0.06, 14)), opticGlassMat);
  centralLaser.rotation.x = Math.PI / 2;
  centralLaser.position.set(0, 0, 0.145);
  mastHead.add(centralLaser);

  // First-person mast camera anchor
  const mastCameraAnchor = new THREE.Object3D();
  mastCameraAnchor.position.set(0, 0.06, 0.22);
  mastHead.add(mastCameraAnchor);

  // Spinning 360° Solid-State/Mechanical LiDAR Turret perched atop the mast head
  const lidarTurret = new THREE.Group();
  lidarTurret.position.set(0, 0.16, 0);
  mastHead.add(lidarTurret);

  const lidarCap = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.088, 0.095, 0.04, 18)), darkCarbonMat);
  lidarCap.position.y = 0.05;
  lidarTurret.add(lidarCap);

  const lidarWindow = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.084, 0.084, 0.065, 18)), lidarRingMat);
  lidarWindow.position.y = 0.0;
  lidarTurret.add(lidarWindow);

  const lidarBase = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.092, 0.098, 0.035, 18)), titaniumMat);
  lidarBase.position.y = -0.045;
  lidarTurret.add(lidarBase);

  // === 5. 6-WHEEL ROCKER-BOGIE SUSPENSION & CHEVRON GROUSER WHEELS ===
  const wheels: THREE.Object3D[] = [];
  const frontSteerPivots: THREE.Object3D[] = [];
  const rearSteerPivots: THREE.Object3D[] = [];

  const wheelRadius = 0.28;
  const wheelWidth = 0.22;
  const axleX = 0.84;
  const wheelZPositions = [0.82, 0.02, -0.82]; // Front, Mid, Rear

  const wheelTireGeo = trackGeo(new THREE.CylinderGeometry(wheelRadius, wheelRadius, wheelWidth, 20));
  const wheelRimGeo = trackGeo(new THREE.CylinderGeometry(wheelRadius * 0.62, wheelRadius * 0.62, wheelWidth + 0.02, 16));
  const wheelHubGeo = trackGeo(new THREE.CylinderGeometry(wheelRadius * 0.26, wheelRadius * 0.26, wheelWidth + 0.05, 12));
  const grouserGeo = trackGeo(new THREE.BoxGeometry(0.028, wheelWidth * 0.94, 0.045));

  const createWheelAssembly = (): THREE.Group => {
    const wheelGroup = new THREE.Group();

    const tire = new THREE.Mesh(wheelTireGeo, wheelRubberMat);
    tire.rotation.z = Math.PI / 2;
    tire.castShadow = true;
    tire.receiveShadow = true;
    wheelGroup.add(tire);

    const rim = new THREE.Mesh(wheelRimGeo, wheelAlloyMat);
    rim.rotation.z = Math.PI / 2;
    wheelGroup.add(rim);

    const hub = new THREE.Mesh(wheelHubGeo, kaptonFoilMat);
    hub.rotation.z = Math.PI / 2;
    wheelGroup.add(hub);

    // 8 Machined Aluminum Tread Grousers around circumference
    for (let g = 0; g < 8; g++) {
      const a = (g / 8) * Math.PI * 2;
      const grouser = new THREE.Mesh(grouserGeo, titaniumMat);
      grouser.position.set(0, Math.sin(a) * wheelRadius, Math.cos(a) * wheelRadius);
      grouser.rotation.x = -a;
      grouser.rotation.z = Math.PI / 2;
      wheelGroup.add(grouser);
    }

    return wheelGroup;
  };

  for (const side of [-1, 1]) {
    // Rocker-Bogie Main Suspension Struts
    const rockerPivotX = side * 0.68;

    // Front diagonal rocker arm (body -> front wheel)
    const frontArm = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.032, 0.032, 0.88, 10)), titaniumMat);
    frontArm.position.set(rockerPivotX, 0.56, 0.44);
    frontArm.rotation.x = 0.88;
    frontArm.castShadow = true;
    bodyGroup.add(frontArm);

    // Rear bogie main link (body -> bogie junction)
    const midArm = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.032, 0.032, 0.72, 10)), titaniumMat);
    midArm.position.set(rockerPivotX, 0.58, -0.22);
    midArm.rotation.x = -0.95;
    midArm.castShadow = true;
    bodyGroup.add(midArm);

    // Bogie crossbar connecting mid and rear wheels
    const bogieBar = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.028, 0.028, 0.86, 10)), titaniumMat);
    bogieBar.position.set(rockerPivotX, 0.46, -0.42);
    bogieBar.rotation.x = Math.PI / 2;
    bogieBar.castShadow = true;
    bodyGroup.add(bogieBar);

    // Three wheel stations per side
    wheelZPositions.forEach((wz, idx) => {
      const steerPivot = new THREE.Group();
      steerPivot.position.set(side * axleX, wheelRadius, wz);
      bodyGroup.add(steerPivot);

      // Vertical steering knuckle fork
      const knuckle = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.028, 0.032, 0.24, 10)), darkCarbonMat);
      knuckle.position.set(-side * 0.08, 0.16, 0);
      steerPivot.add(knuckle);

      const axleStub = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.024, 0.024, 0.16, 10)), titaniumMat);
      axleStub.rotation.z = Math.PI / 2;
      axleStub.position.set(-side * 0.08, 0, 0);
      steerPivot.add(axleStub);

      const wheel = createWheelAssembly();
      steerPivot.add(wheel);
      wheels.push(wheel);

      if (idx === 0) frontSteerPivots.push(steerPivot);
      if (idx === 2) rearSteerPivots.push(steerPivot);
    });
  }

  let currentMastYaw = 0;

  return {
    root,
    bodyGroup,
    wheels,
    frontSteerPivots,
    rearSteerPivots,
    lidarTurret,
    mastHead,
    mastCameraAnchor,
    statusBeaconMat,
    headlightConeMat,
    update({
      dt,
      speedMps,
      steeringRad,
      targetYawLocalRad,
      threatLevel,
      isEvading,
      whiskerLeft = false,
      whiskerRight = false,
      showWhiskers = true,
      showVisionCone = true,
      environmentCondition = 'daylight',
    }) {
      // Spin wheels accurately by linear displacement / wheelRadius
      const dAngle = (speedMps * dt) / wheelRadius;
      for (let i = 0; i < wheels.length; i++) {
        wheels[i].rotation.x += dAngle;
      }

      // Counter-steering on front and rear axles (true planetary rover Ackermann maneuverability)
      const clampedSteer = THREE.MathUtils.clamp(steeringRad, -0.58, 0.58);
      for (let i = 0; i < frontSteerPivots.length; i++) {
        frontSteerPivots[i].rotation.y = THREE.MathUtils.damp(
          frontSteerPivots[i].rotation.y,
          clampedSteer,
          10,
          dt,
        );
      }
      for (let i = 0; i < rearSteerPivots.length; i++) {
        rearSteerPivots[i].rotation.y = THREE.MathUtils.damp(
          rearSteerPivots[i].rotation.y,
          -clampedSteer * 0.68,
          10,
          dt,
        );
      }

      // Spin 360-degree LiDAR turret continuously at 5 Hz
      lidarTurret.rotation.y += dt * Math.PI * 5.2;

      // Smoothly pan stereo vision head toward nearest target / path lookahead
      const clampedMastTarget = THREE.MathUtils.clamp(targetYawLocalRad, -1.15, 1.15);
      currentMastYaw = THREE.MathUtils.damp(currentMastYaw, clampedMastTarget, 5.5, dt);
      mastHead.rotation.y = currentMastYaw;

      // Subtle suspension body heave & pitch under acceleration
      const targetBodyY = Math.sin(performance.now() * 0.008) * Math.min(0.014, Math.abs(speedMps) * 0.004);
      bodyGroup.position.y = THREE.MathUtils.damp(bodyGroup.position.y, targetBodyY, 12, dt);

      // Animate tactile whiskers: flex backward & shift glow to red/amber on obstacle contact
      whiskerLeftGroup.visible = showWhiskers;
      whiskerRightGroup.visible = showWhiskers;
      const targetLeftFlex = whiskerLeft ? 0.42 : Math.sin(performance.now() * 0.006) * 0.03;
      const targetRightFlex = whiskerRight ? -0.42 : -Math.sin(performance.now() * 0.006) * 0.03;
      whiskerLeftGroup.rotation.y = THREE.MathUtils.damp(whiskerLeftGroup.rotation.y, targetLeftFlex, 14, dt);
      whiskerRightGroup.rotation.y = THREE.MathUtils.damp(whiskerRightGroup.rotation.y, targetRightFlex, 14, dt);

      const leftHex = whiskerLeft ? 0xef4444 : 0x22d3ee;
      const rightHex = whiskerRight ? 0xef4444 : 0x22d3ee;
      whiskerLeftTipMat.color.setHex(leftHex);
      whiskerLeftTipMat.emissive.setHex(leftHex);
      whiskerLeftBeamMat.color.setHex(leftHex);
      whiskerRightTipMat.color.setHex(rightHex);
      whiskerRightTipMat.emissive.setHex(rightHex);
      whiskerRightBeamMat.color.setHex(rightHex);

      // Looming Vision Cone tracks mast yaw slightly & shifts color with live neural looming threat
      visionConeGroup.visible = showVisionCone;
      visionConeGroup.rotation.y = currentMastYaw * 0.35;
      if (isEvading || threatLevel >= 0.55) {
        visionConeMat.color.setHex(0xef4444);
        visionConeMat.opacity = 0.2;
        visionConeWireMat.color.setHex(0xf87171);
      } else if (threatLevel >= 0.28) {
        visionConeMat.color.setHex(0xf59e0b);
        visionConeMat.opacity = 0.16;
        visionConeWireMat.color.setHex(0xfbbf24);
      } else {
        visionConeMat.color.setHex(0x06b6d4);
        visionConeMat.opacity = 0.13;
        visionConeWireMat.color.setHex(0x22d3ee);
      }

      // Adapt real SpotLight headlight intensity & volumetric cone opacity to lighting condition
      const targetSpotIntensity =
        environmentCondition === 'night'
          ? 24.0
          : environmentCondition === 'dust'
            ? 14.0
            : environmentCondition === 'glare'
              ? 3.0
              : 1.5;
      const targetConeOpacity =
        environmentCondition === 'night'
          ? 0.22
          : environmentCondition === 'dust'
            ? 0.17
            : 0.055;
      headlightConeMat.opacity = THREE.MathUtils.damp(headlightConeMat.opacity, targetConeOpacity, 6, dt);
      headlightLensMat.emissiveIntensity = environmentCondition === 'night' ? 4.2 : 2.6;
      for (let i = 0; i < headSpotLights.length; i++) {
        headSpotLights[i].intensity = THREE.MathUtils.damp(
          headSpotLights[i].intensity,
          targetSpotIntensity,
          6,
          dt,
        );
      }

      // Update status beacon color (static solid indicator: emerald nominal, amber caution, crimson evading)
      if (isEvading || threatLevel >= 0.65) {
        statusBeaconMat.color.setHex(0xef4444);
        statusBeaconMat.emissive.setHex(0xef4444);
      } else if (threatLevel >= 0.35) {
        statusBeaconMat.color.setHex(0xf59e0b);
        statusBeaconMat.emissive.setHex(0xf59e0b);
      } else {
        statusBeaconMat.color.setHex(0x10b981);
        statusBeaconMat.emissive.setHex(0x10b981);
      }
    },
    dispose() {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
    },
  };
}
