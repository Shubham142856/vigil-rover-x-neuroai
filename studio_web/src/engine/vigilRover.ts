import * as THREE from "three";
import type { PbrTextureSet } from "./assets";

export type StatusLightState = "autonomous" | "uncertain" | "danger" | "manual";

/**
 * Detailed industrial 4WD UGV model matching PyBullet RealWorldEnv physical envelope:
 *   Chassis box: 0.20 m (L) x 0.16 m (W) x 0.10 m (H) centered at +0.05 m ground clearance
 *   Wheels: radius = 0.032 m, wheelbase = 0.14 m, front tactile whiskers x in [0.101..0.20] m, y = +/-0.07 m
 *   Camera eye offset: (+0.09, +0.14, 0) in Three Y-up space (~2.3 deg downward pitch)
 */
export class VigilRoverRig {
  public readonly root = new THREE.Group();
  public readonly chassisGroup = new THREE.Group();
  public readonly cameraMount = new THREE.Group();
  public readonly fovFanMesh: THREE.Mesh;
  private readonly wheels: THREE.Group[] = [];
  private readonly whiskerMeshes: THREE.Mesh[] = [];
  private readonly statusLedMat: THREE.MeshStandardMaterial;
  private readonly cameraRingMat: THREE.MeshStandardMaterial;
  private readonly badgeTex: THREE.Texture;
  private leftWheelAngle = 0;
  private rightWheelAngle = 0;

  constructor(metalPbr: PbrTextureSet | null, badgeTexture: THREE.Texture) {
    this.badgeTex = badgeTexture;
    this.root.name = "vigil_rover_root";

    // Materials: matte anodized aluminum hull, dark structural alloy, treaded vulcanized rubber
    const hullMat = new THREE.MeshStandardMaterial({
      color: 0x161b22,
      metalness: 0.82,
      roughness: 0.34,
      map: metalPbr?.map ?? null,
      normalMap: metalPbr?.normalMap ?? null,
      roughnessMap: metalPbr?.roughnessMap ?? null,
    });
    const alloyMat = new THREE.MeshStandardMaterial({
      color: 0x38414e,
      metalness: 0.88,
      roughness: 0.28,
    });
    const darkRubberMat = new THREE.MeshStandardMaterial({
      color: 0x121417,
      metalness: 0.08,
      roughness: 0.88,
    });
    const coilSpringMat = new THREE.MeshStandardMaterial({
      color: 0x0f766e,
      metalness: 0.65,
      roughness: 0.35,
    });
    this.statusLedMat = new THREE.MeshStandardMaterial({
      color: 0x14b8a6,
      emissive: 0x14b8a6,
      emissiveIntensity: 1.8,
      roughness: 0.2,
    });
    this.cameraRingMat = new THREE.MeshStandardMaterial({
      color: 0x2dd4bf,
      emissive: 0x0d9488,
      emissiveIntensity: 1.4,
      roughness: 0.2,
    });

    // Lower chassis tub & skid belly (matches 0.20 x 0.16 x 0.10 envelope)
    const lowerTub = new THREE.Mesh(new THREE.BoxGeometry(0.188, 0.044, 0.132), alloyMat);
    lowerTub.position.set(0, 0.044, 0);
    lowerTub.castShadow = true;
    lowerTub.receiveShadow = true;
    this.chassisGroup.add(lowerTub);

    // Beveled upper armored cowling (black anodized plates)
    const upperDeck = new THREE.Mesh(new THREE.BoxGeometry(0.196, 0.038, 0.148), hullMat);
    upperDeck.position.set(0, 0.082, 0);
    upperDeck.castShadow = true;
    upperDeck.receiveShadow = true;
    this.chassisGroup.add(upperDeck);

    // Chamfered nose bumper + skid guard
    const frontBumper = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.028, 0.142), alloyMat);
    frontBumper.position.set(0.098, 0.048, 0);
    frontBumper.castShadow = true;
    this.chassisGroup.add(frontBumper);

    const rearBumper = new THREE.Mesh(new THREE.BoxGeometry(0.018, 0.032, 0.142), alloyMat);
    rearBumper.position.set(-0.096, 0.056, 0);
    rearBumper.castShadow = true;
    this.chassisGroup.add(rearBumper);

    // Top branding plate (VIGIL X decal)
    const badgeMat = new THREE.MeshStandardMaterial({
      map: this.badgeTex,
      roughness: 0.36,
      metalness: 0.45,
    });
    const badgePlate = new THREE.Mesh(new THREE.BoxGeometry(0.102, 0.004, 0.068), badgeMat);
    badgePlate.position.set(-0.024, 0.103, 0);
    this.chassisGroup.add(badgePlate);

    // Side ventilation louvers (4 slots per flank)
    for (const sideZ of [-0.075, 0.075]) {
      for (let i = 0; i < 4; i++) {
        const vent = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.014, 0.004), alloyMat);
        vent.position.set(-0.04 + i * 0.02, 0.082, sideZ);
        this.chassisGroup.add(vent);
      }
      // Side cyan status strip
      const led = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.005, 0.004), this.statusLedMat);
      led.position.set(0.01, 0.066, sideZ);
      this.chassisGroup.add(led);
    }

    // Rear glowing tail bar + rear VIGIL X chassis badge visible from low chase view
    const rearLed = new THREE.Mesh(new THREE.BoxGeometry(0.004, 0.009, 0.105), this.statusLedMat);
    rearLed.position.set(-0.101, 0.068, 0);
    this.chassisGroup.add(rearLed);

    const rearPlate = new THREE.Mesh(new THREE.BoxGeometry(0.004, 0.024, 0.072), badgeMat);
    rearPlate.position.set(-0.101, 0.086, 0);
    rearPlate.rotation.y = -Math.PI / 2;
    this.chassisGroup.add(rearPlate);

    // Front + rear LED beacons
    const frontLed = new THREE.Mesh(new THREE.BoxGeometry(0.005, 0.007, 0.092), this.statusLedMat);
    frontLed.position.set(0.10, 0.086, 0);
    this.chassisGroup.add(frontLed);

    // Translucent cyan 81.8 deg H-FOV projection wedge matched to 128x96 PyBullet camera geometry
    const halfW = Math.tan(THREE.MathUtils.degToRad(40.9)) * 1.95;
    const fanGeo = new THREE.BufferGeometry();
    const fanVerts = new Float32Array([
      0.09, 0.135, 0,
      2.04, 0.006, -halfW,
      2.04, 0.006, halfW,
    ]);
    fanGeo.setAttribute("position", new THREE.BufferAttribute(fanVerts, 3));
    fanGeo.computeVertexNormals();
    this.fovFanMesh = new THREE.Mesh(
      fanGeo,
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.16,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
    );
    this.chassisGroup.add(this.fovFanMesh);

    // Hex bolts on upper cowling corners
    const boltGeo = new THREE.CylinderGeometry(0.0032, 0.0032, 0.004, 6);
    for (const bx of [-0.082, 0.082]) {
      for (const bz of [-0.062, 0.062]) {
        const bolt = new THREE.Mesh(boltGeo, alloyMat);
        bolt.position.set(bx, 0.102, bz);
        this.chassisGroup.add(bolt);
      }
    }

    // Visual-only passive rear lidar puck (explicitly non-controller hardware, documented in UI)
    const lidarBase = new THREE.Mesh(new THREE.CylinderGeometry(0.019, 0.022, 0.012, 20), alloyMat);
    lidarBase.position.set(-0.064, 0.107, 0);
    lidarBase.name = "visual_only_rear_housing";
    this.chassisGroup.add(lidarBase);

    // Authentic 128x96 Pi/OV2640 Camera Mast & Turret at exact RealWorldEnv mount (+0.09, +0.14, 0)
    const mastPost = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.046, 0.024), alloyMat);
    mastPost.position.set(0.072, 0.122, 0);
    mastPost.castShadow = true;
    this.chassisGroup.add(mastPost);

    const camHousing = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.026, 0.052), hullMat);
    camHousing.position.set(0.084, 0.14, 0);
    camHousing.rotation.z = -0.04; // ~2.3 deg pitch down matching computeViewMatrix
    camHousing.castShadow = true;
    this.chassisGroup.add(camHousing);

    const lensBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.010, 0.012, 20), alloyMat);
    lensBarrel.rotation.z = Math.PI / 2 - 0.04;
    lensBarrel.position.set(0.099, 0.14, 0);
    this.chassisGroup.add(lensBarrel);

    const lensGlass = new THREE.Mesh(
      new THREE.CylinderGeometry(0.007, 0.007, 0.003, 18),
      new THREE.MeshPhysicalMaterial({ color: 0x0b1320, metalness: 0.1, roughness: 0.05, clearcoat: 1.0 })
    );
    lensGlass.rotation.z = Math.PI / 2 - 0.04;
    lensGlass.position.set(0.104, 0.14, 0);
    this.chassisGroup.add(lensGlass);

    const camRing = new THREE.Mesh(new THREE.TorusGeometry(0.0105, 0.0014, 8, 24), this.cameraRingMat);
    camRing.rotation.y = Math.PI / 2;
    camRing.position.set(0.104, 0.14, 0);
    this.chassisGroup.add(camRing);

    this.cameraMount.position.set(0.09, 0.14, 0);
    this.cameraMount.rotation.z = -0.04;
    this.chassisGroup.add(this.cameraMount);

    // Authentic Front Tactile Whisker Sensors (RealWorldEnv: x in [0.101, 0.20] m, y = +/-0.07 m, z = 0.06 m)
    const whiskerMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      emissive: 0x000000,
      metalness: 0.75,
      roughness: 0.28,
    });
    for (const wz of [-0.07, 0.07]) {
      const whisker = new THREE.Mesh(new THREE.CylinderGeometry(0.0018, 0.0011, 0.099, 8), whiskerMat.clone());
      whisker.rotation.z = Math.PI / 2;
      whisker.position.set(0.1505, 0.06, wz);
      this.chassisGroup.add(whisker);
      this.whiskerMeshes.push(whisker);

      const tipCap = new THREE.Mesh(new THREE.SphereGeometry(0.0032, 10, 10), coilSpringMat);
      tipCap.position.set(0.20, 0.06, wz);
      this.chassisGroup.add(tipCap);
    }

    // 4-Wheel Independent Rocker/Wishbone Suspension + Treaded Tires (r = 0.032 m, wheelbase = 0.14 m)
    const wheelCoords: [number, number][] = [
      [0.07, -0.088],  // FL
      [0.07, 0.088],   // FR
      [-0.07, -0.088], // RL
      [-0.07, 0.088],  // RR
    ];
    for (const [wx, wz] of wheelCoords) {
      // Wishbone arm + miniature shock coil connecting tub to hub
      const arm = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.008, 0.034), alloyMat);
      arm.position.set(wx, 0.034, Math.sign(wz) * 0.068);
      this.chassisGroup.add(arm);

      const shock = new THREE.Mesh(new THREE.CylinderGeometry(0.0045, 0.0045, 0.032, 8), coilSpringMat);
      shock.position.set(wx, 0.056, Math.sign(wz) * 0.064);
      shock.rotation.x = Math.sign(wz) * -0.35;
      this.chassisGroup.add(shock);

      const wheelGroup = new THREE.Group();
      wheelGroup.position.set(wx, 0.032, wz);

      // Tire carcass (radius 0.032 m, width 0.024 m)
      const tire = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.024, 24), darkRubberMat);
      tire.rotation.x = Math.PI / 2;
      tire.castShadow = true;
      tire.receiveShadow = true;
      wheelGroup.add(tire);

      // Molded off-road lug treads around tire circumference
      for (let t = 0; t < 12; t++) {
        const a = (t / 12) * Math.PI * 2;
        const lug = new THREE.Mesh(new THREE.BoxGeometry(0.005, 0.004, 0.025), darkRubberMat);
        lug.position.set(Math.cos(a) * 0.0315, Math.sin(a) * 0.0315, 0);
        lug.rotation.z = a;
        wheelGroup.add(lug);
      }

      // Machined alloy wheel hub + directional bar so tire spin is clear in motion
      const rim = new THREE.Mesh(new THREE.CylinderGeometry(0.019, 0.019, 0.0255, 14), alloyMat);
      rim.rotation.x = Math.PI / 2;
      wheelGroup.add(rim);
      const spoke = new THREE.Mesh(new THREE.BoxGeometry(0.036, 0.005, 0.027), alloyMat);
      wheelGroup.add(spoke);

      this.wheels.push(wheelGroup);
      this.root.add(wheelGroup);
    }

    this.root.add(this.chassisGroup);
  }

  /**
   * Synchronizes wheel rotation, whisker contact indicator, and chassis suspension vibration
   * from authoritative backend/provider velocity & sensor flags.
   */
  updateFromTelemetry(opts: {
    linearSpeedMps: number;
    angularVelRadS: number;
    wheelAnglesRad?: [number, number, number, number] | null;
    whiskerLeft: boolean;
    whiskerRight: boolean;
    cameraHealthy: boolean;
    lightState: StatusLightState;
    dtSec: number;
    simTimeSec: number;
  }): void {
    const {
      linearSpeedMps,
      angularVelRadS,
      wheelAnglesRad,
      whiskerLeft,
      whiskerRight,
      cameraHealthy,
      lightState,
      dtSec,
      simTimeSec,
    } = opts;

    // Spin left/right differential-drive wheels around Z-axis (radius = 0.032 m, half-track = 0.088 m)
    if (wheelAnglesRad && wheelAnglesRad.length === 4) {
      for (let i = 0; i < 4; i++) {
        this.wheels[i].rotation.z = -wheelAnglesRad[i];
      }
    } else {
      const halfTrack = 0.088;
      const vLeft = linearSpeedMps - angularVelRadS * halfTrack;
      const vRight = linearSpeedMps + angularVelRadS * halfTrack;
      this.leftWheelAngle -= (vLeft / 0.032) * dtSec;
      this.rightWheelAngle -= (vRight / 0.032) * dtSec;
      this.wheels[0].rotation.z = this.leftWheelAngle;
      this.wheels[2].rotation.z = this.leftWheelAngle;
      this.wheels[1].rotation.z = this.rightWheelAngle;
      this.wheels[3].rotation.z = this.rightWheelAngle;
    }

    // Micro suspension heave & forward pitch proportion (presentation smoothing only, root untouched)
    const speedMag = Math.abs(linearSpeedMps);
    const roadRipple = speedMag > 0.02 ? Math.sin(simTimeSec * 22.0) * 0.0012 * Math.min(1, speedMag / 0.35) : 0;
    this.chassisGroup.position.y = roadRipple;
    this.chassisGroup.rotation.z = THREE.MathUtils.clamp(-linearSpeedMps * 0.025, -0.02, 0.02);

    // Tactile whisker highlights when physically triggered
    const wStates = [whiskerLeft, whiskerRight];
    for (let i = 0; i < 2; i++) {
      const mat = this.whiskerMeshes[i].material as THREE.MeshStandardMaterial;
      if (wStates[i]) {
        mat.color.setHex(0xef4444);
        mat.emissive.setHex(0xef4444);
        mat.emissiveIntensity = 1.6;
      } else {
        mat.color.setHex(0x94a3b8);
        mat.emissive.setHex(0x000000);
        mat.emissiveIntensity = 0;
      }
    }

    // Status LEDs (restrained research coding: teal=ok, amber=uncertain/manual, red=danger/contact)
    const colorMap: Record<StatusLightState, number> = {
      autonomous: 0x14b8a6,
      manual: 0x38bdf8,
      uncertain: 0xf59e0b,
      danger: 0xef4444,
    };
    const hex = colorMap[lightState];
    this.statusLedMat.color.setHex(hex);
    this.statusLedMat.emissive.setHex(hex);
    this.cameraRingMat.color.setHex(cameraHealthy ? 0x2dd4bf : 0xf59e0b);
    this.cameraRingMat.emissive.setHex(cameraHealthy ? 0x0d9488 : 0xb45309);
  }
}
