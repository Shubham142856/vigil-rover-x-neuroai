import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { SMAAPass } from "three/examples/jsm/postprocessing/SMAAPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";

import type {
  CandidateTrajectory,
  EntityDynamicState,
  EnvironmentManifest,
  SceneEntitySpec,
  TelemetryFrame,
} from "../contract/types";
import { hasFiniteGoal, pbHalfExtentsToThreeSize, pbPosToThree, pbQuatToThree, threePosToPb } from "../contract/coords";
import { AssetLibrary, type HdriKey } from "./assets";
import {
  buildIndustrialForklift,
  buildPedestrianActor,
  buildUtilityCart,
  updatePedestrianAnimation,
  type ArticulatedHumanRig,
  type WheeledActorRig,
} from "./actors";
import { VigilRoverRig, type StatusLightState } from "./vigilRover";
import { buildUrbanCampusEnvironment, type BuiltEnvironment } from "./environments/urbanCampus";
import { buildIndustrialWarehouseEnvironment } from "./environments/warehouse";

export type QualityPreset = "Performance" | "Balanced" | "High" | "Ultra" | "4K Cinematic";
export type ResolutionOption = "1280x720" | "1920x1080" | "2560x1440" | "3840x2160";
export type CameraMode = "chase" | "orbit" | "fpv" | "topdown" | "freeflight" | "inspection";

export interface RenderPerfStats {
  fps: number;
  frameTimeMs: number;
  nativeWidth: number;
  nativeHeight: number;
  displayWidth: number;
  displayHeight: number;
  drawCalls: number;
  triangles: number;
  geometries: number;
  textures: number;
  jsHeapMb: number | null;
  webgl2: boolean;
  webgpuAvailable: boolean;
  gpuRenderer: string;
}

const RES_DIMENSIONS: Record<ResolutionOption, [number, number]> = {
  "1280x720": [1280, 720],
  "1920x1080": [1920, 1080],
  "2560x1440": [2560, 1440],
  "3840x2160": [3840, 2160],
};

interface ManagedDynamicActor {
  spec: SceneEntitySpec;
  group: THREE.Group;
  targetPos: THREE.Vector3;
  targetQuat: THREE.Quaternion;
  derivedSpeed: number;
  lastUpdateMs: number;
  pedRig?: ArticulatedHumanRig;
  wheeledRig?: WheeledActorRig;
  wheelAngle: number;
}

/**
 * Core imperative Three.js 4K WebGL2 engine decoupled from React reconciliation loops.
 * Guards every async asset transition against React StrictMode disposal and prevents FBO blackouts.
 */
export class SimulationEngine {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly pmrem: THREE.PMREMGenerator;
  private readonly assets: AssetLibrary;
  private readonly resizeObserver: ResizeObserver;

  private composer: EffectComposer;
  private renderPass: RenderPass;
  private bloomPass: UnrealBloomPass;
  private smaaPass: SMAAPass;
  private outputPass: OutputPass;
  private usePostComposer = false;

  private readonly sunLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly fallbackGround: THREE.Mesh;
  private readonly dynamicGroup = new THREE.Group();
  private readonly overlayGroup = new THREE.Group();
  private readonly goalGroup = new THREE.Group();
  private readonly frustumHelper: THREE.CameraHelper;
  private readonly fpvProbeCam: THREE.PerspectiveCamera;
  private readonly trailPoints: THREE.Vector3[] = [];
  private readonly trailLine: THREE.Line;
  private readonly predictedGroup = new THREE.Group();

  private rover: VigilRoverRig;
  private campusEnv: BuiltEnvironment | null = null;
  private warehouseEnv: BuiltEnvironment | null = null;
  private campusLoadPromise: Promise<BuiltEnvironment> | null = null;
  private warehouseLoadPromise: Promise<BuiltEnvironment> | null = null;
  private activeEnvKind: "urban" | "warehouse" = "urban";
  private actors = new Map<string, ManagedDynamicActor>();
  private pendingManifest: EnvironmentManifest | null = null;

  private currentQuality: QualityPreset = "High";
  private currentResolution: ResolutionOption = "1920x1080";
  private currentCameraMode: CameraMode = "chase";
  private nightMode = false;
  private wetPavement = true; // Matches wet sunlit stone plaza aesthetic on startup

  private latestTelemetry: TelemetryFrame | null = null;
  private targetRoverPos = new THREE.Vector3(0, 0.05, 0);
  private targetRoverQuat = new THREE.Quaternion();
  private pressedKeys = new Set<string>();
  private pointerPlaceHandler: ((pbXY: [number, number]) => void) | null = null;
  private placementArmed = false;

  private disposed = false;
  private rafId = 0;
  private lastClockMs = performance.now();
  private fpsEma = 60;
  private frameMsEma = 16.6;
  private onPerfStats?: (stats: RenderPerfStats) => void;
  private lastPerfEmit = 0;
  private gpuRendererStr = "Unknown WebGL2 GPU";

  constructor(container: HTMLElement, onPerfStats?: (stats: RenderPerfStats) => void) {
    this.container = container;
    this.onPerfStats = onPerfStats;

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const cvs = this.renderer.domElement;
    cvs.style.position = "absolute";
    cvs.style.inset = "0";
    cvs.style.width = "100%";
    cvs.style.height = "100%";
    cvs.style.display = "block";
    cvs.style.objectFit = "contain";
    container.appendChild(cvs);

    const gl = this.renderer.getContext();
    const dbgInfo = gl.getExtension("WEBGL_debug_renderer_info");
    if (dbgInfo) {
      this.gpuRendererStr = String(gl.getParameter(dbgInfo.UNMASKED_RENDERER_WEBGL));
    }

    // Immediate warm daylight backdrop and ground so frame 0 renders real lit 3D geometry
    this.scene.background = new THREE.Color(0xc9d7e6);
    this.scene.fog = new THREE.FogExp2(0xd8c8b4, 0.011);

    this.camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.03, 180);
    this.camera.position.set(-0.56, 0.24, 0.21);
    this.camera.lookAt(0.95, 0.14, -0.04);

    this.controls = new OrbitControls(this.camera, cvs);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.target.set(0.5, 0.12, 0);

    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.pmrem.compileEquirectangularShader();
    this.assets = new AssetLibrary(this.renderer);

    // Golden-hour key sun + sky hemisphere fill
    this.hemiLight = new THREE.HemisphereLight(0xfff1dc, 0x475569, 0.62);
    this.scene.add(this.hemiLight);

    this.sunLight = new THREE.DirectionalLight(0xffdfb4, 2.65);
    this.sunLight.position.set(11.0, 9.5, 6.2);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 1.0;
    this.sunLight.shadow.camera.far = 40;
    const d = 8.5;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.bias = -0.00035;
    this.sunLight.shadow.normalBias = 0.018;
    this.scene.add(this.sunLight);

    // Temporary ground active only until Poly Haven campus slab loads
    this.fallbackGround = new THREE.Mesh(
      new THREE.PlaneGeometry(40, 40),
      new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.78 })
    );
    this.fallbackGround.rotation.x = -Math.PI / 2;
    this.fallbackGround.position.y = -0.004;
    this.fallbackGround.receiveShadow = true;
    this.scene.add(this.fallbackGround);

    // Build synchronous frame-0 VIGIL X rover immediately (upgraded with PBR metal when loaded)
    const badgeTex = this.assets.createRoverBadgeTexture();
    this.rover = new VigilRoverRig(null, badgeTex);
    this.rover.fovFanMesh.visible = true;
    this.scene.add(this.rover.root);

    // Low-profile ground target projection (avoids distracting vertical poles near narrow slalom barriers)
    const goalRing = new THREE.Mesh(
      new THREE.RingGeometry(0.085, 0.112, 36),
      new THREE.MeshBasicMaterial({ color: 0x14b8a6, side: THREE.DoubleSide, transparent: true, opacity: 0.92 })
    );
    goalRing.rotation.x = -Math.PI / 2;
    goalRing.position.y = 0.004;
    const goalInnerRing = new THREE.Mesh(
      new THREE.RingGeometry(0.042, 0.056, 28),
      new THREE.MeshBasicMaterial({ color: 0x2dd4bf, side: THREE.DoubleSide, transparent: true, opacity: 0.72 })
    );
    goalInnerRing.rotation.x = -Math.PI / 2;
    goalInnerRing.position.y = 0.005;
    const goalDisc = new THREE.Mesh(
      new THREE.CircleGeometry(0.082, 32),
      new THREE.MeshBasicMaterial({ color: 0x14b8a6, transparent: true, opacity: 0.16, depthWrite: false })
    );
    goalDisc.rotation.x = -Math.PI / 2;
    goalDisc.position.y = 0.003;
    this.goalGroup.add(goalRing, goalInnerRing, goalDisc);
    this.goalGroup.position.set(1.45, 0, 0);
    this.overlayGroup.add(this.goalGroup);

    const trailGeo = new THREE.BufferGeometry();
    this.trailLine = new THREE.Line(
      trailGeo,
      new THREE.LineBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0.85 })
    );
    this.overlayGroup.add(this.trailLine, this.predictedGroup);

    this.fpvProbeCam = new THREE.PerspectiveCamera(66, 128 / 96, 0.05, 2.2);
    this.rover.cameraMount.add(this.fpvProbeCam);
    this.fpvProbeCam.rotation.y = -Math.PI / 2;
    this.frustumHelper = new THREE.CameraHelper(this.fpvProbeCam);
    this.frustumHelper.visible = false;
    this.scene.add(this.frustumHelper);

    this.scene.add(this.dynamicGroup, this.overlayGroup);

    // Safe WebGL2 EffectComposer without multisampled-FBO completeness bugs
    const [w, h] = RES_DIMENSIONS[this.currentResolution];
    const hasFloat = Boolean(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"));
    const rt = new THREE.WebGLRenderTarget(w, h, {
      type: hasFloat ? THREE.HalfFloatType : THREE.UnsignedByteType,
      samples: 0,
    });
    this.composer = new EffectComposer(this.renderer, rt);
    this.renderPass = new RenderPass(this.scene, this.camera);
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(w, h), 0.18, 0.32, 1.08);
    this.smaaPass = new SMAAPass(w, h);
    this.outputPass = new OutputPass();
    this.composer.addPass(this.renderPass);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(this.smaaPass);
    this.composer.addPass(this.outputPass);

    this.resizeObserver = new ResizeObserver(() => {
      this.syncDisplayAspect();
    });
    this.resizeObserver.observe(this.container);

    this.applyResolution(this.currentResolution);
    this.applyQualityPreset(this.currentQuality);
    this.bindInputListeners();

    // Start render loop immediately so frame 0 draws without waiting on network/disk IO
    this.startLoop();
  }

  private syncDisplayAspect(): void {
    if (this.disposed) return;
    const rect = this.container.getBoundingClientRect();
    const w = Math.max(rect.width, this.container.clientWidth);
    const h = Math.max(rect.height, this.container.clientHeight);
    if (w > 0 && h > 0 && this.currentCameraMode !== "fpv") {
      // Keep internal backbuffer at user's chosen native resolution while matching projection cleanly
      const [nw, nh] = RES_DIMENSIONS[this.currentResolution];
      this.camera.aspect = nw / nh;
      this.camera.updateProjectionMatrix();
    }
  }

  async initialize(): Promise<void> {
    try {
      const metalPbr = await this.assets.loadPbrSet("metal_plate", 1, 1);
      if (this.disposed) return;

      // Upgrade chassis material with loaded PBR maps in-place
      this.rover.chassisGroup.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const mat = (obj as THREE.Mesh).material as THREE.MeshStandardMaterial;
          if (mat && mat.color.getHex() === 0x161b22 && !mat.map) {
            mat.map = metalPbr.map;
            mat.normalMap = metalPbr.normalMap;
            mat.roughnessMap = metalPbr.roughnessMap;
            mat.needsUpdate = true;
          }
        }
      });

      const initialKind = this.pendingManifest?.scene_id.includes("warehouse") ? "warehouse" : "urban";
      await this.switchEnvironment(initialKind);
      if (this.disposed) return;

      if (this.pendingManifest && this.actors.size === 0) {
        this.applyManifest(this.pendingManifest);
      }
    } catch (err) {
      console.error("SimulationEngine async asset initialization error:", err);
    }
  }

  /**
   * Ensures only the currently selected environment root renders; prevents async loader races
   * (e.g., booting in urban then switching immediately to warehouse on WebSocket handshake)
   * from leaving both campus and warehouse geometry visible simultaneously.
   */
  private syncEnvironmentVisibility(): void {
    if (this.campusEnv) {
      this.campusEnv.root.visible = this.activeEnvKind === "urban";
    }
    if (this.warehouseEnv) {
      this.warehouseEnv.root.visible = this.activeEnvKind === "warehouse";
    }
  }

  async switchEnvironment(kind: "urban" | "warehouse"): Promise<void> {
    if (this.disposed) return;
    this.activeEnvKind = kind;
    this.syncEnvironmentVisibility();

    if (kind === "urban" && !this.campusEnv) {
      // Deduplicate concurrent urban campus builds so parallel calls await the same scene graph
      if (!this.campusLoadPromise) {
        this.campusLoadPromise = buildUrbanCampusEnvironment(this.assets);
      }
      const env = await this.campusLoadPromise;
      if (this.disposed) {
        env.dispose();
        return;
      }
      if (!this.campusEnv) {
        this.campusEnv = env;
        this.scene.add(env.root);
      }
      this.fallbackGround.visible = false;
      this.syncEnvironmentVisibility();
    } else if (kind === "warehouse" && !this.warehouseEnv) {
      // Deduplicate concurrent warehouse builds and sync visibility after awaiting
      if (!this.warehouseLoadPromise) {
        this.warehouseLoadPromise = buildIndustrialWarehouseEnvironment(this.assets);
      }
      const env = await this.warehouseLoadPromise;
      if (this.disposed) {
        env.dispose();
        return;
      }
      if (!this.warehouseEnv) {
        this.warehouseEnv = env;
        this.scene.add(env.root);
      }
      this.fallbackGround.visible = false;
      this.syncEnvironmentVisibility();
    }

    if (this.disposed) return;
    await this.applyLightingAtmosphere();
  }

  private async applyLightingAtmosphere(): Promise<void> {
    if (this.disposed) return;
    const requestedKind = this.activeEnvKind;
    const requestedNight = this.nightMode;
    let hdri: HdriKey = "belfast_sunset_puresky_2k";
    if (requestedKind === "warehouse") {
      hdri = "empty_warehouse_01_1k";
    } else if (requestedNight) {
      hdri = "courtyard_night_1k";
    }

    const envTex = await this.assets.loadHdri(hdri, this.pmrem);
    // Drop stale HDRI completion if user switched environments or lighting while textures decoded
    if (this.disposed || this.activeEnvKind !== requestedKind || this.nightMode !== requestedNight) return;

    this.scene.environment = envTex;
    this.scene.background = envTex;
    this.scene.backgroundBlurriness = requestedKind === "warehouse" ? 0.04 : 0.015;

    if (requestedKind === "warehouse") {
      this.sunLight.intensity = this.nightMode ? 0.35 : 0.85;
      this.hemiLight.intensity = 0.55;
      this.renderer.toneMappingExposure = this.nightMode ? 0.95 : 1.08;
      this.scene.fog = new THREE.FogExp2(0x1f2733, 0.015);
    } else if (this.nightMode) {
      this.sunLight.intensity = 0.25;
      this.sunLight.color.setHex(0x93c5fd);
      this.hemiLight.intensity = 0.25;
      this.renderer.toneMappingExposure = 1.05;
      this.scene.fog = new THREE.FogExp2(0x0b1220, 0.02);
    } else {
      this.sunLight.intensity = 2.65;
      this.sunLight.color.setHex(0xffdfb4);
      this.hemiLight.intensity = 0.6;
      this.renderer.toneMappingExposure = 1.06;
      this.scene.fog = new THREE.FogExp2(0xe2ceb8, 0.0085);
    }
  }

  setNightMode(enabled: boolean): void {
    this.nightMode = enabled;
    void this.applyLightingAtmosphere();
  }

  setWetPavement(enabled: boolean): void {
    this.wetPavement = enabled;
  }

  setOverlays(opts: { showFrustum?: boolean; showTrail?: boolean; showFovFan?: boolean }): void {
    if (opts.showFrustum !== undefined) {
      this.frustumHelper.visible = opts.showFrustum;
    }
    if (opts.showFovFan !== undefined) {
      this.rover.fovFanMesh.visible = opts.showFovFan;
    }
    if (opts.showTrail !== undefined) {
      this.trailLine.visible = opts.showTrail;
    }
  }

  setCameraMode(mode: CameraMode): void {
    this.currentCameraMode = mode;
    this.controls.enabled = mode === "orbit" || mode === "freeflight" || mode === "inspection";

    const rPos = this.rover.root.position;
    if (mode === "inspection") {
      this.controls.target.copy(rPos).add(new THREE.Vector3(0.02, 0.07, 0));
      this.camera.position.copy(rPos).add(new THREE.Vector3(0.28, 0.19, 0.26));
    } else if (mode === "orbit") {
      this.controls.target.copy(rPos).add(new THREE.Vector3(0.45, 0.12, 0));
      this.camera.position.copy(rPos).add(new THREE.Vector3(-1.1, 0.85, 0.95));
    } else if (mode === "freeflight") {
      this.camera.position.copy(rPos).add(new THREE.Vector3(-2.4, 2.1, 2.2));
      this.controls.target.copy(rPos).add(new THREE.Vector3(1.0, 0.2, 0));
    }
  }

  applyQualityPreset(preset: QualityPreset): void {
    this.currentQuality = preset;
    // Render directly via hardware WebGL2 MSAA + ACESFilmic so integrated GPUs sustain high FPS
    // and renderer.info accurately counts scene draw calls and triangles without post-pass overwrite.
    this.usePostComposer = false;
    if (preset === "Performance") {
      this.renderer.shadowMap.enabled = false;
    } else if (preset === "Balanced") {
      this.renderer.shadowMap.enabled = true;
      this.sunLight.shadow.mapSize.set(1024, 1024);
    } else if (preset === "High") {
      this.renderer.shadowMap.enabled = true;
      this.sunLight.shadow.mapSize.set(1536, 1536);
    } else {
      this.renderer.shadowMap.enabled = true;
      this.sunLight.shadow.mapSize.set(2048, 2048);
    }
    if (this.sunLight.shadow.map) {
      this.sunLight.shadow.map.dispose();
      this.sunLight.shadow.map = null;
    }
    this.applyResolution(this.currentResolution);
  }

  applyResolution(res: ResolutionOption): void {
    this.currentResolution = res;
    const [w, h] = RES_DIMENSIONS[res];
    const scale = this.currentQuality === "Performance" ? 0.75 : 1.0;
    const rw = Math.round(w * scale);
    const rh = Math.round(h * scale);
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(rw, rh, false);
    this.composer.setPixelRatio(1);
    this.composer.setSize(rw, rh);
    this.bloomPass.resolution.set(rw, rh);
    this.smaaPass.setSize(rw, rh);
    this.camera.aspect = rw / rh;
    this.camera.updateProjectionMatrix();
  }

  captureScreenshotPng(): string {
    this.renderFrame();
    return this.renderer.domElement.toDataURL("image/png");
  }

  setPlacementHandler(cb: ((pbXY: [number, number]) => void) | null, armed: boolean): void {
    this.pointerPlaceHandler = cb;
    this.placementArmed = armed;
    this.renderer.domElement.style.cursor = armed ? "crosshair" : "grab";
  }

  applyManifest(manifest: EnvironmentManifest): void {
    this.pendingManifest = manifest;
    if (this.disposed) return;

    if (manifest.scene_id.includes("warehouse")) {
      void this.switchEnvironment("warehouse");
    } else {
      void this.switchEnvironment("urban");
    }

    if (hasFiniteGoal(manifest.goal_pb)) {
      const goalThree = pbPosToThree([manifest.goal_pb[0], manifest.goal_pb[1], 0]);
      this.goalGroup.position.copy(goalThree);
      this.goalGroup.visible = true;
    } else {
      this.goalGroup.visible = false;
    }

    for (const actor of this.actors.values()) {
      this.dynamicGroup.remove(actor.group);
    }
    this.actors.clear();
    this.trailPoints.length = 0;
    this.trailLine.geometry.dispose();
    this.trailLine.geometry = new THREE.BufferGeometry();

    const chars: ("CesiumMan.glb" | "Soldier.glb")[] = [
      "CesiumMan.glb",
      "Soldier.glb",
    ];
    let pedIdx = 0;

    for (const spec of manifest.entities) {
      if (spec.kind === "rover" || spec.kind === "goal_marker") continue;
      let group: THREE.Group;
      let pedRig: ArticulatedHumanRig | undefined;
      let wheeledRig: WheeledActorRig | undefined;

      if (spec.kind === "pedestrian") {
        pedRig = buildPedestrianActor(this.assets, chars[pedIdx % chars.length], spec.geometry.height_m ?? 1.65);
        pedIdx++;
        group = pedRig.group;
      } else if (spec.kind === "forklift") {
        wheeledRig = buildIndustrialForklift();
        group = wheeledRig.group;
      } else if (spec.kind === "cart") {
        const he = spec.geometry.half_extents_m ?? [0.16, 0.14, 0.28];
        wheeledRig = buildUtilityCart(he, null, 0xc2410c);
        group = wheeledRig.group;
      } else {
        group = new THREE.Group();
        const he = spec.geometry.half_extents_m ?? [0.05, 0.05, 0.12];
        const [sx, sy, sz] = pbHalfExtentsToThreeSize(he);
        const rgba = spec.geometry.rgba ?? [0.85, 0.26, 0.14, 1];
        const baseColor = new THREE.Color(rgba[0], rgba[1], rgba[2]);
        const isDelineatorPylon = sy >= 0.16 && Math.max(sx, sz) <= 0.15;

        if (isDelineatorPylon) {
          // Slender safety delineator bollard wrapped strictly inside PyBullet [sx, sy, sz] envelope
          const baseH = Math.min(0.028, sy * 0.14);
          const rubberBaseMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85, metalness: 0.1 });
          const base = new THREE.Mesh(new THREE.BoxGeometry(sx, baseH, sz), rubberBaseMat);
          base.position.y = -sy / 2 + baseH / 2;
          base.castShadow = true;
          base.receiveShadow = true;

          const postRadiusTop = Math.min(sx, sz) * 0.34;
          const postRadiusBot = Math.min(sx, sz) * 0.44;
          const postMat = new THREE.MeshStandardMaterial({
            color: baseColor,
            roughness: 0.38,
            metalness: 0.12,
          });
          const post = new THREE.Mesh(new THREE.CylinderGeometry(postRadiusTop, postRadiusBot, sy - baseH, 16), postMat);
          post.position.y = baseH / 2;
          post.castShadow = true;
          post.receiveShadow = true;

          // Two crisp silver reflective collar bands typical of campus safety bollards
          const stripeMat = new THREE.MeshStandardMaterial({
            color: 0xf8fafc,
            emissive: 0x334155,
            emissiveIntensity: 0.2,
            roughness: 0.22,
            metalness: 0.3,
          });
          for (const frac of [0.16, 0.32]) {
            // Interpolate tapered post radius so reflective collars hug the cone cleanly
            const rAtHeight = THREE.MathUtils.lerp(postRadiusBot, postRadiusTop, 0.5 + frac) * 1.05;
            const band = new THREE.Mesh(
              new THREE.CylinderGeometry(rAtHeight, rAtHeight, Math.max(0.016, sy * 0.08), 16),
              stripeMat
            );
            band.position.y = sy * frac;
            group.add(band);
          }
          group.add(base, post);
        } else {
          // Textured static barrier / cargo block matching exact PyBullet footprint with anodized trim cap
          const bodyMat = new THREE.MeshStandardMaterial({
            color: baseColor,
            roughness: 0.58,
            metalness: 0.22,
            transparent: rgba[3] < 0.99,
            opacity: rgba[3],
          });
          const trimMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.45, metalness: 0.65 });
          const core = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), bodyMat);
          core.castShadow = true;
          core.receiveShadow = true;
          const plinth = new THREE.Mesh(
            new THREE.BoxGeometry(sx * 1.01, Math.min(0.018, sy * 0.15), sz * 1.01),
            trimMat
          );
          plinth.position.y = -sy / 2 + Math.min(0.018, sy * 0.15) / 2;
          group.add(core, plinth);
        }
      }

      pbPosToThree(spec.position_pb, group.position);
      // Ground-contact rigs (pedestrians, carts, forklifts) build tire/foot bases at local y = 0
      if (spec.kind === "pedestrian" || spec.kind === "cart" || spec.kind === "forklift") {
        group.position.y = 0;
      }
      pbQuatToThree(spec.quaternion_pb, group.quaternion);
      this.dynamicGroup.add(group);
      this.actors.set(spec.entity_id, {
        spec,
        group,
        targetPos: group.position.clone(),
        targetQuat: group.quaternion.clone(),
        derivedSpeed: 0,
        lastUpdateMs: performance.now(),
        pedRig,
        wheeledRig,
        wheelAngle: 0,
      });
    }
  }

  applyTelemetry(frame: TelemetryFrame): void {
    if (this.disposed) return;
    this.latestTelemetry = frame;
    pbPosToThree(frame.rover.position_pb, this.targetRoverPos);
    pbQuatToThree(frame.rover.quaternion_pb, this.targetRoverQuat);

    // Clear trail and snap chassis cleanly if simulation reset or wrapped to a distant pose
    const targetXZ = new THREE.Vector3(
      this.targetRoverPos.x,
      Math.max(0, this.targetRoverPos.y - 0.05),
      this.targetRoverPos.z
    );
    if (this.rover.root.position.distanceTo(targetXZ) > 0.75 || frame.tick === 0) {
      this.rover.root.position.copy(targetXZ);
      this.rover.root.quaternion.copy(this.targetRoverQuat);
      this.trailPoints.length = 0;
      this.trailLine.geometry.dispose();
      this.trailLine.geometry = new THREE.BufferGeometry();
    }

    if (hasFiniteGoal(frame.goal_pb)) {
      const gThree = pbPosToThree([frame.goal_pb[0], frame.goal_pb[1], 0]);
      this.goalGroup.position.copy(gThree);
      this.goalGroup.visible = true;
    } else {
      this.goalGroup.visible = false;
    }

    if (
      this.trailPoints.length === 0 ||
      this.trailPoints[this.trailPoints.length - 1].distanceTo(this.targetRoverPos) > 0.03
    ) {
      this.trailPoints.push(new THREE.Vector3(this.targetRoverPos.x, 0.015, this.targetRoverPos.z));
      if (this.trailPoints.length > 400) this.trailPoints.shift();
      this.trailLine.geometry.dispose();
      this.trailLine.geometry = new THREE.BufferGeometry().setFromPoints(this.trailPoints);
    }

    this.updatePredictedTrajectories(frame.predicted_trajectories);

    const nowMs = performance.now();
    for (const ent of frame.entities) {
      const actor = this.actors.get(ent.entity_id);
      if (!actor) continue;
      const nextPos = pbPosToThree(ent.position_pb, new THREE.Vector3());
      if (ent.kind === "pedestrian" || ent.kind === "cart" || ent.kind === "forklift") {
        nextPos.y = 0;
      }
      const distJump = actor.targetPos.distanceTo(nextPos);
      const dtTelemetry = Math.max(0.02, (nowMs - actor.lastUpdateMs) / 1000);
      const rawVel = Math.hypot(ent.linear_velocity_pb[0], ent.linear_velocity_pb[1]);
      actor.derivedSpeed = distJump > 0.75 ? rawVel : rawVel > 0.01 ? rawVel : distJump / dtTelemetry;
      actor.lastUpdateMs = nowMs;
      actor.targetPos.copy(nextPos);
      pbQuatToThree(ent.quaternion_pb, actor.targetQuat);
      if (distJump > 0.75 || frame.tick === 0) {
        actor.group.position.copy(actor.targetPos);
        actor.group.quaternion.copy(actor.targetQuat);
      }
      (actor as ManagedDynamicActor & { lastState?: EntityDynamicState }).lastState = ent;
    }
  }

  private updatePredictedTrajectories(trajs: CandidateTrajectory[] | null): void {
    while (this.predictedGroup.children.length > 0) {
      const ch = this.predictedGroup.children.pop() as THREE.Line;
      ch.geometry.dispose();
      (ch.material as THREE.Material).dispose();
    }
    if (!trajs) return;
    for (const tr of trajs) {
      const pts = tr.points_pb.map(([x, y]) => pbPosToThree([x, y, 0.025]));
      if (pts.length < 2) continue;
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color: tr.selected ? 0x10b981 : tr.feasible ? 0x64748b : 0xef4444,
        transparent: true,
        opacity: tr.selected ? 0.95 : 0.45,
      });
      this.predictedGroup.add(new THREE.Line(geo, mat));
    }
  }

  private bindInputListeners(): void {
    window.addEventListener("keydown", this.handleKeyDown);
    window.addEventListener("keyup", this.handleKeyUp);
    this.renderer.domElement.addEventListener("pointerdown", this.handlePointerDown);
  }

  private handleKeyDown = (e: KeyboardEvent): void => {
    this.pressedKeys.add(e.code);
  };
  private handleKeyUp = (e: KeyboardEvent): void => {
    this.pressedKeys.delete(e.code);
  };
  private handlePointerDown = (e: PointerEvent): void => {
    if (!this.placementArmed || !this.pointerPlaceHandler) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const hit = new THREE.Vector3();
    if (ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), hit)) {
      const pb = threePosToPb(hit);
      this.pointerPlaceHandler([Number(pb[0].toFixed(3)), Number(pb[1].toFixed(3))]);
    }
  };

  private renderFrame(): void {
    if (this.usePostComposer) {
      try {
        this.composer.render();
        return;
      } catch {
        this.usePostComposer = false;
      }
    }
    this.renderer.render(this.scene, this.camera);
  }

  private startLoop(): void {
    const tick = (nowMs: number) => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(tick);

      const dtSec = Math.min(0.1, Math.max(0.001, (nowMs - this.lastClockMs) / 1000));
      const frameMs = nowMs - this.lastClockMs;
      this.lastClockMs = nowMs;

      this.fpsEma = this.fpsEma * 0.92 + (1000 / Math.max(1, frameMs)) * 0.08;
      this.frameMsEma = this.frameMsEma * 0.92 + frameMs * 0.08;

      const tSec = nowMs / 1000;

      if (this.activeEnvKind === "urban") this.campusEnv?.update(tSec, this.nightMode, this.wetPavement);
      if (this.activeEnvKind === "warehouse") this.warehouseEnv?.update(tSec, this.nightMode, this.wetPavement);

      const roverTargetXZ = new THREE.Vector3(this.targetRoverPos.x, Math.max(0, this.targetRoverPos.y - 0.05), this.targetRoverPos.z);
      this.rover.root.position.lerp(roverTargetXZ, Math.min(1, dtSec * 18));
      this.rover.root.quaternion.slerp(this.targetRoverQuat, Math.min(1, dtSec * 18));

      const tf = this.latestTelemetry;
      let lightState: StatusLightState = "autonomous";
      if (tf?.body_contact_active || tf?.observation.whisker_left || tf?.observation.whisker_right) {
        lightState = "danger";
      } else if (tf?.action_command === "brake" || tf?.neural?.safety_arbitrator_override) {
        lightState = "uncertain";
      } else if (tf?.control_mode === "manual") {
        lightState = "manual";
      }

      const roverVelThree = new THREE.Vector3(
        tf?.rover.linear_velocity_pb[0] ?? 0,
        tf?.rover.linear_velocity_pb[2] ?? 0,
        -(tf?.rover.linear_velocity_pb[1] ?? 0)
      );
      const roverFwd = new THREE.Vector3(1, 0, 0).applyQuaternion(this.rover.root.quaternion);
      const signedSpeed = tf ? roverVelThree.dot(roverFwd) : 0;
      const yawRate = tf?.rover.angular_velocity_pb[2] ?? 0;

      this.rover.updateFromTelemetry({
        linearSpeedMps: signedSpeed,
        angularVelRadS: yawRate,
        wheelAnglesRad: tf?.rover.wheel_angles_rad,
        whiskerLeft: tf?.observation.whisker_left ?? false,
        whiskerRight: tf?.observation.whisker_right ?? false,
        cameraHealthy: tf?.observation.camera_health === "healthy",
        lightState,
        dtSec,
        simTimeSec: tf?.sim_time_s ?? tSec,
      });

      const showActorBox = Boolean(
        tf && (tf.neural?.predictive_belief_threat !== null && tf.neural?.predictive_belief_threat !== undefined)
      );
      const actorPosLerp = Math.min(1, dtSec * 16);
      const actorRotSlerp = Math.min(1, dtSec * 10);
      for (const actor of this.actors.values()) {
        actor.group.position.lerp(actor.targetPos, actorPosLerp);
        actor.group.quaternion.slerp(actor.targetQuat, actorRotSlerp);
        const st = (actor as ManagedDynamicActor & { lastState?: EntityDynamicState }).lastState;
        const telSpeed = st ? Math.hypot(st.linear_velocity_pb[0], st.linear_velocity_pb[1]) : 0;
        const spd = telSpeed > 0.01 ? telSpeed : actor.derivedSpeed;
        if (actor.pedRig) {
          updatePedestrianAnimation(actor.pedRig, spd, dtSec, tSec, showActorBox);
        }
        if (actor.wheeledRig) {
          actor.wheelAngle -= (spd / 0.04) * dtSec;
          for (const w of actor.wheeledRig.wheels) w.rotation.z = actor.wheelAngle;
        }
      }

      this.updateCamera(dtSec);
      this.frustumHelper.update();
      this.renderFrame();

      if (this.onPerfStats && nowMs - this.lastPerfEmit > 250) {
        this.lastPerfEmit = nowMs;
        const size = new THREE.Vector2();
        this.renderer.getSize(size);
        const rect = this.renderer.domElement.getBoundingClientRect();
        const cRect = this.container.getBoundingClientRect();
        const dispW = Math.round(Math.max(rect.width, cRect.width));
        const dispH = Math.round(Math.max(rect.height, cRect.height));
        const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
        this.onPerfStats({
          fps: Math.round(this.fpsEma),
          frameTimeMs: Number(this.frameMsEma.toFixed(2)),
          nativeWidth: size.x,
          nativeHeight: size.y,
          displayWidth: dispW,
          displayHeight: dispH,
          drawCalls: this.renderer.info.render.calls,
          triangles: this.renderer.info.render.triangles,
          geometries: this.renderer.info.memory.geometries,
          textures: this.renderer.info.memory.textures,
          jsHeapMb: mem ? Math.round(mem.usedJSHeapSize / 1048576) : null,
          webgl2: this.renderer.capabilities.isWebGL2,
          webgpuAvailable: typeof navigator !== "undefined" && "gpu" in navigator,
          gpuRenderer: this.gpuRendererStr,
        });
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private updateCamera(dtSec: number): void {
    const rPos = this.rover.root.position;
    const rQuat = this.rover.root.quaternion;
    const lerpAmt = Math.min(1, dtSec * 6.5);

    if (this.currentCameraMode === "chase") {
      // Ground-level hero chase framing rover in foreground & campus boulevard ahead (Image 2 angle)
      const behind = new THREE.Vector3(-0.56, 0.24, 0.21).applyQuaternion(rQuat).add(rPos);
      const ahead = new THREE.Vector3(0.95, 0.14, -0.04).applyQuaternion(rQuat).add(rPos);
      this.camera.fov = 50;
      this.camera.updateProjectionMatrix();
      this.camera.position.lerp(behind, lerpAmt);
      this.camera.lookAt(ahead);
    } else if (this.currentCameraMode === "fpv") {
      const eye = new THREE.Vector3(0.09, 0.14, 0).applyQuaternion(rQuat).add(rPos);
      const target = new THREE.Vector3(1.09, 0.10, 0).applyQuaternion(rQuat).add(rPos);
      this.camera.fov = 66;
      this.camera.updateProjectionMatrix();
      this.camera.position.copy(eye);
      this.camera.lookAt(target);
    } else if (this.currentCameraMode === "topdown") {
      const topPos = new THREE.Vector3(rPos.x + 0.55, 4.4, rPos.z + 0.01);
      const topLook = new THREE.Vector3(rPos.x + 0.55, 0, rPos.z);
      this.camera.fov = 44;
      this.camera.updateProjectionMatrix();
      this.camera.position.lerp(topPos, lerpAmt);
      this.camera.lookAt(topLook);
    } else {
      if (this.currentCameraMode === "freeflight") {
        const fwd = new THREE.Vector3();
        this.camera.getWorldDirection(fwd);
        const right = new THREE.Vector3().crossVectors(fwd, this.camera.up).normalize();
        const moveSpd = 2.8 * dtSec;
        const delta = new THREE.Vector3();
        if (this.pressedKeys.has("KeyI")) delta.addScaledVector(fwd, moveSpd);
        if (this.pressedKeys.has("KeyK")) delta.addScaledVector(fwd, -moveSpd);
        if (this.pressedKeys.has("KeyJ")) delta.addScaledVector(right, -moveSpd);
        if (this.pressedKeys.has("KeyL")) delta.addScaledVector(right, moveSpd);
        if (this.pressedKeys.has("KeyU")) delta.y += moveSpd;
        if (this.pressedKeys.has("KeyO")) delta.y -= moveSpd;
        this.camera.position.add(delta);
        this.controls.target.add(delta);
      }
      this.camera.fov = 50;
      this.camera.updateProjectionMatrix();
      this.controls.update();
    }
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    window.removeEventListener("keydown", this.handleKeyDown);
    window.removeEventListener("keyup", this.handleKeyUp);
    this.renderer.domElement.removeEventListener("pointerdown", this.handlePointerDown);
    this.controls.dispose();
    this.campusEnv?.dispose();
    this.warehouseEnv?.dispose();
    this.assets.dispose();
    this.pmrem.dispose();
    this.composer.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
