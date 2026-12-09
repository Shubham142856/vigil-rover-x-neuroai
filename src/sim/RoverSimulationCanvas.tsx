import React, { useEffect, useRef, useState } from 'react';
import { ZoomIn, ZoomOut } from 'lucide-react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { SCENARIOS, groundHeightAt, groundNormalAt } from '../shared/scenarios.ts';
import {
  computeAStarPath,
  computeMinClearance,
  evaluateFootprintCandidates,
  ROVER_FOOTPRINT_RADIUS,
  type ActiveObstacle,
} from '../shared/navigation.ts';
import type {
  CameraMode,
  CandidateActionName,
  DriveMode,
  EnvironmentCondition,
  InteractionTool,
  NeuroInferResponse,
  NeuroModelId,
  PyBulletReplayDetail,
  PyBulletTraceFrame,
  ScenarioId,
  TelemetryFrame,
  Vec2,
} from '../shared/types.ts';
import { createProceduralTextures } from './textures.ts';
import { buildRoverRig } from './buildRover.ts';
import { buildEnvironment } from './buildEnvironment.ts';
import { createPerceptionRig, type OverlayVisibility } from './perceptionAndOverlays.ts';
import { buildFeatV3, buildPhaseE3Inputs } from './neuroFeatures.ts';
import { createCustomHurdleActor, type CustomHurdleActor } from './customHurdles.ts';

// Module-scope pre-allocated math objects (zero GC in render loop)
const _normalVec = new THREE.Vector3();
const _fwdVec = new THREE.Vector3();
const _rightVec = new THREE.Vector3();
const _rotMat = new THREE.Matrix4();
const _targetQuat = new THREE.Quaternion();
const _camGoalPos = new THREE.Vector3();
const _camGoalLook = new THREE.Vector3();
const _mastWorldPos = new THREE.Vector3();
const _mastWorldDir = new THREE.Vector3();
const _raycaster = new THREE.Raycaster();
const _pointerNdc = new THREE.Vector2();
const _orbitOffset = new THREE.Vector3();

export interface SimulationControlsProps {
  scenarioId: ScenarioId;
  driveMode: DriveMode;
  cameraMode: CameraMode;
  environmentCondition: EnvironmentCondition;
  interactionTool: InteractionTool;
  running: boolean;
  simSpeed: number;
  resetCounter: number;
  spawnAheadRequest: {
    tool: 'drop_boulder' | 'drop_barrier' | 'spawn_looming';
    nonce: number;
  } | null;
  clearHurdlesNonce: number;
  overlays: OverlayVisibility;
  activeNeuroModel: NeuroModelId;
  activeReplay: PyBulletReplayDetail | null;
  onTelemetry: (frame: TelemetryFrame) => void;
  onNeuroInference: (resp: NeuroInferResponse) => void;
  onCustomHurdleCountChange?: (count: number) => void;
  onReplayFrameUpdate?: (info: { index: number; total: number; frame: PyBulletTraceFrame }) => void;
  onCustomWaypointSet?: (pt: Vec2 | null) => void;
  onBackendPlannerSync?: (payload: {
    scenarioId: ScenarioId;
    roverX: number;
    roverZ: number;
    headingRad: number;
    targetX: number;
    targetZ: number;
  }) => void;
}

export const RoverSimulationCanvas: React.FC<SimulationControlsProps> = ({
  scenarioId,
  driveMode,
  cameraMode,
  environmentCondition,
  interactionTool,
  running,
  simSpeed,
  resetCounter,
  spawnAheadRequest,
  clearHurdlesNonce,
  overlays,
  activeNeuroModel,
  activeReplay,
  onTelemetry,
  onNeuroInference,
  onCustomHurdleCountChange,
  onReplayFrameUpdate,
  onCustomWaypointSet,
  onBackendPlannerSync,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [rendererEpoch, setRendererEpoch] = useState(0);
  const [zoomDisplay, setZoomDisplay] = useState('1.0×');

  // Store reactive React props in refs so WebGLRenderer is initialized ONCE and never torn down
  const propsRef = useRef({
    scenarioId,
    driveMode,
    cameraMode,
    environmentCondition,
    interactionTool,
    running,
    simSpeed,
    overlays,
    activeNeuroModel,
    activeReplay,
    onTelemetry,
    onNeuroInference,
    onCustomHurdleCountChange,
    onReplayFrameUpdate,
    onCustomWaypointSet,
    onBackendPlannerSync,
  });

  propsRef.current = {
    scenarioId,
    driveMode,
    cameraMode,
    environmentCondition,
    interactionTool,
    running,
    simSpeed,
    overlays,
    activeNeuroModel,
    activeReplay,
    onTelemetry,
    onNeuroInference,
    onCustomHurdleCountChange,
    onReplayFrameUpdate,
    onCustomWaypointSet,
    onBackendPlannerSync,
  };

  // Expose imperative actions to React triggers
  const rebuildTriggerRef = useRef<((sid: ScenarioId) => void) | null>(null);
  const envConditionTriggerRef = useRef<((cond: EnvironmentCondition) => void) | null>(null);
  const spawnAheadTriggerRef = useRef<
    ((tool: 'drop_boulder' | 'drop_barrier' | 'spawn_looming') => void) | null
  >(null);
  const clearHurdlesTriggerRef = useRef<(() => void) | null>(null);
  const zoomStepTriggerRef = useRef<((factor: number) => void) | null>(null);
  const zoomResetTriggerRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (rebuildTriggerRef.current) {
      rebuildTriggerRef.current(scenarioId);
    }
  }, [scenarioId, resetCounter]);

  useEffect(() => {
    if (envConditionTriggerRef.current) {
      envConditionTriggerRef.current(environmentCondition);
    }
  }, [environmentCondition]);

  useEffect(() => {
    if (spawnAheadRequest && spawnAheadTriggerRef.current) {
      spawnAheadTriggerRef.current(spawnAheadRequest.tool);
    }
  }, [spawnAheadRequest]);

  useEffect(() => {
    if (clearHurdlesNonce > 0 && clearHurdlesTriggerRef.current) {
      clearHurdlesTriggerRef.current();
    }
  }, [clearHurdlesNonce]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;
    const mountEl: HTMLDivElement = container;
    setContextLost(false);

    // 1. Create a SINGLE WebGLRenderer (no throwaway probe context or loseContext calls!)
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: 'default',
      });
    } catch {
      setContextLost(true);
      return;
    }

    // Detect Software WebGL directly from the active context
    const isSoftwareGl = (() => {
      try {
        const gl = renderer.getContext();
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
        const gpu = String(gl.getParameter(param) ?? '');
        return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
      } catch {
        return false;
      }
    })();

    // 2. Renderer setup (Three.js r160+ PBR standards, tuned for stable VRAM)
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 1.5));
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const width = Math.max(100, container.clientWidth || window.innerWidth);
    const height = Math.max(100, container.clientHeight || window.innerHeight);
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    // WebGL context safety & automatic recovery handlers
    let glLost = false;
    let recoveryTimer = 0;
    const handleContextLost = (e: Event) => {
      e.preventDefault();
      glLost = true;
      setContextLost(true);
      window.clearTimeout(recoveryTimer);
      recoveryTimer = window.setTimeout(() => {
        if (!disposed && glLost) {
          setRendererEpoch((n) => n + 1);
        }
      }, 1400);
    };
    const handleContextRestored = () => {
      window.clearTimeout(recoveryTimer);
      glLost = false;
      setContextLost(false);
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored);

    // 3. Scene, Camera, Environment Map (RoomEnvironment on every device)
    const scene = new THREE.Scene();
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envRT = pmremGenerator.fromScene(new RoomEnvironment(), 0.04);
    scene.environment = envRT.texture;
    scene.environmentIntensity = 0.55;
    pmremGenerator.dispose();

    const camera = new THREE.PerspectiveCamera(48, width / height, 0.15, 480);
    camera.position.set(-14, 12, 34);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.maxPolarAngle = Math.PI * 0.475;
    controls.minDistance = 3.0;
    controls.maxDistance = 155;
    controls.zoomSpeed = 1.25;

    let userInteractingWithOrbit = false;
    controls.addEventListener('start', () => {
      userInteractingWithOrbit = true;
    });
    controls.addEventListener('end', () => {
      userInteractingWithOrbit = false;
    });

    // 4. Balanced 3-Point Planetary Lighting Rig (Warm Sun Key + Cool Sky Hemi + Rim Fill)
    const hemiLight = new THREE.HemisphereLight(0x88b4dc, 0x6b3a28, 0.72);
    scene.add(hemiLight);

    const sunOffset = new THREE.Vector3(42, 38, 28);
    const sunLight = new THREE.DirectionalLight(0xffdfba, 2.35);
    sunLight.position.copy(sunOffset);
    sunLight.castShadow = !isSoftwareGl;
    sunLight.shadow.mapSize.set(1024, 1024);
    sunLight.shadow.camera.near = 2;
    sunLight.shadow.camera.far = 160;
    const shadowBound = 48;
    sunLight.shadow.camera.left = -shadowBound;
    sunLight.shadow.camera.right = shadowBound;
    sunLight.shadow.camera.top = shadowBound;
    sunLight.shadow.camera.bottom = -shadowBound;
    sunLight.shadow.bias = -0.0005;
    sunLight.shadow.normalBias = 0.02;
    scene.add(sunLight);
    scene.add(sunLight.target);

    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.58);
    rimLight.position.set(-38, 18, -32);
    scene.add(rimLight);

    // 5. Procedural Sky Dome (large radius so zooming all the way out never clips sky)
    const skyGeo = new THREE.SphereGeometry(340, 32, 18);
    const skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        topColor: { value: new THREE.Color('#0e1320') },
        horizonColor: { value: new THREE.Color('#3a261f') },
      },
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 topColor;
        uniform vec3 horizonColor;
        varying vec3 vWorldPos;
        void main() {
          float h = clamp(normalize(vWorldPos).y, 0.0, 1.0);
          vec3 col = mix(horizonColor, topColor, pow(h, 0.55));
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    const skyDome = new THREE.Mesh(skyGeo, skyMat);
    scene.add(skyDome);

    // 5B. Procedural Starfield Dome (fades in during Night Ops)
    const starCount = 650;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const theta = (i * 2.399963) % (Math.PI * 2);
      const u = 0.08 + ((i * 0.6180339) % 0.92);
      const r = 195;
      const sinPhi = Math.sqrt(Math.max(0, 1 - u * u));
      starPos[i * 3] = r * sinPhi * Math.cos(theta);
      starPos[i * 3 + 1] = r * u;
      starPos[i * 3 + 2] = r * sinPhi * Math.sin(theta);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0xe2e8f0,
      size: 0.9,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    const starField = new THREE.Points(starGeo, starMat);
    scene.add(starField);

    // 5C. Atmospheric Drifting Planetary Dust Motes (intensifies in Dust Storm)
    const dustCount = 420;
    const dustPos = new Float32Array(dustCount * 3);
    for (let i = 0; i < dustCount; i++) {
      dustPos[i * 3] = ((i * 73.13) % 90) - 45;
      dustPos[i * 3 + 1] = 0.3 + ((i * 19.7) % 10);
      dustPos[i * 3 + 2] = ((i * 41.9) % 90) - 45;
    }
    const dustGeo = new THREE.BufferGeometry();
    dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
    const dustMat = new THREE.PointsMaterial({
      color: 0xd99b6c,
      size: 0.22,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    const dustField = new THREE.Points(dustGeo, dustMat);
    scene.add(dustField);

    // 5D. User-Placed Interactive Hurdles & Looming Threats Group
    const customHurdlesGroup = new THREE.Group();
    scene.add(customHurdlesGroup);
    let customHurdles: CustomHurdleActor[] = [];
    let hurdleIdCounter = 1;

    // 6. Rover + Perception Rig + Dynamic Scenario State
    let activeScenario = SCENARIOS[propsRef.current.scenarioId];
    let textures = createProceduralTextures(
      renderer.capabilities.getMaxAnisotropy(),
      activeScenario.terrainTint,
    );
    const roverRig = buildRoverRig(textures);
    scene.add(roverRig.root);

    const perceptionRig = createPerceptionRig();
    scene.add(perceptionRig.group);

    let envBuild = buildEnvironment(activeScenario, textures);
    scene.add(envBuild.group);

    // Mutable simulation physics & navigation state
    const simState = {
      x: activeScenario.startPosition.x,
      y: groundHeightAt(activeScenario.startPosition.x, activeScenario.startPosition.z, activeScenario),
      z: activeScenario.startPosition.z,
      headingRad: activeScenario.startHeadingRad,
      speedMps: 0,
      steeringRad: 0,
      simTimeSec: 0,
      distanceTraveledM: 0,
      batteryPct: 98.4,
      waypointIdx: 0,
      completedWaypoints: new Set<string>(),
      customTarget: null as Vec2 | null,
      pathPoints: [] as Vec2[],
      lastReplanTime: -10,
      lastTrailTime: 0,
      lastTelemetryEmit: 0,
      selectedAction: 'forward' as CandidateActionName,
      navState: 'autonomous_cruise' as TelemetryFrame['navState'],
      // Real NeuroAI inference state (FAFB-v783 P7.10 & Phase E.3)
      featHistory24: [] as number[][],
      lastNeuroInferMs: 0,
      neuroInFlight: false,
      latestNeuroResp: null as NeuroInferResponse | null,
      prevHeadingRad: activeScenario.startHeadingRad,
      prevPitchRad: 0,
      // Real PyBullet recorded replay state
      replayIdxFloat: 0,
      lastReplayId: null as string | null,
      lastReplayEmitIdx: -1,
      // Smooth zoom state across all camera modes (0.35 = close-up, 1.0 = default, 4.0 = wide arena)
      cameraZoomTarget: 1.0,
      cameraZoomCurrent: 1.0,
      lastZoomLabel: '1.0×',
      keys: {
        forward: false,
        backward: false,
        left: false,
        right: false,
      },
    };

    const clearAllCustomHurdles = () => {
      for (const h of customHurdles) {
        customHurdlesGroup.remove(h.mesh);
        h.dispose();
      }
      customHurdles = [];
      propsRef.current.onCustomHurdleCountChange?.(0);
    };

    const addCustomHurdleAt = (
      tool: 'drop_boulder' | 'drop_barrier' | 'spawn_looming',
      x: number,
      z: number,
    ) => {
      const rDist = Math.hypot(x, z);
      const maxR = activeScenario.arenaRadius * 0.82;
      const clampedX = rDist > maxR ? (x / rDist) * maxR : x;
      const clampedZ = rDist > maxR ? (z / rDist) * maxR : z;

      // Cap at 14 active custom hurdles to keep performance buttery smooth
      if (customHurdles.length >= 14) {
        const oldest = customHurdles.shift();
        if (oldest) {
          customHurdlesGroup.remove(oldest.mesh);
          oldest.dispose();
        }
      }

      const actor = createCustomHurdleActor({
        id: `user-hurdle-${hurdleIdCounter++}`,
        tool,
        x: clampedX,
        z: clampedZ,
        roverX: simState.x,
        roverZ: simState.z,
        roverHeadingRad: simState.headingRad,
        scenario: activeScenario,
      });
      customHurdles.push(actor);
      customHurdlesGroup.add(actor.mesh);
      propsRef.current.onCustomHurdleCountChange?.(customHurdles.length);

      // Force immediate A* replanning around the newly placed hurdle
      simState.lastReplanTime = -10;
    };

    const spawnHurdleAheadOfRover = (
      tool: 'drop_boulder' | 'drop_barrier' | 'spawn_looming',
    ) => {
      const leadDist = tool === 'spawn_looming' ? 11.5 : 7.2;
      const targetX = simState.x + Math.sin(simState.headingRad) * leadDist;
      const targetZ = simState.z + Math.cos(simState.headingRad) * leadDist;
      addCustomHurdleAt(tool, targetX, targetZ);
    };

    const getActiveObstacles = (): ActiveObstacle[] => {
      const moverMap = new Map(envBuild.movingHazards.map((m) => [m.def.id, m]));
      const base = activeScenario.obstacles.map((o) => {
        const m = moverMap.get(o.id);
        return {
          id: o.id,
          label: o.label,
          kind: o.kind,
          x: m ? m.x : o.x,
          z: m ? m.z : o.z,
          vx: m ? m.vx : 0,
          vz: m ? m.vz : 0,
          radius: o.radius,
          height: o.height,
        };
      });
      for (const h of customHurdles) {
        base.push({
          id: h.id,
          label: h.label,
          kind: h.kind,
          x: h.x,
          z: h.z,
          vx: h.vx,
          vz: h.vz,
          radius: h.radius,
          height: h.height,
        });
      }
      return base;
    };

    const applyEnvironmentCondition = (cond: EnvironmentCondition) => {
      const sunDist = 68;
      if (cond === 'night') {
        scene.background = new THREE.Color('#040710');
        scene.fog = new THREE.FogExp2('#050914', 0.015);
        skyMat.uniforms.topColor.value.set('#02040a');
        skyMat.uniforms.horizonColor.value.set('#0c172b');
        sunLight.color.setHex(0x6c8cc7);
        sunLight.intensity = 0.34;
        sunOffset.set(-28, 34, -36);
        sunLight.position.set(simState.x + sunOffset.x, simState.y + sunOffset.y, simState.z + sunOffset.z);
        hemiLight.color.setHex(0x1e3a5f);
        hemiLight.groundColor.setHex(0x0b101a);
        hemiLight.intensity = 0.24;
        rimLight.color.setHex(0x38bdf8);
        rimLight.intensity = 0.28;
        scene.environmentIntensity = 0.16;
        renderer.toneMappingExposure = 0.92;
        starMat.opacity = 0.88;
        dustMat.color.setHex(0xd99b6c);
        dustMat.opacity = 0.1;
        dustMat.size = 0.18;
      } else if (cond === 'glare') {
        // Low blinding horizon sun directly testing looming + whisker circuits
        scene.background = new THREE.Color('#6b4128');
        scene.fog = new THREE.FogExp2('#8c5736', 0.012);
        skyMat.uniforms.topColor.value.set('#2a2335');
        skyMat.uniforms.horizonColor.value.set('#e89954');
        sunLight.color.setHex(0xffd291);
        sunLight.intensity = 3.8;
        const az = simState.headingRad;
        sunOffset.set(Math.sin(az) * sunDist, 9.5, Math.cos(az) * sunDist);
        sunLight.position.set(simState.x + sunOffset.x, simState.y + sunOffset.y, simState.z + sunOffset.z);
        hemiLight.color.setHex(0xffc994);
        hemiLight.groundColor.setHex(0x7c4427);
        hemiLight.intensity = 0.95;
        rimLight.color.setHex(0xfde68a);
        rimLight.intensity = 0.85;
        scene.environmentIntensity = 0.72;
        renderer.toneMappingExposure = 1.24;
        starMat.opacity = 0;
        dustMat.color.setHex(0xd99b6c);
        dustMat.opacity = 0.32;
        dustMat.size = 0.26;
      } else if (cond === 'dust') {
        // Dense rust-ochre planetary dust storm degrading optical visibility
        scene.background = new THREE.Color('#472c21');
        scene.fog = new THREE.FogExp2('#523224', 0.032);
        skyMat.uniforms.topColor.value.set('#38231b');
        skyMat.uniforms.horizonColor.value.set('#7a4b34');
        sunLight.color.setHex(0xdca072);
        sunLight.intensity = 1.25;
        sunOffset.set(34, 24, 28);
        sunLight.position.set(simState.x + sunOffset.x, simState.y + sunOffset.y, simState.z + sunOffset.z);
        hemiLight.color.setHex(0x9a6549);
        hemiLight.groundColor.setHex(0x4a2a1d);
        hemiLight.intensity = 0.62;
        rimLight.color.setHex(0xd97706);
        rimLight.intensity = 0.35;
        scene.environmentIntensity = 0.32;
        renderer.toneMappingExposure = 0.98;
        starMat.opacity = 0;
        dustMat.color.setHex(0xd99b6c);
        dustMat.opacity = 0.78;
        dustMat.size = 0.42;
      } else {
        // Clear Planetary Daylight
        scene.background = new THREE.Color(activeScenario.fogColor);
        scene.fog = new THREE.FogExp2(activeScenario.fogColor, 0.0085);
        skyMat.uniforms.topColor.value.set(activeScenario.skyTopColor);
        skyMat.uniforms.horizonColor.value.set(activeScenario.skyHorizonColor);
        const elev = THREE.MathUtils.degToRad(activeScenario.sunElevationDeg);
        const azim = THREE.MathUtils.degToRad(activeScenario.sunAzimuthDeg);
        sunLight.color.setHex(0xffdfba);
        sunLight.intensity = 2.35;
        sunOffset.set(
          Math.cos(elev) * Math.sin(azim) * sunDist,
          Math.sin(elev) * sunDist,
          Math.cos(elev) * Math.cos(azim) * sunDist,
        );
        sunLight.position.set(simState.x + sunOffset.x, simState.y + sunOffset.y, simState.z + sunOffset.z);
        hemiLight.color.setHex(0x88b4dc);
        hemiLight.groundColor.setHex(0x6b3a28);
        hemiLight.intensity = 0.72;
        rimLight.color.setHex(0x7dd3fc);
        rimLight.intensity = 0.58;
        scene.environmentIntensity = 0.55;
        renderer.toneMappingExposure = 1.08;
        starMat.opacity = 0;
        dustMat.color.setHex(0xd99b6c);
        dustMat.opacity = 0.2;
        dustMat.size = 0.2;
      }
    };

    const applyScenarioEnvironment = (sid: ScenarioId) => {
      // Remove previous environment & user hurdles cleanly
      clearAllCustomHurdles();
      scene.remove(envBuild.group);
      envBuild.dispose();
      textures.dispose();

      activeScenario = SCENARIOS[sid];
      textures = createProceduralTextures(
        renderer.capabilities.getMaxAnisotropy(),
        activeScenario.terrainTint,
      );
      envBuild = buildEnvironment(activeScenario, textures);
      scene.add(envBuild.group);

      // Reset rover physics state
      simState.x = activeScenario.startPosition.x;
      simState.z = activeScenario.startPosition.z;
      simState.y = groundHeightAt(simState.x, simState.z, activeScenario);
      simState.headingRad = activeScenario.startHeadingRad;
      simState.speedMps = 0;
      simState.steeringRad = 0;
      simState.simTimeSec = 0;
      simState.distanceTraveledM = 0;
      simState.batteryPct = 98.4;
      simState.waypointIdx = 0;
      simState.completedWaypoints.clear();
      simState.customTarget = null;
      simState.lastReplanTime = -10;
      simState.lastTrailTime = 0;
      simState.navState = 'autonomous_cruise';
      simState.featHistory24 = [];
      simState.latestNeuroResp = null;
      simState.prevHeadingRad = activeScenario.startHeadingRad;
      simState.prevPitchRad = 0;
      simState.replayIdxFloat = 0;
      simState.lastReplayEmitIdx = -1;
      perceptionRig.clearTrail();

      // Apply current lighting condition (Daylight / Night / Glare / Dust)
      applyEnvironmentCondition(propsRef.current.environmentCondition);

      // Compute initial A* path immediately
      const firstWp = activeScenario.waypoints[0];
      if (firstWp) {
        simState.pathPoints = computeAStarPath(
          { x: simState.x, z: simState.z },
          { x: firstWp.x, z: firstWp.z },
          getActiveObstacles(),
          activeScenario,
        );
      }

      // Place camera cleanly behind/quartering rover on new scenario load
      simState.cameraZoomTarget = 1.0;
      simState.cameraZoomCurrent = 1.0;
      const backX = simState.x - Math.sin(simState.headingRad) * 14 + Math.cos(simState.headingRad) * 8;
      const backZ = simState.z - Math.cos(simState.headingRad) * 14 - Math.sin(simState.headingRad) * 8;
      camera.position.set(backX, simState.y + 9.5, backZ);
      controls.target.set(simState.x, simState.y + 1.2, simState.z);
      controls.update();

      propsRef.current.onCustomWaypointSet?.(null);
    };

    // Unified zoom controller across all camera modes (Chase, Orbit, Aerial/Top, Mast)
    const applyCameraZoomStep = (factor: number) => {
      if (propsRef.current.cameraMode === 'orbit') {
        _orbitOffset.subVectors(camera.position, controls.target);
        const curDist = _orbitOffset.length();
        if (curDist > 0.05) {
          const nextDist = THREE.MathUtils.clamp(
            curDist * factor,
            controls.minDistance,
            controls.maxDistance,
          );
          _orbitOffset.multiplyScalar(nextDist / curDist);
          camera.position.copy(controls.target).add(_orbitOffset);
          controls.update();
        }
      } else {
        simState.cameraZoomTarget = THREE.MathUtils.clamp(
          simState.cameraZoomTarget * factor,
          0.35,
          4.0,
        );
      }
    };

    const resetCameraZoom = () => {
      simState.cameraZoomTarget = 1.0;
      if (propsRef.current.cameraMode === 'orbit') {
        _orbitOffset.subVectors(camera.position, controls.target);
        const curDist = _orbitOffset.length();
        if (curDist > 0.05) {
          _orbitOffset.multiplyScalar(17.5 / curDist);
          camera.position.copy(controls.target).add(_orbitOffset);
          controls.update();
        }
      }
    };

    // Initialize first scenario atmosphere & path
    applyScenarioEnvironment(activeScenario.id);
    rebuildTriggerRef.current = applyScenarioEnvironment;
    envConditionTriggerRef.current = applyEnvironmentCondition;
    spawnAheadTriggerRef.current = spawnHurdleAheadOfRover;
    clearHurdlesTriggerRef.current = clearAllCustomHurdles;
    zoomStepTriggerRef.current = applyCameraZoomStep;
    zoomResetTriggerRef.current = resetCameraZoom;

    // Pre-warm shaders once on hardware GPUs
    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    // 7. Keyboard teleoperation & zoom shortcuts (+ / - / 0)
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        document.activeElement?.tagName === 'INPUT' ||
        document.activeElement?.tagName === 'TEXTAREA' ||
        document.activeElement?.tagName === 'SELECT'
      ) {
        return;
      }
      const k = e.key.toLowerCase();
      if (k === 'w' || k === 'arrowup') simState.keys.forward = true;
      if (k === 's' || k === 'arrowdown') simState.keys.backward = true;
      if (k === 'a' || k === 'arrowleft') simState.keys.left = true;
      if (k === 'd' || k === 'arrowright') simState.keys.right = true;
      if (e.key === '+' || e.key === '=') {
        e.preventDefault();
        applyCameraZoomStep(0.82);
      } else if (e.key === '-' || e.key === '_') {
        e.preventDefault();
        applyCameraZoomStep(1.22);
      } else if (e.key === '0') {
        resetCameraZoom();
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      if (k === 'w' || k === 'arrowup') simState.keys.forward = false;
      if (k === 's' || k === 'arrowdown') simState.keys.backward = false;
      if (k === 'a' || k === 'arrowleft') simState.keys.left = false;
      if (k === 'd' || k === 'arrowright') simState.keys.right = false;
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);

    // 7B. Mouse-wheel & two-finger pinch zoom for Chase, Aerial/Top, and Mast camera modes
    const onWheel = (e: WheelEvent) => {
      if (propsRef.current.cameraMode === 'orbit') return; // OrbitControls handles smooth wheel zoom natively
      e.preventDefault();
      const clampedDelta = THREE.MathUtils.clamp(e.deltaY, -220, 220);
      const factor = Math.exp(clampedDelta * 0.00145);
      simState.cameraZoomTarget = THREE.MathUtils.clamp(
        simState.cameraZoomTarget * factor,
        0.35,
        4.0,
      );
    };
    let lastPinchDist = 0;
    const onTouchStart = (e: TouchEvent) => {
      if (propsRef.current.cameraMode === 'orbit') return;
      if (e.touches.length === 2) {
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        const dy = e.touches[0].clientY - e.touches[1].clientY;
        lastPinchDist = Math.hypot(dx, dy);
      }
    };
    const onTouchMove = (e: TouchEvent) => {
      if (propsRef.current.cameraMode === 'orbit') return;
      if (e.touches.length === 2 && lastPinchDist > 5) {
        e.preventDefault();
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        const dy = e.touches[0].clientY - e.touches[1].clientY;
        const dist = Math.hypot(dx, dy);
        if (dist > 5) {
          const factor = lastPinchDist / dist;
          simState.cameraZoomTarget = THREE.MathUtils.clamp(
            simState.cameraZoomTarget * factor,
            0.35,
            4.0,
          );
          lastPinchDist = dist;
        }
      }
    };
    renderer.domElement.addEventListener('wheel', onWheel, { passive: false });
    renderer.domElement.addEventListener('touchstart', onTouchStart, { passive: true });
    renderer.domElement.addEventListener('touchmove', onTouchMove, { passive: false });

    // 8. Click-to-Navigate Terrain Raycasting (distinguish clean clicks from Orbit drags)
    let pointerDownX = 0;
    let pointerDownY = 0;
    const onPointerDown = (e: PointerEvent) => {
      pointerDownX = e.clientX;
      pointerDownY = e.clientY;
    };
    const onPointerUp = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const moveDist = Math.hypot(e.clientX - pointerDownX, e.clientY - pointerDownY);
      if (moveDist > 6) return; // Was an orbit drag

      const rect = renderer.domElement.getBoundingClientRect();
      _pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      _pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      _raycaster.setFromCamera(_pointerNdc, camera);
      const hits = _raycaster.intersectObject(envBuild.terrainMesh, false);
      if (hits.length > 0) {
        const pt = hits[0].point;
        if (Math.hypot(pt.x, pt.z) < activeScenario.arenaRadius * 0.85) {
          const tool = propsRef.current.interactionTool;
          if (tool === 'drop_boulder' || tool === 'drop_barrier' || tool === 'spawn_looming') {
            addCustomHurdleAt(tool, pt.x, pt.z);
          } else {
            const target = { x: Number(pt.x.toFixed(1)), z: Number(pt.z.toFixed(1)) };
            simState.customTarget = target;
            simState.pathPoints = computeAStarPath(
              { x: simState.x, z: simState.z },
              target,
              getActiveObstacles(),
              activeScenario,
            );
            simState.lastReplanTime = simState.simTimeSec;
            propsRef.current.onCustomWaypointSet?.(target);
            propsRef.current.onBackendPlannerSync?.({
              scenarioId: activeScenario.id,
              roverX: simState.x,
              roverZ: simState.z,
              headingRad: simState.headingRad,
              targetX: target.x,
              targetZ: target.z,
            });
          }
        }
      }
    };
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    // 9. Resize handling (rAF-debounced & change-checked to avoid WebGL backbuffer thrashing)
    let lastW = width;
    let lastH = height;
    let resizeRaf = 0;
    const onResize = () => {
      cancelAnimationFrame(resizeRaf);
      resizeRaf = requestAnimationFrame(() => {
        if (disposed || glLost) return;
        const w = Math.max(100, Math.floor(mountEl.clientWidth || window.innerWidth));
        const h = Math.max(100, Math.floor(mountEl.clientHeight || window.innerHeight));
        if (w === lastW && h === lastH) return;
        lastW = w;
        lastH = h;
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      });
    };
    window.addEventListener('resize', onResize);
    const resizeObserver = new ResizeObserver(() => onResize());
    resizeObserver.observe(mountEl);

    // 10. Continuous Physics, Autonomy, Perception & Render Loop (Software-WebGL Paced!)
    let disposed = false;
    let frameId = 0;
    let lastTimestamp = performance.now();

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext | null;
      if (!gl || gl.isContextLost() || typeof gl.fenceSync !== 'function') {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed || gl.isContextLost()) {
          if (sync && !gl.isContextLost()) gl.deleteSync(sync);
          return;
        }
        const state = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    function tick() {
      if (disposed) return;

      const now = performance.now();
      const realDt = Math.min(0.06, Math.max(0.001, (now - lastTimestamp) / 1000));
      lastTimestamp = now;

      const {
        driveMode: curDriveMode,
        cameraMode: curCamMode,
        environmentCondition: curEnvCond,
        running: isRunning,
        simSpeed: curSimSpeed,
        overlays: curOverlays,
        activeNeuroModel: curNeuroModel,
        activeReplay: curReplay,
      } = propsRef.current;

      const dt = isRunning ? realDt * curSimSpeed : 0;
      simState.simTimeSec += dt;

      // Update animated world (moving hazards, dishes, beacons, custom looming drones, blowing dust)
      if (dt > 0) {
        envBuild.update(dt, simState.simTimeSec);

        // Animate user-spawned dynamic looming drones
        for (let i = 0; i < customHurdles.length; i++) {
          const h = customHurdles[i];
          if (h.rotor) {
            h.rotor.rotation.y += dt * 16;
          }
          if (h.patrolStart && h.patrolEnd && h.patrolSpeed) {
            const target = h.patrolForward ? h.patrolEnd : h.patrolStart;
            const dx = target.x - h.x;
            const dz = target.z - h.z;
            const dist = Math.hypot(dx, dz);
            if (dist < 0.45) {
              h.patrolForward = !h.patrolForward;
            } else {
              const ux = dx / dist;
              const uz = dz / dist;
              h.vx = ux * h.patrolSpeed;
              h.vz = uz * h.patrolSpeed;
              h.x += h.vx * dt;
              h.z += h.vz * dt;
              const hy = groundHeightAt(h.x, h.z, activeScenario);
              h.mesh.position.set(h.x, hy + Math.sin(simState.simTimeSec * 4 + i) * 0.12, h.z);
            }
          }
        }

        // Animate blowing atmospheric dust motes around the rover
        const windSpeed = curEnvCond === 'dust' ? 14.5 : curEnvCond === 'glare' ? 4.5 : 2.2;
        const posArr = (dustGeo.attributes.position as THREE.BufferAttribute).array as Float32Array;
        for (let i = 0; i < dustCount; i++) {
          let px = posArr[i * 3] + windSpeed * dt;
          let pz = posArr[i * 3 + 2] + windSpeed * 0.35 * dt;
          if (px > simState.x + 42) px -= 84;
          if (px < simState.x - 42) px += 84;
          if (pz > simState.z + 42) pz -= 84;
          if (pz < simState.z - 42) pz += 84;
          posArr[i * 3] = px;
          posArr[i * 3 + 2] = pz;
        }
        (dustGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      }

      const activeObstacles = getActiveObstacles();

      // Determine current goal waypoint (custom click target or sequential mission beacon)
      let goalPoint: Vec2 | null = simState.customTarget;
      let activeWaypointLabel = simState.customTarget
        ? `Custom Target (${simState.customTarget.x.toFixed(0)}, ${simState.customTarget.z.toFixed(0)})`
        : 'Mission Complete';

      if (!goalPoint && activeScenario.waypoints.length > 0) {
        const wp = activeScenario.waypoints[simState.waypointIdx % activeScenario.waypoints.length];
        goalPoint = { x: wp.x, z: wp.z };
        activeWaypointLabel = wp.label;
      }

      const vxPrev = Math.sin(simState.headingRad) * simState.speedMps;
      const vzPrev = Math.cos(simState.headingRad) * simState.speedMps;
      let candidates: ReturnType<typeof evaluateFootprintCandidates>['candidates'] = [];
      let minClearanceM = 4.0;

      // === MODE A: REAL PYBULLET RECORDED REPLAY TRACE ===
      if (curReplay && curReplay.trace.length > 0) {
        if (simState.lastReplayId !== curReplay.id) {
          simState.lastReplayId = curReplay.id;
          simState.replayIdxFloat = 0;
          simState.lastReplayEmitIdx = -1;
          simState.distanceTraveledM = 0;
          perceptionRig.clearTrail();
          // Pre-build 3D trajectory path from recorded PyBullet [x_m, y_m, yaw_rad] poses
          const originX = activeScenario.startPosition.x;
          const originZ = activeScenario.startPosition.z;
          const scale = 14.0;
          simState.pathPoints = curReplay.trace.map((f) => ({
            x: originX + f.pose[0] * scale,
            z: originZ - f.pose[1] * scale,
          }));
        }

        if (dt > 0) {
          simState.replayIdxFloat += dt * 7.5;
          if (simState.replayIdxFloat >= curReplay.trace.length) {
            simState.replayIdxFloat = 0;
            perceptionRig.clearTrail();
          }
        }

        const idx = Math.min(curReplay.trace.length - 1, Math.floor(simState.replayIdxFloat));
        const nextIdx = Math.min(curReplay.trace.length - 1, idx + 1);
        const frac = simState.replayIdxFloat - Math.floor(simState.replayIdxFloat);
        const f0 = curReplay.trace[idx];
        const f1 = curReplay.trace[nextIdx];

        const originX = activeScenario.startPosition.x;
        const originZ = activeScenario.startPosition.z;
        const scale = 14.0;

        const targetX = originX + THREE.MathUtils.lerp(f0.pose[0], f1.pose[0], frac) * scale;
        const targetZ = originZ - THREE.MathUtils.lerp(f0.pose[1], f1.pose[1], frac) * scale;

        // Smooth angular interpolation of PyBullet yaw into Three.js headingRad
        let dyaw = f1.pose[2] - f0.pose[2];
        while (dyaw > Math.PI) dyaw -= Math.PI * 2;
        while (dyaw < -Math.PI) dyaw += Math.PI * 2;
        const pyYaw = f0.pose[2] + dyaw * frac;
        const nextHeading = Math.PI / 2 - pyYaw;

        const stepDist = Math.hypot(targetX - simState.x, targetZ - simState.z);
        simState.speedMps = dt > 0 ? Math.min(5.0, stepDist / Math.max(0.01, dt)) : 0;
        simState.steeringRad = THREE.MathUtils.clamp(-dyaw * 1.4, -0.5, 0.5);
        simState.x = targetX;
        simState.z = targetZ;
        simState.y = groundHeightAt(simState.x, simState.z, activeScenario);
        simState.headingRad = nextHeading;
        simState.distanceTraveledM += stepDist;

        const mappedAction: CandidateActionName =
          f0.action === 'left' || f0.action === 'arc_left'
            ? 'arc_left'
            : f0.action === 'right' || f0.action === 'arc_right'
              ? 'arc_right'
              : f0.action === 'brake' || f0.action === 'reverse'
                ? 'reverse'
                : 'forward';
        simState.selectedAction = mappedAction;
        simState.navState =
          f0.plan === 'AVOID' || f0.action === 'brake'
            ? 'evading_looming_threat'
            : f0.plan === 'PROBE'
              ? 'chicane_precision'
              : isRunning
                ? 'autonomous_cruise'
                : 'paused';
        activeWaypointLabel = `PyBullet ${curReplay.summary.family} · ${f0.plan}`;

        if (simState.simTimeSec - simState.lastTrailTime > 0.22 && stepDist > 0.02) {
          perceptionRig.appendTrailPoint(simState.x, simState.y, simState.z);
          simState.lastTrailTime = simState.simTimeSec;
        }

        const evalRes = evaluateFootprintCandidates(
          simState.x,
          simState.z,
          simState.headingRad,
          simState.x + Math.sin(simState.headingRad) * 4,
          simState.z + Math.cos(simState.headingRad) * 4,
          activeObstacles,
          activeScenario,
        );
        candidates = evalRes.candidates;
        minClearanceM = computeMinClearance(
          simState.x,
          simState.z,
          activeObstacles,
          activeScenario.arenaRadius,
        ).clearance;

        if (idx !== simState.lastReplayEmitIdx) {
          simState.lastReplayEmitIdx = idx;
          propsRef.current.onReplayFrameUpdate?.({
            index: idx,
            total: curReplay.trace.length,
            frame: f0,
          });
        }
      } else {
        // Exit replay mode cleanly if previously active
        if (simState.lastReplayId !== null) {
          simState.lastReplayId = null;
          simState.lastReplayEmitIdx = -1;
          simState.lastReplanTime = -10;
          perceptionRig.clearTrail();
        }

        // === MODE B: LIVE CLOSED-LOOP AUTONOMOUS (DRIVEN BY REAL TRAINED WEIGHTS) / MANUAL ===
        // Check waypoint arrival
        if (goalPoint && dt > 0) {
          const distToGoal = Math.hypot(goalPoint.x - simState.x, goalPoint.z - simState.z);
          if (distToGoal < 2.35) {
            if (simState.customTarget) {
              simState.customTarget = null;
              propsRef.current.onCustomWaypointSet?.(null);
              simState.lastReplanTime = -10;
            } else {
              const reachedWp = activeScenario.waypoints[simState.waypointIdx % activeScenario.waypoints.length];
              simState.completedWaypoints.add(reachedWp.id);
              const actor = envBuild.waypointActors.find((a) => a.def.id === reachedWp.id);
              if (actor) actor.completed = true;

              simState.waypointIdx = (simState.waypointIdx + 1) % activeScenario.waypoints.length;
              if (simState.completedWaypoints.size >= activeScenario.waypoints.length) {
                simState.completedWaypoints.clear();
                envBuild.waypointActors.forEach((a) => {
                  a.completed = false;
                });
              }
              simState.lastReplanTime = -10;
            }
          }
        }

        // Periodic A* replanning
        if (goalPoint && simState.simTimeSec - simState.lastReplanTime > 1.4) {
          simState.pathPoints = computeAStarPath(
            { x: simState.x, z: simState.z },
            goalPoint,
            activeObstacles,
            activeScenario,
          );
          simState.lastReplanTime = simState.simTimeSec;
        }

        // Select lookahead target along A* spline (~4.2m ahead)
        let lookaheadTarget: Vec2 = goalPoint ?? { x: simState.x, z: simState.z + 4 };
        if (simState.pathPoints.length > 1) {
          for (let i = 1; i < simState.pathPoints.length; i++) {
            const p = simState.pathPoints[i];
            if (Math.hypot(p.x - simState.x, p.z - simState.z) > 4.2 || i === simState.pathPoints.length - 1) {
              lookaheadTarget = p;
              break;
            }
          }
        }

        // Run Swept-Footprint Turn Checker on all 6 candidate maneuvers
        const evalRes = evaluateFootprintCandidates(
          simState.x,
          simState.z,
          simState.headingRad,
          lookaheadTarget.x,
          lookaheadTarget.z,
          activeObstacles,
          activeScenario,
        );
        candidates = evalRes.candidates;
        const bestAction = evalRes.bestAction;
        simState.selectedAction = bestAction;

        minClearanceM = computeMinClearance(
          simState.x,
          simState.z,
          activeObstacles,
          activeScenario.arenaRadius,
        ).clearance;

        if (dt > 0) {
          let targetSpeed = 0;
          let targetYawRate = 0;
          let targetSteer = 0;

          if (curDriveMode === 'manual') {
            simState.navState = 'manual_override';
            const throttle = (simState.keys.forward ? 1 : 0) - (simState.keys.backward ? 1 : 0);
            const steerInput = (simState.keys.left ? 1 : 0) - (simState.keys.right ? 1 : 0);
            targetSpeed = throttle * 4.4;
            targetSteer = steerInput * 0.52;
            targetYawRate = steerInput * (Math.abs(simState.speedMps) > 0.25 ? 1.15 : 0.85) * (throttle < 0 ? -1 : 1);
          } else {
            // Autonomous Closed-Loop Controller fusing real trained NeuroAI policy + Swept-Footprint Guard
            const desiredAngle = Math.atan2(lookaheadTarget.x - simState.x, lookaheadTarget.z - simState.z);
            let angleErr = desiredAngle - simState.headingRad;
            while (angleErr > Math.PI) angleErr -= Math.PI * 2;
            while (angleErr < -Math.PI) angleErr += Math.PI * 2;

            const fwdDiag = candidates.find((c) => c.action === 'forward');
            const tightCorridor = minClearanceM < 1.55 || (fwdDiag && !fwdDiag.sweptFree);

            // Real neural policy output from POST /api/neuroai/infer (.npz weights)
            const neuro = simState.latestNeuroResp;
            const neuroAction = neuro?.recommendedAction ?? null;
            const neuroFwd = neuro?.actions.find((a) => a.action === 'forward');
            const neuralHighRisk = Boolean(
              neuroFwd && (neuroFwd.vetoed || neuroFwd.pRisk >= 0.42),
            );

            // Sync autonomous maneuver directly with the active trained .npz model's recommendation
            let effectiveAction: CandidateActionName = bestAction;
            if (neuro && bestAction !== 'reverse') {
              if (neuroAction === 'brake' || neuralHighRisk) {
                const leftSafe = candidates.find((c) => (c.action === 'arc_left' || c.action === 'pivot_left') && c.sweptFree);
                const rightSafe = candidates.find((c) => (c.action === 'arc_right' || c.action === 'pivot_right') && c.sweptFree);
                const neuroLeft = neuro.actions.find((a) => a.action === 'left' || a.action === 'arc_left' || a.action === 'pivot_left');
                const neuroRight = neuro.actions.find((a) => a.action === 'right' || a.action === 'arc_right' || a.action === 'pivot_right');
                if (leftSafe && rightSafe) {
                  const leftUtil = neuroLeft?.utility ?? leftSafe.score;
                  const rightUtil = neuroRight?.utility ?? rightSafe.score;
                  effectiveAction = leftUtil >= rightUtil ? leftSafe.action : rightSafe.action;
                } else if (leftSafe) {
                  effectiveAction = leftSafe.action;
                } else if (rightSafe) {
                  effectiveAction = rightSafe.action;
                } else {
                  effectiveAction = 'reverse';
                }
              } else if (neuroAction === 'left' || neuroAction === 'arc_left') {
                const cand = candidates.find((c) => c.action === 'arc_left' && c.sweptFree);
                if (cand) effectiveAction = 'arc_left';
              } else if (neuroAction === 'pivot_left') {
                const cand = candidates.find((c) => c.action === 'pivot_left' && c.sweptFree);
                if (cand) effectiveAction = 'pivot_left';
              } else if (neuroAction === 'right' || neuroAction === 'arc_right') {
                const cand = candidates.find((c) => c.action === 'arc_right' && c.sweptFree);
                if (cand) effectiveAction = 'arc_right';
              } else if (neuroAction === 'pivot_right') {
                const cand = candidates.find((c) => c.action === 'pivot_right' && c.sweptFree);
                if (cand) effectiveAction = 'pivot_right';
              } else if (neuroAction === 'reverse') {
                effectiveAction = 'reverse';
              } else if (neuroAction === 'forward' && fwdDiag?.sweptFree && Math.abs(angleErr) < 0.45) {
                effectiveAction = 'forward';
              }
            }
            simState.selectedAction = effectiveAction;

            if (effectiveAction === 'reverse') {
              targetSpeed = -1.65;
              targetYawRate = 0.72;
              targetSteer = 0.45;
              simState.navState = 'evading_looming_threat';
            } else if (effectiveAction === 'pivot_left') {
              targetSpeed = neuroAction === 'brake' ? 0.35 : 0.75;
              targetYawRate = 1.38;
              targetSteer = 0.54;
              simState.navState = tightCorridor || neuralHighRisk ? 'evading_looming_threat' : 'chicane_precision';
            } else if (effectiveAction === 'pivot_right') {
              targetSpeed = neuroAction === 'brake' ? 0.35 : 0.75;
              targetYawRate = -1.38;
              targetSteer = -0.54;
              simState.navState = tightCorridor || neuralHighRisk ? 'evading_looming_threat' : 'chicane_precision';
            } else if (effectiveAction === 'arc_left') {
              targetSpeed = neuroAction === 'brake' ? 0.85 : neuroAction === 'slow' || tightCorridor ? 1.85 : 3.0;
              targetYawRate = Math.max(0.55, Math.min(1.05, angleErr * 1.15 + 0.32));
              targetSteer = 0.42;
              simState.navState = neuralHighRisk
                ? 'evading_looming_threat'
                : tightCorridor || neuroAction === 'slow'
                  ? 'chicane_precision'
                  : 'autonomous_cruise';
            } else if (effectiveAction === 'arc_right') {
              targetSpeed = neuroAction === 'brake' ? 0.85 : neuroAction === 'slow' || tightCorridor ? 1.85 : 3.0;
              targetYawRate = Math.min(-0.55, Math.max(-1.05, angleErr * 1.15 - 0.32));
              targetSteer = -0.42;
              simState.navState = neuralHighRisk
                ? 'evading_looming_threat'
                : tightCorridor || neuroAction === 'slow'
                  ? 'chicane_precision'
                  : 'autonomous_cruise';
            } else {
              targetYawRate = THREE.MathUtils.clamp(angleErr * 1.45, -1.15, 1.15);
              targetSteer = THREE.MathUtils.clamp(angleErr * 0.65, -0.48, 0.48);
              const cornerSlowdown = 1 - Math.min(0.45, Math.abs(angleErr) * 0.35);
              const neuralSpeedCap =
                neuroAction === 'brake'
                  ? 0.4
                  : neuroAction === 'slow'
                    ? 1.65
                    : tightCorridor
                      ? 2.45
                      : 3.55;
              targetSpeed = neuralSpeedCap * cornerSlowdown;
              simState.navState =
                neuroAction === 'brake'
                  ? 'evading_looming_threat'
                  : neuroAction === 'slow' || tightCorridor
                    ? 'chicane_precision'
                    : 'autonomous_cruise';
            }
          }

          // Smooth physical inertia damping
          simState.speedMps = THREE.MathUtils.damp(simState.speedMps, targetSpeed, 5.2, dt);
          simState.steeringRad = THREE.MathUtils.damp(simState.steeringRad, targetSteer, 8.5, dt);
          simState.headingRad += targetYawRate * dt;

          if (simState.headingRad > Math.PI) simState.headingRad -= Math.PI * 2;
          if (simState.headingRad < -Math.PI) simState.headingRad += Math.PI * 2;

          const nextX = simState.x + Math.sin(simState.headingRad) * simState.speedMps * dt;
          const nextZ = simState.z + Math.cos(simState.headingRad) * simState.speedMps * dt;

          // Hard collision resolution against static solid obstacles & perimeter rim
          let resolvedX = nextX;
          let resolvedZ = nextZ;
          for (let i = 0; i < activeObstacles.length; i++) {
            const o = activeObstacles[i];
            if (o.kind === 'landing_pad') continue;
            const dx = resolvedX - o.x;
            const dz = resolvedZ - o.z;
            const dist = Math.hypot(dx, dz);
            const minAllowed = o.radius + ROVER_FOOTPRINT_RADIUS * 0.92;
            if (dist < minAllowed && dist > 0.001) {
              const push = (minAllowed - dist) / dist;
              resolvedX += dx * push;
              resolvedZ += dz * push;
              simState.speedMps *= 0.45;
            }
          }

          const rDist = Math.hypot(resolvedX, resolvedZ);
          const maxR = activeScenario.arenaRadius * 0.87;
          if (rDist > maxR) {
            resolvedX = (resolvedX / rDist) * maxR;
            resolvedZ = (resolvedZ / rDist) * maxR;
          }

          const stepMoved = Math.hypot(resolvedX - simState.x, resolvedZ - simState.z);
          simState.distanceTraveledM += stepMoved;
          simState.x = resolvedX;
          simState.z = resolvedZ;
          simState.y = groundHeightAt(simState.x, simState.z, activeScenario);
          simState.batteryPct = Math.max(12, simState.batteryPct - (0.012 + Math.abs(simState.speedMps) * 0.004) * dt);

          if (simState.simTimeSec - simState.lastTrailTime > 0.35 && stepMoved > 0.03) {
            perceptionRig.appendTrailPoint(simState.x, simState.y, simState.z);
            simState.lastTrailTime = simState.simTimeSec;
          }
        } else {
          simState.navState = 'paused';
        }
      }

      // Align rover orientation smoothly to terrain surface normal + heading
      const norm = groundNormalAt(simState.x, simState.z, activeScenario);
      _normalVec.set(norm.nx, norm.ny, norm.nz).normalize();
      _fwdVec.set(Math.sin(simState.headingRad), 0, Math.cos(simState.headingRad));
      _rightVec.crossVectors(_normalVec, _fwdVec).normalize();
      _fwdVec.crossVectors(_rightVec, _normalVec).normalize();
      _rotMat.makeBasis(_rightVec, _normalVec, _fwdVec);
      _targetQuat.setFromRotationMatrix(_rotMat);

      roverRig.root.position.set(simState.x, simState.y, simState.z);
      roverRig.root.quaternion.slerp(_targetQuat, dt > 0 ? Math.min(1, dt * 10) : 1);

      // Update shadow frustum to stay centered tightly around rover for crisp shadows
      sunLight.target.position.set(simState.x, simState.y, simState.z);
      sunLight.position.set(
        simState.x + sunOffset.x,
        simState.y + sunOffset.y,
        simState.z + sunOffset.z,
      );

      // Run 48-beam LiDAR, 3D Object Detection, LPLC2 threat fusion, and visual overlays
      const vpW = mountEl.clientWidth || window.innerWidth;
      const vpH = mountEl.clientHeight || window.innerHeight;
      const perception = perceptionRig.runPerception({
        roverX: simState.x,
        roverY: simState.y,
        roverZ: simState.z,
        roverVx: vxPrev,
        roverVz: vzPrev,
        headingRad: simState.headingRad,
        obstacles: activeObstacles,
        waypoints: activeScenario.waypoints,
        completedWaypoints: simState.completedWaypoints,
        scenario: activeScenario,
        camera,
        viewportWidth: vpW,
        viewportHeight: vpH,
        visibility: curOverlays,
        pathPoints: simState.pathPoints,
        candidates,
        selectedAction: simState.selectedAction,
        customTarget: simState.customTarget,
      });

      if (perception.peakLplc2Threat >= 0.52 && curDriveMode === 'autonomous' && !curReplay && dt > 0) {
        simState.navState = 'evading_looming_threat';
      }

      // Build 24-dim feat_v3 sensor history & run real backend trained .npz neural inference (~4 Hz)
      const currentPitchRad = Math.asin(THREE.MathUtils.clamp(_fwdVec.y, -1, 1));
      let dHeading = simState.headingRad - simState.prevHeadingRad;
      while (dHeading > Math.PI) dHeading -= Math.PI * 2;
      while (dHeading < -Math.PI) dHeading += Math.PI * 2;
      const yawRateRad = dt > 0.001 ? dHeading / dt : 0;
      const pitchRateRad = dt > 0.001 ? (currentPitchRad - simState.prevPitchRad) / dt : 0;
      simState.prevHeadingRad = simState.headingRad;
      simState.prevPitchRad = currentPitchRad;

      const feat24 = buildFeatV3({
        speedMps: simState.speedMps,
        yawRateRad,
        pitchRateRad,
        minClearanceM,
        lplc2Peak: perception.peakLplc2Threat,
        sunElevationDeg: curEnvCond === 'glare' ? 7 : curEnvCond === 'night' ? 2 : activeScenario.sunElevationDeg,
        environmentCondition: curEnvCond,
        detections: perception.detections,
        lidarSamples: perception.lidarSamples,
        dt: Math.max(0.016, dt || realDt),
        frameAgeSec: realDt,
      });
      simState.featHistory24.push(feat24);
      if (simState.featHistory24.length > 24) {
        simState.featHistory24.shift();
      }

      if (!curReplay && !simState.neuroInFlight && now - simState.lastNeuroInferMs > 180) {
        simState.lastNeuroInferMs = now;
        simState.neuroInFlight = true;

        const targetPt = goalPoint ?? { x: simState.x + Math.sin(simState.headingRad) * 6, z: simState.z + Math.cos(simState.headingRad) * 6 };
        let goalRel = Math.atan2(targetPt.x - simState.x, targetPt.z - simState.z) - simState.headingRad;
        while (goalRel > Math.PI) goalRel -= Math.PI * 2;
        while (goalRel < -Math.PI) goalRel += Math.PI * 2;
        const goalDist = Math.hypot(targetPt.x - simState.x, targetPt.z - simState.z);

        const e3Payload = buildPhaseE3Inputs({
          speedMps: simState.speedMps,
          yawRateRad,
          minClearanceM,
          lplc2Peak: perception.peakLplc2Threat,
          sunElevationDeg: curEnvCond === 'glare' ? 7 : curEnvCond === 'night' ? 2 : activeScenario.sunElevationDeg,
          environmentCondition: curEnvCond,
          goalBearingRelRad: goalRel,
          goalDistanceM: goalDist,
          detections: perception.detections,
          lidarSamples: perception.lidarSamples,
          candidates,
        });

        fetch('/api/neuroai/infer', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            modelId: curNeuroModel,
            featHistory24: simState.featHistory24.slice(-24),
            state73: e3Payload.state73,
            candidates11: e3Payload.candidates11,
          }),
        })
          .then((res) => (res.ok ? (res.json() as Promise<NeuroInferResponse>) : null))
          .then((resp) => {
            if (!disposed && resp) {
              simState.latestNeuroResp = resp;
              propsRef.current.onNeuroInference(resp);
            }
          })
          .catch(() => {
            // Non-fatal network hiccup
          })
          .finally(() => {
            simState.neuroInFlight = false;
          });
      }

      // Sync biological threat metric directly with the active trained neural model or PyBullet trace
      const syncedBioThreat = (() => {
        if (curReplay && curReplay.trace.length > 0) {
          const idx = Math.min(curReplay.trace.length - 1, Math.floor(simState.replayIdxFloat));
          const frame = curReplay.trace[idx];
          const peakBio = frame.bio13.reduce((mx, v) => Math.max(mx, Math.abs(v)), 0);
          return Number(Math.min(1, Math.max(peakBio, frame.plan === 'AVOID' ? 0.72 : 0)).toFixed(3));
        }
        const neuro = simState.latestNeuroResp;
        if (neuro) {
          const fwdAct = neuro.actions.find((a) => a.action === 'forward') ?? neuro.actions[0];
          const modelRisk = fwdAct?.pRisk ?? 0;
          const dnp01 = neuro.connectomeActivity?.dnp01Mean ?? 0;
          return Number(Math.min(1, Math.max(modelRisk, dnp01)).toFixed(3));
        }
        return perception.peakLplc2Threat;
      })();

      // Compute sensor head pan angle toward closest critical threat or active waypoint
      let mastTargetLocalYaw = 0;
      const topThreat = perception.detections.find((d) => d.threatLevel === 'critical');
      if (topThreat) {
        mastTargetLocalYaw = THREE.MathUtils.degToRad(topThreat.bearingDeg);
      } else if (goalPoint) {
        let b = Math.atan2(goalPoint.x - simState.x, goalPoint.z - simState.z) - simState.headingRad;
        while (b > Math.PI) b -= Math.PI * 2;
        while (b < -Math.PI) b += Math.PI * 2;
        mastTargetLocalYaw = b;
      }

      roverRig.update({
        dt: realDt,
        speedMps: isRunning ? simState.speedMps : 0,
        steeringRad: simState.steeringRad,
        targetYawLocalRad: mastTargetLocalYaw,
        threatLevel: syncedBioThreat,
        isEvading: simState.navState === 'evading_looming_threat',
        whiskerLeft: perception.whiskerLeft,
        whiskerRight: perception.whiskerRight,
        showWhiskers: curOverlays.whiskers,
        showVisionCone: curOverlays.visionCone,
        environmentCondition: curEnvCond,
      });

      // Smooth Camera Choreography with full Zoom In / Zoom Out in every camera mode
      simState.cameraZoomCurrent = THREE.MathUtils.damp(
        simState.cameraZoomCurrent,
        simState.cameraZoomTarget,
        8.5,
        realDt,
      );
      const zoomFactor = simState.cameraZoomCurrent;

      if (curCamMode === 'chase') {
        controls.enabled = false;
        if (Math.abs(camera.fov - 48) > 0.05) {
          camera.fov = THREE.MathUtils.damp(camera.fov, 48, 8, realDt);
          camera.updateProjectionMatrix();
        }
        const backDist = (9.2 + Math.abs(simState.speedMps) * 0.45) * zoomFactor;
        const heightOffset = 1.2 + 3.6 * zoomFactor;
        _camGoalPos.set(
          simState.x - Math.sin(simState.headingRad) * backDist,
          simState.y + heightOffset,
          simState.z - Math.cos(simState.headingRad) * backDist,
        );
        _camGoalLook.set(
          simState.x + Math.sin(simState.headingRad) * (4.5 * Math.min(1.4, zoomFactor)),
          simState.y + 1.35,
          simState.z + Math.cos(simState.headingRad) * (4.5 * Math.min(1.4, zoomFactor)),
        );
        camera.position.x = THREE.MathUtils.damp(camera.position.x, _camGoalPos.x, 5.5, realDt);
        camera.position.y = THREE.MathUtils.damp(camera.position.y, _camGoalPos.y, 5.5, realDt);
        camera.position.z = THREE.MathUtils.damp(camera.position.z, _camGoalPos.z, 5.5, realDt);
        controls.target.lerp(_camGoalLook, Math.min(1, realDt * 6));
        camera.lookAt(controls.target);
      } else if (curCamMode === 'mast') {
        controls.enabled = false;
        const targetFov = THREE.MathUtils.clamp(48 * zoomFactor, 20, 78);
        if (Math.abs(camera.fov - targetFov) > 0.05) {
          camera.fov = THREE.MathUtils.damp(camera.fov, targetFov, 9, realDt);
          camera.updateProjectionMatrix();
        }
        roverRig.mastCameraAnchor.getWorldPosition(_mastWorldPos);
        roverRig.mastHead.getWorldDirection(_mastWorldDir);
        camera.position.copy(_mastWorldPos);
        _camGoalLook.copy(_mastWorldPos).addScaledVector(_mastWorldDir, 16);
        _camGoalLook.y -= 1.6;
        camera.lookAt(_camGoalLook);
      } else if (curCamMode === 'aerial') {
        controls.enabled = true;
        controls.enableZoom = false;
        if (Math.abs(camera.fov - 48) > 0.05) {
          camera.fov = THREE.MathUtils.damp(camera.fov, 48, 8, realDt);
          camera.updateProjectionMatrix();
        }
        if (!userInteractingWithOrbit) {
          _camGoalPos.set(simState.x, simState.y + 44 * zoomFactor, simState.z + 14 * zoomFactor);
          camera.position.x = THREE.MathUtils.damp(camera.position.x, _camGoalPos.x, 4.8, realDt);
          camera.position.y = THREE.MathUtils.damp(camera.position.y, _camGoalPos.y, 4.8, realDt);
          camera.position.z = THREE.MathUtils.damp(camera.position.z, _camGoalPos.z, 4.8, realDt);
          controls.target.x = THREE.MathUtils.damp(controls.target.x, simState.x, 4.5, realDt);
          controls.target.y = THREE.MathUtils.damp(controls.target.y, simState.y, 4.5, realDt);
          controls.target.z = THREE.MathUtils.damp(controls.target.z, simState.z, 4.5, realDt);
        }
        controls.update();
      } else {
        // Orbit mode: smoothly follows rover as center target while giving full user orbit + wheel zoom freedom
        controls.enabled = true;
        controls.enableZoom = true;
        if (Math.abs(camera.fov - 48) > 0.05) {
          camera.fov = THREE.MathUtils.damp(camera.fov, 48, 8, realDt);
          camera.updateProjectionMatrix();
        }
        if (!userInteractingWithOrbit) {
          const dx = simState.x - controls.target.x;
          const dz = simState.z - controls.target.z;
          const factor = 1 - Math.exp(-3.2 * realDt);
          controls.target.x += dx * factor;
          controls.target.y = THREE.MathUtils.damp(controls.target.y, simState.y + 1.1, 4.0, realDt);
          controls.target.z += dz * factor;
          camera.position.x += dx * factor * 0.72;
          camera.position.z += dz * factor * 0.72;
        }
        controls.update();
      }

      // Update zoom magnification readout only when visible text changes (zero extra React re-renders)
      const effectiveMagnification =
        curCamMode === 'orbit'
          ? 17.5 / Math.max(controls.minDistance, camera.position.distanceTo(controls.target))
          : 1 / Math.max(0.25, zoomFactor);
      const nextZoomLabel = `${effectiveMagnification.toFixed(1)}×`;
      if (nextZoomLabel !== simState.lastZoomLabel) {
        simState.lastZoomLabel = nextZoomLabel;
        setZoomDisplay(nextZoomLabel);
      }

      // Render WebGL frame only when context is healthy
      if (!glLost) {
        try {
          renderer.render(scene, camera);
        } catch {
          // Guard transient driver errors during resize or context switch
        }
      }

      // Emit throttled telemetry snapshot (~10 Hz) to React HUD & backend sync
      if (now - simState.lastTelemetryEmit > 100) {
        simState.lastTelemetryEmit = now;
        const pitchRad = Math.asin(THREE.MathUtils.clamp(_fwdVec.y, -1, 1));
        const rollRad = Math.asin(THREE.MathUtils.clamp(_rightVec.y, -1, 1));
        const powerDrawW = Number(
          (94 + Math.abs(simState.speedMps) * 42 + Math.abs(simState.steeringRad) * 28).toFixed(1),
        );
        const headingDeg = ((Math.round(THREE.MathUtils.radToDeg(simState.headingRad)) % 360) + 360) % 360;
        const goalDistM = goalPoint
          ? Math.hypot(goalPoint.x - simState.x, goalPoint.z - simState.z)
          : 0;

        // Compute the 4 real-time Drosophila neural circuit readouts synced with active model/replay:
        // 1) T4/T5 Directional Motion, 2) LC4/LPLC2 Looming, 3) CX Heading Ring, 4) DN Descending Readout
        const neuro = simState.latestNeuroResp;
        const replayFrame =
          curReplay && curReplay.trace.length > 0
            ? curReplay.trace[Math.min(curReplay.trace.length - 1, Math.floor(simState.replayIdxFloat))]
            : null;

        const t4t5MotionActivity = replayFrame
          ? Number(
              Math.min(
                1,
                replayFrame.bio13.slice(0, 12).reduce((acc, v) => acc + Math.abs(v), 0) / 3.2,
              ).toFixed(3),
            )
          : Number(
              Math.min(
                1,
                Math.abs(simState.speedMps) * 0.14 +
                  Math.abs(yawRateRad) * 0.22 +
                  perception.detections.reduce(
                    (mx, d) => Math.max(mx, Math.abs(d.closingSpeedMps) * 0.18),
                    0,
                  ),
              ).toFixed(3),
            );

        const loomingActivity = replayFrame
          ? Number(Math.min(1, Math.abs(replayFrame.bio13[12] ?? 0) + (replayFrame.plan === 'AVOID' ? 0.5 : 0)).toFixed(3))
          : neuro?.connectomeActivity
            ? Number(
                Math.min(
                  1,
                  Math.max(
                    perception.peakLplc2Threat,
                    (neuro.connectomeActivity.lc4Mean + neuro.connectomeActivity.lplc2Mean) * 1.9,
                  ),
                ).toFixed(3),
              )
            : syncedBioThreat;

        const cxHeadingActivity = Number(
          Math.min(
            1,
            Math.max(
              0.08,
              0.5 + 0.34 * Math.cos(simState.headingRad) + Math.min(0.16, Math.abs(yawRateRad) * 0.12),
            ),
          ).toFixed(3),
        );

        const dnReadoutActivity = replayFrame
          ? Number(Math.min(1, replayFrame.u_roi + (replayFrame.action === 'brake' ? 0.55 : 0.15)).toFixed(3))
          : neuro?.connectomeActivity
            ? Number(
                Math.min(
                  1,
                  Math.max(neuro.connectomeActivity.dnp01Mean * 2.4, syncedBioThreat),
                ).toFixed(3),
              )
            : syncedBioThreat;

        propsRef.current.onTelemetry({
          timestampMs: Date.now(),
          simTimeSec: Number(simState.simTimeSec.toFixed(1)),
          scenarioId: activeScenario.id,
          driveMode: curDriveMode,
          navState: simState.navState,
          selectedAction: simState.selectedAction,
          x: Number(simState.x.toFixed(2)),
          y: Number(simState.y.toFixed(2)),
          z: Number(simState.z.toFixed(2)),
          headingDeg,
          pitchDeg: Number(THREE.MathUtils.radToDeg(pitchRad).toFixed(1)),
          rollDeg: Number(THREE.MathUtils.radToDeg(rollRad).toFixed(1)),
          speedMps: Number(simState.speedMps.toFixed(2)),
          steeringDeg: Number(THREE.MathUtils.radToDeg(simState.steeringRad).toFixed(1)),
          minClearanceM: Number(Math.max(0, minClearanceM).toFixed(2)),
          lplc2PeakThreat: syncedBioThreat,
          powerDrawW,
          batteryPct: Number(simState.batteryPct.toFixed(1)),
          distanceTraveledM: Number(simState.distanceTraveledM.toFixed(1)),
          waypointsCompleted: simState.completedWaypoints.size,
          totalWaypoints: activeScenario.waypoints.length,
          activeWaypointLabel,
          detectedCount: perception.detections.length,
          criticalThreatCount: perception.detections.filter((d) => d.threatLevel === 'critical').length,
          goalDistanceM: Number(goalDistM.toFixed(1)),
          whiskerLeft: perception.whiskerLeft,
          whiskerRight: perception.whiskerRight,
          t4t5MotionActivity,
          loomingActivity,
          cxHeadingActivity,
          dnReadoutActivity,
          environmentCondition: curEnvCond,
          opticalConfidence:
            curEnvCond === 'daylight'
              ? 0.96
              : curEnvCond === 'night'
                ? 0.44
                : curEnvCond === 'glare'
                  ? 0.34
                  : 0.41,
          customHurdleCount: customHurdles.length,
          spatialMemoryGrid: perception.spatialMemoryGrid,
          candidates,
          detections: perception.detections,
          lidarSamples: perception.lidarSamples,
        });
      }

      if (glLost) {
        frameId = window.setTimeout(tick, 250);
      } else if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        frameId = requestAnimationFrame(tick);
      }
    }

    frameId = requestAnimationFrame(tick);

    return () => {
      disposed = true;
      window.clearTimeout(recoveryTimer);
      cancelAnimationFrame(resizeRaf);
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      resizeObserver.disconnect();
      window.removeEventListener('resize', onResize);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('wheel', onWheel);
      renderer.domElement.removeEventListener('touchstart', onTouchStart);
      renderer.domElement.removeEventListener('touchmove', onTouchMove);
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);

      controls.dispose();
      clearAllCustomHurdles();
      roverRig.dispose();
      envBuild.dispose();
      perceptionRig.dispose();
      textures.dispose();
      skyGeo.dispose();
      skyMat.dispose();
      starGeo.dispose();
      starMat.dispose();
      dustGeo.dispose();
      dustMat.dispose();
      envRT.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [rendererEpoch]);

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#090C12]">
      {/* Isolated WebGL mount container */}
      <div
        ref={mountRef}
        className="w-full h-full cursor-crosshair"
        aria-label="SYNAPSE 3D Autonomous Rover Simulation Viewport"
      />

      {/* Optical Solar Glare Lens Wash (shown only in Solar Glare stress-test condition) */}
      {environmentCondition === 'glare' && (
        <div
          className="pointer-events-none absolute inset-0 z-10"
          style={{
            background:
              'radial-gradient(ellipse 68% 48% at 50% 18%, rgba(255, 224, 150, 0.42) 0%, rgba(245, 158, 66, 0.16) 44%, rgba(0, 0, 0, 0) 78%)',
          }}
        />
      )}

      {/* Compact On-Canvas Zoom In / Zoom Out Controls (Scroll, Pinch, +, -, or Click) */}
      {!contextLost && (
        <div
          className="absolute right-3 bottom-3 z-20 flex flex-col border border-slate-700/90 bg-[#0a0f18]/95 text-slate-200 select-none"
          aria-label="3D Viewport Zoom Controls"
        >
          <button
            type="button"
            onClick={() => zoomStepTriggerRef.current?.(0.78)}
            title="Zoom In (+ or Scroll Up)"
            aria-label="Zoom In"
            className="flex h-8 w-8 items-center justify-center border-b border-slate-800 text-slate-300 hover:bg-cyan-950/60 hover:text-cyan-300 transition-colors"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => zoomResetTriggerRef.current?.()}
            title="Reset Zoom (Press 0)"
            aria-label="Reset Zoom"
            className="flex h-6 w-8 items-center justify-center border-b border-slate-800 font-mono-tabular text-[9.5px] font-medium text-cyan-300 hover:bg-slate-800/80 hover:text-white transition-colors"
          >
            {zoomDisplay}
          </button>
          <button
            type="button"
            onClick={() => zoomStepTriggerRef.current?.(1.28)}
            title="Zoom Out (- or Scroll Down)"
            aria-label="Zoom Out"
            className="flex h-8 w-8 items-center justify-center text-slate-300 hover:bg-cyan-950/60 hover:text-cyan-300 transition-colors"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {contextLost && (
        <div className="absolute inset-0 z-30 flex items-center justify-center bg-[#090C12]/95 text-slate-200">
          <div className="max-w-md border border-slate-700 bg-[#0f141e] p-6 text-center">
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Restoring 3D Viewport
            </h2>
            <p className="mt-2 text-sm text-slate-400">
              WebGL context was briefly interrupted by the browser GPU process. Reinitializing automatically...
            </p>
            <button
              type="button"
              onClick={() => setRendererEpoch((n) => n + 1)}
              className="mt-4 bg-cyan-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
            >
              Resume 3D Viewport
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
