import * as THREE from 'three';
import { groundHeightAt } from '../shared/scenarios.ts';
import { computeLplc2Threat, type ActiveObstacle } from '../shared/navigation.ts';
import type {
  CandidateActionName,
  DetectedObject,
  FootprintCandidateDiagnostic,
  LidarRaySample,
  ScenarioConfig,
  Vec2,
  WaypointDef,
} from '../shared/types.ts';

const LIDAR_RAY_COUNT = 48;
const LIDAR_MAX_RANGE = 22;
const DETECTION_RANGE = 30;
const MAX_BBOX_SLOTS = 14;
const MAX_PATH_POINTS = 128;
const MAX_TRAIL_POINTS = 260;

// Reusable scratch vectors for zero-GC per-frame projection
const _projVec = new THREE.Vector3();
const _cornerVec = new THREE.Vector3();

export interface OverlayVisibility {
  lidar: boolean;
  detections: boolean;
  path: boolean;
  footprint: boolean;
  whiskers: boolean;
  visionCone: boolean;
}

export interface PerceptionRig {
  group: THREE.Group;
  customTargetRing: THREE.Group;
  runPerception: (params: {
    roverX: number;
    roverY: number;
    roverZ: number;
    roverVx: number;
    roverVz: number;
    headingRad: number;
    obstacles: ActiveObstacle[];
    waypoints: WaypointDef[];
    completedWaypoints: Set<string>;
    scenario: ScenarioConfig;
    camera: THREE.PerspectiveCamera;
    viewportWidth: number;
    viewportHeight: number;
    visibility: OverlayVisibility;
    pathPoints: Vec2[];
    candidates: FootprintCandidateDiagnostic[];
    selectedAction: CandidateActionName;
    customTarget: Vec2 | null;
  }) => {
    detections: DetectedObject[];
    lidarSamples: LidarRaySample[];
    peakLplc2Threat: number;
    whiskerLeft: boolean;
    whiskerRight: boolean;
    spatialMemoryGrid: number[];
  };
  appendTrailPoint: (x: number, y: number, z: number) => void;
  clearTrail: () => void;
  dispose: () => void;
}

export function createPerceptionRig(): PerceptionRig {
  const group = new THREE.Group();
  group.name = 'perception-overlays';

  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  // === 1. 48-BEAM 360° LIDAR RAYCAST FAN + HIT DOTS ===
  const lidarPositions = new Float32Array(LIDAR_RAY_COUNT * 2 * 3);
  const lidarColors = new Float32Array(LIDAR_RAY_COUNT * 2 * 3);
  const lidarGeo = new THREE.BufferGeometry();
  lidarGeo.setAttribute('position', new THREE.BufferAttribute(lidarPositions, 3));
  lidarGeo.setAttribute('color', new THREE.BufferAttribute(lidarColors, 3));
  geometries.push(lidarGeo);

  const lidarMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  });
  materials.push(lidarMat);

  const lidarLines = new THREE.LineSegments(lidarGeo, lidarMat);
  lidarLines.frustumCulled = false;
  group.add(lidarLines);

  const hitPositions = new Float32Array(LIDAR_RAY_COUNT * 3);
  const hitColors = new Float32Array(LIDAR_RAY_COUNT * 3);
  const hitGeo = new THREE.BufferGeometry();
  hitGeo.setAttribute('position', new THREE.BufferAttribute(hitPositions, 3));
  hitGeo.setAttribute('color', new THREE.BufferAttribute(hitColors, 3));
  geometries.push(hitGeo);

  const hitMat = new THREE.PointsMaterial({
    size: 0.28,
    vertexColors: true,
    transparent: true,
    opacity: 0.9,
    depthWrite: false,
  });
  materials.push(hitMat);

  const hitPoints = new THREE.Points(hitGeo, hitMat);
  hitPoints.frustumCulled = false;
  group.add(hitPoints);

  // === 2. POOLED 3D OBJECT DETECTION WIREFRAME BOUNDING BOXES ===
  const unitBoxGeo = new THREE.BoxGeometry(1, 1, 1);
  const unitEdgesGeo = new THREE.EdgesGeometry(unitBoxGeo);
  unitBoxGeo.dispose();
  geometries.push(unitEdgesGeo);

  const bboxMeshes: Array<{ lines: THREE.LineSegments; mat: THREE.LineBasicMaterial }> = [];
  for (let i = 0; i < MAX_BBOX_SLOTS; i++) {
    const mat = new THREE.LineBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
    });
    materials.push(mat);
    const lines = new THREE.LineSegments(unitEdgesGeo, mat);
    lines.visible = false;
    lines.frustumCulled = false;
    group.add(lines);
    bboxMeshes.push({ lines, mat });
  }

  // === 3. A* PLANNED PATH LINE + ROVER BREADCRUMB TRAIL ===
  const pathPosArr = new Float32Array(MAX_PATH_POINTS * 3);
  const pathGeo = new THREE.BufferGeometry();
  pathGeo.setAttribute('position', new THREE.BufferAttribute(pathPosArr, 3));
  pathGeo.setDrawRange(0, 0);
  geometries.push(pathGeo);

  const pathMat = new THREE.LineBasicMaterial({
    color: 0x06b6d4,
    transparent: true,
    opacity: 0.92,
  });
  materials.push(pathMat);

  const pathLine = new THREE.Line(pathGeo, pathMat);
  pathLine.frustumCulled = false;
  group.add(pathLine);

  const trailPosArr = new Float32Array(MAX_TRAIL_POINTS * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPosArr, 3));
  trailGeo.setDrawRange(0, 0);
  geometries.push(trailGeo);

  const trailMat = new THREE.LineBasicMaterial({
    color: 0xf59e0b,
    transparent: true,
    opacity: 0.52,
  });
  materials.push(trailMat);

  const trailLine = new THREE.Line(trailGeo, trailMat);
  trailLine.frustumCulled = false;
  group.add(trailLine);

  let trailCount = 0;

  // === 3B. GLOWING GREEN DIRECTIONAL CHEVRON RIBBON ALONG SELECTED PATH ===
  const chevronShape = new THREE.Shape();
  chevronShape.moveTo(0, 0.42);
  chevronShape.lineTo(0.46, -0.18);
  chevronShape.lineTo(0.28, -0.34);
  chevronShape.lineTo(0, 0.06);
  chevronShape.lineTo(-0.28, -0.34);
  chevronShape.lineTo(-0.46, -0.18);
  chevronShape.closePath();
  const chevronGeo = new THREE.ShapeGeometry(chevronShape);
  chevronGeo.rotateX(-Math.PI / 2);
  geometries.push(chevronGeo);

  const chevronMat = new THREE.MeshBasicMaterial({
    color: 0x34d399,
    transparent: true,
    opacity: 0.72,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  materials.push(chevronMat);

  const MAX_CHEVRONS = 14;
  const chevronPool: THREE.Mesh[] = [];
  for (let i = 0; i < MAX_CHEVRONS; i++) {
    const m = new THREE.Mesh(chevronGeo, chevronMat);
    m.visible = false;
    m.frustumCulled = false;
    group.add(m);
    chevronPool.push(m);
  }

  // === 4. SWEPT-FOOTPRINT CANDIDATE TRAJECTORY ARCS (3 FORWARD CORRIDORS) ===
  const arcConfigs: Array<{ action: CandidateActionName; speed: number; yawRate: number }> = [
    { action: 'forward', speed: 3.4, yawRate: 0 },
    { action: 'arc_left', speed: 2.8, yawRate: 0.72 },
    { action: 'arc_right', speed: 2.8, yawRate: -0.72 },
  ];
  const ARC_STEPS = 12;

  const arcLines = arcConfigs.map((cfg) => {
    const arr = new Float32Array(ARC_STEPS * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    geometries.push(g);
    const m = new THREE.LineBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
    });
    materials.push(m);
    const l = new THREE.Line(g, m);
    l.frustumCulled = false;
    group.add(l);
    return { cfg, line: l, geo: g, mat: m, arr };
  });

  // === 5. CLICK-TO-NAVIGATE CUSTOM TARGET MARKER ===
  const customTargetRing = new THREE.Group();
  customTargetRing.visible = false;
  const targetRingGeo = new THREE.TorusGeometry(1.15, 0.065, 10, 28);
  targetRingGeo.rotateX(Math.PI / 2);
  geometries.push(targetRingGeo);
  const targetRingMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    emissive: 0xf59e0b,
    emissiveIntensity: 1.8,
  });
  materials.push(targetRingMat);
  const targetRingMesh = new THREE.Mesh(targetRingGeo, targetRingMat);
  targetRingMesh.position.y = 0.22;
  customTargetRing.add(targetRingMesh);
  group.add(customTargetRing);

  return {
    group,
    customTargetRing,
    runPerception({
      roverX,
      roverY,
      roverZ,
      roverVx,
      roverVz,
      headingRad,
      obstacles,
      waypoints,
      completedWaypoints,
      scenario,
      camera,
      viewportWidth,
      viewportHeight,
      visibility,
      pathPoints,
      candidates,
      selectedAction,
      customTarget,
    }) {
      // --- A. 48-BEAM 360° LIDAR RAYCASTING ---
      const lidarSamples: LidarRaySample[] = [];
      const sensorOriginY = roverY + 2.02;

      lidarLines.visible = visibility.lidar;
      hitPoints.visible = visibility.lidar;

      for (let i = 0; i < LIDAR_RAY_COUNT; i++) {
        const relAngle = (i / LIDAR_RAY_COUNT) * Math.PI * 2;
        const worldAngle = headingRad + relAngle;
        const dirX = Math.sin(worldAngle);
        const dirZ = Math.cos(worldAngle);

        let bestDist = LIDAR_MAX_RANGE;
        let hit = false;
        let hitKind: LidarRaySample['hitKind'] = 'none';

        // Analytical ray-circle intersection against all solid obstacles
        for (let k = 0; k < obstacles.length; k++) {
          const o = obstacles[k];
          if (o.kind === 'landing_pad') continue;
          const ocX = o.x - roverX;
          const ocZ = o.z - roverZ;
          const proj = ocX * dirX + ocZ * dirZ;
          if (proj < 0 || proj > bestDist + o.radius) continue;
          const perpSq = ocX * ocX + ocZ * ocZ - proj * proj;
          const rSq = o.radius * o.radius;
          if (perpSq < rSq) {
            const tHit = proj - Math.sqrt(rSq - perpSq);
            if (tHit > 0.35 && tHit < bestDist) {
              bestDist = tHit;
              hit = true;
              hitKind = o.kind;
            }
          }
        }

        // Check arena rim
        const endX = roverX + dirX * bestDist;
        const endZ = roverZ + dirZ * bestDist;
        const endY = hit
          ? Math.max(groundHeightAt(endX, endZ, scenario) + 0.9, sensorOriginY - 0.5)
          : groundHeightAt(endX, endZ, scenario) + 0.35;

        lidarSamples.push({
          angleRad: relAngle,
          distanceM: Number(bestDist.toFixed(2)),
          hit,
          hitKind,
        });

        // Write line segment vertices & colors
        const vi = i * 6;
        lidarPositions[vi] = roverX;
        lidarPositions[vi + 1] = sensorOriginY;
        lidarPositions[vi + 2] = roverZ;
        lidarPositions[vi + 3] = endX;
        lidarPositions[vi + 4] = endY;
        lidarPositions[vi + 5] = endZ;

        // Color code: critical red (< 4.5m), caution amber (< 9.5m), nominal cyan
        let r = 0.04;
        let g = 0.72;
        let b = 0.84;
        if (hit && bestDist < 4.8) {
          r = 0.94;
          g = 0.27;
          b = 0.27;
        } else if (hit && bestDist < 9.5) {
          r = 0.96;
          g = 0.62;
          b = 0.07;
        } else if (!hit) {
          r = 0.08;
          g = 0.58;
          b = 0.68;
        }

        lidarColors[vi] = r * 0.45;
        lidarColors[vi + 1] = g * 0.45;
        lidarColors[vi + 2] = b * 0.45;
        lidarColors[vi + 3] = r;
        lidarColors[vi + 4] = g;
        lidarColors[vi + 5] = b;

        const hi = i * 3;
        hitPositions[hi] = endX;
        hitPositions[hi + 1] = hit ? endY : -100; // Hide misses below ground
        hitPositions[hi + 2] = endZ;
        hitColors[hi] = r;
        hitColors[hi + 1] = g;
        hitColors[hi + 2] = b;
      }

      (lidarGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      (lidarGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
      (hitGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      (hitGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;

      // --- B. REAL-TIME 3D OBJECT DETECTION + LPLC2 LOOMING THREAT FUSION ---
      const detections: DetectedObject[] = [];
      let peakLplc2Threat = 0;

      const projectBoxToScreen = (
        cx: number,
        cy: number,
        cz: number,
        halfW: number,
        halfH: number,
      ): { inView: boolean; x: number; y: number; w: number; h: number } => {
        _projVec.set(cx, cy, cz).project(camera);
        if (_projVec.z < -1 || _projVec.z > 1) {
          return { inView: false, x: 0, y: 0, w: 0, h: 0 };
        }
        let minX = Infinity;
        let maxX = -Infinity;
        let minY = Infinity;
        let maxY = -Infinity;

        for (const sx of [-1, 1]) {
          for (const sy of [-1, 1]) {
            for (const sz of [-1, 1]) {
              _cornerVec
                .set(cx + sx * halfW, cy + sy * halfH, cz + sz * halfW)
                .project(camera);
              if (_cornerVec.z > 1) continue;
              const px = (_cornerVec.x * 0.5 + 0.5) * viewportWidth;
              const py = (-_cornerVec.y * 0.5 + 0.5) * viewportHeight;
              if (px < minX) minX = px;
              if (px > maxX) maxX = px;
              if (py < minY) minY = py;
              if (py > maxY) maxY = py;
            }
          }
        }

        const inView =
          Number.isFinite(minX) &&
          maxX > 20 &&
          minX < viewportWidth - 20 &&
          maxY > 56 &&
          minY < viewportHeight - 90;

        return {
          inView,
          x: Math.round(minX),
          y: Math.round(minY),
          w: Math.round(Math.max(36, Math.min(240, maxX - minX))),
          h: Math.round(Math.max(36, Math.min(220, maxY - minY))),
        };
      };

      for (let i = 0; i < obstacles.length; i++) {
        const o = obstacles[i];
        if (o.kind === 'landing_pad') continue;
        const dx = o.x - roverX;
        const dz = o.z - roverZ;
        const dist = Math.hypot(dx, dz);
        if (dist > DETECTION_RANGE) continue;

        const worldAngle = Math.atan2(dx, dz);
        let relBearing = worldAngle - headingRad;
        while (relBearing > Math.PI) relBearing -= Math.PI * 2;
        while (relBearing < -Math.PI) relBearing += Math.PI * 2;
        const bearingDeg = Math.round(THREE.MathUtils.radToDeg(relBearing));

        const lplc2 = computeLplc2Threat(roverX, roverZ, roverVx, roverVz, o);
        if (lplc2.threat > peakLplc2Threat) peakLplc2Threat = lplc2.threat;

        const threatLevel: DetectedObject['threatLevel'] =
          lplc2.threat >= 0.52 || lplc2.distance < 3.0
            ? 'critical'
            : lplc2.threat >= 0.24 || lplc2.distance < 6.8 || o.kind === 'moving_hazard'
              ? 'caution'
              : 'clear';

        const gy = groundHeightAt(o.x, o.z, scenario);
        const centerY = gy + o.height * 0.5;
        const proj = projectBoxToScreen(o.x, centerY, o.z, o.radius * 0.92, o.height * 0.52);

        const confBase = o.kind === 'moving_hazard' ? 0.97 : 0.94;
        const confidence = Number(
          THREE.MathUtils.clamp(confBase - (dist / DETECTION_RANGE) * 0.14, 0.72, 0.99).toFixed(2),
        );

        detections.push({
          id: o.id,
          label: o.label,
          kind: o.kind,
          worldX: Number(o.x.toFixed(1)),
          worldY: Number(centerY.toFixed(1)),
          worldZ: Number(o.z.toFixed(1)),
          radius: o.radius,
          height: o.height,
          distanceM: Number(dist.toFixed(1)),
          bearingDeg,
          confidence,
          lplc2Threat: lplc2.threat,
          closingSpeedMps: lplc2.closingSpeed,
          threatLevel,
          inCameraFov: proj.inView,
          screenX: proj.x,
          screenY: proj.y,
          screenW: proj.w,
          screenH: proj.h,
        });
      }

      // Also detect active scientific waypoint beacons within range
      for (const wp of waypoints) {
        if (completedWaypoints.has(wp.id)) continue;
        const dx = wp.x - roverX;
        const dz = wp.z - roverZ;
        const dist = Math.hypot(dx, dz);
        if (dist > DETECTION_RANGE * 1.1) continue;
        const worldAngle = Math.atan2(dx, dz);
        let relBearing = worldAngle - headingRad;
        while (relBearing > Math.PI) relBearing -= Math.PI * 2;
        while (relBearing < -Math.PI) relBearing += Math.PI * 2;
        const gy = groundHeightAt(wp.x, wp.z, scenario);
        const proj = projectBoxToScreen(wp.x, gy + 1.3, wp.z, 1.35, 1.3);

        detections.push({
          id: wp.id,
          label: wp.label,
          kind: 'waypoint_beacon',
          worldX: wp.x,
          worldY: Number((gy + 1.3).toFixed(1)),
          worldZ: wp.z,
          radius: 1.5,
          height: 2.6,
          distanceM: Number(dist.toFixed(1)),
          bearingDeg: Math.round(THREE.MathUtils.radToDeg(relBearing)),
          confidence: 0.99,
          lplc2Threat: 0,
          closingSpeedMps: 0,
          threatLevel: 'clear',
          inCameraFov: proj.inView,
          screenX: proj.x,
          screenY: proj.y,
          screenW: proj.w,
          screenH: proj.h,
        });
      }

      // Sort detections by urgency then distance
      detections.sort((a, b) => {
        const rank = (t: DetectedObject['threatLevel']) =>
          t === 'critical' ? 0 : t === 'caution' ? 1 : 2;
        const diff = rank(a.threatLevel) - rank(b.threatLevel);
        return diff !== 0 ? diff : a.distanceM - b.distanceM;
      });

      // Update pooled 3D wireframe bounding boxes
      for (let i = 0; i < MAX_BBOX_SLOTS; i++) {
        const slot = bboxMeshes[i];
        const det = detections[i];
        if (!visibility.detections || !det || det.kind === 'waypoint_beacon') {
          slot.lines.visible = false;
          continue;
        }
        slot.lines.visible = true;
        slot.lines.position.set(det.worldX, det.worldY, det.worldZ);
        slot.lines.scale.set(det.radius * 1.9, det.height * 1.05, det.radius * 1.9);

        if (det.threatLevel === 'critical') {
          slot.mat.color.setHex(0xef4444);
          slot.mat.opacity = 0.95;
        } else if (det.threatLevel === 'caution') {
          slot.mat.color.setHex(0xf59e0b);
          slot.mat.opacity = 0.85;
        } else {
          slot.mat.color.setHex(0x06b6d4);
          slot.mat.opacity = 0.55;
        }
      }

      // --- C. UPDATE A* GLOBAL PATH SPLINE + GLOWING GREEN CHEVRONS ---
      pathLine.visible = visibility.path && pathPoints.length > 1;
      trailLine.visible = visibility.path && trailCount > 1;
      if (pathLine.visible) {
        const count = Math.min(MAX_PATH_POINTS, pathPoints.length);
        for (let i = 0; i < count; i++) {
          const p = pathPoints[i];
          const py = groundHeightAt(p.x, p.z, scenario) + 0.24;
          pathPosArr[i * 3] = p.x;
          pathPosArr[i * 3 + 1] = py;
          pathPosArr[i * 3 + 2] = p.z;
        }
        pathGeo.setDrawRange(0, count);
        (pathGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;

        // Place directional chevrons evenly along forward path
        let placed = 0;
        let accumDist = 0;
        let nextEmitDist = 1.6;
        for (let i = 1; i < count && placed < MAX_CHEVRONS; i++) {
          const p0 = pathPoints[i - 1];
          const p1 = pathPoints[i];
          const seg = Math.hypot(p1.x - p0.x, p1.z - p0.z);
          if (seg < 0.01) continue;
          while (accumDist + seg >= nextEmitDist && placed < MAX_CHEVRONS) {
            const frac = (nextEmitDist - accumDist) / seg;
            const cx = p0.x + (p1.x - p0.x) * frac;
            const cz = p0.z + (p1.z - p0.z) * frac;
            const cy = groundHeightAt(cx, cz, scenario) + 0.18;
            const yaw = Math.atan2(p1.x - p0.x, p1.z - p0.z);
            const chev = chevronPool[placed];
            chev.visible = true;
            chev.position.set(cx, cy, cz);
            chev.rotation.set(0, yaw, 0);
            placed++;
            nextEmitDist += 2.35;
          }
          accumDist += seg;
        }
        for (let i = placed; i < MAX_CHEVRONS; i++) {
          chevronPool[i].visible = false;
        }
      } else {
        for (let i = 0; i < MAX_CHEVRONS; i++) {
          chevronPool[i].visible = false;
        }
      }

      // --- D. UPDATE SWEPT-FOOTPRINT CORRIDOR ARCS ---
      for (const arc of arcLines) {
        arc.line.visible = visibility.footprint;
        if (!visibility.footprint) continue;

        const diag = candidates.find((c) => c.action === arc.cfg.action);
        const isSelected = selectedAction === arc.cfg.action;
        const allowed = diag ? diag.sweptFree : true;

        if (!allowed) {
          arc.mat.color.setHex(0xef4444);
          arc.mat.opacity = 0.45;
        } else if (isSelected) {
          arc.mat.color.setHex(0x10b981);
          arc.mat.opacity = 0.95;
        } else {
          arc.mat.color.setHex(0x38bdf8);
          arc.mat.opacity = 0.32;
        }

        let sx = roverX;
        let sz = roverZ;
        let sh = headingRad;
        const dtStep = 1.65 / (ARC_STEPS - 1);
        for (let s = 0; s < ARC_STEPS; s++) {
          const sy = groundHeightAt(sx, sz, scenario) + 0.16;
          arc.arr[s * 3] = sx;
          arc.arr[s * 3 + 1] = sy;
          arc.arr[s * 3 + 2] = sz;
          sh += arc.cfg.yawRate * dtStep;
          sx += Math.sin(sh) * arc.cfg.speed * dtStep;
          sz += Math.cos(sh) * arc.cfg.speed * dtStep;
        }
        (arc.geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      }

      // --- E. CUSTOM CLICK-TO-NAVIGATE TARGET ---
      if (customTarget) {
        customTargetRing.visible = true;
        const ty = groundHeightAt(customTarget.x, customTarget.z, scenario);
        customTargetRing.position.set(customTarget.x, ty, customTarget.z);
        customTargetRing.rotation.y += 0.03;
      } else {
        customTargetRing.visible = false;
      }

      // --- F. TACTILE WHISKER TRIGGERS & LIVE 16x16 EGO-CENTRIC SPATIAL MEMORY GRID ---
      let whiskerLeft = false;
      let whiskerRight = false;
      for (const ray of lidarSamples) {
        let rel = ray.angleRad;
        if (rel > Math.PI) rel -= Math.PI * 2;
        if (ray.hit && ray.distanceM < 2.55) {
          if (rel > 0.12 && rel < 1.15) whiskerLeft = true;
          if (rel < -0.12 && rel > -1.15) whiskerRight = true;
        }
      }

      // 16x16 ego-centric grid covering x in [-16m, +16m] (left->right) and forward z in [0m, 24m]
      // Values: -1 = occluded/unknown, 0 = observed free, 0.2..1.0 = static occupied, 1.2..2.0 = moving/looming threat
      const GRID_N = 16;
      const spatialMemoryGrid = new Array<number>(GRID_N * GRID_N).fill(-1);
      const cellW = 2.0; // 32m lateral span
      const cellD = 1.5; // 24m forward depth

      // Mark free cells along LiDAR rays and occupied cells at hit points
      for (const ray of lidarSamples) {
        let rel = ray.angleRad;
        if (rel > Math.PI) rel -= Math.PI * 2;
        if (Math.abs(rel) > 1.38) continue;
        const lxDir = -Math.sin(rel); // +X on grid = right of rover, -X = left of rover
        const lzDir = Math.cos(rel);
        const maxD = Math.min(23.5, ray.distanceM);

        for (let step = 1.0; step < maxD - 0.6; step += 1.1) {
          const gx = Math.floor((lxDir * step + 16) / cellW);
          const gz = Math.floor((lzDir * step) / cellD);
          if (gx >= 0 && gx < GRID_N && gz >= 0 && gz < GRID_N) {
            const idx = gz * GRID_N + gx;
            if (spatialMemoryGrid[idx] < 0) spatialMemoryGrid[idx] = 0;
          }
        }

        if (ray.hit && ray.distanceM <= 23.5) {
          const gx = Math.floor((lxDir * ray.distanceM + 16) / cellW);
          const gz = Math.floor((lzDir * ray.distanceM) / cellD);
          if (gx >= 0 && gx < GRID_N && gz >= 0 && gz < GRID_N) {
            const idx = gz * GRID_N + gx;
            const isThreat = ray.hitKind === 'moving_hazard' || ray.distanceM < 5.5;
            spatialMemoryGrid[idx] = Math.max(
              spatialMemoryGrid[idx],
              isThreat ? 1.55 : 0.72,
            );
          }
        }
      }

      // Stamp detected obstacle footprints & looming threats cleanly onto spatial memory
      for (const det of detections) {
        if (det.kind === 'waypoint_beacon' || det.distanceM > 23) continue;
        const rad = THREE.MathUtils.degToRad(det.bearingDeg);
        const lx = -Math.sin(rad) * det.distanceM;
        const lz = Math.cos(rad) * det.distanceM;
        if (lz < 0 || lz > 23.5) continue;
        const rCells = Math.max(1, Math.round(det.radius / 1.4));
        const cx = Math.floor((lx + 16) / cellW);
        const cz = Math.floor(lz / cellD);
        const cellVal =
          det.threatLevel === 'critical' || det.kind === 'moving_hazard'
            ? Number((1.35 + det.lplc2Threat * 0.65).toFixed(2))
            : Number((0.55 + Math.min(0.45, det.height * 0.14)).toFixed(2));
        for (let dz = -rCells; dz <= rCells; dz++) {
          for (let dx = -rCells; dx <= rCells; dx++) {
            const gx = cx + dx;
            const gz = cz + dz;
            if (gx >= 0 && gx < GRID_N && gz >= 0 && gz < GRID_N && dx * dx + dz * dz <= rCells * rCells + 0.5) {
              const idx = gz * GRID_N + gx;
              spatialMemoryGrid[idx] = Math.max(spatialMemoryGrid[idx], cellVal);
            }
          }
        }
      }

      return {
        detections,
        lidarSamples,
        peakLplc2Threat: Number(peakLplc2Threat.toFixed(3)),
        whiskerLeft,
        whiskerRight,
        spatialMemoryGrid,
      };
    },
    appendTrailPoint(x: number, y: number, z: number) {
      if (trailCount >= MAX_TRAIL_POINTS) {
        // Shift buffer left by 1 point
        trailPosArr.copyWithin(0, 3);
        trailCount = MAX_TRAIL_POINTS - 1;
      }
      const idx = trailCount * 3;
      trailPosArr[idx] = x;
      trailPosArr[idx + 1] = y + 0.14;
      trailPosArr[idx + 2] = z;
      trailCount++;
      trailGeo.setDrawRange(0, trailCount);
      (trailGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    },
    clearTrail() {
      trailCount = 0;
      trailGeo.setDrawRange(0, 0);
    },
    dispose() {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
    },
  };
}
