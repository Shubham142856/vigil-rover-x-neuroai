import React, { useEffect, useRef, useState } from 'react';
import { Layers, Maximize2, X } from 'lucide-react';
import { SCENARIOS, groundHeightAt } from '../shared/scenarios.ts';
import type { ScenarioId, TelemetryFrame } from '../shared/types.ts';

interface SpatialMemoryPanelProps {
  telemetry: TelemetryFrame | null;
}

interface RememberedLandmark {
  id: string;
  label: string;
  x: number;
  z: number;
  radius: number;
  height: number;
  isDynamic: boolean;
  lastSeenSec: number;
  peakThreat: number;
  motionHistory: Array<{ x: number; z: number }>;
}

interface BreadcrumbPt {
  x: number;
  z: number;
  y: number;
  t: number;
}

interface MemoryStore {
  scenarioId: ScenarioId | null;
  lastSimTime: number;
  breadcrumbs: BreadcrumbPt[];
  landmarks: Map<string, RememberedLandmark>;
  exploredCells: Set<string>;
}

function renderSpatialMemoryScene(params: {
  canvas: HTMLCanvasElement;
  telemetry: TelemetryFrame | null;
  mem: MemoryStore;
  viewMode: 'iso' | 'top';
  expanded: boolean;
}) {
  const { canvas, telemetry, mem, viewMode, expanded } = params;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const parent = canvas.parentElement;
  const cssW = Math.max(120, Math.floor(parent?.clientWidth || (expanded ? 920 : 420)));
  const cssH = Math.max(80, Math.floor(parent?.clientHeight || (expanded ? 460 : 148)));
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  ctx.save();
  ctx.scale(dpr, dpr);

  const w = cssW;
  const h = cssH;

  // Deep tactical gradient backdrop
  const bg = ctx.createRadialGradient(w * 0.5, h * 0.52, 12, w * 0.5, h * 0.5, w * 0.72);
  bg.addColorStop(0, '#0c1526');
  bg.addColorStop(0.65, '#070c16');
  bg.addColorStop(1, '#050810');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  if (!telemetry) {
    ctx.fillStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.font = '11px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Initializing Cognitive Spatial Memory...', w * 0.5, h * 0.5);
    ctx.restore();
    return;
  }

  const scenario = SCENARIOS[telemetry.scenarioId];
  const centerX = telemetry.x * 0.45;
  const centerZ = telemetry.z * 0.45;
  const spanM = expanded ? 34 : 26;

  // Projection helper: 2.5D tilted isometric diorama OR crisp top-down tactical atlas
  const project = (wx: number, wz: number, wy = 0): [number, number] => {
    const dx = wx - centerX;
    const dz = wz - centerZ;

    if (viewMode === 'top') {
      const scale = Math.min(w * 0.9, h * 0.9) / (spanM * 2);
      return [w * 0.5 + dx * scale, h * 0.5 + dz * scale];
    }

    // 2.5D Isometric projection rotated 35 deg around Y for rich architectural depth
    const rot = -0.58;
    const cosR = Math.cos(rot);
    const sinR = Math.sin(rot);
    const rx = dx * cosR - dz * sinR;
    const rz = dx * sinR + dz * cosR;

    const scaleX = (w * 0.94) / (spanM * 2.15);
    const scaleY = (h * 0.92) / (spanM * 1.48);
    const sx = w * 0.5 + rx * scaleX;
    const sy = h * 0.56 + rz * scaleY * 0.62 - wy * (expanded ? 9.5 : 5.2);
    return [sx, sy];
  };

  // === 1. LUMINOUS 2.5D TOPOGRAPHIC TERRAIN WIREFRAME (Real Crater & Dune Relief!) ===
  const gridStep = expanded ? 3.5 : 4.2;
  const gridCount = Math.floor(spanM / gridStep);

  ctx.lineWidth = 0.75;
  for (let gz = -gridCount; gz <= gridCount; gz++) {
    ctx.beginPath();
    let started = false;
    for (let gx = -gridCount; gx <= gridCount; gx++) {
      const wx = centerX + gx * gridStep;
      const wz = centerZ + gz * gridStep;
      const wy = groundHeightAt(wx, wz, scenario);
      const [sx, sy] = project(wx, wz, wy);
      if (!started) {
        ctx.moveTo(sx, sy);
        started = true;
      } else {
        ctx.lineTo(sx, sy);
      }
    }
    const edgeFade = 1 - Math.abs(gz) / (gridCount + 1.5);
    ctx.strokeStyle = `rgba(56, 189, 248, ${(0.08 + edgeFade * 0.14).toFixed(3)})`;
    ctx.stroke();
  }

  for (let gx = -gridCount; gx <= gridCount; gx++) {
    ctx.beginPath();
    let started = false;
    for (let gz = -gridCount; gz <= gridCount; gz++) {
      const wx = centerX + gx * gridStep;
      const wz = centerZ + gz * gridStep;
      const wy = groundHeightAt(wx, wz, scenario);
      const [sx, sy] = project(wx, wz, wy);
      if (!started) {
        ctx.moveTo(sx, sy);
        started = true;
      } else {
        ctx.lineTo(sx, sy);
      }
    }
    const edgeFade = 1 - Math.abs(gx) / (gridCount + 1.5);
    ctx.strokeStyle = `rgba(99, 102, 241, ${(0.07 + edgeFade * 0.12).toFixed(3)})`;
    ctx.stroke();
  }

  // === 2. CRATER TOPOGRAPHIC CONTOUR RINGS ===
  for (const cr of scenario.craters) {
    ctx.strokeStyle = 'rgba(217, 119, 6, 0.32)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    const segs = 24;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const wx = cr.x + Math.cos(a) * cr.radius;
      const wz = cr.z + Math.sin(a) * cr.radius;
      const wy = groundHeightAt(wx, wz, scenario);
      const [sx, sy] = project(wx, wz, wy);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // === 3. EXPLORED MEMORY CORRIDOR CELLS (Soft Glowing Teal Footprint Patches) ===
  const cellM = 2.6;
  ctx.fillStyle = 'rgba(20, 184, 166, 0.14)';
  for (const key of mem.exploredCells) {
    const [cxStr, czStr] = key.split(',');
    const wx = Number(cxStr) * cellM;
    const wz = Number(czStr) * cellM;
    if (Math.abs(wx - centerX) > spanM * 1.15 || Math.abs(wz - centerZ) > spanM * 1.15) continue;
    const wy = groundHeightAt(wx, wz, scenario);
    const [p0x, p0y] = project(wx - cellM * 0.48, wz - cellM * 0.48, wy);
    const [p1x, p1y] = project(wx + cellM * 0.48, wz - cellM * 0.48, wy);
    const [p2x, p2y] = project(wx + cellM * 0.48, wz + cellM * 0.48, wy);
    const [p3x, p3y] = project(wx - cellM * 0.48, wz + cellM * 0.48, wy);
    ctx.beginPath();
    ctx.moveTo(p0x, p0y);
    ctx.lineTo(p1x, p1y);
    ctx.lineTo(p2x, p2y);
    ctx.lineTo(p3x, p3y);
    ctx.closePath();
    ctx.fill();
  }

  // === 4. LUMINOUS VISITED TRAJECTORY RIBBON ===
  if (mem.breadcrumbs.length > 1) {
    // Outer soft cyan bloom stroke
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.24)';
    ctx.lineWidth = expanded ? 6 : 4.5;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < mem.breadcrumbs.length; i++) {
      const pt = mem.breadcrumbs[i];
      const [sx, sy] = project(pt.x, pt.z, pt.y + 0.12);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    // Crisp bright core trajectory line
    ctx.strokeStyle = '#2dd4bf';
    ctx.lineWidth = expanded ? 2.2 : 1.75;
    ctx.beginPath();
    for (let i = 0; i < mem.breadcrumbs.length; i++) {
      const pt = mem.breadcrumbs[i];
      const [sx, sy] = project(pt.x, pt.z, pt.y + 0.12);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    // Periodic luminous memory anchor dots along the trail
    for (let i = 0; i < mem.breadcrumbs.length; i += 8) {
      const pt = mem.breadcrumbs[i];
      const [sx, sy] = project(pt.x, pt.z, pt.y + 0.15);
      ctx.fillStyle = 'rgba(165, 243, 252, 0.85)';
      ctx.beginPath();
      ctx.arc(sx, sy, expanded ? 2.4 : 1.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // === 5. HOLOGRAPHIC ACTIVE PERCEPTION CONE ON TERRAIN ===
  const rY = groundHeightAt(telemetry.x, telemetry.z, scenario);
  const hRad = (telemetry.headingDeg * Math.PI) / 180;
  const coneDist = 14.5;
  const [rx, ry] = project(telemetry.x, telemetry.z, rY + 0.18);
  const leftAng = hRad + 0.46;
  const rightAng = hRad - 0.46;
  const [flx, fly] = project(
    telemetry.x + Math.sin(leftAng) * coneDist,
    telemetry.z + Math.cos(leftAng) * coneDist,
    rY,
  );
  const [frx, fry] = project(
    telemetry.x + Math.sin(rightAng) * coneDist,
    telemetry.z + Math.cos(rightAng) * coneDist,
    rY,
  );
  const coneGrad = ctx.createLinearGradient(rx, ry, (flx + frx) * 0.5, (fly + fry) * 0.5);
  coneGrad.addColorStop(0, 'rgba(34, 211, 238, 0.34)');
  coneGrad.addColorStop(1, 'rgba(34, 211, 238, 0.02)');
  ctx.fillStyle = coneGrad;
  ctx.beginPath();
  ctx.moveTo(rx, ry);
  ctx.lineTo(flx, fly);
  ctx.lineTo(frx, fry);
  ctx.closePath();
  ctx.fill();

  // === 6. EXTRUDED 3D PERSISTENT MEMORY LANDMARK PRISMS (Depth-Sorted Back-to-Front) ===
  const sortedLandmarks = Array.from(mem.landmarks.values()).sort((a, b) => {
    const [, ay] = project(a.x, a.z, 0);
    const [, by] = project(b.x, b.z, 0);
    return ay - by;
  });

  for (const lm of sortedLandmarks) {
    const age = Math.max(0, telemetry.simTimeSec - lm.lastSeenSec);
    const confidence = Math.max(0.32, Math.exp(-age / 32));
    const groundY = groundHeightAt(lm.x, lm.z, scenario);
    const [bx, by] = project(lm.x, lm.z, groundY);

    if (lm.isDynamic) {
      // Ghosted motion memory trail for moving looming drones
      if (lm.motionHistory.length > 1) {
        ctx.strokeStyle = `rgba(248, 113, 113, ${(confidence * 0.65).toFixed(2)})`;
        ctx.lineWidth = expanded ? 2 : 1.4;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        for (let i = 0; i < lm.motionHistory.length; i++) {
          const mp = lm.motionHistory[i];
          const [mx, my] = project(mp.x, mp.z, groundY + 1.4);
          if (i === 0) ctx.moveTo(mx, my);
          else ctx.lineTo(mx, my);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Ground shadow + vertical threat stalk + pulsing crimson diamond beacon
      const [tx, ty] = project(lm.x, lm.z, groundY + Math.max(1.8, lm.height));
      ctx.fillStyle = `rgba(239, 68, 68, ${(confidence * 0.35).toFixed(2)})`;
      ctx.beginPath();
      ctx.ellipse(bx, by, expanded ? 7 : 4.5, expanded ? 3.8 : 2.4, 0, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = `rgba(248, 113, 113, ${(confidence * 0.75).toFixed(2)})`;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(tx, ty);
      ctx.stroke();

      const sz = expanded ? 6.5 : 4.5;
      ctx.fillStyle = `rgba(239, 68, 68, ${confidence.toFixed(2)})`;
      ctx.strokeStyle = '#fecaca';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(tx, ty - sz);
      ctx.lineTo(tx + sz, ty);
      ctx.lineTo(tx, ty + sz);
      ctx.lineTo(tx - sz, ty);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      if (expanded) {
        ctx.fillStyle = 'rgba(254, 202, 202, 0.9)';
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(lm.label, tx, ty - sz - 5);
      }
    } else {
      // Static Remembered Landmark: 3D Extruded Isometric Amber/Violet Memory Column
      const prismH = Math.min(5.2, Math.max(1.4, lm.height));
      const rWorld = Math.max(1.0, Math.min(3.6, lm.radius * 0.72));
      const [b0x, b0y] = project(lm.x - rWorld, lm.z - rWorld, groundY);
      const [b1x, b1y] = project(lm.x + rWorld, lm.z - rWorld, groundY);
      const [b2x, b2y] = project(lm.x + rWorld, lm.z + rWorld, groundY);
      const [b3x, b3y] = project(lm.x - rWorld, lm.z + rWorld, groundY);

      if (viewMode === 'top') {
        ctx.fillStyle = `rgba(167, 139, 250, ${(confidence * 0.42).toFixed(2)})`;
        ctx.strokeStyle = `rgba(251, 191, 36, ${(confidence * 0.9).toFixed(2)})`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(b0x, b0y);
        ctx.lineTo(b1x, b1y);
        ctx.lineTo(b2x, b2y);
        ctx.lineTo(b3x, b3y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else {
        const [t0x, t0y] = project(lm.x - rWorld, lm.z - rWorld, groundY + prismH);
        const [t1x, t1y] = project(lm.x + rWorld, lm.z - rWorld, groundY + prismH);
        const [t2x, t2y] = project(lm.x + rWorld, lm.z + rWorld, groundY + prismH);
        const [t3x, t3y] = project(lm.x - rWorld, lm.z + rWorld, groundY + prismH);

        // Left shaded wall (violet-indigo memory tint)
        ctx.fillStyle = `rgba(129, 140, 248, ${(confidence * 0.48).toFixed(2)})`;
        ctx.beginPath();
        ctx.moveTo(b3x, b3y);
        ctx.lineTo(b2x, b2y);
        ctx.lineTo(t2x, t2y);
        ctx.lineTo(t3x, t3y);
        ctx.closePath();
        ctx.fill();

        // Right sunlit wall (warm amber memory tint)
        ctx.fillStyle = `rgba(245, 158, 11, ${(confidence * 0.56).toFixed(2)})`;
        ctx.beginPath();
        ctx.moveTo(b1x, b1y);
        ctx.lineTo(b2x, b2y);
        ctx.lineTo(t2x, t2y);
        ctx.lineTo(t1x, t1y);
        ctx.closePath();
        ctx.fill();

        // Glowing top cap
        ctx.fillStyle = `rgba(251, 191, 36, ${(confidence * 0.85).toFixed(2)})`;
        ctx.strokeStyle = `rgba(254, 243, 199, ${(confidence * 0.85).toFixed(2)})`;
        ctx.lineWidth = 0.85;
        ctx.beginPath();
        ctx.moveTo(t0x, t0y);
        ctx.lineTo(t1x, t1y);
        ctx.lineTo(t2x, t2y);
        ctx.lineTo(t3x, t3y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        if (expanded) {
          ctx.fillStyle = `rgba(226, 232, 240, ${(confidence * 0.9).toFixed(2)})`;
          ctx.font = '9.5px JetBrains Mono, monospace';
          ctx.textAlign = 'center';
          ctx.fillText(lm.label, (t0x + t2x) * 0.5, Math.min(t0y, t1y) - 4);
        }
      }
    }
  }

  // === 7. ROVER POSITION BEACON & HEADING INDICATOR ===
  const [hx, hy] = project(
    telemetry.x + Math.sin(hRad) * 3.4,
    telemetry.z + Math.cos(hRad) * 3.4,
    rY + 0.35,
  );

  // Soft pulsing halo ring around rover
  const pulse = 0.5 + 0.5 * Math.sin(telemetry.simTimeSec * 5);
  ctx.strokeStyle = `rgba(34, 211, 238, ${(0.35 + pulse * 0.4).toFixed(2)})`;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(rx, ry, (expanded ? 11 : 8) + pulse * 3, 0, Math.PI * 2);
  ctx.stroke();

  // Heading vector
  ctx.strokeStyle = '#e0f2fe';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(rx, ry);
  ctx.lineTo(hx, hy);
  ctx.stroke();

  // Rover bright cyan core marker
  ctx.fillStyle = '#22d3ee';
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.arc(rx, ry, expanded ? 5.2 : 4.1, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // === 8. CORNER HUD MICRO-LEGEND ===
  ctx.textAlign = 'left';
  ctx.font = `${expanded ? 10 : 9}px JetBrains Mono, monospace`;
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
  ctx.fillText(
    `${viewMode === 'iso' ? '2.5D TOPO MEMORY' : 'TOP-DOWN ATLAS'} · ${mem.exploredCells.size * 6}m² mapped`,
    8,
    expanded ? 18 : 14,
  );

  ctx.restore();
}

export const SpatialMemoryPanel: React.FC<SpatialMemoryPanelProps> = ({ telemetry }) => {
  const inlineBoxRef = useRef<HTMLDivElement | null>(null);
  const inlineCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const modalCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [viewMode, setViewMode] = useState<'iso' | 'top'>('iso');
  const [expanded, setExpanded] = useState(false);

  const memoryRef = useRef<MemoryStore>({
    scenarioId: null,
    lastSimTime: 0,
    breadcrumbs: [],
    landmarks: new Map(),
    exploredCells: new Set(),
  });

  const latestRef = useRef({ telemetry, viewMode, expanded });
  latestRef.current = { telemetry, viewMode, expanded };

  const [stats, setStats] = useState({ landmarks: 0, areaSqM: 0 });

  // Redraw directly on container resize without triggering React state updates
  useEffect(() => {
    const box = inlineBoxRef.current;
    if (!box) return;
    let rafId = 0;
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        if (inlineCanvasRef.current) {
          renderSpatialMemoryScene({
            canvas: inlineCanvasRef.current,
            telemetry: latestRef.current.telemetry,
            mem: memoryRef.current,
            viewMode: latestRef.current.viewMode,
            expanded: false,
          });
        }
      });
    });
    ro.observe(box);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  // Accumulate world-frame spatial memory & render both inline + expanded canvases
  useEffect(() => {
    const mem = memoryRef.current;
    if (telemetry) {
      if (mem.scenarioId !== telemetry.scenarioId || telemetry.simTimeSec + 0.5 < mem.lastSimTime) {
        mem.scenarioId = telemetry.scenarioId;
        mem.breadcrumbs = [];
        mem.landmarks.clear();
        mem.exploredCells.clear();
      }
      mem.lastSimTime = telemetry.simTimeSec;

      const scenario = SCENARIOS[telemetry.scenarioId];

      // Mark explored 2.6m spatial cells around rover
      const cellM = 2.6;
      const cx = Math.round(telemetry.x / cellM);
      const cz = Math.round(telemetry.z / cellM);
      for (let ox = -1; ox <= 1; ox++) {
        for (let oz = -1; oz <= 1; oz++) {
          mem.exploredCells.add(`${cx + ox},${cz + oz}`);
        }
      }

      // Append trail breadcrumb every 0.75m
      const lastPt = mem.breadcrumbs[mem.breadcrumbs.length - 1];
      if (!lastPt || Math.hypot(telemetry.x - lastPt.x, telemetry.z - lastPt.z) >= 0.75) {
        mem.breadcrumbs.push({
          x: telemetry.x,
          z: telemetry.z,
          y: groundHeightAt(telemetry.x, telemetry.z, scenario),
          t: telemetry.simTimeSec,
        });
        if (mem.breadcrumbs.length > 320) mem.breadcrumbs.shift();
      }

      // Store & update observed static landmarks + moving drone motion histories
      for (const det of telemetry.detections) {
        if (det.kind === 'waypoint_beacon') continue;
        const isDynamic = det.kind === 'moving_hazard';
        const prev = mem.landmarks.get(det.id);
        const motionHistory = prev ? [...prev.motionHistory] : [];
        if (isDynamic) {
          const lastM = motionHistory[motionHistory.length - 1];
          if (!lastM || Math.hypot(det.worldX - lastM.x, det.worldZ - lastM.z) >= 0.45) {
            motionHistory.push({ x: det.worldX, z: det.worldZ });
            if (motionHistory.length > 14) motionHistory.shift();
          }
        }
        mem.landmarks.set(det.id, {
          id: det.id,
          label: det.label,
          x: det.worldX,
          z: det.worldZ,
          radius: det.radius,
          height: det.height,
          isDynamic,
          lastSeenSec: telemetry.simTimeSec,
          peakThreat: Math.max(det.lplc2Threat, prev ? prev.peakThreat * 0.94 : 0),
          motionHistory,
        });
      }

      // Expire stale dynamic sightings after 16s; static landmarks remain memorized
      for (const [id, lm] of mem.landmarks.entries()) {
        if (lm.isDynamic && telemetry.simTimeSec - lm.lastSeenSec > 16) {
          mem.landmarks.delete(id);
        }
      }

      const nextLandmarks = mem.landmarks.size;
      const nextArea = mem.exploredCells.size * 6;
      setStats((prev) =>
        prev.landmarks === nextLandmarks && prev.areaSqM === nextArea
          ? prev
          : { landmarks: nextLandmarks, areaSqM: nextArea },
      );
    }

    if (inlineCanvasRef.current) {
      renderSpatialMemoryScene({
        canvas: inlineCanvasRef.current,
        telemetry,
        mem,
        viewMode,
        expanded: false,
      });
    }

    if (expanded && modalCanvasRef.current) {
      renderSpatialMemoryScene({
        canvas: modalCanvasRef.current,
        telemetry,
        mem,
        viewMode,
        expanded: true,
      });
    }
  }, [telemetry, viewMode, expanded]);

  return (
    <>
      <div className="flex h-full flex-col border border-slate-800/90 bg-[#0b1018] p-2.5">
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-slate-200 min-w-0">
            <Layers className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
            <span className="truncate">Spatial Memory</span>
            <span className="font-mono-tabular text-[10px] font-normal text-cyan-300/90 shrink-0">
              ({stats.landmarks} nodes)
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setViewMode((m) => (m === 'iso' ? 'top' : 'iso'))}
              className="border border-slate-700/80 bg-[#080c13] px-1.5 py-0.5 text-[9.5px] font-medium text-slate-300 hover:border-cyan-500/70 hover:text-cyan-200 transition-colors"
              title="Toggle 2.5D Isometric vs Top-Down Atlas"
            >
              {viewMode === 'iso' ? '2.5D Iso' : 'Top Map'}
            </button>
            <button
              type="button"
              onClick={() => setExpanded(true)}
              className="inline-flex items-center gap-1 text-[10px] font-medium text-cyan-400 hover:text-cyan-300 transition-colors"
              title="Expand Full Spatial Memory Atlas"
            >
              <Maximize2 className="h-3 w-3" />
            </button>
          </div>
        </div>

        <div
          ref={inlineBoxRef}
          onClick={() => setExpanded(true)}
          className="relative flex-1 cursor-pointer overflow-hidden border border-slate-800/90 bg-[#060a12] hover:border-cyan-500/50 transition-colors min-h-0"
          title="Click to inspect full-size Spatial Memory Atlas"
        >
          <canvas ref={inlineCanvasRef} className="absolute inset-0 block h-full w-full" />

          {/* Bottom-right micro legend */}
          <div className="pointer-events-none absolute right-1.5 bottom-1 flex items-center gap-2 bg-[#060a12]/80 px-1.5 py-0.5 text-[9px] text-slate-300">
            <span className="inline-flex items-center gap-1">
              <span className="h-1.5 w-1.5 bg-teal-400" />
              Trail
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-1.5 w-1.5 bg-amber-400" />
              Memorized
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-1.5 w-1.5 bg-red-500" />
              Dynamic
            </span>
          </div>
        </div>
      </div>

      {/* Expanded Full-Screen Spatial Memory Atlas Modal */}
      {expanded && (
        <div
          className="fixed inset-x-6 top-14 bottom-6 z-40 mx-auto flex max-w-5xl flex-col border border-slate-700 bg-[#0a0f18] text-slate-100 shadow-2xl"
          role="dialog"
          aria-label="SYNAPSE Spatial Memory Topographic Atlas"
        >
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-3.5">
            <div>
              <h2 className="font-display text-base font-semibold tracking-tight text-slate-100">
                SYNAPSE · Persistent Spatial Memory Atlas
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                2.5D topographic elevation mesh, accumulated exploration corridor ({stats.areaSqM} m²),
                and {stats.landmarks} persistent memorized landmarks with dynamic threat ghost trails
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setViewMode((m) => (m === 'iso' ? 'top' : 'iso'))}
                className="border border-cyan-600/70 bg-cyan-950/40 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-900/50"
              >
                View: {viewMode === 'iso' ? '2.5D Isometric' : 'Top-Down Atlas'}
              </button>
              <button
                type="button"
                onClick={() => setExpanded(false)}
                className="inline-flex items-center gap-1.5 border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
                Close
              </button>
            </div>
          </div>

          <div className="relative flex-1 m-3 border border-slate-800 bg-[#060a12] min-h-0 overflow-hidden">
            <canvas
              ref={modalCanvasRef}
              className="absolute inset-0 block h-full w-full"
            />
          </div>
        </div>
      )}
    </>
  );
};
