import React, { useEffect, useRef } from 'react';
import { Radar, GitBranch, Gauge } from 'lucide-react';
import type {
  NeuroInferResponse,
  NeuroModelId,
  PyBulletReplayDetail,
  TelemetryFrame,
} from '../shared/types.ts';

interface RightInstrumentRailProps {
  telemetry: TelemetryFrame | null;
  neuroInference: NeuroInferResponse | null;
  activeNeuroModel: NeuroModelId;
  activeReplay: PyBulletReplayDetail | null;
}

const MODEL_NAMES: Record<NeuroModelId, string> = {
  p710_bio_modular: 'P7.10 Connectome 316n',
  e3_relational: 'E3 Relational',
  e3_conventional: 'E3 Conventional',
  e3_random_enc: 'E3 Random Enc',
};

const ACTION_LABELS: Record<string, string> = {
  forward: 'Advance Forward',
  arc_left: 'Evade Arc Left',
  arc_right: 'Evade Arc Right',
  pivot_left: 'Pivot Left',
  pivot_right: 'Pivot Right',
  reverse: 'Reverse Escape',
  slow: 'Caution Slow',
  brake: 'Emergency Brake',
  left: 'Steer Left',
  right: 'Steer Right',
};

export const RightInstrumentRail: React.FC<RightInstrumentRailProps> = ({
  telemetry,
  neuroInference,
  activeNeuroModel,
  activeReplay,
}) => {
  const radarCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const trajCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // 1. Live 360° Polar LiDAR Sweep & Looming Threat Radar (Instantaneous Sensor View)
  useEffect(() => {
    const canvas = radarCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = '#060a11';
    ctx.fillRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.52;
    const maxR = Math.min(w, h) * 0.44;
    const maxRangeM = 24;

    // Concentric polar range rings (8m, 16m, 24m)
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.55)';
    ctx.lineWidth = 0.85;
    for (const frac of [0.333, 0.666, 1]) {
      ctx.beginPath();
      ctx.arc(cx, cy, maxR * frac, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Radial bearing spokes every 45 deg
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.65)';
    ctx.lineWidth = 0.7;
    for (let deg = 0; deg < 360; deg += 45) {
      const rad = (deg * Math.PI) / 180;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.sin(rad) * maxR, cy - Math.cos(rad) * maxR);
      ctx.stroke();
    }

    // Forward camera FOV wedge
    ctx.fillStyle = 'rgba(34, 211, 238, 0.08)';
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, maxR, -Math.PI * 0.78, -Math.PI * 0.22);
    ctx.closePath();
    ctx.fill();

    // Live 360° LiDAR free-space polygon from telemetry.lidarSamples
    const samples = telemetry?.lidarSamples ?? [];
    if (samples.length > 2) {
      ctx.fillStyle = 'rgba(16, 185, 129, 0.16)';
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.65)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        const r = Math.min(1, s.distanceM / maxRangeM) * maxR;
        // angleRad = 0 is straight ahead (-Y on radar), positive = rover-left (-X on radar)
        const px = cx - Math.sin(s.angleRad) * r;
        const py = cy - Math.cos(s.angleRad) * r;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Plot LiDAR obstacle hit echoes along the envelope
      for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        if (!s.hit) continue;
        const r = Math.min(1, s.distanceM / maxRangeM) * maxR;
        const px = cx - Math.sin(s.angleRad) * r;
        const py = cy - Math.cos(s.angleRad) * r;
        ctx.fillStyle = s.hitKind === 'moving_hazard' ? '#f87171' : '#fbbf24';
        ctx.fillRect(px - 1.5, py - 1.5, 3, 3);
      }
    }

    // Plot detected threats & closing-velocity vectors
    const detections = telemetry?.detections ?? [];
    for (const d of detections) {
      if (d.distanceM > maxRangeM) continue;
      const rad = (d.bearingDeg * Math.PI) / 180;
      const r = (d.distanceM / maxRangeM) * maxR;
      const px = cx - Math.sin(rad) * r;
      const py = cy - Math.cos(rad) * r;

      const isCrit = d.threatLevel === 'critical' || d.lplc2Threat >= 0.5;
      if (isCrit) {
        ctx.strokeStyle = 'rgba(239, 68, 68, 0.7)';
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(px, py, 5.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = isCrit ? '#ef4444' : d.threatLevel === 'caution' ? '#f59e0b' : '#38bdf8';
      ctx.beginPath();
      ctx.arc(px, py, isCrit ? 3.1 : 2.1, 0, Math.PI * 2);
      ctx.fill();

      // Closing velocity vector toward rover
      if (d.closingSpeedMps > 0.65) {
        const vx = (cx - px) * 0.34;
        const vy = (cy - py) * 0.34;
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 1.45;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(px + vx, py + vy);
        ctx.stroke();
      }
    }

    // Left & Right tactile whisker proximity arcs
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = telemetry?.whiskerLeft ? '#ef4444' : '#22d3ee';
    ctx.beginPath();
    ctx.arc(cx, cy, 12, Math.PI * 1.12, Math.PI * 1.44);
    ctx.stroke();

    ctx.strokeStyle = telemetry?.whiskerRight ? '#ef4444' : '#22d3ee';
    ctx.beginPath();
    ctx.arc(cx, cy, 12, Math.PI * 1.56, Math.PI * 1.88);
    ctx.stroke();

    // Rover center icon pointing forward (up)
    ctx.fillStyle = '#22d3ee';
    ctx.beginPath();
    ctx.moveTo(cx, cy - 6.5);
    ctx.lineTo(cx - 4.5, cy + 4.5);
    ctx.lineTo(cx + 4.5, cy + 4.5);
    ctx.closePath();
    ctx.fill();

    // Compact polar labels
    ctx.fillStyle = 'rgba(148, 163, 184, 0.78)';
    ctx.font = '8.5px JetBrains Mono, monospace';
    ctx.fillText('FWD', cx - 8, cy - maxR - 3);
    ctx.fillText('8m', cx + 3, cy - maxR * 0.333 + 3);
    ctx.fillText('16m', cx + 3, cy - maxR * 0.666 + 3);
    ctx.fillText('24m', cx + 3, cy - maxR + 9);
  }, [telemetry]);

  // 2. Render Predicted Trajectories Fan Plot (Selected green, Candidate cyan, Blocked/Vetoed red)
  useEffect(() => {
    const canvas = trajCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = '#060a11';
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w * 0.5, 6);
    ctx.lineTo(w * 0.5, h - 6);
    ctx.moveTo(10, h - 14);
    ctx.lineTo(w - 10, h - 14);
    ctx.stroke();

    const originX = w * 0.5;
    const originY = h - 14;
    const candidates = telemetry?.candidates ?? [];
    const selected = telemetry?.selectedAction ?? 'forward';

    const specs: Record<string, { yaw: number; len: number }> = {
      forward: { yaw: 0, len: 68 },
      arc_left: { yaw: -0.68, len: 64 },
      arc_right: { yaw: 0.68, len: 64 },
      pivot_left: { yaw: -1.18, len: 46 },
      pivot_right: { yaw: 1.18, len: 46 },
    };

    for (const cand of candidates) {
      const sp = specs[cand.action];
      if (!sp) continue;

      const neuroScore = neuroInference?.actions.find((a) => a.action === cand.action);
      const isBlocked = !cand.sweptFree || Boolean(neuroScore?.vetoed);
      const isSelected = selected === cand.action;

      ctx.strokeStyle = isBlocked
        ? '#ef4444'
        : isSelected
          ? '#34d399'
          : '#38bdf8';
      ctx.lineWidth = isSelected ? 2.5 : 1.35;
      ctx.setLineDash(isBlocked ? [4, 3] : isSelected ? [] : [2, 2]);

      ctx.beginPath();
      ctx.moveTo(originX, originY);
      const steps = 12;
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        const ang = sp.yaw * t;
        const px = originX + Math.sin(ang) * sp.len * t;
        const py = originY - Math.cos(ang * 0.65) * sp.len * t;
        ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);

    ctx.fillStyle = '#22d3ee';
    ctx.beginPath();
    ctx.moveTo(originX, originY - 6);
    ctx.lineTo(originX - 4.5, originY + 4);
    ctx.lineTo(originX + 4.5, originY + 4);
    ctx.closePath();
    ctx.fill();
  }, [telemetry, neuroInference]);

  const activeScore = neuroInference?.actions.find(
    (a) => a.action === neuroInference.recommendedAction,
  );
  const rawAction = neuroInference?.recommendedAction ?? telemetry?.selectedAction ?? 'forward';
  const readableAction = ACTION_LABELS[rawAction] ?? rawAction;
  const optPct = Math.round((telemetry?.opticalConfidence ?? 0.96) * 100);

  return (
    <aside className="flex h-full w-[268px] shrink-0 flex-col gap-2.5 border-l border-slate-800/90 bg-[#0a0e16] p-2.5 overflow-y-auto">
      {/* 1. Live 360° LiDAR & Threat Radar (Instantaneous Sensor View) */}
      <section className="border border-slate-800/90 bg-[#0b1018] p-2.5">
        <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold text-slate-200">
          <span className="inline-flex items-center gap-1.5">
            <Radar className="h-3.5 w-3.5 text-cyan-400" />
            LiDAR &amp; Threat Radar
          </span>
          <span className="font-mono-tabular text-[10px] text-slate-400">
            {telemetry?.criticalThreatCount
              ? `${telemetry.criticalThreatCount} threat`
              : '360° live'}
          </span>
        </div>
        <div className="border border-slate-800/80 bg-[#060a11]">
          <canvas ref={radarCanvasRef} width={240} height={154} className="w-full h-[150px] block" />
        </div>
        <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-400">
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 bg-emerald-400/70" />
            Clear
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 bg-amber-400" />
            LiDAR Hit
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 bg-red-500" />
            Looming
          </span>
        </div>
      </section>

      {/* 2. Predicted Trajectories */}
      <section className="border border-slate-800/90 bg-[#0b1018] p-2.5">
        <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold text-slate-200">
          <span className="inline-flex items-center gap-1.5">
            <GitBranch className="h-3.5 w-3.5 text-cyan-400" />
            Predicted Trajectories
          </span>
          <span className="font-mono-tabular text-[10px] text-emerald-400 truncate max-w-[96px]">
            {telemetry?.selectedAction ?? '—'}
          </span>
        </div>
        <div className="border border-slate-800/80 bg-[#060a11]">
          <canvas ref={trajCanvasRef} width={240} height={88} className="w-full h-[84px] block" />
        </div>
        <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-400">
          <span className="text-emerald-400">— Selected</span>
          <span className="text-sky-400">·· Candidate</span>
          <span className="text-red-400">-- Blocked / Veto</span>
        </div>
      </section>

      {/* 3. Rover State & Telemetry Table */}
      <section className="flex-1 border border-slate-800/90 bg-[#0b1018] p-2.5">
        <div className="mb-2 flex items-center justify-between text-[11px] font-semibold text-slate-200">
          <span className="inline-flex items-center gap-1.5">
            <Gauge className="h-3.5 w-3.5 text-cyan-400" />
            State &amp; Telemetry
          </span>
          <span className="font-mono-tabular text-[10px] text-slate-400">
            {telemetry ? `${telemetry.simTimeSec.toFixed(1)}s` : '0.0s'}
          </span>
        </div>

        <dl className="space-y-1.5 text-[11px] font-mono-tabular">
          <div className="flex justify-between border-b border-slate-800/60 pb-1">
            <dt className="font-sans text-slate-400">Maneuver</dt>
            <dd className="font-sans font-semibold text-emerald-400">{readableAction}</dd>
          </div>
          <div className="flex justify-between border-b border-slate-800/60 pb-1">
            <dt className="font-sans text-slate-400">Goal Distance</dt>
            <dd className="text-slate-100">
              {telemetry ? `${telemetry.goalDistanceM.toFixed(1)} m` : '—'}
            </dd>
          </div>
          <div className="flex justify-between border-b border-slate-800/60 pb-1">
            <dt className="font-sans text-slate-400">Velocity</dt>
            <dd className="text-slate-100">
              {telemetry ? `${telemetry.speedMps.toFixed(2)} m/s` : '0.00 m/s'}
            </dd>
          </div>
          <div className="flex justify-between border-b border-slate-800/60 pb-1">
            <dt className="font-sans text-slate-400">Min Clearance</dt>
            <dd
              className={
                telemetry && telemetry.minClearanceM < 1.2
                  ? 'text-red-400 font-semibold'
                  : telemetry && telemetry.minClearanceM < 2.2
                    ? 'text-amber-300'
                    : 'text-emerald-400'
              }
            >
              {telemetry ? `${telemetry.minClearanceM.toFixed(2)} m` : '—'}
            </dd>
          </div>
          <div className="flex justify-between border-b border-slate-800/60 pb-1">
            <dt className="font-sans text-slate-400">Whiskers (L / R)</dt>
            <dd>
              <span className={telemetry?.whiskerLeft ? 'text-red-400 font-semibold' : 'text-slate-400'}>
                L:{telemetry?.whiskerLeft ? 'CONTACT' : 'CLEAR'}
              </span>
              <span className="mx-1 text-slate-600">/</span>
              <span className={telemetry?.whiskerRight ? 'text-red-400 font-semibold' : 'text-slate-400'}>
                R:{telemetry?.whiskerRight ? 'CONTACT' : 'CLEAR'}
              </span>
            </dd>
          </div>
          <div className="flex justify-between border-b border-slate-800/60 pb-1">
            <dt className="font-sans text-slate-400">Optical Visibility</dt>
            <dd
              className={
                optPct < 50 ? 'text-amber-300 font-semibold' : 'text-emerald-400'
              }
            >
              {optPct}%{optPct < 50 ? ' (Loom+Whisker)' : ''}
            </dd>
          </div>
          <div className="flex justify-between border-b border-slate-800/60 pb-1">
            <dt className="font-sans text-slate-400">Collision Risk</dt>
            <dd
              className={
                (activeScore?.pRisk ?? 0) >= 0.42
                  ? 'text-red-400 font-semibold'
                  : (activeScore?.pRisk ?? 0) >= 0.2
                    ? 'text-amber-300'
                    : 'text-cyan-300'
              }
            >
              {activeScore ? activeScore.pRisk.toFixed(3) : '—'}
            </dd>
          </div>
          <div className="flex justify-between border-b border-slate-800/60 pb-1">
            <dt className="font-sans text-slate-400">Compute Latency</dt>
            <dd className="text-emerald-400">
              {neuroInference ? `${neuroInference.inferenceMs.toFixed(1)} ms` : '—'}
            </dd>
          </div>
          <div className="flex justify-between">
            <dt className="font-sans text-slate-400">Controller</dt>
            <dd className="text-cyan-300 truncate max-w-[130px]">
              {activeReplay ? activeReplay.summary.model : MODEL_NAMES[activeNeuroModel]}
            </dd>
          </div>
        </dl>
      </section>
    </aside>
  );
};
