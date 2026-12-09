import React, { useEffect, useRef } from 'react';
import { X, Crosshair } from 'lucide-react';
import type { TelemetryFrame } from '../shared/types.ts';

interface PerceptionDrawerProps {
  telemetry: TelemetryFrame | null;
  onClose: () => void;
}

export const PerceptionDrawer: React.FC<PerceptionDrawerProps> = ({ telemetry, onClose }) => {
  const radarCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = radarCanvasRef.current;
    if (!canvas || !telemetry) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const maxR = Math.min(cx, cy) - 16;
    const maxRangeM = 22;

    ctx.fillStyle = '#090d14';
    ctx.fillRect(0, 0, w, h);

    // Concentric range rings (5m, 10m, 15m, 20m)
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 1;
    for (const rMeters of [5, 10, 15, 20]) {
      const rPx = (rMeters / maxRangeM) * maxR;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = '#64748b';
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillText(`${rMeters}m`, cx + 4, cy - rPx + 11);
    }

    // Crosshairs
    ctx.beginPath();
    ctx.moveTo(cx, 12);
    ctx.lineTo(cx, h - 12);
    ctx.moveTo(12, cy);
    ctx.lineTo(w - 12, cy);
    ctx.stroke();

    // Forward Stereo Camera FOV Cone (±38°)
    const fovHalf = (38 * Math.PI) / 180;
    ctx.fillStyle = 'rgba(6, 182, 212, 0.08)';
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, maxR, -Math.PI / 2 - fovHalf, -Math.PI / 2 + fovHalf);
    ctx.closePath();
    ctx.fill();

    // Draw 48 Live LiDAR Beams & Returns
    for (const ray of telemetry.lidarSamples) {
      // Rover-local angle: 0 = forward (top of radar, -PI/2 in canvas coords)
      const canvasAngle = -Math.PI / 2 - ray.angleRad;
      const distPx = (Math.min(maxRangeM, ray.distanceM) / maxRangeM) * maxR;
      const ex = cx + Math.cos(canvasAngle) * distPx;
      const ey = cy + Math.sin(canvasAngle) * distPx;

      let strokeColor = 'rgba(6, 182, 212, 0.25)';
      let dotColor = '#06b6d4';
      if (ray.hit && ray.distanceM < 4.8) {
        strokeColor = 'rgba(239, 68, 68, 0.55)';
        dotColor = '#ef4444';
      } else if (ray.hit && ray.distanceM < 9.5) {
        strokeColor = 'rgba(245, 158, 11, 0.45)';
        dotColor = '#f59e0b';
      }

      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      if (ray.hit) {
        ctx.fillStyle = dotColor;
        ctx.beginPath();
        ctx.arc(ex, ey, 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Draw Detected Object Markers
    for (const det of telemetry.detections) {
      if (det.distanceM > maxRangeM) continue;
      const rad = (det.bearingDeg * Math.PI) / 180;
      const canvasAngle = -Math.PI / 2 - rad;
      const distPx = (det.distanceM / maxRangeM) * maxR;
      const ox = cx + Math.cos(canvasAngle) * distPx;
      const oy = cy + Math.sin(canvasAngle) * distPx;

      ctx.strokeStyle =
        det.threatLevel === 'critical'
          ? '#ef4444'
          : det.threatLevel === 'caution'
            ? '#f59e0b'
            : '#10b981';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(ox - 5, oy - 5, 10, 10);
    }

    // Center Rover Footprint Icon
    ctx.fillStyle = '#f8fafc';
    ctx.beginPath();
    ctx.moveTo(cx, cy - 8);
    ctx.lineTo(cx - 5, cy + 6);
    ctx.lineTo(cx + 5, cy + 6);
    ctx.closePath();
    ctx.fill();
  }, [telemetry]);

  return (
    <div
      className="fixed inset-x-4 top-16 bottom-24 z-30 mx-auto flex max-w-5xl flex-col border border-slate-800 bg-[#0b0f17] text-slate-100 shadow-2xl"
      role="dialog"
      aria-label="Perception and Object Detection Console"
    >
      <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
        <div>
          <h2 className="font-display text-lg font-semibold tracking-tight text-slate-100">
            Perception & Object Detection
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            48-beam 360° LiDAR return map fused with stereo vision tracking and bio-inspired EMD-LPLC2 looming-threat scoring
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="inline-flex items-center gap-1.5 border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-slate-500 hover:text-white whitespace-nowrap shrink-0"
        >
          <X className="h-3.5 w-3.5" />
          Return to 3D
        </button>
      </div>

      <div className="grid flex-1 grid-cols-1 gap-6 overflow-y-auto p-6 lg:grid-cols-12">
        {/* Left: Polar LiDAR Radar */}
        <div className="flex flex-col lg:col-span-5">
          <div className="mb-3 flex items-center justify-between text-xs text-slate-400">
            <span className="font-medium text-slate-200">360° Polar LiDAR Scan</span>
            <span className="font-mono-tabular">Range 22.0 m · 48 beams</span>
          </div>
          <div className="flex items-center justify-center border border-slate-800 bg-[#090d14] p-3">
            <canvas
              ref={radarCanvasRef}
              width={320}
              height={320}
              className="max-w-full"
            />
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-400 font-mono-tabular">
            <span className="text-cyan-400">Nominal &gt; 9.5m</span>
            <span aria-hidden="true">·</span>
            <span className="text-amber-400">Caution 4.8–9.5m</span>
            <span aria-hidden="true">·</span>
            <span className="text-red-400">Critical &lt; 4.8m</span>
          </div>
        </div>

        {/* Right: Tracked Detections Table */}
        <div className="flex flex-col lg:col-span-7">
          <div className="mb-3 flex items-center justify-between text-xs text-slate-400">
            <span className="font-medium text-slate-200">Tracked Objects in Sensor Horizon</span>
            <span className="font-mono-tabular">
              {telemetry ? `${telemetry.detectedCount} targets · ${telemetry.criticalThreatCount} critical` : 'Waiting for telemetry'}
            </span>
          </div>

          <div className="flex-1 overflow-auto border border-slate-800 bg-[#090d14]">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="px-3 py-2.5 font-medium">Object</th>
                  <th className="px-3 py-2.5 font-medium">Class</th>
                  <th className="px-3 py-2.5 font-medium text-right">Range</th>
                  <th className="px-3 py-2.5 font-medium text-right">Bearing</th>
                  <th className="px-3 py-2.5 font-medium text-right">Conf.</th>
                  <th className="px-3 py-2.5 font-medium text-right">LPLC2</th>
                  <th className="px-3 py-2.5 font-medium">State</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 font-mono-tabular">
                {telemetry && telemetry.detections.length > 0 ? (
                  telemetry.detections.map((det) => (
                    <tr key={det.id} className="hover:bg-slate-900/60">
                      <td className="px-3 py-2 font-sans text-slate-100">{det.label}</td>
                      <td className="px-3 py-2 text-slate-400">{det.kind.replace('_', ' ')}</td>
                      <td className="px-3 py-2 text-right text-slate-100">{det.distanceM.toFixed(1)} m</td>
                      <td className="px-3 py-2 text-right text-slate-300">
                        {det.bearingDeg > 0 ? `+${det.bearingDeg}°` : `${det.bearingDeg}°`}
                      </td>
                      <td className="px-3 py-2 text-right text-slate-300">
                        {Math.round(det.confidence * 100)}%
                      </td>
                      <td
                        className={`px-3 py-2 text-right font-semibold ${
                          det.lplc2Threat >= 0.52
                            ? 'text-red-400'
                            : det.lplc2Threat >= 0.24
                              ? 'text-amber-300'
                              : 'text-slate-400'
                        }`}
                      >
                        {det.lplc2Threat.toFixed(2)}
                      </td>
                      <td className="px-3 py-2 font-sans">
                        {det.threatLevel === 'critical' ? (
                          <span className="font-medium text-red-400">Critical</span>
                        ) : det.threatLevel === 'caution' ? (
                          <span className="font-medium text-amber-300">Caution</span>
                        ) : (
                          <span className="text-emerald-400">Nominal</span>
                        )}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={7} className="px-4 py-8 text-center font-sans text-slate-500">
                      <Crosshair className="mx-auto mb-2 h-5 w-5 text-slate-600" />
                      No objects inside active 30 m sensor radius.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
