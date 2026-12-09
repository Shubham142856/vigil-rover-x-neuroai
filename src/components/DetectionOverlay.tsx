import React from 'react';
import type { DetectedObject } from '../shared/types.ts';

interface DetectionOverlayProps {
  detections: DetectedObject[];
  visible: boolean;
}

const KIND_LABELS: Record<DetectedObject['kind'], string> = {
  boulder: 'BOULDER',
  ridge: 'RIDGE',
  habitat: 'HABITAT',
  solar_array: 'SOLAR',
  relay_dish: 'RELAY',
  cargo_module: 'CARGO',
  landing_pad: 'PAD',
  moving_hazard: 'MOVING HAZARD',
  waypoint_beacon: 'WAYPOINT',
};

export const DetectionOverlay: React.FC<DetectionOverlayProps> = ({ detections, visible }) => {
  if (!visible) return null;

  // Limit HUD screen brackets to the top 6 clearest in-view detections to keep the viewport crisp
  const projected = detections
    .filter(
      (d) =>
        d.inCameraFov &&
        d.screenX !== undefined &&
        d.screenY !== undefined &&
        d.screenW !== undefined &&
        d.screenH !== undefined &&
        d.distanceM <= 26,
    )
    .slice(0, 6);

  return (
    <div className="pointer-events-none absolute inset-0 z-10 overflow-hidden" aria-hidden="true">
      {projected.map((det) => {
        const borderColor =
          det.threatLevel === 'critical'
            ? '#ef4444'
            : det.threatLevel === 'caution'
              ? '#f59e0b'
              : det.kind === 'waypoint_beacon'
                ? '#10b981'
                : '#06b6d4';

        const textColor =
          det.threatLevel === 'critical'
            ? 'text-red-400'
            : det.threatLevel === 'caution'
              ? 'text-amber-300'
              : det.kind === 'waypoint_beacon'
                ? 'text-emerald-300'
                : 'text-cyan-300';

        return (
          <div
            key={det.id}
            className="absolute"
            style={{
              transform: `translate3d(${det.screenX}px, ${det.screenY}px, 0)`,
              width: `${det.screenW}px`,
              height: `${det.screenH}px`,
              border:
                det.threatLevel === 'critical'
                  ? '1px solid rgba(239, 68, 68, 0.72)'
                  : undefined,
              backgroundColor:
                det.threatLevel === 'critical'
                  ? 'rgba(239, 68, 68, 0.08)'
                  : undefined,
            }}
          >
            {/* Four corner reticle ticks */}
            <div
              className="absolute top-0 left-0 h-2.5 w-2.5 border-t-2 border-l-2"
              style={{ borderColor }}
            />
            <div
              className="absolute top-0 right-0 h-2.5 w-2.5 border-t-2 border-r-2"
              style={{ borderColor }}
            />
            <div
              className="absolute bottom-0 left-0 h-2.5 w-2.5 border-b-2 border-l-2"
              style={{ borderColor }}
            />
            <div
              className="absolute bottom-0 right-0 h-2.5 w-2.5 border-b-2 border-r-2"
              style={{ borderColor }}
            />

            {/* Compact telemetry tag above bracket */}
            <div
              className="absolute -top-5 left-0 flex items-center gap-1.5 whitespace-nowrap px-1.5 py-0.5 text-[10px] font-mono-tabular leading-none border"
              style={{
                backgroundColor: 'rgba(9, 12, 18, 0.88)',
                borderColor: det.threatLevel === 'critical' ? 'rgba(239,68,68,0.6)' : 'rgba(51,65,85,0.6)',
              }}
            >
              <span className={`font-semibold ${textColor}`}>{KIND_LABELS[det.kind]}</span>
              <span className="text-slate-500">·</span>
              <span className="text-slate-100">{det.distanceM.toFixed(1)}m</span>
              {det.lplc2Threat >= 0.2 && (
                <>
                  <span className="text-slate-500">·</span>
                  <span className={det.lplc2Threat >= 0.52 ? 'text-red-400 font-semibold' : 'text-amber-300'}>
                    Risk: {det.lplc2Threat.toFixed(2)}
                  </span>
                </>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
};
