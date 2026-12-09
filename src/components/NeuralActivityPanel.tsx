import React from 'react';
import { Activity } from 'lucide-react';
import type { TelemetryFrame, TelemetryHistoryPoint } from '../shared/types.ts';

interface NeuralActivityPanelProps {
  history: TelemetryHistoryPoint[];
  telemetry: TelemetryFrame | null;
}

const CHANNELS = [
  {
    key: 't4t5' as const,
    title: 'T4/T5',
    subtitle: '(Motion)',
    stroke: '#22d3ee',
    fill: 'rgba(34, 211, 238, 0.14)',
    textClass: 'text-cyan-300',
  },
  {
    key: 'looming' as const,
    title: 'LC4/LPLC2',
    subtitle: '(Looming)',
    stroke: '#f59e0b',
    fill: 'rgba(245, 158, 11, 0.14)',
    textClass: 'text-amber-300',
  },
  {
    key: 'cxHeading' as const,
    title: 'CX',
    subtitle: '(Heading)',
    stroke: '#a78bfa',
    fill: 'rgba(167, 139, 250, 0.14)',
    textClass: 'text-violet-300',
  },
  {
    key: 'dnReadout' as const,
    title: 'DN',
    subtitle: '(Readout)',
    stroke: '#f43f5e',
    fill: 'rgba(244, 63, 94, 0.14)',
    textClass: 'text-rose-400',
  },
];

function buildSparkPath(
  points: TelemetryHistoryPoint[],
  key: 't4t5' | 'looming' | 'cxHeading' | 'dnReadout',
  w: number,
  h: number,
): { line: string; area: string } {
  if (points.length < 2) {
    return { line: '', area: '' };
  }
  const coords = points.map((p, idx) => {
    const x = (idx / (points.length - 1)) * w;
    const val = Math.max(0, Math.min(1, p[key]));
    const y = h - 4 - val * (h - 10);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const line = coords.join(' ');
  const area = `0,${h} ${line} ${w},${h}`;
  return { line, area };
}

export const NeuralActivityPanel: React.FC<NeuralActivityPanelProps> = ({
  history,
  telemetry,
}) => {
  const latestMap = {
    t4t5: telemetry?.t4t5MotionActivity ?? 0,
    looming: telemetry?.loomingActivity ?? 0,
    cxHeading: telemetry?.cxHeadingActivity ?? 0,
    dnReadout: telemetry?.dnReadoutActivity ?? 0,
  };

  return (
    <div className="flex h-full flex-col border border-slate-800/90 bg-[#0b1018] p-2.5">
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-slate-200">
          <Activity className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
          <span>Circuit Activity</span>
          <span className="font-normal text-slate-400">(Real-Time)</span>
        </div>
        <span className="font-mono-tabular text-[10px] text-slate-500">
          4-Circuit Drosophila Readout
        </span>
      </div>

      <div className="grid flex-1 grid-cols-4 gap-2 min-h-0">
        {CHANNELS.map((ch) => {
          const { line, area } = buildSparkPath(history, ch.key, 120, 66);
          const curVal = latestMap[ch.key];
          return (
            <div
              key={ch.key}
              className="flex flex-col justify-between border border-slate-800/80 bg-[#080c13] p-1.5 min-w-0"
            >
              <div className="flex items-baseline justify-between gap-1">
                <div className="truncate leading-tight">
                  <div className={`text-[10px] font-semibold ${ch.textClass}`}>
                    {ch.title}
                  </div>
                  <div className="text-[9px] text-slate-500">{ch.subtitle}</div>
                </div>
                <span className="font-mono-tabular text-[10px] text-slate-200 shrink-0">
                  {curVal.toFixed(2)}
                </span>
              </div>

              <svg
                viewBox="0 0 120 66"
                preserveAspectRatio="none"
                className="mt-1 h-[62px] w-full"
              >
                <line x1="0" y1="22" x2="120" y2="22" stroke="#1e293b" strokeDasharray="2 2" />
                <line x1="0" y1="44" x2="120" y2="44" stroke="#1e293b" strokeDasharray="2 2" />
                {area && <polygon points={area} fill={ch.fill} />}
                {line && (
                  <polyline
                    fill="none"
                    stroke={ch.stroke}
                    strokeWidth="1.6"
                    strokeLinejoin="round"
                    points={line}
                  />
                )}
              </svg>
            </div>
          );
        })}
      </div>
    </div>
  );
};
