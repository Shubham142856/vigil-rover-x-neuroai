import React from 'react';
import { X, RefreshCw, Cpu } from 'lucide-react';
import type {
  NeuroBenchmarksPayload,
  NeuroInferResponse,
  NeuroModelId,
  PlannerEvaluateResponse,
  TelemetryFrame,
  TelemetryHistoryPoint,
} from '../shared/types.ts';

interface TelemetryDrawerProps {
  telemetry: TelemetryFrame | null;
  history: TelemetryHistoryPoint[];
  backendPlan: PlannerEvaluateResponse | null;
  plannerLoading: boolean;
  neuroInference: NeuroInferResponse | null;
  activeNeuroModel: NeuroModelId;
  benchmarks: NeuroBenchmarksPayload | null;
  onSelectNeuroModel: (id: NeuroModelId) => void;
  onRequestBackendPlan: () => void;
  onClose: () => void;
}

const MODEL_OPTIONS: Array<{ id: NeuroModelId; label: string; short: string }> = [
  { id: 'p710_bio_modular', label: 'P7.10 Bio-Modular 316n (FAFB-v783)', short: 'P7.10 316n' },
  { id: 'e3_relational', label: 'P7.12 E_learned_relational', short: 'E3 Relational' },
  { id: 'e3_conventional', label: 'P7.12 Control Conventional', short: 'E3 Conv.' },
  { id: 'e3_random_enc', label: 'P7.12 Control Random Enc', short: 'E3 Rand Enc' },
];

function buildPolyline(
  points: TelemetryHistoryPoint[],
  accessor: (p: TelemetryHistoryPoint) => number,
  maxVal: number,
  width: number,
  height: number,
): string {
  if (points.length < 2) return '';
  return points
    .map((p, idx) => {
      const x = (idx / (points.length - 1)) * width;
      const norm = Math.max(0, Math.min(1, accessor(p) / maxVal));
      const y = height - norm * (height - 14) - 7;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

export const TelemetryDrawer: React.FC<TelemetryDrawerProps> = ({
  telemetry,
  history,
  backendPlan,
  plannerLoading,
  neuroInference,
  activeNeuroModel,
  benchmarks,
  onSelectNeuroModel,
  onRequestBackendPlan,
  onClose,
}) => {
  const chartW = 460;
  const chartH = 128;

  const speedPoints = buildPolyline(history, (p) => Math.abs(p.speed), 5, chartW, chartH);
  const clearancePoints = buildPolyline(history, (p) => Math.min(8, p.clearance), 8, chartW, chartH);
  const threatPoints = buildPolyline(history, (p) => p.threat, 1, chartW, chartH);

  const activeModelMeta = benchmarks?.loadedModels.find((m) => m.id === activeNeuroModel);

  return (
    <div
      className="fixed inset-x-4 top-16 bottom-24 z-30 mx-auto flex max-w-6xl flex-col border border-slate-800 bg-[#0b0f17] text-slate-100 shadow-2xl"
      role="dialog"
      aria-label="NeuroAI Inference, Telemetry and Kinematics"
    >
      <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
        <div>
          <h2 className="font-display text-lg font-semibold tracking-tight text-slate-100">
            NeuroAI Live Weights, Connectome Firing & Kinematics
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Real-time forward passes on loaded .npz weights from shubham142856/vigil-rover-x-neuroai alongside rover kinematics
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onRequestBackendPlan}
            disabled={plannerLoading}
            className="inline-flex items-center gap-1.5 border border-cyan-700/80 bg-cyan-950/60 px-3 py-1.5 text-xs font-medium text-cyan-200 transition-colors hover:bg-cyan-900/70 disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${plannerLoading ? 'animate-spin' : ''}`} />
            Verify A* on Backend
          </button>
          <button
            type="button"
            onClick={onClose}
            className="inline-flex items-center gap-1.5 border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-slate-500 hover:text-white whitespace-nowrap shrink-0"
          >
            <X className="h-3.5 w-3.5" />
            Return to 3D
          </button>
        </div>
      </div>

      <div className="flex-1 space-y-6 overflow-y-auto p-6">
        {/* === LIVE TRAINED NEUROAI INFERENCE PANEL === */}
        <section className="border border-slate-800 bg-[#090d14] p-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-cyan-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-slate-100">
                  Live Trained Neural Policy Inference (POST /api/neuroai/infer)
                </div>
                <div className="font-mono-tabular text-[11px] text-slate-400">
                  Weights: {neuroInference?.weightFile ?? activeModelMeta?.weightFile ?? 'loading...'}
                  {activeModelMeta ? ` · ${activeModelMeta.architecture}` : ''}
                </div>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-1">
              {MODEL_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onSelectNeuroModel(opt.id)}
                  className={`px-2.5 py-1 text-[11px] font-medium border transition-colors whitespace-nowrap ${
                    activeNeuroModel === opt.id
                      ? 'border-cyan-500/70 bg-cyan-950/60 text-cyan-300'
                      : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:text-slate-100'
                  }`}
                >
                  {opt.short}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Action Score Table */}
            <div className="lg:col-span-7">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-200">
                  Model Action Risk & Utility Distribution
                </span>
                <span className="font-mono-tabular text-[11px] text-slate-400">
                  Decision:{' '}
                  <strong className="text-cyan-300">
                    {neuroInference?.recommendedAction ?? '—'}
                  </strong>
                  {' · '}
                  Latency:{' '}
                  <strong
                    className={
                      (neuroInference?.inferenceMs ?? 0) < 50 ? 'text-emerald-400' : 'text-amber-300'
                    }
                  >
                    {neuroInference ? `${neuroInference.inferenceMs.toFixed(2)} ms` : '—'}
                  </strong>{' '}
                  / 50 ms budget
                </span>
              </div>

              <div className="overflow-x-auto border border-slate-800 bg-[#0b0f17]">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="px-2.5 py-2 font-medium">Action</th>
                      <th className="px-2.5 py-2 font-medium text-right">p_risk</th>
                      <th className="px-2.5 py-2 font-medium text-right">pred_prog</th>
                      <th className="px-2.5 py-2 font-medium text-right">gain / dU</th>
                      <th className="px-2.5 py-2 font-medium text-right">Utility</th>
                      <th className="px-2.5 py-2 font-medium">5-Horizon / Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono-tabular">
                    {(neuroInference?.actions ?? []).map((act) => {
                      const isRec = neuroInference?.recommendedAction === act.action;
                      return (
                        <tr
                          key={act.action}
                          className={isRec ? 'bg-cyan-950/35' : 'hover:bg-slate-900/50'}
                        >
                          <td className="px-2.5 py-1.5 text-slate-100">
                            {act.action}
                            {isRec && (
                              <span className="ml-1.5 font-sans text-[10px] font-semibold text-cyan-400">
                                ACTIVE
                              </span>
                            )}
                          </td>
                          <td
                            className={`px-2.5 py-1.5 text-right ${
                              act.pRisk >= 0.45
                                ? 'text-red-400'
                                : act.pRisk >= 0.2
                                  ? 'text-amber-300'
                                  : 'text-emerald-400'
                            }`}
                          >
                            {act.pRisk.toFixed(3)}
                          </td>
                          <td className="px-2.5 py-1.5 text-right text-slate-200">
                            {act.predProg.toFixed(3)}
                          </td>
                          <td className="px-2.5 py-1.5 text-right text-slate-300">
                            {act.predGain.toFixed(3)}
                          </td>
                          <td className="px-2.5 py-1.5 text-right text-slate-100">
                            {act.utility.toFixed(3)}
                          </td>
                          <td className="px-2.5 py-1.5">
                            {act.horizons && act.horizons.length > 0 ? (
                              <div className="flex items-center gap-1">
                                {act.horizons.map((h, i) => (
                                  <div
                                    key={i}
                                    title={`Horizon ${i + 1}: ${h.toFixed(3)}`}
                                    className="h-3 w-4 bg-slate-800 overflow-hidden"
                                  >
                                    <div
                                      className={
                                        h >= 0.45
                                          ? 'h-full bg-red-500'
                                          : h >= 0.2
                                            ? 'h-full bg-amber-400'
                                            : 'h-full bg-emerald-500'
                                      }
                                      style={{ width: `${Math.min(100, Math.round(h * 100))}%` }}
                                    />
                                  </div>
                                ))}
                                {act.vetoed && (
                                  <span className="ml-1 font-sans text-[10px] text-red-400">
                                    VETO
                                  </span>
                                )}
                              </div>
                            ) : (
                              <span
                                className={`font-sans text-[11px] ${
                                  act.vetoed ? 'text-red-400' : 'text-emerald-400'
                                }`}
                              >
                                {act.vetoed ? 'Risk Vetoed' : 'Nominal'}
                              </span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                    {!neuroInference && (
                      <tr>
                        <td colSpan={6} className="px-3 py-5 text-center font-sans text-slate-500">
                          Waiting for live neural forward pass from backend...
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            {/* FAFB-v783 Connectome Firing Monitor / Phase E.3 Latent Strip */}
            <div className="lg:col-span-5 flex flex-col justify-between border border-slate-800 bg-[#0b0f17] p-3.5">
              {neuroInference?.connectomeActivity ? (
                <>
                  <div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-200">
                        FAFB-v783 Connectome Firing (316 Neurons)
                      </span>
                      <span className="font-mono-tabular text-[11px] text-slate-400">
                        Peak {neuroInference.connectomeActivity.peakActivation.toFixed(3)}
                      </span>
                    </div>
                    <div className="mt-3 space-y-2.5 text-xs">
                      {[
                        {
                          label: 'LC4 Looming Angular (104n)',
                          val: neuroInference.connectomeActivity.lc4Mean,
                          color: 'bg-cyan-400',
                        },
                        {
                          label: 'LPLC2 Radial Expansion (210n)',
                          val: neuroInference.connectomeActivity.lplc2Mean,
                          color: 'bg-amber-400',
                        },
                        {
                          label: 'DNp01 Giant Fiber Escape (2n)',
                          val: neuroInference.connectomeActivity.dnp01Mean,
                          color: 'bg-red-400',
                        },
                      ].map((pop) => (
                        <div key={pop.label}>
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-300">{pop.label}</span>
                            <span className="font-mono-tabular text-slate-200">
                              {pop.val.toFixed(3)}
                            </span>
                          </div>
                          <div className="mt-1 h-1.5 w-full bg-slate-800">
                            <div
                              className={`h-full ${pop.color} transition-all duration-150`}
                              style={{ width: `${Math.min(100, Math.max(2, pop.val * 100))}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="mt-4 border-t border-slate-800 pt-3">
                    <div className="mb-1.5 flex justify-between text-[11px] text-slate-400">
                      <span>Sampled Connectome Unit Activations (24 units)</span>
                      <span className="font-mono-tabular">1,513 Dale-Law edges</span>
                    </div>
                    <div className="flex h-12 items-end gap-0.5 bg-[#090d14] p-1 border border-slate-800/80">
                      {neuroInference.connectomeActivity.topSample.map((v, i) => (
                        <div
                          key={i}
                          className="flex-1 bg-cyan-400/85"
                          style={{ height: `${Math.min(100, Math.max(6, v * 100))}%` }}
                        />
                      ))}
                    </div>
                  </div>
                </>
              ) : (
                <>
                  <div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-200">
                        Phase E.3 Relational Latent Vector z_t (32-dim)
                      </span>
                      <span className="font-mono-tabular text-[11px] text-cyan-300">
                        ||z_t|| = {(neuroInference?.latentNorm ?? 0).toFixed(3)}
                      </span>
                    </div>
                    <p className="mt-1.5 text-[11px] text-slate-400">
                      Encodes 73-dim sensorimotor state [O_t(19), M_t(40), H_t(6), D_t(8)] through GELU + tanh weights before scoring 11-dim maneuver candidates.
                    </p>
                  </div>

                  <div className="mt-4 border-t border-slate-800 pt-3">
                    <div className="mb-1.5 flex justify-between text-[11px] text-slate-400">
                      <span>Latent Activations (24 / 32 dims, signed tanh)</span>
                      <span className="font-mono-tabular">[-1.0, +1.0]</span>
                    </div>
                    <div className="flex h-16 items-center gap-0.5 bg-[#090d14] px-1 border border-slate-800/80">
                      {(neuroInference?.latentSample ?? []).map((v, i) => {
                        const pct = Math.min(48, Math.max(4, Math.abs(v) * 48));
                        return (
                          <div key={i} className="relative flex-1 h-full">
                            <div
                              className={`absolute inset-x-0 ${
                                v >= 0 ? 'bg-cyan-400/85' : 'bg-amber-400/85'
                              }`}
                              style={
                                v >= 0
                                  ? { bottom: '50%', height: `${pct}%` }
                                  : { top: '50%', height: `${pct}%` }
                              }
                            />
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        </section>

        {/* Precision Metric Strip */}
        <div className="grid grid-cols-2 gap-4 border-b border-slate-800 pb-6 sm:grid-cols-3 lg:grid-cols-6">
          <div>
            <div className="text-xs text-slate-400">Ground Speed</div>
            <div className="mt-1 font-mono-tabular text-2xl font-semibold text-slate-100">
              {telemetry ? telemetry.speedMps.toFixed(2) : '0.00'}
              <span className="ml-1 text-xs font-normal text-slate-400">m/s</span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">Min Clearance</div>
            <div
              className={`mt-1 font-mono-tabular text-2xl font-semibold ${
                telemetry && telemetry.minClearanceM < 1.0
                  ? 'text-red-400'
                  : telemetry && telemetry.minClearanceM < 2.0
                    ? 'text-amber-300'
                    : 'text-emerald-400'
              }`}
            >
              {telemetry ? telemetry.minClearanceM.toFixed(2) : '0.00'}
              <span className="ml-1 text-xs font-normal text-slate-400">m</span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">LPLC2 Threat</div>
            <div
              className={`mt-1 font-mono-tabular text-2xl font-semibold ${
                telemetry && telemetry.lplc2PeakThreat >= 0.52
                  ? 'text-red-400'
                  : telemetry && telemetry.lplc2PeakThreat >= 0.24
                    ? 'text-amber-300'
                    : 'text-cyan-300'
              }`}
            >
              {telemetry ? telemetry.lplc2PeakThreat.toFixed(2) : '0.00'}
              <span className="ml-1 text-xs font-normal text-slate-400">idx</span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">Pitch / Roll</div>
            <div className="mt-1 font-mono-tabular text-2xl font-semibold text-slate-100">
              {telemetry ? `${telemetry.pitchDeg.toFixed(1)}°` : '0.0°'}
              <span className="ml-1.5 text-xs font-normal text-slate-400">
                / {telemetry ? `${telemetry.rollDeg.toFixed(1)}°` : '0.0°'}
              </span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">Power Draw</div>
            <div className="mt-1 font-mono-tabular text-2xl font-semibold text-slate-100">
              {telemetry ? telemetry.powerDrawW.toFixed(0) : '0'}
              <span className="ml-1 text-xs font-normal text-slate-400">W</span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">Odometer</div>
            <div className="mt-1 font-mono-tabular text-2xl font-semibold text-slate-100">
              {telemetry ? telemetry.distanceTraveledM.toFixed(1) : '0.0'}
              <span className="ml-1 text-xs font-normal text-slate-400">m</span>
            </div>
          </div>
        </div>

        {/* Live Time-Series Charts */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div>
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">Velocity & Obstacle Clearance</span>
              <span className="font-mono-tabular text-slate-400">
                <span className="text-cyan-400">Speed (0–5 m/s)</span> ·{' '}
                <span className="text-emerald-400">Clearance (0–8 m)</span>
              </span>
            </div>
            <div className="border border-slate-800 bg-[#090d14] p-2">
              <svg viewBox={`0 0 ${chartW} ${chartH}`} className="h-32 w-full">
                {[0.25, 0.5, 0.75].map((f) => (
                  <line
                    key={f}
                    x1={0}
                    y1={chartH * f}
                    x2={chartW}
                    y2={chartH * f}
                    stroke="#1e293b"
                    strokeDasharray="3 3"
                  />
                ))}
                {clearancePoints && (
                  <polyline
                    fill="none"
                    stroke="#10b981"
                    strokeWidth="2"
                    points={clearancePoints}
                  />
                )}
                {speedPoints && (
                  <polyline
                    fill="none"
                    stroke="#06b6d4"
                    strokeWidth="2"
                    points={speedPoints}
                  />
                )}
              </svg>
            </div>
          </div>

          <div>
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">EMD-LPLC2 Looming Threat Index</span>
              <span className="font-mono-tabular text-slate-400">
                Evasion threshold 0.52 · Scale 0.00–1.00
              </span>
            </div>
            <div className="border border-slate-800 bg-[#090d14] p-2">
              <svg viewBox={`0 0 ${chartW} ${chartH}`} className="h-32 w-full">
                <line
                  x1={0}
                  y1={chartH - 0.52 * (chartH - 14) - 7}
                  x2={chartW}
                  y2={chartH - 0.52 * (chartH - 14) - 7}
                  stroke="#ef4444"
                  strokeOpacity="0.45"
                  strokeDasharray="4 4"
                />
                {threatPoints && (
                  <polyline
                    fill="none"
                    stroke="#f59e0b"
                    strokeWidth="2"
                    points={threatPoints}
                  />
                )}
              </svg>
            </div>
          </div>
        </div>

        {/* Swept-Footprint Turn Checker Table + Backend Verification Output */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-8">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">
                Swept-Footprint Turn Checker Candidates
              </span>
              <span className="font-mono-tabular text-slate-400">
                Active selection: {telemetry?.selectedAction ?? '—'}
              </span>
            </div>
            <div className="overflow-x-auto border border-slate-800 bg-[#090d14]">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="px-3 py-2 font-medium">Maneuver</th>
                    <th className="px-3 py-2 font-medium">Swept Free</th>
                    <th className="px-3 py-2 font-medium text-right">Est. Clearance</th>
                    <th className="px-3 py-2 font-medium text-right">Utility Score</th>
                    <th className="px-3 py-2 font-medium">Constraint Check</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 font-mono-tabular">
                  {(telemetry?.candidates ?? []).map((cand) => {
                    const isSelected = telemetry?.selectedAction === cand.action;
                    return (
                      <tr
                        key={cand.action}
                        className={isSelected ? 'bg-cyan-950/35' : 'hover:bg-slate-900/50'}
                      >
                        <td className="px-3 py-2 text-slate-100">
                          {cand.action}
                          {isSelected && (
                            <span className="ml-2 font-sans text-[11px] font-medium text-cyan-400">
                              Selected
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2 font-sans">
                          {cand.sweptFree ? (
                            <span className="text-emerald-400">Clear</span>
                          ) : (
                            <span className="text-red-400">Blocked</span>
                          )}
                        </td>
                        <td className="px-3 py-2 text-right text-slate-200">
                          {cand.estimatedClearanceM.toFixed(2)} m
                        </td>
                        <td className="px-3 py-2 text-right text-slate-200">
                          {cand.score.toFixed(2)}
                        </td>
                        <td className="px-3 py-2 text-slate-400">
                          {cand.rejectedBy ?? 'Nominal envelope'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="flex flex-col lg:col-span-4">
            <div className="mb-2 text-xs font-medium text-slate-200">
              Backend API Planner Verification
            </div>
            <div className="flex-1 border border-slate-800 bg-[#090d14] p-4 text-xs">
              {backendPlan ? (
                <div className="space-y-3 font-mono-tabular">
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Recommended Action</span>
                    <span className="font-semibold text-cyan-300">
                      {backendPlan.recommendedAction}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">A* Path Length</span>
                    <span className="text-slate-100">{backendPlan.pathLengthM.toFixed(2)} m</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">A* Waypoint Nodes</span>
                    <span className="text-slate-100">{backendPlan.path.length} nodes</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Server Compute Time</span>
                    <span className="text-emerald-400">{backendPlan.computeTimeMs.toFixed(2)} ms</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">LPLC2 Threat Peak</span>
                    <span className="text-amber-300">{backendPlan.lplc2PeakThreat.toFixed(3)}</span>
                  </div>
                  <div className="border-t border-slate-800 pt-2 font-sans text-[11px] text-slate-400">
                    Endpoint: POST /api/planner/evaluate · Last synced{' '}
                    {new Date(backendPlan.computedAt).toLocaleTimeString()}
                  </div>
                </div>
              ) : (
                <div className="flex h-full flex-col justify-between text-slate-400">
                  <p>
                    Click <strong className="text-slate-200">Verify A* on Backend</strong> or click any point on the 3D terrain to execute the server-side A* pathfinder and footprint checker via <code className="text-cyan-300">/api/planner/evaluate</code>.
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
