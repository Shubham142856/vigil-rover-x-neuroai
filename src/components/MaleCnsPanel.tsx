import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Network, X, Crosshair, Layers, Activity, Cpu } from 'lucide-react';
import type {
  MaleCnsGraphNode,
  MaleCnsGraphVariant,
  MaleCnsPayload,
  MaleCnsVariantKey,
  TelemetryFrame,
} from '../shared/types.ts';

interface MaleCnsPanelProps {
  maleCns: MaleCnsPayload | null;
  telemetry: TelemetryFrame | null;
  onExpandConnectome: () => void;
}

const CIRCUIT_PALETTE: Record<string, string> = {
  t4t5_directional_motion: '#22d3ee', // Cyan (Motion)
  lobula_plate_relay: '#38bdf8', // Sky (Motion Relay)
  lc4_lplc2_looming: '#818cf8', // Indigo/Violet (Looming)
  central_complex_heading: '#e879f9', // Magenta (Heading)
  recurrent_temporal_memory: '#a78bfa', // Violet
  dynamic_predictive_belief: '#60a5fa', // Blue
  causal_active_perception: '#34d399', // Emerald
  descending_command_circuitry: '#2dd4bf', // Teal/Mint (Descending DN)
  vnc_ascending_feedback: '#fb7185', // Rose (VNC Readout)
};

function getGroupActivity(group: string, telemetry: TelemetryFrame | null): number {
  if (!telemetry) return 0.35;
  if (group === 't4t5_directional_motion' || group === 'lobula_plate_relay') {
    return telemetry.t4t5MotionActivity;
  }
  if (group === 'lc4_lplc2_looming') {
    return telemetry.loomingActivity;
  }
  if (group === 'central_complex_heading') {
    return telemetry.cxHeadingActivity;
  }
  if (group === 'descending_command_circuitry' || group === 'vnc_ascending_feedback') {
    return telemetry.dnReadoutActivity;
  }
  return (telemetry.t4t5MotionActivity + telemetry.loomingActivity) * 0.5;
}

function getBounds(nodes: MaleCnsGraphNode[]) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < nodes.length; i++) {
    const [x, y] = nodes[i].p;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  if (!Number.isFinite(minX)) {
    return { minX: -5.4, maxX: 5.6, minY: -2.6, maxY: 2.6 };
  }
  return {
    minX: minX - 0.35,
    maxX: maxX + 0.35,
    minY: minY - 0.3,
    maxY: maxY + 0.3,
  };
}

/**
 * Renders the genuine MaleCNS v1.0 Drosophila connectome strictly from real neuron body IDs,
 * 3D anatomical coordinates, and directed synaptic edges in `data/neuroai/malecns_graphs.json`.
 */
function renderRealConnectome(params: {
  canvas: HTMLCanvasElement;
  variant: MaleCnsGraphVariant;
  groupMeta: MaleCnsPayload['groupMeta'];
  telemetry: TelemetryFrame | null;
  maxEdges: number;
  baseNodeRadius: number;
  degreeMap: Float32Array;
  maxDegree: number;
  selectedIndex: number | null;
}) {
  const {
    canvas,
    variant,
    groupMeta,
    telemetry,
    maxEdges,
    baseNodeRadius,
    degreeMap,
    maxDegree,
    selectedIndex,
  } = params;

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = '#060a11';
  ctx.fillRect(0, 0, w, h);

  const nodes = variant.nodes;
  const edges = variant.edges_sampled;
  const bounds = getBounds(nodes);
  const spanX = Math.max(0.1, bounds.maxX - bounds.minX);
  const spanY = Math.max(0.1, bounds.maxY - bounds.minY);
  const padX = 16;
  const padY = 14;
  const mapX = (px: number) => padX + ((px - bounds.minX) / spanX) * (w - padX * 2);
  const mapY = (py: number) => padY + ((bounds.maxY - py) / spanY) * (h - padY * 2);
  const cx = w * 0.5;
  const cy = h * 0.5;

  // Subtle ambient anatomical backdrop glow
  const grad = ctx.createRadialGradient(cx, cy, 6, cx, cy, w * 0.48);
  grad.addColorStop(0, 'rgba(34, 211, 238, 0.09)');
  grad.addColorStop(0.55, 'rgba(99, 102, 241, 0.04)');
  grad.addColorStop(1, 'rgba(6, 10, 17, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // 1. Curved directed synaptic tracts from real `edges_sampled` [fromIdx, toIdx, sign, weight]
  const edgeLimit = Math.min(maxEdges, edges.length);
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (let i = 0; i < edgeLimit; i++) {
    const [fromIdx, toIdx, sign, weight] = edges[i];
    const nA = nodes[fromIdx];
    const nB = nodes[toIdx];
    if (!nA || !nB) continue;

    const isHighlighted =
      selectedIndex !== null && (fromIdx === selectedIndex || toIdx === selectedIndex);
    if (selectedIndex !== null && !isHighlighted && i % 2 === 1) continue;

    const x1 = mapX(nA.p[0]);
    const y1 = mapY(nA.p[1]);
    const x2 = mapX(nB.p[0]);
    const y2 = mapY(nB.p[1]);

    // Gentle quadratic bend toward midline for clear biological tract bundling
    const mx = (x1 + x2) * 0.5;
    const my = (y1 + y2) * 0.5;
    const ctrlX = mx + (cx - mx) * 0.24;
    const ctrlY = my + (cy - my) * 0.24;

    const act = getGroupActivity(nA.g, telemetry);
    const wNorm = Math.min(1, Math.log1p(weight) / 7.2);
    const baseColor =
      sign < 0
        ? '#f43f5e'
        : CIRCUIT_PALETTE[nA.g] ?? groupMeta[nA.g]?.color ?? '#38bdf8';

    ctx.strokeStyle = baseColor;
    ctx.lineWidth = isHighlighted ? 1.55 : 0.45 + wNorm * 0.55;
    ctx.globalAlpha = isHighlighted
      ? 0.92
      : selectedIndex !== null
        ? 0.04
        : 0.055 + act * 0.14 + wNorm * 0.07;

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.quadraticCurveTo(ctrlX, ctrlY, x2, y2);
    ctx.stroke();
  }
  ctx.restore();

  // 2. Render every real neuron node scaled by true synaptic degree & live circuit firing
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    const color = CIRCUIT_PALETTE[n.g] ?? groupMeta[n.g]?.color ?? '#38bdf8';
    const act = getGroupActivity(n.g, telemetry);
    const degNorm = maxDegree > 0 ? Math.sqrt((degreeMap[i] ?? 0) / maxDegree) : 0;
    const nx = mapX(n.p[0]);
    const ny = mapY(n.p[1]);
    const r = baseNodeRadius * (0.68 + degNorm * 1.45 + act * 0.45);

    // Subtle soft glow halo for genuine high-degree hub neurons
    if (degNorm > 0.38 || i === selectedIndex) {
      ctx.fillStyle = color;
      ctx.globalAlpha = i === selectedIndex ? 0.42 : 0.12 + act * 0.14;
      ctx.beginPath();
      ctx.arc(nx, ny, r * (i === selectedIndex ? 3.2 : 2.3), 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = i === selectedIndex ? '#ffffff' : color;
    ctx.globalAlpha =
      selectedIndex !== null && i !== selectedIndex ? 0.35 + act * 0.3 : 0.45 + act * 0.55;
    ctx.beginPath();
    ctx.arc(nx, ny, i === selectedIndex ? r * 1.5 : r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function useDegreeMap(variant: MaleCnsGraphVariant | null) {
  return useMemo(() => {
    if (!variant) return { degreeMap: new Float32Array(0), maxDegree: 1 };
    const deg = new Float32Array(variant.nodes.length);
    for (let i = 0; i < variant.edges_sampled.length; i++) {
      const [u, v] = variant.edges_sampled[i];
      if (u >= 0 && u < deg.length) deg[u] += 1;
      if (v >= 0 && v < deg.length) deg[v] += 1;
    }
    let maxD = 1;
    for (let i = 0; i < deg.length; i++) {
      if (deg[i] > maxD) maxD = deg[i];
    }
    return { degreeMap: deg, maxDegree: maxD };
  }, [variant]);
}

export const MaleCnsPanel: React.FC<MaleCnsPanelProps> = ({
  maleCns,
  telemetry,
  onExpandConnectome,
}) => {
  const mode3 = maleCns?.mode3 ?? null;
  const neurons = mode3?.n_nodes ?? 1674;
  const directedEdges = mode3?.n_edges ?? 35057;
  const t4t5Count = mode3?.group_counts.t4t5_directional_motion ?? 160;
  const readoutDn = mode3?.n_readout ?? 731;

  return (
    <div className="flex h-full flex-col border border-slate-800/90 bg-[#0a0f17] p-2.5">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-slate-200 min-w-0">
          <Network className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
          <span className="truncate">MaleCNS Connectome</span>
          <span className="font-normal text-slate-400 shrink-0">(Mode 3)</span>
        </div>
        <button
          type="button"
          onClick={onExpandConnectome}
          className="text-[10px] font-medium text-cyan-400 hover:text-cyan-300 transition-colors whitespace-nowrap shrink-0"
        >
          Inspect Graph
        </button>
      </div>

      <div className="grid flex-1 grid-cols-12 gap-2.5 min-h-0">
        {/* Real Anatomical MaleCNS Mode 3 Diagram generated directly from malecns_graphs.json */}
        <button
          type="button"
          onClick={onExpandConnectome}
          title="Click to open interactive MaleCNS neuron & synapse explorer"
          className="col-span-8 relative flex items-center justify-center overflow-hidden border border-slate-800/90 bg-[#050911] hover:border-cyan-500/50 transition-colors"
        >
          <img
            src="/assets/malecns_mode3_anatomical.svg"
            alt="Real MaleCNS v1.0 Mode 3 Anatomical Connectome Diagram (1,674 neurons, 35,057 directed edges)"
            className="h-full w-full object-contain"
          />
          {/* Subtle live circuit firing bar strip along bottom edge */}
          <div className="pointer-events-none absolute inset-x-1.5 bottom-1 flex items-center gap-1.5 bg-[#050911]/85 px-1.5 py-0.5 text-[9px] font-mono-tabular text-slate-300">
            <span className="inline-flex items-center gap-1 text-cyan-300">
              <span className="h-1.5 w-1.5 rounded-full bg-cyan-400" />
              M {(telemetry?.t4t5MotionActivity ?? 0).toFixed(2)}
            </span>
            <span className="inline-flex items-center gap-1 text-indigo-300">
              <span className="h-1.5 w-1.5 rounded-full bg-indigo-400" />
              L {(telemetry?.loomingActivity ?? 0).toFixed(2)}
            </span>
            <span className="inline-flex items-center gap-1 text-fuchsia-300">
              <span className="h-1.5 w-1.5 rounded-full bg-fuchsia-400" />
              CX {(telemetry?.cxHeadingActivity ?? 0).toFixed(2)}
            </span>
            <span className="inline-flex items-center gap-1 text-teal-300">
              <span className="h-1.5 w-1.5 rounded-full bg-teal-400" />
              DN {(telemetry?.dnReadoutActivity ?? 0).toFixed(2)}
            </span>
          </div>
        </button>

        {/* Exact Anatomical Statistics */}
        <div className="col-span-4 flex flex-col justify-center space-y-1.5 text-[10.5px] font-mono-tabular">
          <div className="flex items-center justify-between border-b border-slate-800/70 pb-1">
            <span className="font-sans text-slate-400">Neurons</span>
            <span className="font-semibold text-slate-100">{neurons.toLocaleString()}</span>
          </div>
          <div className="flex items-center justify-between border-b border-slate-800/70 pb-1">
            <span className="font-sans text-slate-400">Edges</span>
            <span className="font-semibold text-cyan-300">{directedEdges.toLocaleString()}</span>
          </div>
          <div className="flex items-center justify-between border-b border-slate-800/70 pb-1">
            <span className="font-sans text-slate-400">T4/T5</span>
            <span className="font-semibold text-teal-300">{t4t5Count.toLocaleString()}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="font-sans text-slate-400">DN Readout</span>
            <span className="font-semibold text-fuchsia-300">{readoutDn.toLocaleString()}</span>
          </div>
        </div>
      </div>
    </div>
  );
};

interface MaleCnsDrawerProps {
  maleCns: MaleCnsPayload | null;
  telemetry: TelemetryFrame | null;
  onClose: () => void;
}

export const MaleCnsDrawer: React.FC<MaleCnsDrawerProps> = ({
  maleCns,
  telemetry,
  onClose,
}) => {
  const fullCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [selectedVariantKey, setSelectedVariantKey] = useState<MaleCnsVariantKey>('mode3');
  const [selectedNodeIdx, setSelectedNodeIdx] = useState<number | null>(null);

  const activeVariant = useMemo(() => {
    if (!maleCns) return null;
    return maleCns.variants?.[selectedVariantKey] ?? maleCns.mode3;
  }, [maleCns, selectedVariantKey]);

  const { degreeMap, maxDegree } = useDegreeMap(activeVariant);

  useEffect(() => {
    setSelectedNodeIdx(null);
  }, [selectedVariantKey]);

  useEffect(() => {
    if (!fullCanvasRef.current || !maleCns || !activeVariant) return;
    renderRealConnectome({
      canvas: fullCanvasRef.current,
      variant: activeVariant,
      groupMeta: maleCns.groupMeta,
      telemetry,
      maxEdges: 2400,
      baseNodeRadius: activeVariant.n_nodes > 3500 ? 1.45 : 2.05,
      degreeMap,
      maxDegree,
      selectedIndex: selectedNodeIdx,
    });
  }, [maleCns, activeVariant, telemetry, degreeMap, maxDegree, selectedNodeIdx]);

  // Interactive click-to-inspect real MaleCNS neuron ID and synaptic connections
  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!fullCanvasRef.current || !activeVariant) return;
    const rect = fullCanvasRef.current.getBoundingClientRect();
    const clickX = ((e.clientX - rect.left) / rect.width) * fullCanvasRef.current.width;
    const clickY = ((e.clientY - rect.top) / rect.height) * fullCanvasRef.current.height;

    const nodes = activeVariant.nodes;
    const bounds = getBounds(nodes);
    const spanX = Math.max(0.1, bounds.maxX - bounds.minX);
    const spanY = Math.max(0.1, bounds.maxY - bounds.minY);
    const padX = 16;
    const padY = 14;
    const w = fullCanvasRef.current.width;
    const h = fullCanvasRef.current.height;

    let bestIdx = -1;
    let bestDistSq = 18 * 18;
    for (let i = 0; i < nodes.length; i++) {
      const nx = padX + ((nodes[i].p[0] - bounds.minX) / spanX) * (w - padX * 2);
      const ny = padY + ((bounds.maxY - nodes[i].p[1]) / spanY) * (h - padY * 2);
      const d2 = (nx - clickX) ** 2 + (ny - clickY) ** 2;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestIdx = i;
      }
    }
    setSelectedNodeIdx(bestIdx >= 0 ? bestIdx : null);
  };

  const inspectedNeuron = useMemo(() => {
    if (selectedNodeIdx === null || !activeVariant) return null;
    const node = activeVariant.nodes[selectedNodeIdx];
    if (!node) return null;
    let inEdges = 0;
    let outEdges = 0;
    let totalSynWeight = 0;
    for (let i = 0; i < activeVariant.edges_sampled.length; i++) {
      const [u, v, , weight] = activeVariant.edges_sampled[i];
      if (u === selectedNodeIdx) {
        outEdges++;
        totalSynWeight += weight;
      } else if (v === selectedNodeIdx) {
        inEdges++;
        totalSynWeight += weight;
      }
    }
    return { node, inEdges, outEdges, totalSynWeight };
  }, [selectedNodeIdx, activeVariant]);

  return (
    <div
      className="fixed inset-x-4 top-14 bottom-4 z-30 mx-auto flex max-w-6xl flex-col border border-slate-800 bg-[#0b0f17] text-slate-100 shadow-2xl"
      role="dialog"
      aria-label="SYNAPSE MaleCNS v1.0 Anatomical Connectome Explorer"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-6 py-4">
        <div>
          <h2 className="font-display text-lg font-semibold tracking-tight text-slate-100">
            SYNAPSE · MaleCNS v1.0 Anatomical Connectome
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Rendered directly from real neuron body IDs and directed synaptic edges in{' '}
            <span className="font-mono text-cyan-300">malecns_graphs.json</span> ({maleCns?.source ?? 'male-cns:v1.0'})
          </p>
        </div>
        <div className="flex items-center gap-2">
          {/* Interactive Real Graph Variant Switcher */}
          <div className="flex items-center border border-slate-800 bg-[#080c13] p-0.5 text-[11px]">
            {(
              [
                { key: 'mode3', label: 'Mode 3 (1,674n)' },
                { key: 'mode2', label: 'Mode 2 (5,177n)' },
                { key: 'relay_restored_3147', label: 'Relay-Restored (3,147n)' },
              ] as const
            ).map((v) => (
              <button
                key={v.key}
                type="button"
                onClick={() => setSelectedVariantKey(v.key)}
                className={`px-2.5 py-1 font-medium transition-colors ${
                  selectedVariantKey === v.key
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/50'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                {v.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onClose}
            className="inline-flex items-center gap-1.5 border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
            Return to 3D
          </button>
        </div>
      </div>

      {maleCns && activeVariant && (
        <div className="flex-1 space-y-6 overflow-y-auto p-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Large Real MaleCNS Graph Canvas (Click any neuron to inspect real Body ID) */}
            <div className="lg:col-span-8 flex flex-col">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium text-slate-200">
                  {activeVariant.label} — <span className="font-mono text-slate-400">{activeVariant.name}</span>
                </span>
                <span className="font-mono-tabular text-slate-400">
                  {activeVariant.n_nodes.toLocaleString()} neurons ·{' '}
                  {activeVariant.n_edges.toLocaleString()} directed edges (min_syn={activeVariant.min_syn})
                </span>
              </div>

              <div className="relative border border-slate-800 bg-[#060a11] p-2">
                <canvas
                  ref={fullCanvasRef}
                  width={820}
                  height={360}
                  onClick={handleCanvasClick}
                  className="h-auto w-full cursor-crosshair"
                />
                <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-400 px-1">
                  <span className="inline-flex items-center gap-1.5">
                    <Crosshair className="h-3 w-3 text-cyan-400" />
                    Click any neuron to inspect real MaleCNS Body ID &amp; synaptic pathways
                  </span>
                  <span>
                    Showing top {activeVariant.edges_sampled.length.toLocaleString()} weighted directed edges ·{' '}
                    Excitatory by circuit / Inhibitory in crimson
                  </span>
                </div>
              </div>

              {/* Selected Neuron Real Inspector Bar */}
              {inspectedNeuron && (
                <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3 border border-cyan-500/40 bg-cyan-950/20 px-3.5 py-2 text-xs font-mono-tabular">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                    <span className="font-semibold text-cyan-300">
                      Neuron Body ID #{inspectedNeuron.node.id}
                    </span>
                    <span className="font-sans text-slate-200">
                      {maleCns.groupMeta[inspectedNeuron.node.g]?.label ?? inspectedNeuron.node.g}
                    </span>
                    <span className="text-slate-400">
                      3D Pos: ({inspectedNeuron.node.p[0].toFixed(2)}, {inspectedNeuron.node.p[1].toFixed(2)},{' '}
                      {inspectedNeuron.node.p[2].toFixed(2)})
                    </span>
                  </div>
                  <div className="flex items-center gap-3 text-[11px]">
                    <span className="text-emerald-300">Out: {inspectedNeuron.outEdges}</span>
                    <span className="text-sky-300">In: {inspectedNeuron.inEdges}</span>
                    <span className="text-amber-300">
                      Sampled Synapses: {inspectedNeuron.totalSynWeight.toLocaleString()}
                    </span>
                    <button
                      type="button"
                      onClick={() => setSelectedNodeIdx(null)}
                      className="text-slate-400 hover:text-white underline font-sans"
                    >
                      Clear
                    </button>
                  </div>
                </div>
              )}

              {/* Circuit Group Breakdown */}
              <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5 text-[11px] text-slate-300">
                {Object.entries(activeVariant.group_counts).map(([gk, cnt]) => {
                  const meta = maleCns.groupMeta[gk];
                  const swatch = CIRCUIT_PALETTE[gk] ?? meta?.color ?? '#38bdf8';
                  return (
                    <span key={gk} className="inline-flex items-center gap-1.5">
                      <span
                        className="inline-block h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: swatch }}
                      />
                      <span>{meta?.label ?? gk}:</span>
                      <strong className="font-mono-tabular text-slate-100">{cnt.toLocaleString()}</strong>
                    </span>
                  );
                })}
              </div>
            </div>

            {/* Right Stats Column */}
            <div className="lg:col-span-4 space-y-4">
              {/* Anatomical Dataset Reference Table */}
              <div className="border border-slate-800 bg-[#090d14] p-4 text-xs">
                <div className="mb-2.5 flex items-center gap-1.5 font-semibold text-slate-100">
                  <Layers className="h-3.5 w-3.5 text-cyan-400" />
                  <span>Anatomical Dataset Overview</span>
                </div>
                <table className="w-full border-collapse text-left text-[11px]">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="pb-1.5 font-medium">Network</th>
                      <th className="pb-1.5 text-right font-medium">Neurons</th>
                      <th className="pb-1.5 text-right font-medium">Directed Edges</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono-tabular">
                    {(maleCns.anatomicalDatasets ?? []).map((row) => (
                      <tr key={row.id}>
                        <td className="py-1.5 font-sans text-slate-200">{row.network}</td>
                        <td className="py-1.5 text-right text-slate-100">
                          {row.neurons.toLocaleString()}
                        </td>
                        <td className="py-1.5 text-right text-cyan-300">
                          {row.directedEdges >= 1_000_000
                            ? `${(row.directedEdges / 1_000_000).toFixed(2)}M`
                            : row.directedEdges.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-2.5 text-[10px] leading-relaxed text-slate-400">
                  Note: The full MaleCNS v1.0 dataset contains approximately{' '}
                  <strong className="text-slate-200">124 million individual synapses</strong>, distinct from
                  the <strong className="text-slate-200">25.56 million</strong> directed neuron-to-neuron edges.
                </p>
              </div>

              {/* Active Variant Calibration Summary */}
              <div className="border border-slate-800 bg-[#090d14] p-4 text-xs">
                <div className="mb-2.5 flex items-center gap-1.5 font-semibold text-slate-100">
                  <Cpu className="h-3.5 w-3.5 text-cyan-400" />
                  <span>{activeVariant.label} Calibration</span>
                </div>
                <div className="space-y-2 font-mono-tabular">
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Sensory Inputs</span>
                    <span>{activeVariant.n_sensory.toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Readout (DN + VNC)</span>
                    <span className="text-fuchsia-300">{activeVariant.n_readout.toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Best Val Loss</span>
                    <span className="text-emerald-400">
                      {activeVariant.best_val_loss > 0
                        ? activeVariant.best_val_loss.toFixed(4)
                        : 'Untrained E.6 Audit'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Calibrated Brier</span>
                    <span className="text-cyan-300">
                      {activeVariant.val_brier_cal > 0 ? activeVariant.val_brier_cal.toFixed(4) : '—'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Calibrated ECE</span>
                    <span>
                      {activeVariant.val_ece_cal > 0 ? activeVariant.val_ece_cal.toFixed(4) : '—'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Mean Synaptic Gain g_ij</span>
                    <span>{activeVariant.g_ij_mean.toFixed(4)}</span>
                  </div>
                </div>
              </div>

              <div className="border border-slate-800 bg-[#090d14] p-4 text-xs">
                <div className="mb-2 flex items-center gap-1.5 font-semibold text-slate-100">
                  <Activity className="h-3.5 w-3.5 text-cyan-400" />
                  <span>E.6 Motion Transmission Audit</span>
                </div>
                <div className="space-y-1.5 font-mono-tabular text-[11px]">
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">T4/T5 Path Gain Ratio</span>
                    <span className="text-cyan-300">
                      {maleCns.fullTraced.e6_findings.variant_path_gain_ratio_t4t5}×
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Mode 3 Dir. Readability</span>
                    <span>{maleCns.fullTraced.e6_findings.directional_readability_mode3}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-400">Relay-Restored Readability</span>
                    <span className="text-emerald-400">
                      {maleCns.fullTraced.e6_findings.directional_readability_variant}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* MaleCNS V2 Closed-Loop Ablation Table */}
          <div>
            <div className="mb-2 text-xs font-medium text-slate-200">
              MaleCNS V2 Stage 5 Closed-Loop Ablations (Seed 71203 · Trained Results)
            </div>
            <div className="overflow-x-auto border border-slate-800 bg-[#090d14]">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="px-3 py-2 font-medium">Experiment Arm</th>
                    <th className="px-3 py-2 font-medium text-right">Best Epoch</th>
                    <th className="px-3 py-2 font-medium text-right">Train Time</th>
                    <th className="px-3 py-2 font-medium text-right">Peak Goal Rate</th>
                    <th className="px-3 py-2 font-medium text-right">Peak Pair Rate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono-tabular">
                  {maleCns.v2Ablations.map((arm) => (
                    <tr key={arm.arm} className="hover:bg-slate-900/50">
                      <td className="px-3 py-2 font-sans text-slate-100">{arm.arm}</td>
                      <td className="px-3 py-2 text-right text-slate-300">{arm.best_epoch}</td>
                      <td className="px-3 py-2 text-right text-slate-300">
                        {arm.train_seconds.toFixed(1)} s
                      </td>
                      <td className="px-3 py-2 text-right text-emerald-400">
                        {(arm.best_sel_goal_rate * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2 text-right text-cyan-300">
                        {(arm.best_sel_pair_rate * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
