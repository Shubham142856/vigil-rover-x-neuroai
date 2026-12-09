import React, { useState } from 'react';
import { X, Save, Trash2, Download, Play, Square, CheckCircle2 } from 'lucide-react';
import type {
  MissionRunSummary,
  NeuroBenchmarksPayload,
  PyBulletReplaySummary,
  ScenarioId,
  TelemetryFrame,
} from '../shared/types.ts';

interface MissionsDrawerProps {
  missions: MissionRunSummary[];
  loading: boolean;
  error: string | null;
  telemetry: TelemetryFrame | null;
  benchmarks: NeuroBenchmarksPayload | null;
  replays: PyBulletReplaySummary[];
  activeReplayId: string | null;
  onPlayReplay: (id: string) => Promise<void>;
  onStopReplay: () => void;
  onSaveCurrentMission: (name: string, notes: string) => Promise<void>;
  onDeleteMission: (id: string) => Promise<void>;
  onSelectScenario: (id: ScenarioId) => void;
  onClose: () => void;
}

type DrawerTab = 'replays' | 'benchmarks' | 'snapshots';

export const MissionsDrawer: React.FC<MissionsDrawerProps> = ({
  missions,
  loading,
  error,
  telemetry,
  benchmarks,
  replays,
  activeReplayId,
  onPlayReplay,
  onStopReplay,
  onSaveCurrentMission,
  onDeleteMission,
  onSelectScenario,
  onClose,
}) => {
  const [tab, setTab] = useState<DrawerTab>('replays');
  const [runName, setRunName] = useState('');
  const [runNotes, setRunNotes] = useState('');
  const [saving, setSaving] = useState(false);
  const [loadingReplayId, setLoadingReplayId] = useState<string | null>(null);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await onSaveCurrentMission(runName.trim(), runNotes.trim());
      setRunName('');
      setRunNotes('');
    } finally {
      setSaving(false);
    }
  };

  const handleExportJson = (run: MissionRunSummary) => {
    const blob = new Blob([JSON.stringify(run, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${run.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleTriggerReplay = async (id: string) => {
    setLoadingReplayId(id);
    try {
      await onPlayReplay(id);
      onClose();
    } finally {
      setLoadingReplayId(null);
    }
  };

  return (
    <div
      className="fixed inset-x-4 top-16 bottom-24 z-30 mx-auto flex max-w-6xl flex-col border border-slate-800 bg-[#0b0f17] text-slate-100 shadow-2xl"
      role="dialog"
      aria-label="PyBullet Replays, Model Benchmarks and Mission Archive"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-6 py-4">
        <div>
          <h2 className="font-display text-lg font-semibold tracking-tight text-slate-100">
            Trained Benchmarks, PyBullet Replays & Mission Archive
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Real recorded PyBullet Phase E.3 traces, GPU evaluation outputs, FAFB-v783 connectome provenance, and saved sessions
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

      {/* Clean Segmented Sub-Navigation */}
      <div className="flex items-center gap-6 border-b border-slate-800 bg-[#090d14] px-6 text-xs font-medium">
        {(
          [
            { id: 'replays', label: `PyBullet Replays (${replays.length})` },
            { id: 'benchmarks', label: 'Trained Benchmarks & Connectome' },
            { id: 'snapshots', label: `Live Snapshots (${missions.length})` },
          ] as const
        ).map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setTab(item.id)}
            className={`relative py-3 transition-colors whitespace-nowrap ${
              tab === item.id
                ? 'text-cyan-300 after:absolute after:inset-x-0 after:bottom-0 after:h-0.5 after:bg-cyan-400'
                : 'text-slate-400 hover:text-slate-100'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="flex-1 space-y-6 overflow-y-auto p-6">
        {/* === TAB 1: REAL PYBULLET REPLAY TRACES === */}
        {tab === 'replays' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <span>
                Recorded closed-loop PyBullet trajectories from{' '}
                <code className="text-cyan-300">runs/p712-phase-e3/replays/*_trace.json</code> — play any trace directly on the 3D rover with live 13-channel T4/T5 <code className="text-slate-200">bio13</code> vectors.
              </span>
              {activeReplayId && (
                <button
                  type="button"
                  onClick={onStopReplay}
                  className="inline-flex items-center gap-1.5 border border-amber-600/70 bg-amber-950/50 px-2.5 py-1 text-xs font-medium text-amber-200 hover:bg-amber-900/60"
                >
                  <Square className="h-3 w-3" />
                  Stop Active Replay
                </button>
              )}
            </div>

            <div className="overflow-x-auto border border-slate-800 bg-[#090d14]">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="px-3 py-2.5 font-medium">Scenario Family & Seed</th>
                    <th className="px-3 py-2.5 font-medium">Model / Arm</th>
                    <th className="px-3 py-2.5 font-medium text-right">Goal</th>
                    <th className="px-3 py-2.5 font-medium text-right">Collisions</th>
                    <th className="px-3 py-2.5 font-medium text-right">Along Goal</th>
                    <th className="px-3 py-2.5 font-medium text-right">Delta U ROI</th>
                    <th className="px-3 py-2.5 font-medium text-right">p95 Latency</th>
                    <th className="px-3 py-2.5 font-medium text-right">Frames</th>
                    <th className="px-3 py-2.5 font-medium text-right">3D Playback</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 font-mono-tabular">
                  {replays.map((rp) => {
                    const isPlaying = activeReplayId === rp.id;
                    return (
                      <tr
                        key={rp.id}
                        className={isPlaying ? 'bg-cyan-950/35' : 'hover:bg-slate-900/60'}
                      >
                        <td className="px-3 py-2.5 font-sans">
                          <div className="font-medium text-slate-100">{rp.family}</div>
                          <div className="font-mono-tabular text-[11px] text-slate-400">
                            seed {rp.seed} · variant {rp.variant} · {rp.pair_id}
                          </div>
                        </td>
                        <td className="px-3 py-2.5 font-sans">
                          <div className="text-slate-200">{rp.model}</div>
                          <div className="text-[11px] text-slate-400">cf_arm: {rp.cf_arm}</div>
                        </td>
                        <td className="px-3 py-2.5 text-right font-sans">
                          {rp.goal ? (
                            <span className="text-emerald-400 font-medium">Reached</span>
                          ) : (
                            <span className="text-amber-300">In Progress</span>
                          )}
                        </td>
                        <td
                          className={`px-3 py-2.5 text-right ${
                            rp.collisions === 0 ? 'text-emerald-400' : 'text-red-400'
                          }`}
                        >
                          {rp.collisions}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-200">
                          {rp.along_goal_m.toFixed(3)} m
                        </td>
                        <td className="px-3 py-2.5 text-right text-cyan-300">
                          {rp.delta_u_roi >= 0 ? `+${rp.delta_u_roi.toFixed(3)}` : rp.delta_u_roi.toFixed(3)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-200">
                          {rp.p95_ms.toFixed(2)} ms
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-400">
                          {rp.traceFrames}
                        </td>
                        <td className="px-3 py-2.5 text-right font-sans">
                          {isPlaying ? (
                            <button
                              type="button"
                              onClick={onStopReplay}
                              className="inline-flex items-center gap-1 border border-amber-500/70 bg-amber-950/60 px-2.5 py-1 text-[11px] font-medium text-amber-200 hover:bg-amber-900/60"
                            >
                              <Square className="h-3 w-3" />
                              Stop
                            </button>
                          ) : (
                            <button
                              type="button"
                              disabled={loadingReplayId === rp.id}
                              onClick={() => handleTriggerReplay(rp.id)}
                              className="inline-flex items-center gap-1 bg-cyan-500 px-2.5 py-1 text-[11px] font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
                            >
                              <Play className="h-3 w-3" />
                              {loadingReplayId === rp.id ? 'Loading...' : 'Play in 3D'}
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                  {replays.length === 0 && (
                    <tr>
                      <td colSpan={9} className="px-4 py-8 text-center font-sans text-slate-500">
                        Loading PyBullet replay traces from backend...
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* === TAB 2: REAL TRAINED GPU BENCHMARKS & FAFB-v783 CONNECTOME PROVENANCE === */}
        {tab === 'benchmarks' && benchmarks && (
          <div className="space-y-6">
            {/* Loaded .npz Model Registry */}
            <div>
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-200">
                  Loaded .npz Neural Models (Active in Node.js Inference Engine)
                </span>
                <span className="font-mono-tabular text-[11px] text-slate-400">
                  Source: {benchmarks.repoUrl}
                </span>
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {benchmarks.loadedModels.map((m) => (
                  <div
                    key={m.id}
                    className="border border-slate-800 bg-[#090d14] p-3.5 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-slate-100">{m.name}</span>
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                    </div>
                    <div className="mt-1 font-mono-tabular text-[11px] text-cyan-300">
                      {m.weightFile}
                    </div>
                    <div className="mt-1.5 text-[11px] text-slate-400">{m.architecture}</div>
                    <div className="mt-2 flex items-center justify-between border-t border-slate-800/80 pt-2 font-mono-tabular text-[11px]">
                      <span className="text-slate-400">{m.deviceTrained}</span>
                      <span className="text-emerald-400">{m.headlineMetric}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* P7.10 Tesla T4 80-Trial Matched Evaluation */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="lg:col-span-7">
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-200">
                    P7.10 Bio-Modular 316n Matched Evaluation ({benchmarks.p710Metrics.cuda_name})
                  </span>
                  <span className="font-mono-tabular text-[11px] text-slate-400">
                    train {benchmarks.p710Metrics.train_n} · val {benchmarks.p710Metrics.val_n} · test {benchmarks.p710Metrics.test_n}
                  </span>
                </div>
                <div className="overflow-x-auto border border-slate-800 bg-[#090d14]">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="px-3 py-2 font-medium">Evaluation Suite</th>
                        <th className="px-3 py-2 font-medium text-right">Trials</th>
                        <th className="px-3 py-2 font-medium text-right">Collisions</th>
                        <th className="px-3 py-2 font-medium text-right">CF Goals</th>
                        <th className="px-3 py-2 font-medium text-right">Stalls</th>
                        <th className="px-3 py-2 font-medium text-right">Max p95</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70 font-mono-tabular">
                      {Object.entries(benchmarks.p710MatchedEval).map(([suite, r]) => (
                        <tr key={suite} className="hover:bg-slate-900/50">
                          <td className="px-3 py-2 font-sans text-slate-200">{suite}</td>
                          <td className="px-3 py-2 text-right text-slate-300">{r.n}</td>
                          <td
                            className={`px-3 py-2 text-right font-semibold ${
                              r.body_collisions === 0 ? 'text-emerald-400' : 'text-red-400'
                            }`}
                          >
                            {r.body_collisions}
                          </td>
                          <td className="px-3 py-2 text-right text-cyan-300">
                            {r.collision_free_goals}/{r.n}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-300">
                            {r.permanent_stalls}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-300">
                            {r.ctrl_p95_ms_max.toFixed(1)} ms
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* P7.10 3-Seed Test Metrics */}
              <div className="lg:col-span-5">
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-200">
                    P7.10 3-Seed Ensemble Test Metrics
                  </span>
                  <span className="font-mono-tabular text-[11px] text-slate-400">
                    {benchmarks.p710Metrics.elapsed_s.toFixed(0)}s GPU train
                  </span>
                </div>
                <div className="overflow-x-auto border border-slate-800 bg-[#090d14]">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="px-2.5 py-2 font-medium">Seed</th>
                        <th className="px-2.5 py-2 font-medium text-right">Risk Acc</th>
                        <th className="px-2.5 py-2 font-medium text-right">Brier</th>
                        <th className="px-2.5 py-2 font-medium text-right">Prog MAE</th>
                        <th className="px-2.5 py-2 font-medium text-right">dU MAE</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70 font-mono-tabular">
                      {Object.entries(benchmarks.p710Metrics.seeds).map(([seed, s]) => (
                        <tr key={seed}>
                          <td className="px-2.5 py-2 text-slate-200">seed {seed}</td>
                          <td className="px-2.5 py-2 text-right text-emerald-400">
                            {(s.test_risk_acc * 100).toFixed(2)}%
                          </td>
                          <td className="px-2.5 py-2 text-right text-slate-300">
                            {s.test_risk_brier.toFixed(4)}
                          </td>
                          <td className="px-2.5 py-2 text-right text-slate-300">
                            {s.test_prog_mae.toFixed(4)}
                          </td>
                          <td className="px-2.5 py-2 text-right text-slate-300">
                            {s.test_du_mae.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {/* Phase E.3 Ablation Table */}
            <div>
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-200">
                  Phase E.3 Relational Ablation ({benchmarks.e3TrainSummary.device_name})
                </span>
                <span className="font-mono-tabular text-[11px] text-slate-400">
                  {benchmarks.e3TrainSummary.elapsed_s.toFixed(1)}s GPU train
                </span>
              </div>
              <div className="overflow-x-auto border border-slate-800 bg-[#090d14]">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="px-3 py-2 font-medium">Model Variant</th>
                      <th className="px-3 py-2 font-medium text-right">Val Loss</th>
                      <th className="px-3 py-2 font-medium text-right">Risk AP</th>
                      <th className="px-3 py-2 font-medium text-right">Prog Pearson r</th>
                      <th className="px-3 py-2 font-medium text-right">Gain Pearson r</th>
                      <th className="px-3 py-2 font-medium text-right">Util Pearson r</th>
                      <th className="px-3 py-2 font-medium text-right">Mirror Diff</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono-tabular">
                    {benchmarks.e3TrainSummary.models.map((m) => (
                      <tr key={m.mode} className="hover:bg-slate-900/50">
                        <td className="px-3 py-2 font-sans text-slate-200">{m.mode}</td>
                        <td className="px-3 py-2 text-right text-slate-300">{m.val_loss.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right text-emerald-400">{m.val_risk_ap.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right text-cyan-300">{m.val_prog_pearson.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right text-slate-200">{m.val_gain_pearson.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right text-slate-200">{m.val_util_pearson.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right text-slate-400">
                          {m.mirror_mean_abs_diff_util.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* FAFB-v783 Connectome Provenance */}
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {[
                { title: 'Escape Looming Circuit (FAFB-v783)', data: benchmarks.connectome.escape },
                { title: 'Heading Compass Ring (FAFB-v783)', data: benchmarks.connectome.compass },
              ].map((circuit) => (
                <div key={circuit.title} className="border border-slate-800 bg-[#090d14] p-4 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-slate-100">{circuit.title}</span>
                    <span className="font-mono-tabular text-cyan-300">
                      {circuit.data.selected_nodes}n / {circuit.data.retained_edges.toLocaleString()} edges
                    </span>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 font-mono-tabular text-[11px] text-slate-300">
                    {Object.entries(circuit.data.cell_types).map(([ct, count]) => (
                      <span key={ct}>
                        {ct}: <strong className="text-slate-100">{count}</strong>
                      </span>
                    ))}
                  </div>
                  <div className="mt-2.5 border-t border-slate-800/80 pt-2 font-mono-tabular text-[10px] text-slate-500 break-all">
                    SHA-256: {circuit.data.connection_sha256}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* === TAB 3: LIVE SESSION SNAPSHOTS === */}
        {tab === 'snapshots' && (
          <div className="space-y-6">
            <form
              onSubmit={handleSave}
              className="grid grid-cols-1 gap-3 border-b border-slate-800 pb-6 md:grid-cols-12"
            >
              <div className="md:col-span-4">
                <label htmlFor="mission-name" className="block text-xs text-slate-400">
                  Snapshot Label
                </label>
                <input
                  id="mission-name"
                  type="text"
                  maxLength={80}
                  value={runName}
                  onChange={(e) => setRunName(e.target.value)}
                  placeholder="e.g., P7.10 Chicane Clearance Pass 01"
                  className="mt-1 w-full border border-slate-700 bg-[#090d14] px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
                />
              </div>
              <div className="md:col-span-5">
                <label htmlFor="mission-notes" className="block text-xs text-slate-400">
                  Engineering Notes
                </label>
                <input
                  id="mission-notes"
                  type="text"
                  maxLength={200}
                  value={runNotes}
                  onChange={(e) => setRunNotes(e.target.value)}
                  placeholder="Optional observation on neural risk veto or clearance"
                  className="mt-1 w-full border border-slate-700 bg-[#090d14] px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
                />
              </div>
              <div className="flex items-end md:col-span-3">
                <button
                  type="submit"
                  disabled={saving || !telemetry}
                  className="inline-flex w-full items-center justify-center gap-1.5 bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:opacity-50 whitespace-nowrap"
                >
                  <Save className="h-3.5 w-3.5" />
                  {saving ? 'Saving...' : 'Save Live Snapshot'}
                </button>
              </div>
            </form>

            {error && (
              <div className="border border-red-900 bg-red-950/50 px-4 py-2.5 text-xs text-red-300">
                {error}
              </div>
            )}

            <div>
              <div className="mb-3 flex items-center justify-between text-xs text-slate-400">
                <span className="font-medium text-slate-200">Stored Backend Runs</span>
                <span className="font-mono-tabular">{missions.length} records</span>
              </div>

              <div className="overflow-x-auto border border-slate-800 bg-[#090d14]">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="px-3 py-2.5 font-medium">Run Name</th>
                      <th className="px-3 py-2.5 font-medium">Scenario</th>
                      <th className="px-3 py-2.5 font-medium text-right">Distance</th>
                      <th className="px-3 py-2.5 font-medium text-right">Min Clear.</th>
                      <th className="px-3 py-2.5 font-medium text-right">Peak LPLC2</th>
                      <th className="px-3 py-2.5 font-medium text-right">Waypoints</th>
                      <th className="px-3 py-2.5 font-medium text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {loading && missions.length === 0 ? (
                      <tr>
                        <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                          Loading mission archive from backend...
                        </td>
                      </tr>
                    ) : missions.length === 0 ? (
                      <tr>
                        <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                          No mission snapshots saved yet.
                        </td>
                      </tr>
                    ) : (
                      missions.map((run) => (
                        <tr key={run.id} className="hover:bg-slate-900/60">
                          <td className="px-3 py-2.5">
                            <div className="font-medium text-slate-100">{run.name}</div>
                            <div className="mt-0.5 text-[11px] text-slate-400">
                              {run.status} · {run.notes}
                            </div>
                          </td>
                          <td className="px-3 py-2.5 text-slate-300 whitespace-nowrap">
                            {run.scenarioName}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono-tabular text-slate-200 whitespace-nowrap">
                            {run.distanceM.toFixed(1)} m
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono-tabular text-emerald-400 whitespace-nowrap">
                            {run.minClearanceM.toFixed(2)} m
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono-tabular text-amber-300 whitespace-nowrap">
                            {run.peakLplc2Threat.toFixed(2)}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono-tabular text-slate-300 whitespace-nowrap">
                            {run.waypointsCompleted}/{run.totalWaypoints}
                          </td>
                          <td className="px-3 py-2.5 text-right whitespace-nowrap">
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() => {
                                  onSelectScenario(run.scenarioId);
                                  onClose();
                                }}
                                title="Load scenario"
                                className="inline-flex items-center gap-1 border border-slate-700 px-2 py-1 text-[11px] text-slate-200 hover:border-cyan-500 hover:text-cyan-300"
                              >
                                <Play className="h-3 w-3" />
                                Load
                              </button>
                              <button
                                type="button"
                                onClick={() => handleExportJson(run)}
                                title="Download JSON telemetry log"
                                className="inline-flex items-center border border-slate-700 p-1 text-slate-300 hover:border-slate-500 hover:text-white"
                              >
                                <Download className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={() => onDeleteMission(run.id)}
                                title="Delete mission run"
                                className="inline-flex items-center border border-slate-700 p-1 text-slate-400 hover:border-red-700 hover:text-red-400"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
