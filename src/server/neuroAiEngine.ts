import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadNpzFile, type NpyTensor } from './npzLoader.ts';
import type {
  NeuroActionScore,
  NeuroBenchmarksPayload,
  NeuroInferRequest,
  NeuroInferResponse,
  NeuroModelId,
  PyBulletReplayDetail,
  PyBulletReplaySummary,
} from '../shared/types.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.resolve(__dirname, '../../data/neuroai');

export const P710_ACTIONS = ['forward', 'slow', 'brake', 'left', 'right'] as const;

function asF32(t: NpyTensor): Float32Array {
  if (t.data instanceof Float32Array) return t.data;
  if (t.data instanceof Float64Array || t.data instanceof Int32Array) {
    return Float32Array.from(t.data);
  }
  throw new Error(`Expected numeric tensor, got ${t.dtype}`);
}

function gelu(x: number): number {
  return 0.5 * x * (1.0 + Math.tanh(0.79788456 * (x + 0.044715 * x * x * x)));
}

function sigmoid(x: number): number {
  const c = Math.max(-20, Math.min(20, x));
  return 1.0 / (1.0 + Math.exp(-c));
}

function softplus(x: number): number {
  if (x > 20) return x;
  if (x < -20) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

interface SparseEdge {
  to: number;
  from: number;
  weight: number;
}

interface BioModularSeedModel {
  seed: string;
  nNeurons: number;
  beliefSkipDim: number;
  alpha: Float32Array;
  oneMinusAlpha: Float32Array;
  edges: SparseEdge[]; // Pre-sparsified w_eff = adj * sign * softplus(theta) (only 1,513 non-zero edges!)
  encW: Float32Array; // [316, 24]
  encB: Float32Array; // [316]
  actEmb: Float32Array; // [5, 16]
  hr0W: Float32Array; // [48, 356]
  hr0B: Float32Array; // [48]
  hr2W: Float32Array; // [6, 48]
  hr2B: Float32Array; // [6]
  hu0W: Float32Array; // [48, 356]
  hu0B: Float32Array; // [48]
  hu2W: Float32Array; // [2, 48]
  hu2B: Float32Array; // [2]
}

interface PortableRelationalWeights {
  mode: 'E_learned_relational' | 'F_control_conventional' | 'F_control_random_enc';
  sMean: Float32Array; // [73]
  sStd: Float32Array; // [73]
  cMean: Float32Array; // [11]
  cStd: Float32Array; // [11]
  encW1: Float32Array; // [73, 96]
  encB1: Float32Array; // [96]
  encW2: Float32Array; // [96, 32]
  encB2: Float32Array; // [32]
  headW1: Float32Array; // [43, 32]
  headB1: Float32Array; // [32]
  headW2: Float32Array; // [32, 4]
  headB2: Float32Array; // [4]
}

/**
 * Exact TypeScript runtime executing the real trained weights from
 * github.com/shubham142856/vigil-rover-x-neuroai:
 *  1. P7.10 BioModularCUDA 3-seed FAFB-v783 Connectome RNN (p710_weights.npz)
 *  2. Phase E.3 PortableRelationalModel (weights_e3_relational.npz + control ablations)
 *  3. Real PyBullet recorded traces and evaluation benchmark reports.
 */
export class NeuroAiEngine {
  private p710FeatMean: Float32Array;
  private p710FeatStd: Float32Array;
  private p710Seeds: BioModularSeedModel[] = [];
  private e3Models: Map<string, PortableRelationalWeights> = new Map();
  private replays: Map<string, PyBulletReplayDetail> = new Map();
  private benchmarks: NeuroBenchmarksPayload;

  constructor() {
    // 1. Load P7.10 FAFB-v783 3-seed BioModular Connectome RNN
    const p710Raw = loadNpzFile(path.join(DATA_DIR, 'p710_weights.npz'));
    this.p710FeatMean = asF32(p710Raw['feat_mean']);
    this.p710FeatStd = asF32(p710Raw['feat_std']);

    for (const seed of ['s7', 's17', 's27']) {
      const p = `Full_Bio_Modular__${seed}__`;
      const adj = asF32(p710Raw[`${p}adj`]);
      const sign = asF32(p710Raw[`${p}sign`]);
      const theta = asF32(p710Raw[`${p}theta`]);
      const tauLogit = asF32(p710Raw[`${p}tau_logit`]);
      const nNeurons = p710Raw[`${p}adj`].shape[0];
      const beliefSkipTensor = p710Raw[`${p}belief_skip_dim`];
      const beliefSkipDim = Number(
        beliefSkipTensor.data instanceof BigInt64Array
          ? beliefSkipTensor.data[0]
          : (beliefSkipTensor.data as Float32Array)[0],
      );

      // Exact PyTorch formula: alpha = 0.05 + 0.85 * sigmoid(tau_logit)
      const alpha = new Float32Array(nNeurons);
      const oneMinusAlpha = new Float32Array(nNeurons);
      for (let i = 0; i < nNeurons; i++) {
        alpha[i] = 0.05 + 0.85 * sigmoid(tauLogit[i]);
        oneMinusAlpha[i] = 1.0 - alpha[i];
      }

      // Exact PyTorch formula: w_eff = adj * sign * softplus(theta)
      // Store only non-zero biological connectome edges (1,513 out of 99,856 -> 65x faster exact matmul!)
      const edges: SparseEdge[] = [];
      for (let row = 0; row < nNeurons; row++) {
        const rowOff = row * nNeurons;
        for (let col = 0; col < nNeurons; col++) {
          const a = adj[rowOff + col];
          if (a !== 0) {
            const w = a * sign[rowOff + col] * softplus(theta[rowOff + col]);
            if (w !== 0) {
              // In PyTorch: z @ w_eff.t() -> out[row] += z[col] * w_eff[row, col]
              edges.push({ to: row, from: col, weight: w });
            }
          }
        }
      }

      this.p710Seeds.push({
        seed,
        nNeurons,
        beliefSkipDim,
        alpha,
        oneMinusAlpha,
        edges,
        encW: asF32(p710Raw[`${p}enc_w`]),
        encB: asF32(p710Raw[`${p}enc_b`]),
        actEmb: asF32(p710Raw[`${p}act_emb`]),
        hr0W: asF32(p710Raw[`${p}hr0_w`]),
        hr0B: asF32(p710Raw[`${p}hr0_b`]),
        hr2W: asF32(p710Raw[`${p}hr2_w`]),
        hr2B: asF32(p710Raw[`${p}hr2_b`]),
        hu0W: asF32(p710Raw[`${p}hu0_w`]),
        hu0B: asF32(p710Raw[`${p}hu0_b`]),
        hu2W: asF32(p710Raw[`${p}hu2_w`]),
        hu2B: asF32(p710Raw[`${p}hu2_b`]),
      });
    }

    // 2. Load Phase E.3 Relational & Control Trained Models
    const loadE3 = (
      file: string,
      mode: PortableRelationalWeights['mode'],
    ): PortableRelationalWeights => {
      const raw = loadNpzFile(path.join(DATA_DIR, file));
      return {
        mode,
        sMean: asF32(raw['s_mean']),
        sStd: asF32(raw['s_std']),
        cMean: asF32(raw['c_mean']),
        cStd: asF32(raw['c_std']),
        encW1: asF32(raw['enc_w1']),
        encB1: asF32(raw['enc_b1']),
        encW2: asF32(raw['enc_w2']),
        encB2: asF32(raw['enc_b2']),
        headW1: asF32(raw['head_w1']),
        headB1: asF32(raw['head_b1']),
        headW2: asF32(raw['head_w2']),
        headB2: asF32(raw['head_b2']),
      };
    };

    this.e3Models.set(
      'e3_relational',
      loadE3('weights_e3_relational.npz', 'E_learned_relational'),
    );
    this.e3Models.set(
      'e3_conventional',
      loadE3('weights_e3_conv.npz', 'F_control_conventional'),
    );
    this.e3Models.set(
      'e3_random_enc',
      loadE3('weights_e3_rand_enc.npz', 'F_control_random_enc'),
    );

    // 3. Load Real PyBullet Phase E.3 Replay Traces
    const replayDir = path.join(DATA_DIR, 'replays');
    const replayFiles = fs.readdirSync(replayDir).filter((f) => f.endsWith('.json'));
    for (const file of replayFiles) {
      const parsed = JSON.parse(
        fs.readFileSync(path.join(replayDir, file), 'utf8'),
      ) as PyBulletReplayDetail;
      const id = file.replace(/_trace\.json$/, '');
      parsed.id = id;
      this.replays.set(id, parsed);
    }

    // 4. Load Real Training & Benchmark Reports + FAFB-v783 Connectome Audit
    const p710Metrics = JSON.parse(
      fs.readFileSync(path.join(DATA_DIR, 'p710_metrics.json'), 'utf8'),
    );
    const p710EvalRaw = JSON.parse(
      fs.readFileSync(path.join(DATA_DIR, 'p710_matched_eval_80t.json'), 'utf8'),
    );
    const p700Report = JSON.parse(
      fs.readFileSync(path.join(DATA_DIR, 'p700_report.json'), 'utf8'),
    );
    const p700Training = JSON.parse(
      fs.readFileSync(path.join(DATA_DIR, 'p700_training.json'), 'utf8'),
    );
    const e3TrainSummary = JSON.parse(
      fs.readFileSync(path.join(DATA_DIR, 'e3_train_summary.json'), 'utf8'),
    );
    const connectomeAudit = JSON.parse(
      fs.readFileSync(path.join(DATA_DIR, 'connectome_audit.json'), 'utf8'),
    );

    const p710Mode = p710EvalRaw.modes?.lattice_bio_raw_veto ?? {};
    const seedEntries = Object.values(p710Metrics.seeds ?? {}) as Array<{ test_risk_acc: number }>;
    const meanRiskAccPct =
      seedEntries.length > 0
        ? ((seedEntries.reduce((acc, s) => acc + s.test_risk_acc, 0) / seedEntries.length) * 100).toFixed(1)
        : '0.0';
    const holdoutSuite = p710Mode.holdout_16 ?? { collision_free_goals: 0, n: 0, body_collisions: 0 };
    const totalP710Collisions =
      (p710Mode.original_18?.body_collisions ?? 0) +
      (p710Mode.fresh_forklift_4?.body_collisions ?? 0) +
      (p710Mode.fresh_chicane_4?.body_collisions ?? 0) +
      (p710Mode.holdout_16?.body_collisions ?? 0);

    const e3ByMode = new Map<string, { val_prog_pearson: number; val_util_pearson: number; val_risk_ap: number }>(
      (e3TrainSummary.models ?? []).map((m: { mode: string; val_prog_pearson: number; val_util_pearson: number; val_risk_ap: number }) => [m.mode, m]),
    );
    const e3RelStats = e3ByMode.get('E_learned_relational');
    const e3ConvStats = e3ByMode.get('F_control_conventional');
    const e3RandStats = e3ByMode.get('F_control_random_enc');

    this.benchmarks = {
      repoUrl: 'https://github.com/shubham142856/vigil-rover-x-neuroai',
      loadedModels: [
        {
          id: 'p710_bio_modular',
          name: 'P7.10 Bio-Modular (FAFB-v783 316n RNN)',
          weightFile: 'runs/p710-gpu/p710_weights.npz',
          architecture: `${this.p710Seeds.length}-seed Dale-Law FAFB-v783 Connectome RNN (${connectomeAudit.escape.selected_nodes} neurons, ${connectomeAudit.escape.retained_edges.toLocaleString()} edges)`,
          deviceTrained: `${p710Metrics.cuda_name} (${p710Metrics.train_n} train / ${p710Metrics.test_n} test)`,
          headlineMetric: `${meanRiskAccPct}% mean risk acc · ${holdoutSuite.collision_free_goals}/${holdoutSuite.n} holdout chicanes · ${totalP710Collisions} total collisions`,
        },
        {
          id: 'e3_relational',
          name: 'P7.12 Phase E.3 Learned Relational',
          weightFile: 'runs/p712-phase-e3/weights_e3_relational.npz',
          architecture: '73-dim Heading-Relative T4/T5 + Ego-Polar Memory -> 32-dim Latent MLP',
          deviceTrained: `${e3TrainSummary.device_name} (${Number(e3TrainSummary.elapsed_s).toFixed(1)}s)`,
          headlineMetric: `Risk AP = ${e3RelStats?.val_risk_ap.toFixed(4)} · Prog r = ${e3RelStats?.val_prog_pearson.toFixed(4)} · Util r = ${e3RelStats?.val_util_pearson.toFixed(4)}`,
        },
        {
          id: 'e3_conventional',
          name: 'P7.12 Phase E.3 Control (Conventional)',
          weightFile: 'runs/p712-phase-e3/weights_e3_conv.npz',
          architecture: 'Ablation baseline masking T4/T5 bio13 & polar memory M_t',
          deviceTrained: `${e3TrainSummary.device_name} (${Number(e3TrainSummary.elapsed_s).toFixed(1)}s)`,
          headlineMetric: `Risk AP = ${e3ConvStats?.val_risk_ap.toFixed(4)} · Prog r = ${e3ConvStats?.val_prog_pearson.toFixed(4)} · Util r = ${e3ConvStats?.val_util_pearson.toFixed(4)}`,
        },
        {
          id: 'e3_random_enc',
          name: 'P7.12 Phase E.3 Control (Random Encoder)',
          weightFile: 'runs/p712-phase-e3/weights_e3_rand_enc.npz',
          architecture: 'Ablation control with frozen random encoder + trained candidate head',
          deviceTrained: `${e3TrainSummary.device_name} (${Number(e3TrainSummary.elapsed_s).toFixed(1)}s)`,
          headlineMetric: `Risk AP = ${e3RandStats?.val_risk_ap.toFixed(4)} · Prog r = ${e3RandStats?.val_prog_pearson.toFixed(4)} · Util r = ${e3RandStats?.val_util_pearson.toFixed(4)}`,
        },
      ],
      connectome: {
        escape: connectomeAudit.escape,
        compass: connectomeAudit.compass,
      },
      p710Metrics,
      p710MatchedEval: {
        original_18: p710Mode.original_18,
        fresh_forklift_4: p710Mode.fresh_forklift_4,
        fresh_chicane_4: p710Mode.fresh_chicane_4,
        holdout_16: p710Mode.holdout_16,
      },
      p700ReportDev: p700Report.dev,
      p700Training: {
        device: p700Training.device,
        epochs: p700Training.epochs,
        trainRows: p700Training.train_rows,
        valRows: p700Training.val_rows,
      },
      e3TrainSummary,
    };
  }

  getBenchmarks(): NeuroBenchmarksPayload {
    return this.benchmarks;
  }

  listReplays(): PyBulletReplaySummary[] {
    return Array.from(this.replays.values()).map((r) => ({
      id: r.id,
      ...r.summary,
      traceFrames: r.trace.length,
    }));
  }

  getReplay(id: string): PyBulletReplayDetail | null {
    return this.replays.get(id) ?? null;
  }

  /**
   * Runs exact forward pass of P7.10 3-seed FAFB-v783 Bio-Modular Connectome RNN.
   * Input: featHistory [T, 24] (1..24 timesteps of feat_v3 sensor features).
   */
  runP710BioModular(featHistory: number[][]): {
    actions: NeuroActionScore[];
    recommendedAction: string;
    connectomeActivity: {
      lc4Mean: number;
      lplc2Mean: number;
      dnp01Mean: number;
      peakActivation: number;
      topSample: number[];
    };
  } {
    const T = Math.min(24, Math.max(1, featHistory.length));
    const normSeq: Float32Array[] = [];
    for (let t = featHistory.length - T; t < featHistory.length; t++) {
      const row = featHistory[t];
      const norm = new Float32Array(24);
      for (let c = 0; c < 24; c++) {
        const val = Number.isFinite(row[c]) ? row[c] : 0;
        const std = Math.max(this.p710FeatStd[c], 1e-6);
        norm[c] = (val - this.p710FeatMean[c]) / std;
      }
      normSeq.push(norm);
    }
    const lastNorm = normSeq[normSeq.length - 1];

    // Accumulate 3-seed ensemble outputs across all 5 actions
    const aggRisk = new Float64Array(5);
    const aggProg = new Float64Array(5);
    const aggDu = new Float64Array(5);
    const aggHorizons: Float64Array[] = Array.from({ length: 5 }, () => new Float64Array(5));
    const aggZ = new Float64Array(316);

    for (const m of this.p710Seeds) {
      const N = m.nNeurons; // 316
      const z = new Float32Array(N);
      const nextZ = new Float32Array(N);
      const rec = new Float32Array(N);

      // Recurrent FAFB-v783 connectome rollout across T timesteps
      for (let t = 0; t < T; t++) {
        const x = normSeq[t];
        rec.fill(0);
        for (let e = 0; e < m.edges.length; e++) {
          const edge = m.edges[e];
          rec[edge.to] += z[edge.from] * edge.weight;
        }
        for (let n = 0; n < N; n++) {
          let drive = m.encB[n] + rec[n];
          const wOff = n * 24;
          for (let c = 0; c < 24; c++) {
            drive += x[c] * m.encW[wOff + c];
          }
          nextZ[n] = m.oneMinusAlpha[n] * z[n] + m.alpha[n] * Math.tanh(drive);
        }
        z.set(nextZ);
      }

      for (let n = 0; n < N; n++) aggZ[n] += z[n] / this.p710Seeds.length;

      // Evaluate dual risk + utility heads for all 5 actions
      const roDim = N + m.beliefSkipDim + 16; // 316 + 24 + 16 = 356
      const roIn = new Float32Array(roDim);
      roIn.set(z, 0);
      for (let c = 0; c < m.beliefSkipDim; c++) {
        roIn[N + c] = lastNorm[c];
      }

      const hr0 = new Float32Array(48);
      const hu0 = new Float32Array(48);

      for (let a = 0; a < 5; a++) {
        for (let e = 0; e < 16; e++) {
          roIn[N + m.beliefSkipDim + e] = m.actEmb[a * 16 + e];
        }

        // Risk head: Linear(356->48) -> ReLU -> Linear(48->6)
        for (let h = 0; h < 48; h++) {
          let s = m.hr0B[h];
          const wOff = h * roDim;
          for (let j = 0; j < roDim; j++) s += roIn[j] * m.hr0W[wOff + j];
          hr0[h] = s > 0 ? s : 0;
        }
        const outR = new Float32Array(6);
        for (let o = 0; o < 6; o++) {
          let s = m.hr2B[o];
          const wOff = o * 48;
          for (let h = 0; h < 48; h++) s += hr0[h] * m.hr2W[wOff + h];
          outR[o] = s;
        }

        // Protected risk = sigmoid(outR[5]); 5-horizon cumulative hazard = 1 - prod(1 - sigmoid(outR[0..4]))
        const pProt = sigmoid(outR[5]);
        let surv = 1.0;
        for (let k = 0; k < 5; k++) {
          const hk = sigmoid(outR[k]);
          surv *= 1.0 - hk;
          aggHorizons[a][k] += (1.0 - surv) / this.p710Seeds.length;
        }
        aggRisk[a] += pProt / this.p710Seeds.length;

        // Utility head: Linear(356->48) -> ReLU -> Linear(48->2) -> [prog, dU]
        for (let h = 0; h < 48; h++) {
          let s = m.hu0B[h];
          const wOff = h * roDim;
          for (let j = 0; j < roDim; j++) s += roIn[j] * m.hu0W[wOff + j];
          hu0[h] = s > 0 ? s : 0;
        }
        let prog = m.hu2B[0];
        let du = m.hu2B[1];
        for (let h = 0; h < 48; h++) {
          prog += hu0[h] * m.hu2W[h];
          du += hu0[h] * m.hu2W[48 + h];
        }
        aggProg[a] += prog / this.p710Seeds.length;
        aggDu[a] += du / this.p710Seeds.length;
      }
    }

    // Compute biological population summaries (FAFB-v783 partition: 104 LC4, 210 LPLC2, 2 DNp01)
    let lc4Sum = 0;
    for (let i = 0; i < 104; i++) lc4Sum += Math.abs(aggZ[i]);
    let lplc2Sum = 0;
    for (let i = 104; i < 314; i++) lplc2Sum += Math.abs(aggZ[i]);
    let dnp01Sum = Math.abs(aggZ[314]) + Math.abs(aggZ[315]);
    let peakAct = 0;
    for (let i = 0; i < 316; i++) {
      const v = Math.abs(aggZ[i]);
      if (v > peakAct) peakAct = v;
    }

    // Downsample 24 representative neurons across LC4 / LPLC2 / DNp01 for live firing-rate strip
    const topSample: number[] = [];
    for (let i = 0; i < 24; i++) {
      const idx = Math.min(315, Math.floor((i / 23) * 315));
      topSample.push(Number(aggZ[idx].toFixed(3)));
    }

    const actions: NeuroActionScore[] = P710_ACTIONS.map((action, idx) => {
      const pRisk = Number(aggRisk[idx].toFixed(4));
      const predProg = Number(aggProg[idx].toFixed(4));
      const predGain = Number(aggDu[idx].toFixed(4));
      // Safety-veto utility combining learned progress + uncertainty gain - risk penalty
      const utility = Number((predProg + 0.45 * predGain - 2.4 * pRisk).toFixed(4));
      return {
        action,
        pRisk,
        predProg,
        predGain,
        utility,
        horizons: Array.from(aggHorizons[idx]).map((v) => Number(v.toFixed(3))),
        vetoed: pRisk >= 0.42,
      };
    });

    const safeActions = actions.filter((a) => !a.vetoed);
    const pool = safeActions.length > 0 ? safeActions : actions;
    const best = [...pool].sort((a, b) => b.utility - a.utility)[0];

    return {
      actions,
      recommendedAction: best.action,
      connectomeActivity: {
        lc4Mean: Number((lc4Sum / 104).toFixed(3)),
        lplc2Mean: Number((lplc2Sum / 210).toFixed(3)),
        dnp01Mean: Number((dnp01Sum / 2).toFixed(3)),
        peakActivation: Number(peakAct.toFixed(3)),
        topSample,
      },
    };
  }

  /**
   * Runs exact PortableRelationalModel forward pass (Phase E.3 weights_e3_*.npz).
   */
  runPhaseE3Relational(
    modelId: 'e3_relational' | 'e3_conventional' | 'e3_random_enc',
    state73: number[],
    candidateRows11: Array<{ action: string; features: number[] }>,
  ): {
    actions: NeuroActionScore[];
    recommendedAction: string;
    latentNorm: number;
    latentSample: number[];
  } {
    const m = this.e3Models.get(modelId) ?? this.e3Models.get('e3_relational')!;

    // Apply exact ablation mask if running conventional control
    const s = new Float32Array(73);
    if (m.mode === 'F_control_conventional') {
      for (let i = 13; i < 19; i++) s[i] = Number.isFinite(state73[i]) ? state73[i] : 0;
      for (let i = 59; i < 65; i++) s[i] = Number.isFinite(state73[i]) ? state73[i] : 0;
    } else {
      for (let i = 0; i < 73; i++) s[i] = Number.isFinite(state73[i]) ? state73[i] : 0;
    }

    // Normalize state
    const sn = new Float32Array(73);
    for (let i = 0; i < 73; i++) {
      sn[i] = (s[i] - m.sMean[i]) / Math.max(m.sStd[i], 1e-6);
    }

    // Encoder: GELU(sn @ enc_w1[73, 96] + enc_b1[96]) -> tanh(h1 @ enc_w2[96, 32] + enc_b2[32])
    const h1 = new Float32Array(96);
    for (let j = 0; j < 96; j++) {
      let acc = m.encB1[j];
      for (let i = 0; i < 73; i++) acc += sn[i] * m.encW1[i * 96 + j];
      h1[j] = gelu(acc);
    }

    const z = new Float32Array(32);
    let zSq = 0;
    for (let j = 0; j < 32; j++) {
      let acc = m.encB2[j];
      for (let i = 0; i < 96; i++) acc += h1[i] * m.encW2[i * 32 + j];
      z[j] = Math.tanh(acc);
      zSq += z[j] * z[j];
    }

    // Head per candidate: concat([z(32), cn(11)]) -> GELU(x @ head_w1[43, 32] + head_b1) -> head_w2[32, 4] + head_b2
    const x = new Float32Array(43);
    x.set(z, 0);
    const hHead = new Float32Array(32);

    const actions: NeuroActionScore[] = candidateRows11.map(({ action, features }) => {
      for (let k = 0; k < 11; k++) {
        const v = Number.isFinite(features[k]) ? features[k] : 0;
        x[32 + k] = (v - m.cMean[k]) / Math.max(m.cStd[k], 1e-6);
      }

      for (let j = 0; j < 32; j++) {
        let acc = m.headB1[j];
        for (let i = 0; i < 43; i++) acc += x[i] * m.headW1[i * 32 + j];
        hHead[j] = gelu(acc);
      }

      const raw = new Float32Array(4);
      for (let o = 0; o < 4; o++) {
        let acc = m.headB2[o];
        for (let j = 0; j < 32; j++) acc += hHead[j] * m.headW2[j * 4 + o];
        raw[o] = acc;
      }

      const pRisk = Number(sigmoid(raw[0]).toFixed(4));
      const predProg = Number(raw[1].toFixed(4));
      const predGain = Number(sigmoid(raw[2]).toFixed(4));
      const utility = Number(raw[3].toFixed(4));
      return {
        action,
        pRisk,
        predProg,
        predGain,
        utility,
        vetoed: pRisk >= 0.45,
      };
    });

    const safePool = actions.filter((a) => !a.vetoed);
    const pool = safePool.length > 0 ? safePool : actions;
    const best = [...pool].sort((a, b) => b.utility - a.utility)[0];

    return {
      actions,
      recommendedAction: best?.action ?? 'forward',
      latentNorm: Number(Math.sqrt(zSq).toFixed(3)),
      latentSample: Array.from(z.slice(0, 24)).map((v) => Number(v.toFixed(3))),
    };
  }

  infer(req: NeuroInferRequest): NeuroInferResponse {
    const t0 = performance.now();
    const modelId: NeuroModelId = req.modelId;

    if (modelId === 'p710_bio_modular') {
      const out = this.runP710BioModular(req.featHistory24);
      return {
        modelId,
        weightFile: 'runs/p710-gpu/p710_weights.npz',
        inferenceMs: Number((performance.now() - t0).toFixed(2)),
        recommendedAction: out.recommendedAction,
        actions: out.actions,
        connectomeActivity: out.connectomeActivity,
      };
    }

    const out = this.runPhaseE3Relational(
      modelId === 'e3_conventional'
        ? 'e3_conventional'
        : modelId === 'e3_random_enc'
          ? 'e3_random_enc'
          : 'e3_relational',
      req.state73,
      req.candidates11,
    );

    return {
      modelId,
      weightFile:
        modelId === 'e3_conventional'
          ? 'runs/p712-phase-e3/weights_e3_conv.npz'
          : modelId === 'e3_random_enc'
            ? 'runs/p712-phase-e3/weights_e3_rand_enc.npz'
            : 'runs/p712-phase-e3/weights_e3_relational.npz',
      inferenceMs: Number((performance.now() - t0).toFixed(2)),
      recommendedAction: out.recommendedAction,
      actions: out.actions,
      latentNorm: out.latentNorm,
      latentSample: out.latentSample,
    };
  }
}
