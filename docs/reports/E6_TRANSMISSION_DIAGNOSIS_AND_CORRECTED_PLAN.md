# E.6 Motion-Transmission Diagnosis and Corrected Plan

**Status:** E.6 Tasks 1–2 complete on frozen Stage 5 checkpoints (CPU, no training). Task 3 is specified and frozen but not built. Task 4 is specified.
**Preserved:** commit `c5daf202` (E.6 audit), all Stage 5 checkpoints, the frozen E5 benchmark, and P7.10 as the operational rover baseline.

**Evidence**

| Run | What it contains |
|---|---|
| [`runs/e6-motion-transmission-v1`](../../runs/e6-motion-transmission-v1/REPORT.md) | Score audit and A↔B channel swaps (E.6 steps 1–2) |
| [`runs/e6-transmission-dynamics-v1`](../../runs/e6-transmission-dynamics-v1/REPORT.md) | Channel split; Jacobian path gain; saturation; cancellation; late vs weak; multirate |
| [`runs/e6-relay-audit-v1`](../../runs/e6-relay-audit-v1/REPORT.md) | Full MaleCNS T4/T5 → readout pathway audit and the frozen variant rule |

Scripts are in `VIGIL_NEURO_FINAL/`: `e6_motion_transmission.py`, `e6_transmission_dynamics.py`, `e6_relay_audit.py`. The tests (`test_e6_*.py`, 10 in total) cover batched-replay parity, exact forward/backward Jacobian adjointness, and agreement with finite differences to within 0.5%.

---

## 1. Answer

The reduced Mode 3 graph does not transmit T4/T5 motion to the go/wait readout. The cause is **structural**: graph reduction removed the lobula-plate relay neurons through which T4/T5 reach descending neurons. The other candidate causes were checked and ruled out (§3). With no motion route available, the intact model separates the two histories in a pair mainly through **occupancy memory**.

This is a statement about our reduced model, not about fly motion vision.

## 2. Which channels carry the intact decision (measured, not inferred)

The table below swaps one channel group between the two histories of a pair at every capture. Transfer is the fraction of the pair's decision gap that moves (0 = none, 1 = all). Each value is the median over 68 histories, then the mean over 3 seeds.

| Channel group | Intact | Rewired | MLP |
|---|---:|---:|---:|
| Polar memory (all) | **0.54** | 0.23 | 0.02 |
| — occupancy part | 0.47 | 0.17 | 0.02 |
| — knownness part | 0.03 | 0.00 | 0.00 |
| Looming channels (raw/res LPLC2, LC4) | 0.05 | 0.00 | 0.00 |
| IPM ground-contact channels | 0.11 | 0.00 | 0.00 |
| Brightness / contrast | 0.12 | 0.01 | 0.00 |
| All non-motion together | 0.94 | 0.28 | 0.02 |
| EMD (T4/T5) motion | 0.00 | 0.73 | 0.97 |
| Kalman tracker | 0.02 | 0.00 | 0.01 |

- **Occupancy memory is the largest single carrier.** It enters through the 272 heading/belief sensory nodes; the swap restricted to that route gives transfer 0.54.
- **The LC4/LPLC2 node contribution is not looming.** It comes from the IPM and brightness/contrast channels that are routed into those nodes. The earlier label "looming" for the 0.32 LC4-node transfer was imprecise.
- **The groups are not additive** (0.54 + 0.05 + 0.11 + 0.12 < 0.94), because the readout is nonlinear.
- **This history signal is legitimate.** The occupancy map records where the actor has been; it is not simulator leakage. But it does not travel through the motion pathway.

## 3. Why T4/T5 does not reach the decision

All quantities below come from the trained intact checkpoints. Path gain is the RMS per node of ∂Δ/∂(drive) at capture k, where Δ = J_go − J_wait at the decision.

| Candidate cause | Test | Result | Verdict |
|---|---|---|---|
| Input weights too small | ‖B‖ emd→T4/T5; A−B drive into T4/T5 | Intact 10.3 vs rewired 10.6. The A−B T4/T5 drive (2.99) is the **largest** of any node group (others 0.57–0.69). | Ruled out |
| Saturation | mean (1 − z²) and share of \|z\| > 0.95 | T4/T5 nodes 18% saturated in intact, 20% in rewired; readout 0% in both | Ruled out as the difference |
| Excitation/inhibition cancellation | \|Σ w·δh\| / Σ\|w·δh\| over two downstream steps | 1.00 for a T4/T5 impulse | Ruled out |
| Arrives too late | Impulse with 12 extra held steps; substeps | With 12 extra held steps the peak grows only 1.3–2.5× and stays ~60× below LC4/LPLC2. Captures 7–8 cannot reach the readout at m = 1. | Real, but secondary |
| **Weak recurrent path** | Path gain per unit drive | Intact T4/T5 ≈ 2×10⁻⁴, **~30× below** LC4/LPLC2 in the same model (≈ 7×10⁻³) and **~10× below** rewired T4/T5 (≈ 2×10⁻³) | **Primary cause** |
| **Missing relays** | Full-graph audit (§4) | Mode 3 keeps 0.01% of ≤3-hop T4/T5 → DN flow | **Explains the weak path** |

The linear analysis agrees with the actual nonlinear swaps: correlation 0.73–0.95 across channel groups.

## 4. The full anatomical graph

- **T4/T5 never synapse onto descending neurons**, in the fly or in our graph. Every route needs at least two hops, so "zero one-hop readout reach" is not itself an anomaly. The anomaly is the missing two- and three-hop relays.
- **Mode 3's own 160 T4/T5 neurons** send 62,543 output synapses. Only **2.8%** land inside Mode 3, and 6.4% inside Mode 2.
- **Lobula-plate outputs are absent from both reduced graphs.** The share column is each family's portion of the ≤3-hop T4/T5 → DN flow in the full graph:

| Family | Full | Mode 2 | Mode 3 | Share of ≤3-hop flow |
|---|---:|---:|---:|---:|
| VS (incl. VSm, VST) | 34 | 0 | 0 | 41% |
| LPT | 302 | 0 | 0 | 16% |
| LLPC | 761 | 0 | 0 | 12% |
| LPi (local inhibitory) | 755 | 5 | 0 | 11% |
| HS | 8 | 0 | 0 | 9% |
| LPLC | 417 | 388 | 185 | 8% |
| H1/H2 | 4 | 0 | 0 | 5% |
| LPC | 380 | 0 | 0 | 5% |

Shares overlap because a path can cross two relay types.

- **Flow retained:**
  - Mode 3 keeps **0.01%** of the full-graph ≤3-hop T4/T5 → DN flow, and Mode 2 keeps **0.14%**.
  - The looming pathway, for comparison, keeps 95% of its direct LC4/LPLC2 → DN flow in Mode 3.
- **Why this happened:** the Mode 3 extraction kept named core types, the 160 highest-degree T4/T5, and top-degree mushroom-body, descending, VNC and ascending neurons. It never selected the lobula-plate projection types.
- **Mode 2 is not a motion-pathway reference.** It is larger but lacks the same relays.

## 5. Corrections to the circulated assessment

1. **"Principally occupancy memory"** is now measured rather than inferred: memory 0.54 (occupancy 0.47), looming channels 0.05, IPM 0.11, brightness/contrast 0.12.
2. **Timing:**
   - The network steps once per camera capture: 10 Hz, 9 captures over 0.8 s, not the 20 Hz rover tick.
   - Five substeps would be 20 ms each.
   - With a = 0.45 per 0.1 s step, τ ≈ 0.22 s.
3. **Multirate integration is not a fix.**
   - On frozen weights, substeps (a/m, same τ) remove the hard zero for the last captures. T4/T5 influence at those captures stays at 10⁻⁵–10⁻⁴, 250–750× below LC4/LPLC2 at the same captures.
   - At earlier captures T4/T5 is still about 60× below LC4/LPLC2, with or without substeps.
   - Decisions are 99% unchanged at m = 2 and 5, but only propagation was interpreted.
   - Deprioritise it until a motion route exists.
4. **"Problem B: information arrives too weakly"** now has a cause. It is a weak recurrent path from T4/T5 to the readout, explained by missing relays. Input weights, saturation and E/I cancellation are ruled out (§3).
5. **"0 one-step readout reach"** is expected biologically (§4). The anomaly is the missing two- and three-hop relay routes.
6. **The relay audit's answer is yes:** relevant relays were removed. Task 1's "if none, investigate dynamics and readout placement" branch does not apply.
7. **The extraction rule should be simple and frozen.** A deterministic knockout rule (§6) replaces the open-ended "min |V′| subject to coverage ≥ γ" optimisation. That leaves fewer researcher degrees of freedom.
8. **Mode 2 should be removed** from the experimental comparison table as a "larger functional reference" for motion (§4).
9. **Task 4's matched pairs are already pixel-identical at the final frame.** The leak is in the 171-dim sensor features (occupancy memory, IPM, brightness). See §7.
10. **Completion percentages** are subjective and are left out of anything sent to an agent.

## 6. Task 3 — the one pathway-preserving variant (rule frozen 2026-12-08, before any evaluation)

**Rule:** V = Mode 3 ∪ every neuron of each non-source, non-target cell type whose removal drops the full-graph ≤3-hop T4/T5 → DN input-normalised flow by **≥ 1%**.

- The sensory sets are unchanged, including the same 160 T4/T5.
- The readout is the exact same 731 neurons.
- Edges are taken from the full graph at ≥ 5 synapses.

**Result:**
- **Size:** 3,147 neurons (+1,473) and 49,534 edges (Mode 3: 35,057).
- **Types added:** VS, VSm, VST1/2, HST, H2, LLPC1–3, LPC1, LPLC1, LPLC4, LPT21/28/31/50, LPi21/34/43, Nod1/5, vCal3, PS213/351/352 and CB4066. LPLC2 was already present.

| Flow from Mode 3 T4/T5 to Mode 3 readout (h = 1..4) | Mode 3 retained | Variant retained |
|---|---|---|
| T4/T5 → readout | —, 19.1%, 4.5%, 0.7% | —, **89.0%**, **32.2%**, 9.0% |
| LC4/LPLC2 → readout (control) | 100%, 57.8%, 16.4%, 3.3% | 100%, 59.8%, 17.2%, 3.5% |

These are **structural** numbers only. Whether the restored routes transmit motion must be measured on dynamics first (§8, step 1).

**Expected runtime cost:** about 1.9× the Mode 3 node count and 1.4× its edges. Mode 3's CPU tick p95 is 14 ms against a 50 ms budget, so the variant should fit. Measure it before relying on it.

## 7. Task 4 — corrected motion-history diagnostic (specification)

- **Already true of the existing pairs:** the final RGB frames are byte-identical, and the earlier motion and physically verified actions differ.
- **Needs controlling:** the 171-dim features that differ at the final capture:
  - occupancy memory differs in 34 of 34 pairs;
  - IPM, brightness and looming channels differ in 14 of 34.

  Matching occupancy memory physically while earlier motion differs may be impossible, because memory records where the actor has been. Use two complementary controls:
  - **Replay-time control (available now):** swap or mask the non-motion channel groups between A and B, as in §2. A model that uses motion keeps its decision under this swap.
  - **Physical control (new pairs):** construct pairs whose occupancy and IPM features match within a stated tolerance at the final capture. Freeze the pairs and the tolerance before evaluating any model.
- **Labels:** labels come only from evaluator-side physical outcomes.
- **Ambiguous cases:** include genuinely ambiguous histories, labelled as such.
- **Separate panel:** keep a natural evaluation that uses all legitimate sensor channels. Occupancy memory is legitimate there.
- **Resolving power:** the unfiltered panel has 4 decisive pairs of 24 and cannot rank models. Any new natural panel needs enough decisive pairs to resolve a 10-point difference under the pair-cluster bootstrap.

## 8. Next experiment (preregistered order; stop before large-scale training)

1. **Transmission at matched initialisation.** Build the variant from the frozen rule (§6). Measure T4/T5 and LC4 path gain to the decision (§3) at matched random initialisation for:
   - Mode 3;
   - the variant;
   - a degree-preserving rewired variant;
   - a matched MLP.

   Use the same input routing, readout set, latent size and step count for all.

   **Pass criterion, fixed now:** variant T4/T5 path gain ≥ 5× Mode 3's, with LC4 path gain within ±50%. No training is needed.
2. **Only if step 1 passes:** train variant, Mode 3, rewired-variant and MLP arms with the Stage 5 recipe (3 seeds, same epochs, same selection rule). Evaluate them on the existing eval split and on the Task 4 replay-time control.

   **Primary endpoint:** EMD-swap transfer, i.e. whether motion now carries the decision. Accuracy is secondary.

   This step is the first new training run and needs explicit approval.
3. **If step 1 fails:** report the negative result. Then examine readout placement, for example whether the 731 readout neurons are the right descending targets for lobula-plate outputs, before any further graph change.

**Controls throughout:**
- The original Stage 5 models stay untouched.
- Do not weaken the comparison models.
- Leave sealed seeds unopened.
- Do not search over subgraphs: one variant, one rule.

---

## Instruction for Antigravity / Codex

```text
VIGIL E.6 — Motion-pathway recovery, step 1 only

Context (already established; do not redo):
- Commits c5daf202 and the E.6 diagnosis commit hold the audit, transmission dynamics and
  full-graph relay audit. Read docs/reports/E6_TRANSMISSION_DIAGNOSIS_AND_CORRECTED_PLAN.md first.
- Finding: Mode 3 omits the lobula-plate relays (VS, HS, H1/H2, LLPC, LPC, LPT); it keeps 0.01% of
  <=3-hop T4/T5->DN flow. Intact T4/T5 path gain to the decision is ~30x below LC4/LPLC2 and ~10x
  below rewired. Input weights, saturation and E/I cancellation are ruled out. The intact model
  decides mainly from occupancy memory (transfer 0.54), which is legitimate history.

Preserve: all Stage 5 checkpoints, runs/e5-*, runs/e6-*, the frozen benchmark, P7.10, sealed seeds.

Task: build the single pathway-preserving variant with the frozen rule in
runs/e6-relay-audit-v1/relay_audit.json["proposed_variant"] (Mode 3 + 26 relay types, 3,147
neurons, same 160 T4/T5 sensory neurons and same 731 readout neurons). Do not change the rule.
Cache it alongside the existing mode2/mode3 subgraphs, with the same file format and fields.

Measure, at matched random initialisation (3 seeds), using the existing
e6_transmission_dynamics.py machinery (path gain, impulse response, cancellation, saturation):
Mode 3, the variant, a degree-preserving rewired variant (seed 42), and the matched MLP where
applicable. Keep input routing, readout set, latent size (32) and 9 steps per history identical.

Pass criterion (fixed): variant T4/T5 path gain >= 5x Mode 3, LC4/LPLC2 path gain within +-50%.
Report pass or fail with the numbers. Also report CPU tick p95 for the variant.

Do not train. Do not evaluate navigation outcomes. Stop and report.
```
