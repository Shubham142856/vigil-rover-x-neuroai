# E.6 Task 2: Output-Placement Audit

**Graph analysis only.** No dynamics, no training, no navigation outcomes. Whole traced MaleCNS v1.0 graph (edges ≥ 5 synapses) plus the frozen `mode3_realtime_sub`, `mode3_motion_relay_v1` and `mode3_size_ctrl_v1` graphs. Function labels come from `dnan_cluster_function_20260509.csv` (published annotations) and are reported, not assumed. Script: `VIGIL_NEURO_FINAL/e6_output_placement.py`; full numbers: `output_placement.json`.

The failed 5× gate on `mode3_motion_relay_v1` is unchanged and is not re-evaluated here.

## Answer

**Yes, the readout is poorly placed for motion, but not where expected.**

1. **The escape DNs are already read out, and anatomically they are looming neurons.** DNp01, DNp02 and DNp04 receive no relay input at all; 28–75% of their input is LC4/LPLC2. Better placement cannot route motion into them.
2. **Most wide-field motion output goes to DNs that are not in the graph.** HS, VS and H2 feed DNb03, DNg41, DNg46, DNge097, DNp22 and others, none of which were selected. 156 of the 256 DNs that receive relay input are missing.
3. **The missing DNs are motion-dominated.** In the variant, T4/T5 ÷ LC4 flow is 0.0096 at the current readout and 0.157 at the DNs outside it, about 16× higher.
4. **Motion is diluted across the readout.** 48 of 731 readout neurons carry 90% of T4/T5 flow. 194 readout neurons are ascending (AN) feedback neurons, not motor outputs. This plausibly explains why decoder-free readout gain (2.04×) was lower than decision gain (3.72×).

## 1. What the 731 readout neurons are

They are every DN, VNC and AN neuron in Mode 3 (`malecns_data.py`, `readout_idx = DN | VNC | AN`). The DNs were a fixed core list (LC4/LPLC2-driven escape DNs, DNa01–03, DNb01/02/05) plus annotated locomotion DNs plus the **top 220 DNs by total synapse count**. Nothing in the rule refers to motion pathways.

| Class | Count | Note |
|---|---:|---|
| DN | 297 | of 1,318 DNs in the full graph; 145 have a published function label |
| VNC | 240 | 210 intrinsic, 30 motor |
| AN | 194 | ascending: feedback to the brain, not motor output |

Most common DN labels in the readout: flight 53, steering 13 (+12 "steering?"), walking 12, escape takeoff 14 (across label spellings), song 8.

## 2. Where relay → DN synapses land

| Source → DN | Synapses | On readout DNs | On DNs absent from graph | DNs receiving | of those read out |
|---|---:|---:|---:|---:|---:|
| 26 relay types | 72,844 | 75.9% | 24.1% | 256 | 100 |
| relay, excitatory | 69,420 | 77.8% | 22.2% | 242 | 99 |
| relay, inhibitory | 3,424 | 37.5% | **62.5%** | 73 | 26 |
| LC4/LPLC2 (comparison) | 54,893 | 98.0% | 2.0% | 43 | 39 |
| T4/T5 direct | 0 | — | — | 0 | 0 |

Looming output was covered almost completely by design. Relay output is covered by synapse count (76%), but the 156 missing DNs are the ones where relay input is a large share of their total input (DNg46 50%, DNpe008 37%, DNb03 36%, DNa07 28%, DNp07 26%, DNg41 24%). Most of the inhibitory relay drive is also missing.

**Two relay families reach different DNs:**
- **LPLC1/LPLC4** (lobula-plate–lobula columnar types) supply most relay input to the escape-adjacent DNs (DNp03, DNp05, DNp06, DNp11, DNp35) and to DNb05/DNp31/DNp26. Almost all of these are already read out.
- **HS/VS/H2/LPT/Nod** (wide-field tangential and related) feed DNb03, DNg41, DNg46, DNge094, DNge097, DNp22, DNp53 and DNge043, which are all absent. Of their targets, only DNp15, DNp17 and DNp20 (DNp20 labelled "flight, tuned to rotational flow fields") are read out.

## 3. The named descending neurons

All 14 neurons (7 types × 2) are in Mode 3 and in the readout. Input fraction = share of the neuron's total input synapses.

| Type | Published label | Relay input (frac) | Main relay types | LC4/LPLC2 input (frac) | Hops from T4/T5 (variant) | T4/T5 2-hop flow: Mode 3 → variant |
|---|---|---:|---|---:|---|---|
| DNp01 | escape takeoff (giant fiber) | 0 (0%) | — | 11,198 (31%) | 2–3 | 4.5e-4 → 4.5e-4 |
| DNp02 | escape takeoff | 0 (0%) | — | 4,205 (28%) | 2–3 | 4.5e-5 → 4.5e-5 |
| DNp03 | **flight** | 7,403 (42%) | LPLC4, LPLC1 | 2,492 (14%) | 2–3 | 9.2e-6 → 2.5e-4 |
| DNp04 | escape takeoff | 5 (0.03%) | — | 14,978 (75%) | 2–3 | 1.4e-3 → 1.4e-3 |
| DNp05 | escape takeoff | 1,371 (14%) | LPLC4 | 1,255 (13%) | 2–3 | 2.1e-5 → 2.1e-5 |
| DNp06 | escape takeoff | 2,841 (7%) | LPLC1 | 2,679 (7%) | 2–3 | 2.3e-4 → 3.0e-4 |
| DNp11 | escape takeoff | 1,375 (8%) | LPLC1, LPLC4 | 3,643 (21%) | 2–3 | 6.7e-6 → 8.4e-6 |

All relay synapses onto these seven are excitatory (cholinergic). No T4/T5 neuron contacts any DN directly. DNp03 is labelled **flight**, not escape, so the earlier "escape DNs DNp01–06/11" grouping was inaccurate for DNp03. Within the variant, 3- and 4-hop T4/T5 flow to these seven is 2–100× below the full-graph value; intermediates outside the variant still carry most of the multi-hop route.

## 4. Structural counterfactual

Input-normalized flow (sum over 1–4 hops) when DNs outside the readout may join the graph with their real edges only:

| Graph | Targets | T4/T5 flow | LC4/LPLC2 flow | T4/T5 ÷ LC4 |
|---|---|---:|---:|---:|
| Mode 3 | current 731 | 0.011 | 6.20 | 0.0018 |
| Mode 3 + all DNs | 1,021 DNs not read out | 0.0023 | 0.89 | 0.0026 |
| Variant | current 731 | 0.060 | 6.25 | 0.0096 |
| Variant + all DNs | 1,021 DNs not read out | 0.146 | 0.93 | **0.157** |
| SizeCtrl + all DNs | 1,021 DNs not read out | 0.0023 | 0.90 | 0.0026 |

The missing motion-dominated DNs only matter once the relays are present: relays and placement interact. Without relays (Mode 3, SizeCtrl) the outside DNs carry no extra motion.

Within the variant's current readout, T4/T5 flow is concentrated: 12 neurons carry 50%, 48 carry 90% (DNp17 23%, DNp31 9%, DNp26 6%, DNp04 6%). By class, DN 94%, VNC 3%, AN 3%; for LC4, DN 92%, VNC 2%, AN 6%.

## 5. Proposed follow-up (rule frozen in the script; thresholds await approval)

**RelayDN arm:** Variant + every DN absent from the variant with ≥ 1 relay edge (156 DNs, real edges only). Readout = the 731 minus 156 ascending neurons (fixed seed-0 draw) plus the 156 new DNs, so **readout size and decoder capacity stay at 731**.

**CtrlDN arm:** the same, except the 156 added DNs have **no relay input** and are matched one-to-one on total input synapses (10/50/90th percentiles 184/624/4,557 vs 188/623/4,570). The same 156 ANs are dropped and the node count is the same (3,303).

| Arm | Nodes | Readout | T4/T5 flow | vs Variant | LC4 flow | vs Variant |
|---|---:|---:|---:|---:|---:|---:|
| Variant (original readout) | 3,147 | 731 | 0.060 | 1 | 6.25 | 1 |
| **RelayDN** | 3,303 | 731 | 0.193 | **3.20×** | 6.03 | 0.97× |
| CtrlDN | 3,303 | 731 | 0.060 | 0.99× | 6.03 | 0.97× |

This is a structural prediction. For the relay variant, structural flow predicted 5.5× over Mode 3 and the dynamics delivered 3.72×, so dynamic gains should be expected below 3.2×. The draft preregistration is in `runs/e6-readout-placement-v1/PREREGISTRATION.draft.json`.

## Limits

- Flow is a linear, input-normalized path measure. It ignores dynamics, saturation, timing and learned weights.
- Signs come from consensus neurotransmitter predictions; glutamate is treated as inhibitory, as elsewhere in the project.
- Function labels cover 145 of the 297 readout DNs and fewer of the missing DNs; unlabelled DNs are not assigned a function here.
- The timing bottleneck (last two captures not reaching the readout) is not addressed by placement. Most added DNs are 2–3 hops from T4/T5, the same depth as the current readout.
