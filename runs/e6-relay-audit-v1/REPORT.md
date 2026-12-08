# E.6 Task 1: Full MaleCNS T4/T5 → Readout Pathway Audit

**Graph:** 165,122 traced neurons, 6,235,682 directed edges with ≥ 5 synapses (MaleCNS v1.0, `mode1_whole_cns_min5`). Mode 2 = 5,177 neurons, Mode 3 = 1,674 (1.01% of the traced graph).

**Flow measure:** A[post, pre] = fraction of the postsynaptic neuron's input synapses from pre; k-hop flow = 1ᵀ_targets Aᵏ 1_sources. *Retained* = flow when every node on the path (sources, relays, targets) must lie inside the subgraph, divided by full-graph flow.

## 1. Reachability (cumulative targets reached within h directed hops)

| Sources → targets | Graph | h=1 | h=2 | h=3 | h=4 |
|---|---|---:|---:|---:|---:|
| all_T4T5 -> descending_neurons | full_graph | 0 | 297 | 1192 | 1317 |
| all_T4T5 -> descending_neurons | within_mode2_nodes | 0 | 43 | 372 | 556 |
| all_T4T5 -> descending_neurons | within_mode3_nodes | 0 | 16 | 118 | 275 |
| mode3_T4T5_160 -> mode3_readout_731 | full_graph | 0 | 60 | 561 | 731 |
| mode3_T4T5_160 -> mode3_readout_731 | within_mode2_nodes | 0 | 13 | 259 | 712 |
| mode3_T4T5_160 -> mode3_readout_731 | within_mode3_nodes | 0 | 16 | 212 | 703 |

T4/T5 never contact a descending neuron directly; every route needs ≥ 2 hops.

## 2. How much T4/T5 → descending flow each reduced graph keeps

| Sources → targets | full-graph flow (h=1..4) | Mode 2 retained | Mode 3 retained |
|---|---|---|---|
| all_T4T5 -> readout_class_DN_VNC_AN | 0, 10.4, 27.7, 44.1 | —, 0.40%, 0.09%, 0.03% | —, 0.08%, 0.01%, 0.00% |
| all_T4T5 -> descending_neurons | 0, 10.3, 12.1, 12.5 | —, 0.40%, 0.14%, 0.04% | —, 0.08%, 0.01%, 0.00% |
| mode3_T4T5_160 -> readout_class_DN_VNC_AN | 0, 0.119, 0.365, 0.643 | —, 0.99%, 0.16%, 0.04% | —, 7.03%, 0.60%, 0.07% |
| mode3_T4T5_160 -> descending_neurons | 0, 0.119, 0.156, 0.198 | —, 0.99%, 0.23%, 0.06% | —, 7.04%, 0.98%, 0.14% |
| LC4_LPLC2 -> descending_neurons | 5.21, 2.33, 1.89, 1.72 | —, —, —, — | 95.46%, 27.64%, 5.33%, 0.88% |

The 160 T4/T5 neurons kept in Mode 3 send 62,543 output synapses (≥ 5 per edge) in the full graph; **2.83%** land on neurons inside Mode 3 and 6.41% inside Mode 2. Main first-hop partners: LPi34 9.18%, Tlp14 6.37%, LLPC1 6.30%, Y11 6.29%, Tlp13 5.36%, LLPC2 5.20%, LPi12 5.08%, TmY20 4.95%, LPi3412 4.19%, Y13 3.80%.

## 3. Relay cell types on ≤ 3-hop T4/T5 → DN paths

Ranked by the flow passing through each type. *KO drop* = fraction of full-graph ≤ 3-hop (≤ 4-hop) T4/T5 → DN flow lost when every neuron of that type is removed.

| Type | Superclass | NT | n | in Mode 2 | in Mode 3 | synapses from T4/T5 | synapses to DN | share of ≤3-hop flow | KO drop ≤3 | KO drop ≤4 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VSm | visual_projection | acetylcholine | 4 | 0 | 0 | 15,907 | 2,199 | 18.04% | 18.03% | 16.43% |
| VST2 | visual_projection | acetylcholine | 7 | 0 | 0 | 5,584 | 1,697 | 11.20% | 11.20% | 9.99% |
| HST | visual_projection | acetylcholine | 2 | 0 | 0 | 1,823 | 1,829 | 7.42% | 7.42% | 6.21% |
| VS | visual_projection | acetylcholine | 18 | 0 | 0 | 146,315 | 2,214 | 6.48% | 6.48% | 5.79% |
| LPT28 | visual_projection | acetylcholine | 2 | 0 | 0 | 1,933 | 488 | 5.59% | 5.59% | 4.76% |
| VST1 | visual_projection | acetylcholine | 5 | 0 | 0 | 2,365 | 788 | 5.23% | 5.22% | 4.56% |
| LLPC1 | visual_projection | acetylcholine | 285 | 0 | 0 | 75,250 | 6,078 | 5.08% | 5.04% | 6.44% |
| LPLC2 | visual_projection | acetylcholine | 185 | 185 | 185 | 58,949 | 22,664 | 4.78% | 4.45% | 4.21% |
| H2 | visual_projection | acetylcholine | 2 | 0 | 0 | 51,876 | 1,795 | 4.73% | 4.73% | 4.02% |
| LPi34 | ol_intrinsic | glutamate | 119 | 0 | 0 | 164,477 | 0 | 3.62% | 3.62% | 4.81% |
| LLPC3 | visual_projection | acetylcholine | 219 | 0 | 0 | 65,958 | 2,626 | 3.54% | 3.54% | 5.32% |
| LPC1 | visual_projection | acetylcholine | 224 | 0 | 0 | 44,102 | 647 | 3.53% | 3.50% | 4.49% |
| LPT31 | visual_projection | acetylcholine | 8 | 0 | 0 | 1,698 | 873 | 2.96% | 2.94% | 2.71% |
| LLPC2 | visual_projection | acetylcholine | 250 | 0 | 0 | 62,837 | 5,554 | 2.91% | 2.87% | 3.60% |
| PS213 | cb_intrinsic | glutamate | 2 | 0 | 0 | 0 | 1,498 | 2.52% | 2.52% | 2.84% |
| LPT50 | visual_projection | gaba | 2 | 0 | 0 | 26,162 | 375 | 2.29% | 2.29% | 2.32% |
| Nod1 | visual_projection | acetylcholine | 4 | 0 | 0 | 1,265 | 928 | 2.15% | 2.14% | 2.52% |
| vCal3 | visual_projection | acetylcholine | 2 | 0 | 0 | 4,711 | 834 | 1.96% | 1.96% | 2.17% |
| DNg46 | descending_neuron | glutamate | 2 | 0 | 0 | 0 | 776 | 1.78% | target | target |
| LPLC1 | visual_projection | acetylcholine | 134 | 119 | 0 | 29,746 | 11,912 | 1.76% | 1.73% | 1.87% |
| LPLC4 | visual_projection | acetylcholine | 97 | 84 | 0 | 188 | 25,938 | 1.73% | 1.73% | 2.37% |
| LPi21 | ol_intrinsic | gaba | 2 | 2 | 0 | 120,138 | 0 | 1.63% | 1.63% | 2.13% |
| LPT21 | visual_projection | acetylcholine | 2 | 0 | 0 | 8,570 | 225 | 1.54% | 1.54% | 1.54% |
| LPi43 | ol_intrinsic | glutamate | 61 | 0 | 0 | 77,867 | 0 | 1.41% | 1.41% | 1.91% |
| Nod5 | visual_projection | acetylcholine | 2 | 0 | 0 | 1,483 | 474 | 1.19% | 1.19% | 1.11% |
| PS352 | cb_intrinsic | acetylcholine | 2 | 0 | 0 | 0 | 1,283 | 1.13% | 1.13% | 1.55% |
| CB4066 | cb_intrinsic | gaba | 14 | 0 | 0 | 0 | 1,551 | 1.07% | 1.07% | 1.28% |
| PS351 | cb_intrinsic | acetylcholine | 4 | 0 | 0 | 0 | 1,038 | 1.07% | 1.07% | 1.36% |
| DNge097 | descending_neuron | glutamate | 2 | 0 | 0 | 0 | 1,544 | 0.96% | target | target |
| Nod4 | visual_projection | acetylcholine | 2 | 0 | 0 | 4,502 | 267 | 0.95% | 0.95% | 1.32% |

## 4. Canonical lobula-plate output populations

| Family | n full | in Mode 2 | in Mode 3 | synapses from T4/T5 | synapses to DN | share of ≤3-hop T4/T5→DN flow |
|---|---:|---:|---:|---:|---:|---:|
| HS | 8 | 0 | 0 | 87,875 | 2,928 | 8.81% |
| VS | 34 | 0 | 0 | 170,171 | 6,898 | 40.95% |
| H1/H2 | 4 | 0 | 0 | 61,007 | 1,795 | 4.87% |
| LPLC | 417 | 388 | 185 | 89,060 | 60,527 | 8.29% |
| LLPC | 761 | 0 | 0 | 204,116 | 14,502 | 11.55% |
| LPC | 380 | 0 | 0 | 93,188 | 1,347 | 4.55% |
| LPi | 755 | 5 | 0 | 821,469 | 0 | 11.31% |
| Y | 1367 | 0 | 0 | 256,988 | 276 | 0.90% |
| LPT | 302 | 0 | 0 | 103,458 | 6,372 | 16.24% |

Shares overlap (a path can cross two relay types), so they do not sum to 100%.

## 5. Proposed pathway-preserving variant (rule frozen before any evaluation)

**Rule:** Mode3 U all neurons of non-source/non-target types whose knockout drops full-graph <=3-hop T4/T5->DN flow by >= 1%. Sensory T4/T5 stays the Mode 3 set of 160; readout stays the exact Mode 3 set of 731; only intermediate relays are added.

**Size:** 3,147 neurons (+1,473 over Mode 3), 49,534 edges ≥ 5 synapses (Mode 3: 35,057).

Relay types added: VSm (4, acet, KO 18.03%), VST2 (7, acet, KO 11.20%), HST (2, acet, KO 7.42%), VS (18, acet, KO 6.48%), LPT28 (2, acet, KO 5.59%), VST1 (5, acet, KO 5.22%), LLPC1 (285, acet, KO 5.04%), H2 (2, acet, KO 4.73%), LPLC2 (185, acet, KO 4.45%, already in Mode 3), LPi34 (119, glut, KO 3.62%), LLPC3 (219, acet, KO 3.54%), LPC1 (224, acet, KO 3.50%), LPT31 (8, acet, KO 2.94%), LLPC2 (250, acet, KO 2.87%), PS213 (2, glut, KO 2.52%), LPT50 (2, gaba, KO 2.29%), Nod1 (4, acet, KO 2.14%), vCal3 (2, acet, KO 1.96%), LPLC1 (134, acet, KO 1.73%), LPLC4 (97, acet, KO 1.73%), LPi21 (2, gaba, KO 1.63%), LPT21 (2, acet, KO 1.54%), LPi43 (61, glut, KO 1.41%), Nod5 (2, acet, KO 1.19%), PS352 (2, acet, KO 1.13%), CB4066 (14, gaba, KO 1.07%), PS351 (4, acet, KO 1.07%).

| Flow (h = 1..4) | Mode 3 retained | Variant retained |
|---|---|---|
| Mode 3 T4/T5 (160) → Mode 3 readout (731) | —, 19.08%, 4.53%, 0.73% | —, 88.98%, 32.15%, 8.95% |
| LC4/LPLC2 → Mode 3 readout (control) | 100.00%, 57.75%, 16.41%, 3.33% | 100.00%, 59.79%, 17.19%, 3.51% |

Readout neurons reached from the 160 T4/T5 within h hops: Mode 3 [0, 16, 212, 703], variant [0, 58, 423, 721].

This is a structural statement only. Whether the restored routes transmit motion to the decision must be measured on the dynamics before any navigation evaluation.
