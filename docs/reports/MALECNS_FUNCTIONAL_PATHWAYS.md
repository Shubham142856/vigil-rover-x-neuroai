# MaleCNS v1.0 Functional Pathway Extraction & Structural Reachability

## 1. Seven Sensorimotor Circuit Inventories (`status == 'Traced'`, N = 165,122 Neurons)

| Functional Circuit | Traced Neurons | Known-Sign Fraction | Unknown / Modulatory NTs | Top Consensus NT Breakdown |
| --- | ---: | ---: | ---: | --- |
| `optic_t4_t5` | 13,581 | 1.000 | 1 | acetylcholine:13580, unclear:1 |
| `optic_lc4_lplc2` | 542 | 1.000 | 0 | acetylcholine:542 |
| `central_complex_heading_steering` | 847 | 1.000 | 0 | acetylcholine:805, glutamate:42 |
| `mushroom_body_memory` | 4,495 | 0.926 | 332 | acetylcholine:4114, dopamine:332, glutamate:26, gaba:23 |
| `descending_motor_commands` | 1,318 | 0.968 | 42 | acetylcholine:931, gaba:241, glutamate:104, unclear:36 |
| `vnc_premotor_motor` | 13,953 | 0.930 | 974 | acetylcholine:5557, gaba:5317, glutamate:2405, unclear:619 |
| `ascending_feedback` | 2,413 | 0.976 | 59 | acetylcholine:1791, gaba:417, glutamate:142, unclear:57 |

## 2. Structural Sensorimotor Bridge Flows (`min_synapses >= 5` Directed Chemical Edges)

| Anatomical Bridge | Directed Edges (>=5 syn) | Total Synapses |
| --- | ---: | ---: |
| `T4/T5 -> LC4/LPLC2` | **12,721** | 89,132 |
| `Optic(T4/T5+LC4/LPLC2) -> CX` | **0** | 0 |
| `CX (EPG/PFL/hDelta) -> Descending(DN)` | **242** | 5,295 |
| `MB -> Descending(DN)` | **166** | 4,009 |
| `LC4/LPLC2 -> Descending(DN)` | **3,997** | 92,743 |
| `Descending(DN) -> VNC Premotor/Motor` | **91,760** | 1,654,223 |
| `VNC -> Ascending(AN)` | **77,083** | 1,329,454 |
| `Ascending(AN) -> Central Brain (CX/MB/DN)` | **22,825** | 506,641 |

Notice why Female FAFB (`467` nodes across two isolated files) could not plan structurally: FAFB brain-only had **0 VNC premotor/motor neurons** and **0 Ascending feedback edges**, leaving sensory looms disconnected from closed-loop descending-to-body steering.

## 3. Extracted Sparse Execution Subgraphs
- **Mode 2 (`mode2_functional_reduced`):** `5,177` neurons, `255,448` directed synapses (`min_syn >= 3`), `sensory=1914`, `cand_mod=1400`, `readout(DN+VNC+AN)=2268`.
- **Mode 3 (`mode3_realtime_sub`):** `1,674` neurons, `35,057` directed synapses (`min_syn >= 5`), `sensory=743`, `cand_mod=472`, `readout=731`.
