# Female FlyWire (FAFB v783) to MaleCNS (v1.0) Cell-Type Correspondence Audit

## 1. Core VIGIL FAFB Subgraph (467 Neurons across Escape + Compass) vs MaleCNS v1.0

| Group | FAFB v783 Type | FAFB Count | MaleCNS v1.0 Type | MaleCNS Traced Count | Sides (L/R/M) | MaleCNS Consensus NTs | `mcns_fw_edge_comp` Verdicts |
| --- | --- | ---: | --- | ---: | --- | --- | --- |
| escape | `LC4` | 104 | `LC4` | **126** | L:71, R:55 | acetylcholine:126 | dimorphic:5, isomorphic:406, noise:588 |
| escape | `LPLC2` | 210 | `LPLC2` | **185** | L:94, R:91 | acetylcholine:185 | dimorphic:9, isomorphic:574, noise:636 |
| escape | `DNp01` | 2 | `DNp01` | **2** | L:1, R:1 | acetylcholine:2 | dimorphic:3, isomorphic:213, noise:594 |
| compass | `EPG` | 47 | `EPG` | **46** | L:23, R:23 | acetylcholine:46 | isomorphic:177, noise:302 |
| compass | `PEG` | 20 | `PEG` | **18** | L:9, R:9 | acetylcholine:18 | isomorphic:97, noise:237 |
| compass | `PEN_a/PEN1` | 20 | `PEN_a(PEN1)` | **20** | L:10, R:10 | acetylcholine:20 | isomorphic:76, noise:117 |
| compass | `PEN_b/PEN2` | 22 | `PEN_b(PEN2)` | **22** | L:11, R:11 | acetylcholine:22 | isomorphic:90, noise:146 |
| compass | `Delta7` | 42 | `Delta7` | **42** | L:21, R:21 | glutamate:42 | isomorphic:48, noise:154 |

## 2. Connected Motor-Planning & Feedback Families Present in MaleCNS (Absent in VIGIL's Disconnected 467-Node FAFB Graphs)

| Pathway Family | MaleCNS Traced Count | Unique Cell Types | Structural Planning Role |
| --- | ---: | ---: | --- |
| `T4 (a/b/c/d)` | **6861** | 4 | Optic ON motion detection across full bilateral retina |
| `T5 (a/b/c/d)` | **6719** | 4 | Optic OFF motion detection across full bilateral retina |
| `PFL steering (PFL1/2/3)` | **50** | 3 | Central-complex goal-to-steering output comparing heading (EPG) vs goal vector |
| `hDelta (A-M)` | **189** | 13 | Fan-shaped body vector transformation & allocentric/egocentric routing |
| `Kenyon cells (KC*)` | **4064** | 15 | Mushroom body sparse expansion & context memory |
| `MBON*` | **97** | 37 | Mushroom body learned valence/danger readout |
| `DNa/b/p descending` | **412** | 167 | Brain-to-VNC steering (`DNa01/02`), locomotion (`DNb*`), and escape (`DNp01`) |
| `AN ascending` | **1849** | 556 | VNC-to-brain proprioceptive & motor-state feedback loop (impossible in brain-only FAFB) |

## 3. Correspondence Caveats & Biological Fidelity Boundaries
- **Non-identical stoichiometry:** `LC4` expands (`104 -> 126`), `LPLC2` contracts (`210 -> 185`), and `EPG` (`47 -> 46`) + `PEG` (`20 -> 18`) show small inter-individual/sex differences (`isomorphic` vs occasional dimorphic/thresholded edges in `mcns_fw_edge_comp.feather`).
- **Function not inferred from name alone:** Cross-dataset type equivalence identifies homologous anatomy, NOT guaranteed identical physiology or weights.
- **Excluded/Uncertain signs:** In `body-neurotransmitters-male-cns-v1.0.feather`, central `glutamate` is treated inhibitory (`-1`), while glutamate motor/efferent projections and aminergic/unclear neurons retain `sign = 0.0` explicitly.
