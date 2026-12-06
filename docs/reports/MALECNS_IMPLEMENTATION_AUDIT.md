# MaleCNS v1.0 Implementation & Verification Audit (`MALECNS_IMPLEMENTATION_AUDIT.md`)

**Boundary Discipline:** Strictly distinguishes **Implemented, Executed & Verified on Disk** from **Proposed Architecture / Pending Behavioral Intelligence**. Passing structural and gradient tests establishes numerical & anatomical integrity *only*; **it does not yet establish biological superiority or improved closed-loop navigation.**

---

## 1. Dataset Release, Acquisition & Checksum Verification

Acquired via [malecns_fetch.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_fetch.py) into `D:\rover\data\male-cns-v1.0\` (raw binary `.feather`/`.tar.gz` excluded in [.gitignore](file:///D:/rover/.gitignore#L9-L17)); full record in [MALECNS_DATA_MANIFEST.json](file:///D:/rover/docs/reports/MALECNS_DATA_MANIFEST.json):
- **Primary Release:** `male-cns:v1.0` (*Cell*, Sept 3, 2026; DOI `10.1016/j.cell.2026.08.015`, portal `https://male-cns.janelia.org/`).
- **Primary Flat Connectome Tables (`md5_verified: true` vs GCS API metadata):**
  1. `body-annotations-male-cns-v1.0-minconf-0.5.feather` (`14,483,314` bytes, SHA-256 `2177e246113e...`)
  2. `body-neurotransmitters-male-cns-v1.0.feather` (`43,282,834` bytes, SHA-256 `95c928922066...`)
  3. `connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather` (`508,025,642` bytes, SHA-256 `9b3beab17bad...`)
- **8 Companion `flyconnectome/2025malecns` Metadata Tables:** `dnan_cluster_function_20260509.csv`, `mcns_fw_edge_comp_mappings.json`, `sensory_network_traversal_model_layers.feather`, `mcns_lvl_6_hsbm_communities.feather`, `mcns_fw_edge_comp.feather` (`100,367,578` bytes), `male-cns-v1.0-synapse-connection-precision-recall-by-roi.csv`, `male-cns-v1.0-traced-synapse-capture-by-roi.csv`, `optic-column-type-assignments-v1.0.xlsx`.

---

## 2. Exact Traced Pool, Sparse CSR Format & Neurotransmitter Mapping

Executed by [malecns_data.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_data.py) (`load_s = 12.14 s` on `data/male-cns-v1.0/`):
- **Traced Population (`status == 'Traced'`):** **`165,122` neurons** sorted by `bodyId` (`int64`).
- **Synapse & Directed-Edge Totals:**
  - `min_syn >= 1`: **`25,563,197` directed chemical edges**, **`124,025,048` synapses**.
  - `min_syn >= 5`: **`6,235,682` directed chemical edges**, **`89,731,552` synapses**.
- **Sparse Matrix Format:** `scipy.sparse.csr_matrix` / `cupyx.scipy.sparse.csr_matrix` (`row = post`, `col = pre`, `indptr`/`indices` as `int32`, data `float32`) so `W @ x_col` computes incoming postsynaptic drive directly without `N x N` dense allocation (note: dense `165,122^2` float32 would require ~`109 GB`). Cached files (`data/male-cns-v1.0/cache/`): `mode1_whole_cns_min5.npz` (`21.7 MB`), `mode2_functional_reduced.npz` (`762 KB`), `mode3_realtime_sub.npz` (`106 KB`).
- **Neurotransmitter Distribution & Sign Convention (`_consensus_nt_sign` in [malecns_data.py:55-73](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_data.py#L55-L73)):**
  - Consensus counts across the `165,122` traced nodes: `acetylcholine = 103,718`, `glutamate = 29,296`, `gaba = 22,055`, `histamine = 5,910`, `unclear = 3,100`, `NaN = 502`, `dopamine = 392`, `octopamine = 101`, `serotonin = 48`.
  - **Assigned chemical signs:** `acetylcholine -> +1.0`; `gaba -> -1.0`; `histamine -> -1.0`; central `glutamate -> -1.0` (`GluCl` inhibition); **excluded (`0.0` explicitly):** motor/efferent `glutamate`, `dopamine`, `serotonin`, `octopamine`, and `unclear/NaN`. Electrical gap junctions and graded non-chemical signaling remain absent.

---

## 3. Female FlyWire (FAFB v783) Correspondence & Functional Pathway Flows

Audited in [FEMALE_TO_MALE_CORRESPONDENCE_AUDIT.md](file:///D:/rover/docs/reports/FEMALE_TO_MALE_CORRESPONDENCE_AUDIT.md) and [MALECNS_FUNCTIONAL_PATHWAYS.md](file:///D:/rover/docs/reports/MALECNS_FUNCTIONAL_PATHWAYS.md):
- **Core VIGIL FAFB (`467` nodes) -> MaleCNS (`165,122` nodes) Homologs:**  
  `LC4` (`104 -> 126`), `LPLC2` (`210 -> 185`), `DNp01` (`2 -> 2`), `EPG` (`47 -> 46`), `PEG` (`20 -> 18`), `PEN_a/PEN1` (`20 -> 20`), `PEN_b/PEN2` (`22 -> 22`), `Delta7` (`42 -> 42`).
- **Newly Connected Motor-Planning & Feedback Families Present in MaleCNS:**  
  `T4a-d` (`6,861`), `T5a-d` (`6,719`), `PFL1/2/3` (`50`), `hDelta (A-M)` (`189`), `Kenyon cells` (`4,064`), `MBON*` (`97`), `DNa/b/p` descending (`412`; total `descending_motor_commands` pool `1,318`), `vnc_premotor_motor` (`13,953`), `AN` ascending feedback (`1,849`; total ascending pool `2,413`).
- **Directed Structural Flows (`min_syn >= 5`):**  
  `T4/T5 -> LC4/LPLC2`: `12,721` edges (`89,132` syn) | **`Optic(T4/T5+LC4/LPLC2) -> CX`: `0` direct edges** (indirect via anterior visual / ascending pathways) | `CX -> DN`: `242` edges | `MB -> DN`: `166` edges | `LC4/LPLC2 -> DN`: `3,997` edges | `DN -> VNC`: `91,760` edges (`1.654M` syn) | `VNC -> AN`: `77,083` edges (`1.329M` syn) | `AN -> Central Brain (CX/MB/DN)`: `22,825` edges (`506,641` syn).

---

## 4. Neural Dynamics Equations, Three Execution Modes & RTX 4050 Measurements

Implemented in [malecns_lif.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_lif.py) and [malecns_batch_learn.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_batch_learn.py):
- **Eq. 1 Spiking Reference (Shiu et al. 2024, `dt = 1.0 ms`):** `v_rest = -52.0 mV`, `v_reset = -52.0 mV`, `v_thresh = -45.0 mV`, `tau_m = 20.0 ms`, `t_refrac = 2.0 ms`, `tau_syn = 5.0 ms`, `w_syn = 0.275 mV`, exact exponential Euler integration `beta_v = exp(-dt/tau_m)` with spike delay buffer and refractory clamp.
- **Eq. 2 Sparse Parameterization & Constraints:** `W_ij = M_ij * s_ij * f(N_ij) * g_ij`, where `M_ij in {0,1}` (fixed connectome CSR mask), `s_ij in {-1, 0, +1}` (fixed Dale's law sign), `f(N_ij) = log(1 + N_ij) / row_sum` (fixed anatomical strength prior), and `g_ij = softplus(theta_ij) >= 0` (trainable nonnegative conductance gain, initialized at `theta_init = 0.541325` -> `g_ij = 1.0`).
- **Eq. 3 Rate Core (`alpha = 0.45`, multi-step recurrent Euler):** `h_{k+1} = (1 - alpha) h_k + alpha tanh(W h_k + B_in s + B_cand c + b)`.
- **Trainable Parameter Inventory vs Fixed Constraints (`STATE_DIM = 155`, `CAND_DIM = 14`, readout dim `5` = `[logit_risk, prog, util, omega_L, omega_R]`):**
  - **Mode 2 (`mode2_functional_reduced`: `5,177` nodes, `255,448` edges, `min_syn >= 3`):** `585,047` trainable floats (`theta=255,448`, `b_in=155x1914=296,670`, `b_cand=14x1400=19,600`, `c_out=2268x5=11,340`, `d_cand=14x5=70`, `bias_out=5`, `h_bias=1914`); `M_ij, s_ij, N_ij` remain strictly fixed.
  - **Mode 3 (`mode3_realtime_sub`: `1,674` nodes, `35,057` edges, `min_syn >= 5`):** `161,303` trainable floats (`theta=35,057`, `b_in=115,165`, `b_cand=6,608`, `c_out=3,655`, `d_cand=70`, `bias_out=5`, `h_bias=743`).
- **Measured RTX 4050 Laptop GPU (`6,140.5 MB` VRAM, `batch_size = 8`) Benchmark** ([MALECNS_RTX4050_BENCHMARK.md](file:///D:/rover/docs/reports/MALECNS_RTX4050_BENCHMARK.md)):
  - `mode1_whole_cns_min5` (`165,122 / 6,235,682`): `48.20 MB` CSR (`126.65 MB` CuPy LIF pool), `138.61 ms` LIF 50×1ms (`NO` vs 50ms budget), `11.17 ms` 5-step rate.
  - `mode2_functional_reduced` (`5,177 / 255,448`): `1.97 MB` CSR (`4.89 MB` pool), `70.38 ms` LIF (`NO`), `2.70 ms` rate (`YES`, `~0.50 s/epoch` steady sparse BPTT at `batch=128, bptt_steps=4`).
  - `mode3_realtime_sub` (`1,674 / 35,057`): `0.27 MB` CSR (`0.86 MB` pool), `50.45 ms` LIF (`NO`), `1.67 ms` rate (`YES`, `~0.19 s/epoch` steady sparse BPTT). *(Note: rate benchmark measures isolated neural forward steps only — NOT full perception + PyBullet + planner loop latency.)*

---

## 5. Exact Scope of the 7 Passing Tests in `test_malecns.py` (`Ran 7 tests in 1.766s`)

1. `test_contract_stabilized_vs_chassis_coupled`: Verifies `CameraExtrinsicContract.effective_pitch_rad()` returns `0.0` when `stabilized_horizon=True` vs IMU pitch when `False`.
2. `test_ray_plane_intersection_matches_trig_to_machine_precision`: Verifies ray-plane intersection agrees with `z = h / tan(...)` to `< 1e-11 m`.
3. `test_resting_silence_and_analytic_rate_agreement`: Verifies Shiu LIF zero-input quiescence at `-52.0 mV` and simulated firing frequency within `+-3 Hz` of the closed-form LIF ISI formula over `2000` steps (`1.0 s`).
4. `test_dale_law_sign_depolarizes_vs_hyperpolarizes`: Verifies ACh (`+1`) depolarizes and GABA (`-1`) hyperpolarizes postsynaptic targets across delayed spikes.
5. `test_sparse_bptt_gradients_match_central_finite_difference`: Verifies exact analytical CSR BPTT gradients match two-sided central finite differences (`delta <= max(2e-4, 0.03*|g|)`) across all 7 parameter tensors (`theta, b_in, b_cand, c_out, d_cand, bias_out, h_bias`).
6. `test_ablation_rewire_oracle_and_motor_adapter`: Verifies circuit edge-mask ablation leaves canonical signs intact, `EmbodiedMotorIntentAdapter` computes forward/turn wheel kinematics, `ORACLE_KEYS` raises `AssertionError` on leakage, and Resolution-IV design builds `16` balanced runs across `8` mechanisms.
7. `test_shadow_executive_preserves_frozen_actions_with_mode3_cns`: Loads `mode3_realtime_sub` in `ShadowProtectedExecutive` alongside frozen `BioCrossingPlanner(predictor=None)` over 25 ticks of `va_alcove_ped__approach_conflict__slate_blue__mL`, verifying `0` oracle leaks, finite MaleCNS shadow logging, and `100%` action preservation (`0` overrides).

**Explicit Negative Gap Statement:** None of these tests evaluate **converged predictive accuracy, velocity estimation, biological vs conventional dominance, or closed-loop goal improvement** — all four remain open empirical tests under Gates 3–8.
