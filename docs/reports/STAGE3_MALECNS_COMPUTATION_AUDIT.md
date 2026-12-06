# Stage 3 — MaleCNS Computational Graph, Adapter Bypass, Gradient & Temporal Audit (Deliverables 4, 5, 6)

**Audit Script:** [e4_stage3_cns_compute_audit.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_stage3_cns_compute_audit.py)  
**Verified Artifact:** [runs/stage3-compute-audit-20261204-032933-137378/summary.json](file:///D:/rover/runs/stage3-compute-audit-20261204-032933-137378/summary.json)

---

## 1. Complete Parameter & Compute-Graph Audit (`[171]` State + `[18]` Candidate)

Inside `SparseMaleCNSRateNetwork` ([malecns_batch_learn.py:133-360](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_batch_learn.py#L133-L360)):
`out = h_read @ c_out + c_dev @ d_cand + bias_out`

| Component | Role | `Mode 2` (`5,177` nodes) | `Mode 3` (`1,674` nodes) | Notes |
| --- | --- | ---: | ---: | --- |
| `theta` (`g_ij = softplus(theta)`) | Anatomical connectome gains | `255,448` (`41.1%`) | `35,057` (`20.0%`) | Preserves `M_ij`, Dale signs `s_ij` |
| `b_in` | Dense linear sensory projection | **`327,294`** (`52.7%`) | **`127,053`** (`72.6%`) | Exceeds `theta` in BOTH modes |
| `b_cand` | Dense candidate drive to CX/MB | `25,200` | `8,496` | Feeds `cmod_dev` only |
| `c_out` | Dense readout from DN/VNC | `11,340` | `3,655` | Projects `readout_idx -> 5` |
| `d_cand` | **Direct candidate-to-output skip** | `90` | `90` | **Zero biological state dependence** |
| `h_bias` + `bias_out` | Node & output biases | `1,919` | `748` | Additive offsets |
| **Total / Adapter:Connectome Ratio** | — | **`621,291` (`1.432 : 1`)** | **`175,099` (`3.995 : 1`)** | Linear I/O outnumbers synapses |

---

## 2. Adapter Bypass Decomposition & Why Rewired / Frozen Gains Matched Mode 2

Evaluated across `val(1,454)` samples (`rewired_seed=42` properly restored on `MaleCNS_Rewired`):

| Model & Intervention | Risk AP | `Brier_cal` | `ECE_cal` | `Prog r` | `Util r` | Key Attribution |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **`MaleCNS_Mode2` Full** | `0.6233` | `0.0755` | `0.0379` | `0.5424` | `0.3961` | `logit var`: `cns=3.184` vs `d_cand=0.426` (`corr=0.937`) |
| `Mode2` — `d_cand=0` (`cns_no_dcand`) | `0.5887` | `0.0740` | `0.0372` | **`-0.0532`** | **`0.0532`** | **`d_cand` carries nearly 100% of `prog` & `util`** |
| `Mode2` — `h_read=0` (`bypass_only`) | `0.1623` | `0.1561` | `0.1808` | `0.3429` | `0.1283` | `util var`: `bypass=0.1457 > cns=0.1250` |
| `Mode2` — `b_cand=0, d_cand=0` (`sensory_only`) | `0.5718` | `0.0777` | `0.0419` | `0.1580` | `0.1606` | Risk mostly from dense `b_in -> W -> c_out` |
| `Mode2` — `theta` reset to `g=1.0` | `0.6192` | — | — | — | `0.3898` | Resetting all `255k` gains loses only `0.0041` AP |
| **`MaleCNS_Mode3` Full** | `0.6178` | `0.0773` | `0.0486` | `0.5797` | `0.4829` | Smaller graph (`cns_no_dcand` holds `util_r=0.390`) |
| **`MaleCNS_UntrainedGains` (`g=1.0`)** | `0.6243` | `0.0777` | `0.0477` | `0.6210` | `0.4684` | **Matches intact `Mode 2` via `b_in/c_out/d_cand`** |
| **`MaleCNS_Rewired` (`seed=42` restored)** | `0.6392` | `0.0753` | `0.0411` | `0.5744` | `0.4969` | Without `d_cand`: `prog_r=-0.281`, `util_r=0.023` |

**Core Diagnostic Finding:**
1. **`d_cand` DID NOT dominate risk (`logit_risk`), it monopolized action utility (`prog_r`, `util_r`):** For `Mode 2`, removing `d_cand` drops `AP` slightly (`0.6233 -> 0.5887`), **but collapses `prog_r` (`0.5424 -> -0.0532`) and `util_r` (`0.3961 -> 0.0532`)** (`corr(cns, full_util) = 0.0713`, `Rewired` without `d_cand` drops `util_r` to `0.0225`). Because candidate features enter `d_cand` linearly without multiplicative interaction with biological state `h`, utility predictions cannot modulate by obstacle/heading state except linearly.
2. **Dense Echo-State-Style `b_in` / `c_out` Adapters Absorbed Risk Learning:** With `327k` trainable weights in `b_in` + `11.3k` in `c_out` and fixed random-like or rewired reservoir recurrence (`theta` barely modified), ANY well-connected 5,177-node graph (intact, `g=1.0`, or randomly rewired) can map `s_171` to `~0.62–0.64` risk AP!
3. **Note on Closed-Loop `MaleCNS_Rewired` Bug Fixed Here:** During `controlled-cns-cycle-v1`, `MaleCNSRateBackend` did not re-apply `rewired_seed=42` at load time, causing `var_cns` to drop to `0.00156` (`corr(bypass, full) = 0.9999`) during closed-loop eval. Rewiring persistence is now fixed in [malecns_batch_learn.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_batch_learn.py) and [e4_controlled_cns_cycle.py](file:///D:/rover/VIGIL_NEURO_FINAL/e4_controlled_cns_cycle.py).

---

## 3. Exact Temporal Semantics of `bptt=3` (Deliverable 5)

Direct inspection of `SparseMaleCNSRateNetwork.forward_and_grads` ([malecns_batch_learn.py:336-345](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_batch_learn.py#L336-L345)) establishes:
- `h` is reset to **`xp.zeros((self.n_nodes, bsz))`** on every single training sample and closed-loop `score_candidates` call.
- `for _step in range(3): r = w_csr @ h + ext_col; z = tanh(r); h = (1 - 0.45)*h + 0.45*z` performs **3 identical Euler numerical relaxation iterations on ONE frozen snapshot `ext_col`**.
- **It does NOT propagate hidden state across sequential rover control ticks (`20 Hz`) or sequential camera captures (`10 Hz`)**; all temporal memory currently lives in the hand-built `6`-capture `MotionHistoryBuffer` inside `s_171`.

---

## 4. Gradient Flow, Gain Shift Distribution, Saturation & Why `T4/T5` Had `0/36` Effect (Deliverable 6)

- **Tensor Gradient Norms (`Mode 2`):**
  - `d_cand` RMS = **`0.01796`** (`L2 = 0.1704`, `100%` active) — **`6,000x` larger per parameter than `theta`** (`RMS = 0.000003`, `L2 = 0.001477`, only **`17.27%` nonzero**)!
  - `b_in` `L2 = 0.05436`, `c_out` `L2 = 0.03554`, `bias_out` `RMS = 0.01772`.
- **Conductance Gain Deviation Distribution `|g_ij - 1.0|` (`Mode 2`, `255,448` edges):**
  - **`p50 = 0.0000` (over half of all connectome edges stayed at exact `1.0`!)**, `mean = 0.02649`, `p90 = 0.14352`, `p99 = 0.25368`, `max = 0.32934`, `frac(|g-1| > 0.05) = 15.83%`, `frac(> 0.20) = 4.45%`.
  - Hidden `tanh` saturation rate (`|z| > 0.95`): `14.28%` (`Mode 2`), `17.53%` (`Mode 3`).
- **Structural Hops & Pathway Gradient Disparity (Why `T4/T5` Failed Despite Active Firing):**
  - `lc4_lplc2_looming` (`514` nodes): `min_hop = 1` (`100% <= 3 hops` to `readout_idx` via direct `LC4 -> DN` edges), `act_std = 0.6108`, **`theta_grad_l2 = 0.001061`**.
  - `t4t5_directional_motion` (`800` nodes): `min_hop = 2` (`93.63% <= 3 hops`), neurons ARE actively driven (`act_rms = 0.6377`, `act_std = 0.6050`, `b_in_l2 = 42.38`), **YET `theta_grad_l2 = 1.1e-05` — `~100x` smaller than `lc4_lplc2` and `133x` smaller than `descending_command_circuitry` (`0.001467`)!**
  - Furthermore, with `3` damped (`alpha=0.45`) Euler steps starting from `h=0`, `vnc_ascending_feedback` (`2–3` hops downstream of sensory drive, `n_in_sensory=0`) reaches only **`act_rms = 0.00110`** (`~600x` smaller than optic lobes), starving long sensorimotor VNC loops of gradient signal (`th_grad = 0.000166`).
