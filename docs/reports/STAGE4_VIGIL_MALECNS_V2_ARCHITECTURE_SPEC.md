# Stage 4 — VIGIL-MaleCNS V2 Architecture, Preregistered Stage 5 Plan & Recovery Audit Index (Deliverables 7, 8, 9, 10)

> [!IMPORTANT]
> **ARCHITECTURE REVIEW GATE ACTIVE:** Per Section 9 of the Research Director Recovery Plan, **no new full training run (`Stage 5`) has been launched.** All V2 modules, mathematical formulations, unit checks, CUDA parity tests, and diagnostics across Stages 0–4 are presented here for explicit sign-off before Stage 5 compute is authorized.

---

## 1. Deliverable 7 — VIGIL-MaleCNS V2 Equations, Architecture & Temporal Data Pipeline

**Prototype Implementation:** [malecns_v2_arch.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_v2_arch.py) (`MaleCNSV2Network`, `build_sensory_pathway_mask`, `SURVIVAL_HORIZONS_S`).

### 1.1 Mathematical Formulation (`Eqs. A–F`)

1. **Eq. A — Anatomically Masked Sequential Connectome Core (`step_observation` & `forward_sequence_and_grads`):**
   - Unlike V1 (`bptt=3` resetting `h=0` per snapshot and iterating 3 Euler passes over one static input `ext_col`), V2 maintains persistent connectome neural activity across genuine chronological observations $o_1, \dots, o_T$ ($T$ physical ticks at $20\text{ Hz}$ / $10\text{ Hz}$ camera captures):
     $$h_t = (1 - \alpha) h_{t-1} + \alpha \tanh\!\Big(W_{\mathrm{eff}} h_{t-1} + (B_{\mathrm{in}} \odot M_{\mathrm{sens}}) o_t + b_h\Big), \qquad \alpha = 0.45$$
   - Structural edge conductances strictly preserve connectome mask $M_{ij}$, Dale transmitter signs $s_{ij}$, and normalized synapse counts $f(N_{ij})$:
     $$W_{\mathrm{eff}} = M_{ij} \, s_{ij} \, f(N_{ij}) \, \mathrm{softplus}(\theta_{ij})$$
   - **Pathway-Isolated Sensory Routing ($M_{\mathrm{sens}} \in \{0,1\}^{171 \times N_{\mathrm{sens}}}$):** `build_sensory_pathway_mask()` prevents high-capacity linear crosstalk (`327k` arbitrary dense `b_in` links in V1 Mode 2) by routing:
     - `dims 0..3` (IPM / brightness / contrast) $\rightarrow$ `lc4_lplc2_looming | dynamic_predictive_belief`
     - `dims 4..6` (`raw/res lplc2`, `lc4`) $\rightarrow$ `lc4_lplc2_looming`
     - `dims 7..46` (`4×5` polar memory $p_{\mathrm{occ}}$, known confidence) $\rightarrow$ `dynamic_predictive_belief | causal_active_perception | central_complex_heading`
     - `dims 47..52` (`H_t` goal heading, uncertainty, speed, camera health) $\rightarrow$ `central_complex_heading`
     - `dims 53..154` (`6` captured frames $\times 17$ channels): T4/T5 optic motion (`0..11`) $\rightarrow$ `t4t5_directional_motion`, frame looming (`12`) $\rightarrow$ `t4t5_directional_motion | lc4_lplc2_looming`, gyro/speed/freshness (`13..16`) $\rightarrow$ `central_complex_heading | t4t5_directional_motion`
     - `dims 155..170` (Phase D tracker state `tk16`) $\rightarrow$ `dynamic_predictive_belief | central_complex_heading`.

2. **Eq. B — Low-Rank Connectome Bottleneck & Auxiliary Pathway Supervision (`L_mot`, `L_pred`):**
   - Low-rank biological state bottleneck ($L = 32$):
     $$z_t = \tanh\!\big(h_t[\mathrm{readout}]^\top W_z\big)$$
   - Auxiliary optic velocity readout (forces T4/T5 circuits to encode signed relative crossing velocity before motor readout, addressing the `100×` T4/T5 gradient starvation observed in Stage 3):
     $$\hat{m}_t = h_t[\mathrm{t4t5}]^\top W_{\mathrm{mot}} + b_{\mathrm{mot}}, \qquad \mathcal{L}_{\mathrm{mot}} = \frac{1}{2}\,\mathrm{MSE}(\hat{m}_t, m_t^*)$$
   - Latent next-observation transition head (grounds `(z_t, e_a)` in future world dynamics rather than static shortcuts):
     $$\hat{o}_{t+1} = [z_t,\, e_a] W_{\mathrm{obs}} + b_{\mathrm{obs}}, \qquad \mathcal{L}_{\mathrm{obs}} = \frac{1}{2}\,\mathrm{MSE}(\hat{o}_{t+1}, o_{t+1}^*)$$

3. **Eq. C — Factored Bilinear State–Action Interaction Decoder (`d_cand` Bypass Removed):**
   - Stage 3 proved V1's linear candidate skip `c @ d_cand` carried $\approx 100\%$ of utility/progress fit (`corr = 0.071` with biological state) and Stage 1 proved its short-horizon `pred_util` pulled `MaleCNS_Mode2` into `fwd_8` wall-approaches (`1/12` on `controls`). V2 removes `d_cand` (`allow_direct_bypass = False` default) and scores candidate trajectories via multiplicative state–action gating:
     $$e_a = \tanh(c_a W_a + b_a), \qquad u_{t,a} = \tanh\!\Big(z_t W_{hz} + e_a W_{ae} + \big((z_t P_{\mathrm{bil}}) \odot (e_a Q_{\mathrm{bil}})\big) U_{\mathrm{bil}}\Big)$$
     $$\mathrm{raw}_{t,a} = u_{t,a} W_{\mathrm{out}} + b_{\mathrm{out}} \in \mathbb{R}^{H+3}$$
   - Online closed-loop efficiency: $h_t \rightarrow z_t$ runs **once per tick** (`step_observation`), while `decode_candidates(z_t, c_batch)` evaluates all $K$ candidates via dense $K \times 32$ bilinear products in `< 0.3 ms`.

4. **Eq. D & E — Discrete Multi-Horizon Conditional Survival Hazards & Future Viability:**
   - Adapts [p712_phase_c_train.py](file:///D:/rover/VIGIL_NEURO_FINAL/p712_phase_c_train.py)'s discrete survival formulation to extended crossing horizons `SURVIVAL_HORIZONS_S = (0.25, 0.50, 1.00, 2.00, 4.00)` (up from Phase C's `[0.1, 0.3, 0.6, 1.2, 2.4]` s grid so `3–4 s` pedestrian crossings remain distinguishable):
     $$q_k = \sigma(\mathrm{clip}(\mathrm{raw}_{t,a,k}, -20, 20)), \qquad R_H = 1 - \prod_{k=1}^{H}(1 - q_k)$$
     $$\mathcal{L}_{\mathrm{surv}} = \frac{\sum_{b,k} m_{b,k}\,\mathrm{BCEWithLogits}(\mathrm{raw}_{b,k}, y^{\mathrm{surv}}_{b,k})}{\max(1, \sum_{b,k} m_{b,k})}$$
   - Plus progress $\hat{p}_{t,a}$, calibrated long-horizon path-completion utility $\hat{u}_{t,a}$, and post-maneuver future viability $\hat{v}_{t,a}$ (`L_prog`, `L_util`, `0.5 * L_viab`):
     $$\mathcal{L}_{\mathrm{total}} = \lambda_{\mathrm{mot}} \mathcal{L}_{\mathrm{mot}} + \lambda_{\mathrm{st}} \mathcal{L}_{\mathrm{obs}} + \lambda_{\mathrm{surv}} \mathcal{L}_{\mathrm{surv}} + \lambda_{\mathrm{prog}} \mathcal{L}_{\mathrm{prog}} + \lambda_{\mathrm{util}}\!\left(\mathcal{L}_{\mathrm{util}} + \tfrac{1}{2}\mathcal{L}_{\mathrm{viab}}\right)$$

5. **Eq. F — Executive Alignment (`EventCommit` + `ProgressiveDeadline` Integration):**
   - Candidate utility regression targets must subtract short-horizon bias (`util_target` reflects **full 80-tick completion minus detour hazard**, never bare prefix progress), preventing Stage 1's `fwd_8` trap.
   - Closed-loop switching uses Stage 1's Event-Triggered Hierarchical Motor Commitment rule:
     $$\Delta J_t = J_t(a_{\mathrm{new}}) - J_t(a_{\mathrm{continue}}) > C_{\mathrm{switch}} + \eta_t \quad (\eta_t = 0.12\,\bar{u}_{\mathrm{ROI}})$$
     with Stage-0 tactile/looming/emergency interrupts preserved unconditionally and chunked deadline budgeting capped cleanly within hardware timing margins.

### 1.2 Temporal Sequence Rollout Collection Design (Reusing Phase C Labels)

To train `forward_sequence_and_grads(o_seq, c_final, ...)`:
- Collect contiguous windows $o_{t-T+1 \dots t}$ of length $T = 16$ (`0.8 s` at `20 Hz`, deterministic `_vigil_uid` perception, `ORACLE_KEYS` zero-leak at input) alongside `24`-dim next-step summary targets $o_{t+1}^*$, oracle `4`-dim T4/T5 relative pedestrian velocity $m_t^*$ (training-time only), discrete survival hazard indicators $y^{\mathrm{surv}}_{1..5}$ with right-censoring masks $m_{1..5}$ across `(0.25, 0.50, 1.00, 2.00, 4.00)` s, and post-maneuver viability targets $y^{\mathrm{viab}}$.
- Left–right symmetry augmentation applies the verified involutive mirror (`mirror_crossing_batch` across the entire $T$-step sequence and terminal candidate vector).

---

## 2. Deliverable 8 — Verification of V2 Structural & Gradient Properties

Executed via [test_recovery_v2_gate.py](file:///D:/rover/VIGIL_NEURO_FINAL/test_recovery_v2_gate.py) (`CPU`) and RTX 4050 CUDA smoke verification:
- **Sensory Pathway Routing (`test_sensory_mask_routes_pathways_without_crosstalk`):** Confirmed `M_sens` strictly isolates T4/T5 optic motion rows (`53..154`), looming rows (`4..6`), and CX heading rows (`47..52`) onto their anatomical target sets.
- **True Temporal Persistence (`test_sequential_persistence_and_bilinear_state_dependence`):** Modifying ONLY frame $o_0$ in a 4-tick sequence produces direct candidate prediction changes (`max |Delta q| > 1e-4`, `|Delta util| > 1e-4`) even with identical terminal $o_3$ and `c_final`, AND offline `forward_sequence_and_grads` matches tick-by-tick online `step_observation` + `decode_candidates` within `atol = 1e-6`.
- **Exact Sequence BPTT Gradients (`test_sequence_bptt_analytical_gradients_match_central_finite_differences`):** Central finite differences (`eps = 2.5e-3`) matched analytical sequence BPTT gradients (`< 3%` relative tolerance above float32 floor) across `theta`, `b_in`, `w_z`, `w_a`, `p_bil`, `q_bil`, `u_bil`, `w_hz`, `w_ae`, `w_out`, `w_obs_pred`, and `w_mot_aux`.
- **RTX 4050 CUDA Real Connectome Parity (`mode3_realtime_sub`: `1,674` nodes, `35,057` edges):** `malecns-python.ps1` GPU pass succeeded (`CUDA_V2_OK`, monotone cumulative hazards `r_cum_mono = True`, non-zero connectome & input gradients `th_grad_l2 = 0.000761`, `bin_grad_l2 = 0.049199`).

---

## 3. Deliverable 9 — Conditional Stage 5 Preregistered Experimental Protocol (NOT YET EXECUTED)

> [!CAUTION]
> **Pending Gate Sign-Off:** Do NOT execute any Stage 5 run until the Architecture Review Gate approves this specification and decides whether GPU online inference + Stage 2 tight neural cutoff fixes (`neural_reserve_ms >= 18 ms` or GPU `step_observation`) should be baked in beforehand.

### 3.1 Preregistered Training & Evaluation Arms (`6` Matched Arms)

All arms share identical `P0-1 + P0_2b_LocalClear` + `_vigil_uid` deterministic perception, Stage 1 `EventCommit` + Stage 2 chunked deadline scheduling (with GPU inference for sparse CNS models), `T=16` sequence windows, and bilateral mirror augmentation:
1. **`Planner_Only` (Frozen Baseline):** Native geometric planner (`controls: 9/12`, `val: 4/36`, `test: 2/48`).
2. **`MLP_V2_Matched` (Capacity-Matched Non-Connectome Control):** Bilinear MLP sequence encoder of matched latent dim (`L=32`) and identical losses/data.
3. **`MaleCNS_V2_Full` (`mode3_realtime_sub` or GPU-hosted `mode2`):** Full V2 sequence connectome (`M_sens`, `allow_direct_bypass=False`, bilinear head, `L_mot + L_obs + L_surv + L_util + L_viab`).
4. **`MaleCNS_V2_FrozenGains` (`theta` frozen, `g_ij = 1.0`):** Isolates whether biological synaptic conductance plasticity `theta` contributes beyond static structure + adapters (`b_in`, bilinear readout).
5. **`MaleCNS_V2_Rewired` (`rewired_seed=42`, saved & enforced at inference):** Degree-preserving randomized CSR topology matched in parameter count to test true connectome motif value.
6. **`MaleCNS_V2_T4T5_Ablated` (`apply_circuit_ablation(..., "t4t5_directional_motion")`):** Paired causal lesion test proving directional motion pathway contribution on crossing splits.

### 3.2 Mandatory Acceptance Thresholds & Fresh Non-Sealed Confirmation Panel

Because `val(36)` has now guided multiple architecture choices (`Stage 1–4`), **acceptance MUST satisfy both**:
1. **Closed-loop non-regression + gain on `controls(12)` and `val(36)`** (plus `16/16` static chicane invariance).
2. **Real-time `20 Hz` 1-worker budget:** `p95 <= 48.0 ms`, `p99 <= 50.0 ms`, **verified reduction in `missed > 50 ms` toward `0`** under both nominal and `+14 ms` transient stall tests after raising `neural_reserve_ms` / running CNS step on GPU.
3. **Positive connectome ablation specificity:** `MaleCNS_V2_Full` outperforms `MaleCNS_V2_Rewired` and `MaleCNS_V2_T4T5_Ablated` on sequential motion/crossing metrics (`paired_bootstrap` difference & pathway sensitivity), NOT merely matching via adapters (`Stage 3` lesson).
4. **Fresh Preregistered Non-Sealed Confirmation Panel:** `N >= 48` newly generated crossing scenarios with fresh seeds strictly disjoint from `train(72)`, `val(36)`, `controls(12)`, and **`SEALED_SEEDS` (`871072..871095`)** before ever considering any single-shot sealed holdout unlock.

---

## 4. Deliverable 10 — Consolidated Recovery Audit Index (Stages 0–4)

### 4.1 Positive vs Negative Findings Summary

| Stage | Key Result Type | Verified Finding | Artifact / Report |
| :---: | :---: | --- | --- |
| **0** | **Resolved Bug** | Track anchor key `id(tr)` heap-reuse collision eliminated via deterministic monotonic `_vigil_uid`; `7/7` isolation probes & `5/5` diverging episodes now `100%` deterministic (`0` diffs across seeds/worker history). Fixed `MaleCNS_Rewired` `rewired_seed` reload provenance. | [STAGE0_DETERMINISM_CLOSURE.md](file:///D:/rover/docs/reports/STAGE0_DETERMINISM_CLOSURE.md) |
| **1** | **Root Cause Reversal** | `MaleCNS_Mode2`'s `1/12` control failure (`113.25` stops) was **NOT risk over-braking**: **`D2_RiskOnly_Mode2` recovered `7/12` (`56.83` stops)** while **`D2_UtilProgOnly_Mode2` collapsed to `0/12` (`126.92` stops)** due to `+1.01..+1.29` `pred_util` pulling onto short-horizon `fwd_8`. **`E1_EventCommit_BioMLP` restored `Bio_Full_MLP` `5/12 -> 7/12` (`0` contacts)**. Native `Planner_Only` still leads (`9/12` controls, `4/36` val). | [STAGE1_EXECUTIVE_FACTORIAL_REPORT.md](file:///D:/rover/docs/reports/STAGE1_EXECUTIVE_FACTORIAL_REPORT.md) |
| **2** | **Refuted Shortcut & Honest Latency** | Hardcoding `K=24` coarse pre-screening loses `70.2%` of optimal choices and `46.8%` of safe non-brake bypasses; progressive chunking (`chunk_size=16`) preserves `p95 <= 47.9 ms` (`p99 = 49.24 ms`) for `Bio_Full_MLP` even under `+14 ms` stalls (`7/2160` misses), **but `Mode 2` CPU `SpMM` misses `276/2160` (`p95 = 55.9 ms`)** and unguarded post-reserve overhead causes `1.3%–12.8%` misses on Python non-RTOS (no hard-RT claim made). | [STAGE2_DEADLINE_ENGINEERING_REPORT.md](file:///D:/rover/docs/reports/STAGE2_DEADLINE_ENGINEERING_REPORT.md) |
| **3** | **Architectural Root Cause** | `b_in` (`327k` Mode 2 / `127k` Mode 3) outnumbers connectome `theta` (`1.43x` / `4.00x`); `d_cand` monopolized utility (`corr=0.07` with CNS state); `bptt=3` iterated 3 identical steps from `h=0`; `p50 |g_ij-1| = 0.0`; `T4/T5` had `100×` smaller `theta` gradient (`1.1e-5`) than `LC4/LPLC2` (`1.06e-3`); VNC feedback damped to `act_rms=0.00110`. | [STAGE3_MALECNS_COMPUTATION_AUDIT.md](file:///D:/rover/docs/reports/STAGE3_MALECNS_COMPUTATION_AUDIT.md) |
| **4** | **V2 Module Verified** | `MaleCNSV2Network` implements genuine $T$-tick recurrent state, `M_sens` pathway mask, bilinear state-action interaction (`no d_cand`), multi-horizon survival hazards, and auxiliary T4/T5/obs heads; `7/7` recovery unit tests + finite-diff gradients + RTX 4050 CUDA smoke check verified. | [malecns_v2_arch.py](file:///D:/rover/VIGIL_NEURO_FINAL/malecns_v2_arch.py) |

### 4.2 Architecture Review Gate Checklist

- [x] Stage 0 determinism discrepancy root-caused and regression-tested (`_vigil_uid`, `rewired_seed`)
- [x] Frozen baselines, `runs/controlled-cns-cycle-v1/`, and `SEALED_SEEDS (871072..871095)` untouched
- [x] Stage 1 `2×2` factorial + component ablations + `EventCommit` verified without threshold hacks
- [x] Stage 2 `K` pruning regret & uncontended 1-worker latency audited without false hard-RT claims
- [x] Stage 3 compute graph, `d_cand`, `bptt=3`, gradient starvation, and `T4/T5` failure quantified
- [x] Stage 4 V2 architecture + finite-diff gradients + CUDA smoke check verified
- [ ] **GATE HOLD:** Awaiting Research Director authorization before touching neural cutoff tuning or launching any Stage 5 training run.
