# VIGIL Rover X — Unified Mathematical Registry

**Purpose:** Formal mathematical inventory of every perception, connectome-constrained neural dynamics, spatial memory, prediction, active-sensing, decision, arbitration, and real-time scheduling mechanism in VIGIL Rover X (`D:\rover\VIGIL_NEURO_FINAL\`).  
**Discipline:** Explicitly distinguishes **Implemented & Verified Code** (citing exact files and lines) from **Proposed MaleCNS Extensions**; removes zero existing mechanisms.

---

## Summary Ledger: Proposal Equations 1–10 vs Existing Implementation

| Eq | Concept | Status in VIGIL Today | Exact Existing Source | Proposed MaleCNS Extension / Upgrade |
| --- | --- | --- | --- | --- |
| **Eq. 1** | Biological spiking LIF dynamics | **Implemented & Unit-Tested (`test_malecns.py`)** | `malecns_lif.py:35-193` | Offline Shiu et al. 2024 sparse CSR (`165,122` traced neurons; `138.61 ms` vs `50 ms`) |
| **Eq. 2** | Connectome-constrained synaptic weights | **Implemented (`W_ij = M_ij s_ij f(N_ij) softplus(theta_ij)`)** | `malecns_lif.py:71-85`, `malecns_batch_learn.py:113-223`, `camera_escape.py:57-73`, `compass_benchmark.py:25-95` | Nonnegative conductance gains `g_ij >= 0` preserving `M_ij` & Dale signs `s_ij` |
| **Eq. 3** | Recurrent firing-rate dynamics | **Implemented & Finite-Diff Verified** | `malecns_lif.py:195-232`, `malecns_batch_learn.py:240-362`, `camera_escape.py:69-72`, `compass_benchmark.py:111` | `h_{t+1} = (1-alpha)h_t + alpha*tanh(W h_t + B_in o + B_cand c + b)` (`Mode 2: 2.7 ms`, `Mode 3: 1.67 ms`) |
| **Eq. 4** | T4/T5 Hassenstein–Reichardt motion | **Implemented & Verified (`10/10` motion probe)** | `t4_t5_vision.py:164-296`, `predictive_belief_interface.py:173-185` | Paired with stabilized `gyro_y=0.0` camera contract (`P0-1`) |
| **Eq. 5** | Looming expansion `theta(t)` / `TTC` & LC4/LPLC2 | **Implemented & Verified** (`12/12` R05 / EMD reference parity) | `t4_t5_vision.py:183-206`, `camera_escape.py:37-55` | Integrated alongside T4/T5 into dynamic track conditioning & Stage-0 stop |
| **Eq. 6** | Central-complex circular heading memory | **Implemented & Verified** (EPG attractor + von Mises Kalman filter) | `compass_benchmark.py:48-140`, `spatial_belief_v2.py:29-238` | Feeds `H_t` goal-heading & heading uncertainty `sigma_psi` into MaleCNS `CX` |
| **Eq. 7 / RD Eq. 2** | Predictive spatial memory `[p_s, p_d, u, a]` | **Implemented in Shared Interface (`test_predictive_belief.py`)** | `predictive_belief_interface.py:213-232`, `e4_experiment_p02_occupancy.py:95-190`, `sensor_occupancy_map.py:75-343` | Combines `P0-1 + P0_2b_LocalClear` static grid `p_s` with conditioned dynamic tracks `p_d` |
| **RD Eq. 4 & 5** | Predictive moving-object state `z_t` & space-time risk `R(a)` | **Implemented (`conventional_kalman` vs `bio_motion_conditioned`)** | `p712_phase_d_belief.py:44-220`, `predictive_belief_interface.py:109-290` | Constant-velocity `z_{t+k}` + `sigma_k` propagated over `H=20` (`1.0 s`) trajectories |
| **Eq. 8** | Learned internal action-conditioned world model | **Implemented (`PortableBioCrossingPredictor` & `SparseMaleCNSRateNetwork`)** | `e4_bio_crossing_train.py:70-178`, `malecns_batch_learn.py:113-362` | Needs clean `P0-1+LocalClear` + `R(a)` dataset regeneration (`Gate 4`) before full sweep |
| **Eq. 9** | Causal information recoverability `G_t(a)` | **Implemented** (`G_t` ray-cast visibility + `U_task` entropy reduction) | `p712_phase_e3_geometry.py:212-260`, `spatial_belief_v2.py:287-315` | Condition VOI / scan utility on MaleCNS recurrent uncertainty state |
| **Eq. 10 / RD Eq. 6** | Autonomous utility + independent safety shield | **Implemented & Shadow-Tested (`Stage 6`)** | `e4_bio_crossing_planner.py:165-337`, `safety_arbitrator_v2.py:164-439`, `malecns_interface.py:158-223` | `ShadowProtectedExecutive` verified preserving `100%` actions & zero oracle leak |

---

## Detailed Registry by Mechanism

### 1. Biological Spiking Neural Dynamics (Eq. 1 — MaleCNS Reference)
- **Status:** **Implemented in MaleCNS Module (`VIGIL_NEURO_FINAL/malecns_lif.py`, Eq. 1)**; absent in prior FAFB v783 runtime controllers.
- **Equations:**
  - Membrane ODE: $\tau_m \frac{dV_i}{dt} = -(V_i - V_{\text{rest}}) + R_m I_i(t)$, discretized at step $\Delta t$ (`dt = 0.0005–0.002 s`):
    $V_i^{k+1} = \beta V_i^k + (1 - \beta)(V_{\text{rest}} + R_m I_i^k) - S_i^k (V_{\text{thr}} - V_{\text{reset}})$ where $\beta = \exp(-\Delta t / \tau_m)$, spike $S_i^k = \mathbb{I}[V_i^k \ge V_{\text{thr}}]$, followed by refractory clamp (`t_ref = 2.0 ms`, Shiu et al. 2024 parameters: $V_{\text{rest}} = -52\text{ mV}, V_{\text{thr}} = -45\text{ mV}, V_{\text{reset}} = -52\text{ mV}, \tau_m = 20\text{ ms}, w_{\text{syn}} = 0.275\text{ mV}$ scaling, synaptic delay queue).
- **Source Files:** `VIGIL_NEURO_FINAL/malecns_lif.py` (new); reference Shiu et al., *Nature* 2024 (`10.1038/s41586-024-07763-9`).
- **Dimensions & Units:** $V \in \mathbb{R}^{B \times N_{\text{neurons}}}$ [mV], $S \in \{0,1\}^{B \times N_{\text{neurons}}}$ [spikes/step], $W \in \mathbb{R}^{N \times N}$ sparse CSR [mV / spike].
- **Assumptions & Known Limits:** Predicted consensus transmitters carry classification error (`glutamate` treated inhibitory `-1` in central fly CNS except verified excitatory neuromuscular junctions; `GABA` `-1`; `ACh` `+1`; unknown signs retained explicitly as zero/uncertain in sensitivity runs). Does not fit within 50 ms real-time budget for whole 166k-neuron simulation at $\Delta t \le 1\text{ ms}$.
- **Biological Justification:** Grounded directly in whole-brain *Drosophila* connectome LIF simulations (Shiu et al. 2024).

### 2. Connectome-Constrained Synaptic Parameterization (Eq. 2)
- **Status:** **Existing fixed normalization + New Trainable Nonnegative Gain `g_ij` (`malecns_cns_model.py`)**.
- **Equations:**
  - Legacy FAFB fixed: $W^{\text{FAFB}}_{ij} = \frac{M_{ij} s_j N_{ij}}{\max(1, \sum_k |M_{ik} s_k N_{ik}|)}$ (`compass_benchmark.py:93-95`, `camera_escape.py:60-61`).
  - Unified MaleCNS (Eq. 2): $W_{ij} = M_{ij}\, s_{ij}\, f(N_{ij})\, g_{ij}$, where $M_{ij} \in \{0, 1\}$ is the fixed anatomical CSR adjacency mask (`synapses >= min_syn`), $s_{ij} \in \{+1, -1, 0\}$ is predicted presynaptic neurotransmitter sign (`ACH -> +1`, `GABA/GLUT -> -1`, unknown masked), $f(N_{ij}) = \frac{\log(1 + N_{ij})}{\text{row\_scale}}$ stabilizes heavy-tailed synapse counts $[1..10^4]$, and $g_{ij} = \text{softplus}(\theta_{ij}) \ge 0$ (or clamped $g_{ij} \in [g_{\min}, g_{\max}]$) is trainable synaptic conductance gain preserving excitation/inhibition sign (Dale's law / anatomical sparsity).
- **Inputs / Outputs:** Pre/post sparse CSR indices `(indptr, indices)`, synapse counts `N_ij`, transmitter signs `s_ij` -> effective signed sparse weights `W_eff` per mini-batch gradient step.
- **Known Limits:** Anatomical synapse count $N_{ij}$ is not a physiological conductance measurement; electrical gap junctions and neuromodulators (DA/5-HT/OA) are absent from chemical weight tables.

### 3. Recurrent Firing-Rate Neural Computation (Eq. 3)
- **Status:** **Implemented (legacy FAFB)** + **Unified MaleCNS Sparse Rate Core (`malecns_cns_model.py`)**.
- **Equations:**
  - Legacy: $r_{t+1} = \operatorname{clip}\big(r_t + 0.15(\tanh(W_{\text{norm}} r_t) - r_t), 0, 2\big)$ (`compass_benchmark.py:111`); $x_{t+1} = x_t + 0.2(\tanh(d_t + 0.8 W x_t) - x_t)$ (`camera_escape.py:71`).
  - MaleCNS unified Euler rate model (`dt_ctrl = 0.05 s`, sub-steps `K_sub = 2..4`):
    $h_i(t + \Delta t) = (1 - \alpha_i) h_i(t) + \alpha_i \phi\left(\sum_j W_{ij} h_j(t) + B_i o_t + b_i\right)$, $\alpha_i = \Delta t / \tau_i$, $\phi(\cdot) = \tanh(\cdot)$ or $\text{softplus}(\cdot)/\text{ReLU}$ as configured.
- **Dimensions:** $h_t \in \mathbb{R}^{B \times N_{\text{sub}}}$, inputs $o_t \in \mathbb{R}^{B \times D_{\text{sens}}}$, outputs at DN/motor readout neurons $y_t \in \mathbb{R}^{B \times D_{\text{out}}}$.

### 4. Visual Contrast Adaptation, Ego-Motion Homography & T4/T5 EMD Motion (Eq. 4)
- **Status:** **Implemented & Verified (`10/10` matched directional ordering, `e4_crossing_motion_probe.py`)**.
- **Equations (`VIGIL_NEURO_FINAL/t4_t5_vision.py:30-296`):**
  - **Weber luminance normalization (`lines 30-34, 152-154`):** $L = (0.299 R + 0.587 G + 0.114 B)/255$; $g_{\text{adapt}} = \frac{0.5}{\max(\bar L, 0.12)}$; $\tilde L = \operatorname{clip}(L \cdot g_{\text{adapt}}, 0, 2)$.
  - **IMU 3D rotation homography warp (`lines 37-95, 264-272`):** Compensates yaw $\Delta \psi = \omega_z \Delta t$ and pitch $\Delta \theta = \omega_y \Delta t$ via inverse planar homography $p_{t-1} \sim K R_x(\Delta \theta) R_y(\Delta \psi)^{-1} K^{-1} p_t$ with $f_x = f_y = \frac{96}{2\tan(33^\circ)} \approx 73.914\text{ px}$, $c_x=63.5, c_y=47.5$, bilinearly warping delayed maps before temporal correlation.
  - **High-pass temporal filter + ON/OFF rectification (`lines 156-162`):**
    $H_t = \alpha_h (\tilde H_{t-1} + \tilde L_t - \tilde L^{\text{warp}}_{t-1})$, $\alpha_h = \frac{\tau_h}{\tau_h+\Delta t}$ ($\tau_h = 0.25\text{ s}$); $E^{\text{ON}} = \max(H_t - c_\theta, 0)$, $E^{\text{OFF}} = \max(-H_t - c_\theta, 0)$ ($c_\theta = 0.015$).
  - **Hassenstein–Reichardt 2-quadrant EMD (`lines 161-176`):**
    $\Lambda_t = \alpha_l \tilde\Lambda_{t-1} + (1 - \alpha_l) E_t$ ($\tau_l = 0.05\text{ s}$);
    $D_h(y,x,t) = \Lambda(y,x,t) E(y,x+1,t) - E(y,x,t)\Lambda(y,x+1,t)$ summed across ON (`T4`) and OFF (`T5`); analogous vertical $D_v$ with $+y$ shift.
  - **3-sector representation (`lines 213-282`):** `spatial_bio_13` = `[res_h[0:3], res_e[0:3], res_v[0:3], raw_h[0:3], lateral_imbalance]`.
- **Temporal Resolution & Inputs:** Camera updates at `10 Hz` ($\Delta t = 0.10\text{ s}$), `96x128` uint8 RGB + `(gyro_z, gyro_y)` -> `13`-dim spatial motion + `LPLC2/LC4` scalars.
- **Known Failures:** `10 Hz` sampling aliases fast angular jumps; `T4/T5` spatial pooling into 3 horizontal strips loses fine-grained object-ID persistence during occlusion; did not outperform `Dir_Ablated` (`AP 0.6567 vs 0.6616`) on ghost-wall-corrupted crossings.

### 5. Biological Looming & Time-to-Collision (`LPLC2`, `LC4`, `DNp01`, Eq. 5)
- **Status:** **Implemented & Verified (`t4_t5_vision.py:178-206`, `camera_escape.py:13-73`, `safety_arbitrator_v2.py:164-215`)**.
- **Equations:**
  - Ideal pinhole looming geometry: $\theta(t) = 2 \arctan(l / z(t))$, $\text{TTC} \approx \sin\theta / \dot\theta$ (conceptual Eq. 5 for approaching targets).
  - Pixel-space 4-quadrant LPLC2 outbound opponency (`t4_t5_vision.py:183-198`):
    $Q_k = 10^3 \cdot \operatorname{mean}_{(x,y)\in \text{quad}_k} \max(d_k(y,x), 0)$ for $k\in\{L,R,U,D\}$;
    $\text{LPLC2} = \left(\prod_{k=1}^4 \max(Q_k - 0.02, 0)\right)^{1/4}$.
  - LC4 translational-drift gate (`lines 201-205`):
    $I_{\text{lat}} = 10^3 |\operatorname{mean}(D_h)|$; $g_{\text{rad}} = \max\left(0, 1 - \frac{I_{\text{lat}}}{\max(0.5(Q_L+Q_R)+10^{-6}, 0.15)}\right)$; $\text{LC4} = \overline{Q} \cdot g_{\text{rad}}$.
- **Known Failures:** Correctly suppresses lateral crossings (`g_rad -> 0`), which means LPLC2/LC4 alone intentionally cannot solve side-crossing wait-vs-pass timing.

### 6. Ground-Plane Camera IPM & Adaptive Physical Braking Envelope
- **Status:** **Implemented (`ground_range_estimator.py:27-161`, `p710_audit_observability.py:24-115`) + Extrinsic Contract Audited in `P0-1`**.
- **Equations:**
  - Camera-to-ground contact range: $\alpha_{\text{eff}} = \theta_{\text{tilt}} + \theta_{\text{pitch,eff}} + \arctan\left(\frac{v_{\text{bot}} - c_y}{f_y}\right)$, $z_{\text{cam}} = \frac{h_{\text{cam}}}{\tan\alpha_{\text{eff}}}$, $x_{\text{rel}} = z_{\text{cam}} + x_{\text{cam,off}} - 0.015$, $y_{\text{rel}} = z_{\text{cam}} \frac{c_x - u}{f_x}$.
  - Adaptive stopping distance (`ground_range_estimator.py:150-161`):
    $a_{\text{eff}}(\mu) = 0.80 \cdot \min(1.0, \max(0.30, \mu)/0.60)$;
    $d_{\text{stop}}(v, \mu) = v \tau_{\text{react}} + \frac{v^2}{2 a_{\text{eff}}(\mu)} + d_{\text{margin}}$ ($\tau_{\text{react}}=0.10\text{ s}, d_{\text{margin}}=0.05\text{ m}$).
- **Known Failures (Audited in `P0-1`):** `SensorLocalOccupancyMap.update()` passed leaky IMU `gyro_y` `pitch_rad` into a horizon-stabilized render (`stabilized_horizon=True`), causing up to `14.75 cm` close bias (`[31,48]`, `[36,50]` false corridor walls).

### 7. Central-Complex Heading Memory & Circular Bayesian Statistics (Eq. 6)
- **Status:** **Implemented (`compass_benchmark.py:15-140`, `spatial_belief_v2.py:29-238`)**.
- **Equations:**
  - Spectral connectome E-PG column embedding (`compass_benchmark.py:42-65`): eigen-decomposition of symmetrized EPG excitation minus Delta7 inhibition gives column phases $\phi_i \in [-\pi, \pi)$; circular readout $\hat\psi = \operatorname{atan2}(\sum_i r_i \sin\phi_i, \sum_i r_i \cos\phi_i)$ (Eq. 6).
  - Circular von Mises propagation & fusion (`spatial_belief_v2.py:29-67, 181-238`):
    $R(\kappa) = I_1(\kappa)/I_0(\kappa)$; $\kappa_{\text{pred}} = R^{-1}\left(R(\kappa_t)\exp(-\tfrac{1}{2}\sigma^2_{\text{proc}})\right)$;
    consistent cue vector fusion $(\kappa_x, \kappa_y) = \kappa_{\text{pred}}(\cos\mu,\sin\mu) + \kappa_{\text{vis}}(\cos\psi_{\text{vis}},\sin\psi_{\text{vis}})$; conflicting cue ($|\Delta| > 35^\circ$) mixture $0.6 R(\kappa_{\text{pred}})e^{i\mu} + 0.4 R(\kappa_{\text{vis}})e^{i\psi_{\text{vis}}}$ preventing overconfident jumps; calibrated circular std $\sigma_\psi = \sqrt{-2\ln R(\kappa)}$.

### 8. Spatial Occupancy Grid, Belief Map & Dynamic Object Tracking (Eq. 7)
- **Status:** **Implemented (Combined Log-Odds + Separate Kalman Dynamic Tracker)**; **Decoupled `[p_s, p_d, u, a]` Proposed (Eq. 7)**.
- **Equations:**
  - `SensorLocalOccupancyMap` (`80 x 63` cells at `0.03 m`, `x in [-0.45, 2.05]`, `y in [-1.15, 1.15]` in BIO-1, `-0.95..0.95` default):
    $L_t(c) = \operatorname{clip}\left(e^{-\Delta t/\tau_{\text{decay}}} L_{t-1}(c) + \Delta L(o_t, c), -4.0, 4.5\right)$, $p_t(c) = (1 + e^{-L_t(c)})^{-1}$; discrete state `1` (free) if $p<0.35 \land \text{age} \le 2.5\text{ s}$, `2` (occ) if $p\ge 0.60 \land \text{age} \le 8.0\text{ s}$, else `0` (unknown).
  - `ProbabilisticDynamicTracker` (`p712_phase_d_belief.py:44-220`): Constant-velocity 2D Kalman tracker $z = [x, y, v_x, v_y]$ (`max_tracks=4`) with position/velocity variance propagation $\sigma^2_{\text{pos}} \leftarrow \sigma^2_{\text{pos}} + \Delta t^2 \sigma^2_{\text{vel}} + q_{\text{pos}}\Delta t$ and nearest-neighbor association ($r_{\text{meas}}=0.008\text{ m}^2$).
- **Known Failures (Critical — Diagnosed in Write Provenance):**
  1. `np.add.at` hit accumulation writes up to `+19.8` unclamped log-odds in 1 capture vs deduplicated `-0.50`/`-0.45` free clearing.
  2. Global `n_clip < 35` disables ALL free-ray clearing when bottom-edge clipping reaches 35 columns.
  3. Static and moving actors share one `L_t(c)` array (`8.0 s` persistence), painting ghost walls in dynamic doorways (`27.38 t` mean delay after clear).
- **Proposed Eq. 7 Upgrade:** Separate $b_t(c) = [p_s(c), p_d(c), u(c), a(c)]$ alongside local angular clearing & hit deduplication (`P0-2`).

### 9. Learned Action-Conditioned Risk, Progress & Utility World Model (Eq. 8)
- **Status:** **Implemented (`e4_bio_crossing_train.py`, `e4_bio_crossing_features.py`, `e4_bio_crossing_planner.py`)** + **Proposed Recurrent MaleCNS World Model**.
- **Equations:**
  - Present MLP prefix evaluator (`STATE_DIM = 155`, `CAND_DIM = 14`, `hidden = 96`, `latent = 32`):
    $z_t = \tanh(\text{GELU}(\hat s_t W_1 + b_1) W_2 + b_2)$;
    $(\text{logit}_r, \hat p, \hat u) = \text{GELU}([z_t, \hat c(a)] H_1 + b_3) H_2 + b_4$; trained on weighted BCE (risk) + Huber ($\delta=0.25$) progress & utility with analytical backpropagation (`max_rel_err = 2.63e-10`).
  - Proposed Eq. 8 MaleCNS recurrent dynamics: $h_{t+1} = F_\theta(h_t, o_{t+1}, a_t)$ predicting $p_\theta(b_{t+1} \mid h_t, a_t)$.

### 10. Causal Information Recoverability $G_t(a)$ (Eq. 9)
- **Status:** **Implemented (`spatial_belief_v2.py:287-315`, `p712_phase_e3_geometry.py:212-300`)**.
- **Equations:**
  - Binary cell/sector entropy $H_{\text{bin}}(p) = -p\log_2 p - (1-p)\log_2(1-p)$ (`rst == 0` -> `1.35`, `rst == 1` -> `0.08 * H_bin`).
  - Ray-cast visibility gain relative to immediate stop (`p712_phase_e3_geometry.py:245-256`):
    $G_t(a) = \operatorname{clip}\left(\frac{\sum_{c \in \text{ROI}} \mathbb{I}[\text{vis}(c \mid \text{traj}_a) \land \neg\text{vis}(c \mid \text{brake})] \cdot 4 w_t(c) (0.72\, u_t(c))}{0.45 \sum_{c\in\text{ROI}} w_t(c)}, 0, 1\right)$.
  - **Invariant:** Unknown/stale cells NEVER collapse to free (`rst == 0` retains `p = 0.50` / entropy weight `1.35`), and turning away from a blind spot never yields fake gain because weights `w_t(c)` are fixed in rover-to-goal ROI coordinates across all candidates.

### 11. Autonomous Decision Utility $J(a)$, Independent Safety Arbitration & Deadlines (Eq. 10)
- **Status:** **Implemented & Frozen (`ExperimentalG41Planner(arm='D')`, `BioCrossingPlanner`, `safety_arbitrator_v2.py`)**.
- **Equations (`e4_bio_crossing_planner.py:265-320`):**
  - Geometric candidate objective:
    $J_{\text{geom}}(a) = 1.55 (d_{\text{goal}} - d_{\text{end}}) - 0.22 |\Delta\psi_{\text{goal}}| + 0.42 \min(0.25, c_{\min}) - 0.35 u_{\text{unk}} - (0.008 L + 0.012 N_{\text{turn}}) - 0.08 \mathbb{I}[a_0=\text{brake}]$.
  - Active-sensing + learned utility:
    $J(a) = J_{\text{geom}}(a) + \mathbb{I}[\neg\text{fwd\_clear}](0.85\,\text{VOI}(a) - 0.35\, c_{\text{sense}}) - 2.40\,\hat p_{\text{risk}}(a) + 0.45\,\hat p_{\text{prog}}(a) + 1.25\,\hat u_{\text{util}}(a)$.
  - **Independent Stage-0 Safety Guard (`e4_bio_crossing_planner.py:166-195`):** Executes BEFORE any learned head (`whisker_left or whisker_right`, `!camera_healthy`, `em_stop` via `fuse_biological_visual_threat`), cannot be overridden by $J(a)$.
  - **Arbitration Risk Heuristic (`safety_arbitrator_v2.py:427-431`):** $R_{\text{arb}}(r_4, r_8) = \min(1, \max(r_4, r_8) + \kappa |r_4 - r_8|)$, $\kappa=0.50$ (heuristic conservative combination, not a formal safety guarantee).
  - **Deadline Enforcement (`e4_bio_crossing_planner.py:225-248`):** Control tick budget `total_budget_ms = 48.0 ms` (against `20 Hz` = `50 ms` physics tick); drops into fast non-active geometric lattice if remaining budget `<= 2.0 ms`, abstaining via `"brake"` if no safe candidate exists.
  - **Known Limit:** With `80`-tick VOI raycasting + learned evaluation, worst ticks in BIO-1 reached `96.884 ms` (base) / `136.938 ms` (learned) because VOI ran after occupancy check when `!forward_clear`.

---

## Differential-Drive Embodiment Motor Adapter (Connecting MaleCNS Intent to Wheel Kinematics)

$$\begin{aligned}
v_t &= \frac{r}{2}(\omega_{R,t} + \omega_{L,t}) = 0.35\, u_{\text{fwd}} + 0.12\, u_{\text{slow}} \quad [\text{m/s}], \\
\dot\psi_t &= \frac{r}{d}(\omega_{R,t} - \omega_{L,t}) = 1.0\, (u_{\text{left}} - u_{\text{right}}) \quad [\text{rad/s}],
\end{aligned}$$

discretized over $\Delta t = 0.05\text{ s}$ with actuator acceleration clamp $|\Delta v| \le 0.80\,\Delta t = 0.04\text{ m/s}$ per tick (`sensor_occupancy_map.py:36-38, 201`, `p712_phase_e_causal.py:49-57`) and discrete command interface `{"forward", "slow", "brake", "left", "right"}`. Biological DN/VNC motor-intent outputs map to continuous motor intent $(v_{\text{intent}}, \dot\psi_{\text{intent}})$ and structured lookahead sequence priors evaluated through the **external** `SensorLocalOccupancyMap` + `ActionFeasibilityChecker` shield (preserving Stage-0 protection inviolate).
