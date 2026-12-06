# VIGIL Rover X — Integrated MaleCNS Architecture, Sensorimotor Specification & Attribution Protocol

**Milestone Gate:** Foundations, Mathematical Specification & Attribution Protocol (Shadow-Verified Before Closed-Loop Control Promotion).

---

## 1. Integrated Architecture & Dependency Diagram

```mermaid
flowchart LR
    subgraph SENSORS["Raw Legitimate Sensors (Zero Oracle Keys)"]
        CAM["RGB Camera 10Hz (96x128)"]
        IMU["IMU (gyro_z, gyro_y, accel_x)"]
        ENC["Wheel Encoders (360 CPR)"]
        WHK["Tactile Whiskers (L/R)"]
    end

    subgraph ENG_OBS["Track A: Engineered Physical Foundation"]
        MON["ObservationIntegrityMonitor (P5.1)<br/>freshness, blackout, freeze, glare"]
        GEO["CameraExtrinsicContract (P0-1)<br/>horizon-stabilized ray-plane IPM"]
        MAP["SensorLocalOccupancyMap + Phase D Tracker<br/>(static p_s vs dynamic p_d upgrade in P0-2)"]
        CXB["FactorizedSpatialBelief<br/>von Mises heading kappa + U_task"]
    end

    subgraph BIO_CNS["Track B: MaleCNS Unified Biological Substrate (v1.0)"]
        ADP_IN["SensorObservationAdapter<br/>O_static(7) + M_t(40) + H_t(6) + Temporal(102)"]
        OL["Optic Lobes: T4/T5 EMD + LC4/LPLC2"]
        CX["Central Complex: EPG/PEG/PEN/Delta7 + PFL steering"]
        MB["Mushroom Body / Central Interneurons: Temporal Memory"]
        DN["Descending Neurons (DNa/DNb/DNp)"]
        VNC["Ventral Nerve Cord Premotor + Leg Coordinators"]
        AN["Ascending Neurons (Efference / Body Feedback)"]
        ADP_OUT["EmbodiedMotorIntentAdapter<br/>v=(r/2)(wR+wL), yaw_dot=(r/d)(wR-wL)<br/>+ K-step maneuver risk/prog/util"]
    end

    subgraph EXEC["External Arbitration & Shield (Non-Bypassable)"]
        SHIELD["Stage-0 Protective Guard (Whisker / Outage / IPM EM Stop)<br/>+ ActionFeasibilityChecker + 48 ms Deadline"]
        PLAN["Motion-Lattice Planner J(a) = J_geom + VOI - w_r*R + w_p*P + w_u*U"]
        ACT["Rover Actuator (forward / slow / brake / left / right)"]
    end

    CAM --> MON
    CAM --> OL
    CAM --> GEO
    IMU --> MON --> CXB
    ENC --> MAP
    WHK --> SHIELD
    MON --> CXB --> MAP
    GEO --> MAP
    MAP --> ADP_IN
    CXB --> ADP_IN
    OL --> CX --> MB --> DN --> VNC --> AN --> CX
    AN --> MB
    VNC --> ADP_OUT
    DN --> ADP_OUT
    ADP_IN --> OL
    ADP_IN --> CX
    ADP_OUT -. "Shadow Mode / Offline Scoring (Gate Protected)" .-> PLAN
    SHIELD --> ACT
    MAP --> SHIELD --> PLAN
```

---

## 2. Three Execution Modes Sharing One Interface

| Mode | Representation | Typical Scale | Intended Role |
| --- | --- | --- | --- |
| **Mode 1 (`whole_cns_lif`)** | Shiu et al. (2024) sparse CSR Leaky Integrate-and-Fire over all connected MaleCNS traced neurons (`N ~ 166k`) | Full connectome | Offline biophysical reference, emergent spike propagation & ablation baseline |
| **Mode 2 (`functional_reduced`)** | Induced connected structural-planning subgraph (Optic `T4/T5`+`LC4`/`LPLC2` -> CX `EPG`/`PEN`/`Delta7`/`PFL` -> MB `KC`/`MBON` -> `DNa`/`DNb`/`DNp` -> `VNC` <-> `AN` + 1-hop bridges) | ~3k–15k neurons | Batched GPU training (`g_ij >= 0` gain learning) & structured multi-step lookahead planning |
| **Mode 3 (`realtime_sub`)** | Distilled sparse functional core honoring anatomical constraints $M_{ij}$ & signs $s_{ij}$ | ~512–2,048 neurons | Real-time closed-loop execution strictly within the `50 ms` (`48 ms` planner) budget |

---

## 3. Shared Sensorimotor Interface Specification (`VIGIL_NEURO_FINAL/malecns_interface.py`)

- **Sensor Observation Input (`STATE_DIM = 155`, zero oracle):**
  - `[0:7]`: `O_static` (`ipm_detected`, `ipm_clearance_m`, `brightness`, `contrast`, `raw_lplc2`, `residual_lplc2`, `residual_lc4`)
  - `[7:47]`: `M_t` (`4 x 5` egocentric polar occupancy probability & observation knownness)
  - `[47:53]`: `H_t` (`cos(alpha_goal)`, `sin(alpha_goal)`, `d_goal/2`, `heading_unc/0.5`, `speed/0.35`, `cam_healthy`)
  - `[53:155]`: `6`-frame (`0.60 s` @ `10 Hz`) temporal window × `17` dims (`spatial_bio_13` + metadata `[present, fresh, gyro_z, speed]`)
- **Action Prefix Candidate Input (`CAND_DIM = 14`, horizon `K = 10` ticks = `0.50 s`):**
  - Encodes candidate kinematic displacement, terminal yaw change, braking fraction, minimum map clearance, and unknown-ray exposure per maneuver without leaking world/oracle IDs.
- **Embodied Motor-Intent Readout (`EmbodiedMotorIntentAdapter`):**
  - Bilateral descending + VNC premotor neurons map via linear readout + soft clamp into `(omega_L, omega_R)` -> differential-drive `(v_intent, psi_dot_intent)`, paired with candidate heads `p_risk`, `pred_prog`, `pred_util` constrained to act only *inside* the safe candidate set verified by external occupancy/protection.

---

## 4. Stage 7 Functional Attribution Experimental Protocol (No Premature Deletions)

All `8` functional mechanisms remain toggleable in configuration (`malecns_interface.FUNCTIONAL_CIRCUITS`) while keeping the canonical MaleCNS anatomical graph intact:
1. `t4t5_directional_motion`
2. `lc4_lplc2_looming`
3. `central_complex_heading`
4. `recurrent_temporal_memory`
5. `dynamic_predictive_belief`
6. `causal_active_perception`
7. `descending_command_circuitry`
8. `vnc_ascending_feedback`

### Experimental Arms for Every Tested Circuit / Hypothesis
| Arm / Comparison | Scientific Question Answered |
| --- | --- |
| **Full Connected Reference ($\mathcal{M}_{\text{full}}$)** | Joint performance across static, crossing, blackout, and active-sensing panels |
| **Immediate Individual Ablation ($\mathcal{M}_{-i}$)** | Acute reliance on mechanism $i$; attribution $\Delta_i = J(\mathcal{M}_{\text{full}}) - J(\mathcal{M}_{-i})$ |
| **Retrained Ablation** | Compensatory plasticity: can remaining circuits absorb the role? |
| **Degree-Preserving Rewired Control** | Controls for parameter count & degree distribution vs genuine biological wiring |
| **Untrained / Random Synaptic Gains ($g_{ij}=1$ or random)** | Isolates contribution of trained gains vs connectome prior structure alone |
| **Matched Conventional Replacement (GRU/MLP/LK)** | Equal parameter/FLOP/FOV benchmark under identical sensors & actions |
| **Resolution-IV Fractional Factorial (`16` runs) + Paired Interactions ($I_{ij}$)** | Captures pairwise synergy $I_{ij} = J_{ij} - J_i - J_j + J_0$ without running all $2^8 = 256$ sweeps blindly |
| **Pathway Restoration** | Verifies reversibility of lost capability when mechanism $i$ is restored |

**Primary Endpoints (Preregistered Split Discipline):** Collision-free goal completion (paired world-level CI over `train`/`val`, strictly never tuned on held-out `test` or sealed `871072..871095`), body contact episodes & events, delay after clearance, blackout heading error, and wall-clock RTX 4050 latency vs `50 ms` deadline.
