# SYNAPSE — Connectome Rover Simulation

Interactive 3D planetary rover simulation powered by trained `.npz` policy weights, the MaleCNS v1.0 Drosophila connectome dataset (`1,674` Mode 3 neurons / `35,057` directed edges), FAFB-v783 connectome RNN, and recorded PyBullet Phase E.3 replay traces.

## Included Components
- **3D Planetary Rover Simulation (`src/sim/`)**: 6-wheel rocker-bogie articulated rover with pan-tilt sensor mast, tactile whiskers (L/R), looming vision cone, 4 planetary scenarios (`Looming Threat Loop`, `Ares Outpost`, `Narrow Chicane`, `Crater Survey`), adverse visibility modes (`Daylight`, `Night Ops`, `Solar Glare`, `Dust Storm`), interactive terrain obstacle injector (`Set Goal`, `Place Rock`, `Place Wall`, `Loom Drone`), and 4 camera modes (`Chase`, `Orbit`, `Mast`, `Top`).
- **Live Connectome & Policy Telemetry (`src/components/`)**:
  - 4-circuit real-time firing meters (`T4/T5 Motion`, `LC4/LPLC2 Looming`, `CX Heading`, `DN Readout`)
  - Real anatomical **MaleCNS v1.0** diagram (`public/assets/malecns_mode3_anatomical.svg`) & interactive connectome explorer (`Mode 3`, `Mode 2`, `Relay-Restored`)
  - Dedicated 360° **LiDAR & Threat Radar** + **Predicted Trajectories** fan
  - Persistent 2.5D isometric **Spatial Memory** topographic map with expandable atlas view
- **Pure Node.js Inference Runtime (`server.ts`, `src/server/`)**: Executes real `.npz` weights and serves recorded PyBullet traces directly with zero Python runtime required:
  - `data/neuroai/p710_weights.npz` (P7.10 3-seed 316-neuron FAFB-v783 Connectome RNN)
  - `data/neuroai/weights_e3_relational.npz` (Phase E.3 Relational Memory)
  - `data/neuroai/weights_e3_conv.npz` & `data/neuroai/weights_e3_rand_enc.npz`
  - `data/neuroai/malecns_graphs.json` & `data/neuroai/replays/*_trace.json`

## Quick Start (Windows, macOS, Linux)

Requires **Node.js 18.18+** (or 20+ / 22+).

```bash
git clone https://github.com/shubham142856/vigil-rover-x-neuroai.git
cd vigil-rover-x-neuroai
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.

### Production Build & Run

```bash
npm run build
npm start
```
