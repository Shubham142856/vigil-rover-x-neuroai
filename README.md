# VIGIL Rover-X — 3D NeuroAI Autonomous Rover Studio

Interactive 3D planetary rover simulation and live neural inference studio powered by the trained `.npz` weights, FAFB-v783 Drosophila connectome RNN, and recorded PyBullet Phase E.3 replay traces from `shubham142856/vigil-rover-x-neuroai`.

## Included Components
- **3D WebGL Rover & Planetary Simulation (`src/sim/`)**: 6-wheel rocker-bogie articulated rover with pan-tilt sensor mast, 4 planetary scenarios, 48-beam 360° LiDAR, 3D object detection, swept-footprint trajectory arcs, and camera modes (`Orbit`, `Chase`, `Mast`, `Aerial`).
- **Live Trained Neural Inference Backend (`server.ts`, `src/server/`)**: Pure Node.js `.npz` loader and forward-pass runtime executing:
  - `data/neuroai/p710_weights.npz` (P7.10 3-seed 316-neuron FAFB-v783 Dale-Law Connectome RNN)
  - `data/neuroai/weights_e3_relational.npz` (Phase E.3 `E_learned_relational`)
  - `data/neuroai/weights_e3_conv.npz` (Phase E.3 `F_control_conventional`)
  - `data/neuroai/weights_e3_rand_enc.npz` (Phase E.3 `F_control_random_enc`)
- **Recorded PyBullet Replays & Benchmarks (`data/neuroai/`)**: 4 closed-loop Phase E.3 `*_trace.json` replays with 13-channel T4/T5 `bio13` vectors, plus GPU evaluation reports and FAFB-v783 connectome SHA-256 audit data.

## Run Locally

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

### Production Build

```bash
npm run build
npm start
```
