# VIGIL X — Project AURORA 4K Presentation Guide

## 1. Architecture & Agent Ownership
- **Frontend (`studio_web/`):** Vite + React 18 + TypeScript + Three.js WebGL2, owned by Antigravity.
- **Shared Contract (`docs/BACKEND_INTEGRATION_CONTRACT.md`):** Version `1.0.0` schema (`ws://127.0.0.1:8765/ws/telemetry` + REST `http://127.0.0.1:8765/api/v1`).
- **Python Backend (`VIGIL_NEURO_FINAL/studio_backend/`):** PyBullet `RealWorldEnv`, P7.10 frozen operational baseline, and genuine neural channels, owned by Claude Code.

## 2. Single-Command Launchers
- **Launch 4K Web Studio:**
  ```powershell
  cd C:\Users\shiva\Downloads\rover\rover
  .\launch_studio_web.ps1 -Dev:$false
  ```
  Opens `http://127.0.0.1:5173/` (or `npx vite preview --port 4173` at `http://127.0.0.1:4173/`).
- **Native PyBullet Fallback Visualizer:**
  ```powershell
  cd D:\rover
  .\rover-python.ps1 VIGIL_NEURO_FINAL\launch_real_world_sim.py
  ```

## 3. Recommended Presentation Sequence
1. **Urban Campus Hero View (`Preview` or `Live` Mode):**
   - Start on `Simulation` tab with `Chase` camera, `Wet Pavement` ON, golden-hour `belfast_sunset_puresky_2k.hdr` lighting, `High` (`1920x1080`) or `Ultra`/`4K Cinematic` (`3840x2160`).
   - Show the **VIGIL X** rover (4 treaded wheels, double-wishbone shocks, 128×96 camera turret, front tactile whiskers, cyan `81.8° H-FOV / 66° V-FOV` ground cone), modern glass atrium with warm interior lighting, stone plaza puddle reflections, planters, benches, `VIGIL` avenue banners, fallen autumn leaves, and skeletally animated GLB pedestrians.
   - Click `Inspect` camera to orbit close-up around rover chassis details, then `FPV 66°` to demonstrate presentation perspective alongside the **genuine `128×96` controller camera panel**.
2. **Recorded PyBullet Benchmark Proof (`Replay` Mode):**
   - Switch Simulation Provider to `replay`.
   - Play `rep_pedestrian_cart_corridor`, `rep_patrol_reversal_rail`, and `rep_two_actor_scissors` across `A_go` vs `A_wait` vs `B_go` vs `B_wait` — showing real PyBullet `128×96` frames, real `DualPathwayT4T5Vision` 13-channel motion bars, and bottom sparkline waveforms.
3. **Interactive MaleCNS Connectome Explorer (`MaleCNS (165k)` Tab):**
   - Demonstrate `165,122` full traced CNS summary, toggle between **Original Mode 3 (`1,674` neurons)**, **Relay-Restored Variant (`3,147` neurons, `+1,473` lobula-plate relays)**, and **Mode 2 (`5,177` neurons)**.
   - Highlight `lobula_plate_relay` and note exact E.6 findings: **3.72×** T4/T5 path-gain improvement (**failed ≥5× gate**), **96.7%** directional ridge readability, explicitly untrained/unvalidated for autonomous escape.
4. **Secondary Environment & Active Escape (`Active Escape` Tab & `industrial_warehouse`):**
   - Switch to `Active Escape`, adjust crossing threat speed (`0.15–0.95 m/s`), depth, and direction, and place custom static/moving obstacles directly by clicking on the 3D ground.
   - Switch Scene to `industrial_warehouse` to demonstrate lazy-loaded warehouse pallet racks, crates, barrels, overhead LED bays, and crossing forklift.
5. **Live PyBullet Integration (`Live` Mode):**
   - Once Claude Code's backend server runs on port `8765`, switch Provider to `live` to drive live `P7.10` / `E4-G2` closed-loop episodes with real occupancy grids, predicted candidate trajectories, and measured loop latency (`50 ms` budget).
   - Export true native `3840×2160` PNG captures anytime via the **`4K PNG`** button.
