# MaleCNS RTX 4050 Sparse Simulation & Computational Feasibility Benchmark

- **Device Tested:** `cuda` (`batch_size = 8`)
- **Full Traced MaleCNS v1.0 Pool (`load_s = 12.14s`):** `165,122` traced neurons, `25,563,197` edges (`min>=1`, `124,025,048` synapses), `6,235,682` edges (`min>=5`).

| Execution Mode | Nodes | Directed Edges | CSR Memory (MB) | Init (ms) | LIF 50x1ms Total (ms) | Firing-Rate 5-Step (ms / 50ms tick) | Fits 50ms Rate Budget | Fits 50ms LIF Budget | GPU VRAM Used (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |
| `mode1_whole_cns_min5` | 165,122 | 6,235,682 | 48.2 | 260.64 | 138.61 | 11.17 | YES | NO | 126.65/6140.5 |
| `mode2_functional_reduced` | 5,177 | 255,448 | 1.97 | 2.56 | 70.38 | 2.7 | YES | NO | 4.89/6140.5 |
| `mode3_realtime_sub` | 1,674 | 35,057 | 0.27 | 1.11 | 50.45 | 1.67 | YES | NO | 0.86/6140.5 |

## Scientific Interpretation
- Sparse CSR fits the **entire 165,122-neuron MaleCNS** (`min>=5`, `6,235,682` edges) in just `48.2 MB` CSR (`126.65 MB` CuPy pool with LIF delay buffers) on the RTX 4050's 6 GB VRAM without dense matrices.
- Full-network multi-millisecond spiking (`Mode 1 LIF` at `50 steps/tick`: `138.61 ms` measured vs `50 ms`) exceeds the closed-loop real-time deadline; therefore **Mode 2 (`functional_reduced`, `2.7 ms` rate / `70.38 ms` LIF)** handles fast batched RTX 4050 training and **Mode 3 (`realtime_sub`, `1.67 ms` rate / `50.45 ms` LIF)** handles real-time closed-loop execution while **Mode 1** serves as the offline biophysical reference.
