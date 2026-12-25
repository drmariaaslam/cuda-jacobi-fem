# Benchmark summary

Results published in M. Aslam, O. Riaz, S. Mumtaz and A. D. Asif, *"Performance Comparison of
GPU-Based Jacobi Solvers Using CUDA Provided Synchronization Methods,"* IEEE Access, vol. 8,
pp. 31792–31812, 2020, [doi:10.1109/ACCESS.2020.2973669](https://doi.org/10.1109/ACCESS.2020.2973669).

Speed-up = time of the sequential CPU Jacobi solver (Intel Core i7-8750H, double precision) ÷ GPU
solver time. All GPU runs use cyclic row distribution and converge to ‖r‖/‖x‖ < 10⁻⁵.

## Hardware

| | GeForce GTX 1060 | Quadro P4000 |
|---|---|---|
| SMs / CUDA cores | 10 / 1,280 | 14 / 1,792 |
| Memory | 6 GB GDDR5, 192 GB/s | 8 GB GDDR5, 243 GB/s |
| Compute capability | 6.1 | 6.1 |
| Software | CUDA 10.0, GCC 7.3.0, Ubuntu 18.04 | same |

## Speed-up per solver and mesh

| Solver `-s` | P4000 sq8 | P4000 **sq9** | GTX 1060 sq8 | GTX 1060 **sq9** |
|:-:|--:|--:|--:|--:|
| 1 | 46.4× | 56.2× | 42.2× | 44.8× |
| 2 | 57.4× | **59.6×** | 45.6× | **45.7×** |
| 3 | 19.0× | 39.8× | 22.9× | 37.0× |
| 4 | 57.3× | **59.6×** | 45.3× | **45.6×** |
| 5 | 19.3× | 39.9× | 22.1× | 36.1× |
| 6 | 50.5× | 58.0× | 43.4× | 45.2× |
| 7 | 48.7× | 47.6× | 38.7× | 36.8× |
| 8 | 19.0× | 36.2× | 21.9× | 32.1× |
| 9 | 54.1× | 58.3× | 46.4× | 45.4× |

sq8 = 525,313 DOFs; sq9 = 2,099,201 DOFs.

## GPU solver time on sq9 (seconds)

| Solver `-s` | Quadro P4000 | GTX 1060 |
|:-:|--:|--:|
| 1 | 939 | 1,179 |
| 2 | 886 | 1,157 |
| 4 | 886 | 1,159 |
| 6 | 911 | 1,169 |
| 9 | 906 | 1,164 |

## Observations

1. **Up to 60× and 46×.** Solvers 2 and 4 are the fastest on both GPUs. In the paper, the butterfly
   communication method outperformed the critical-execution methods provided by CUDA 10.0
   (`atomicAdd`, `atomicAdd_block`, grid synchronization).
2. **Memory coalescing matters most.** With cyclic (round-robin) distribution, consecutive threads
   read consecutive CSR rows, so a half-warp's loads merge into one 128-byte transaction.
3. **Speed-up grows with problem size.** Larger meshes keep more threads busy, and per-iteration
   overheads (kernel launch, device-to-host copy of the convergence norms) shrink relative to the
   computation.
4. **Full-GPU (cooperative groups) solvers** remove the host round-trip. `grid.sync()` limits the
   grid to the number of co-resident blocks, so their performance depends on occupancy.

The raw per-run CSV/XLSX data is not published here. It is available from the author on request.
