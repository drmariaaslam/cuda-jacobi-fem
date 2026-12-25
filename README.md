# GPU-Accelerated Jacobi Solver for Finite Element Systems (CUDA + OpenMP)

A CUDA/C++ implementation of the **Jacobi iterative solver** for sparse linear systems produced
by the **Finite Element Method** on unstructured 2D triangular meshes (Gmsh format). It includes
the full pipeline, from parallel mesh reading to the GPU solve:

```
 Gmsh mesh ──► parallel mesh reading ──► element stiffness assembly ──► Dirichlet BCs ──► CSR ──► Jacobi solve
   (.msh)         (OpenMP, Gmesh)          (OpenMP, tree reduction)      (OpenMP)       (OpenMP)   (CPU or GPU)
```

This code accompanies the paper

> M. Aslam, O. Riaz, S. Mumtaz and A. D. Asif, **"Performance Comparison of GPU-Based Jacobi Solvers
> Using CUDA Provided Synchronization Methods,"** *IEEE Access*, vol. 8, pp. 31792–31812, 2020.
> [doi:10.1109/ACCESS.2020.2973669](https://doi.org/10.1109/ACCESS.2020.2973669)

**Headline result:** the GPU solvers reach up to **60× speed-up on a Quadro P4000** and **46× on a
GeForce GTX 1060** over the sequential CPU Jacobi solver (Intel Core i7-8750H, double precision).

> **All rights reserved.** The code is public so that reviewers can read it. It is **not** licensed
> for reuse. See [LICENSE](LICENSE).

---

## Highlights

- **Multi-stage parallel FEM pipeline:** OpenMP mesh reading with per-thread file offsets,
  per-thread local stiffness matrices merged by a **log₂(P) tree reduction**, and parallel Dirichlet
  elimination and CSR construction.
- **Nine GPU Jacobi solvers** that explore where the convergence check runs (host vs. device) and
  how the residual/solution norms are reduced:
  - **Hybrid solvers (1–6):** SpMV and Jacobi update on the GPU, with the convergence test on the
    host. They differ in the reduction strategy: shared-memory butterfly, block-level `atomicAdd`,
    global `atomicAdd`, and local norms.
  - **Full-GPU solvers (7–9):** a single persistent kernel that uses **cooperative groups
    (`grid.sync()`)** for grid-wide synchronization, so there is no host round-trip per iteration.
- **Three row-to-thread distribution strategies**, each built as a separate binary:
  - `cyclic`: round-robin rows per thread, which gives **coalesced** global-memory access
  - `block`: a contiguous chunk of rows per thread
  - `nochunk`: one row per thread
- Occupancy-driven launch configuration (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`) sized to
  the device's SM count.

## Repository layout

```
include/cuda_check.h          CUDA error-checking / device-selection helpers
src/fem/                      FEM pipeline: Gmsh reader, elements, sparse matrix, CSR
src/solvers/cyclic/           kernel.cu (driver + OpenMP stages) and solver kernels, cyclic rows
src/solvers/block/            same solvers, block row distribution
src/solvers/nochunk/          same solvers, one row per thread (hybrid solvers 1–6)
meshes/                       sq.msh, a small 2D square test mesh (13 nodes)
results/                      benchmark results published in IEEE Access (2020)
```

| Solver `-s` | Name | Kernels | Convergence check |
|:-:|---|---|---|
| 0 | CPU OpenMP Jacobi | — | host |
| 1 | Hybrid 1.1 | `SpMV` + `CyclicJacobiWithoutSync` | host |
| 2 | Hybrid 2 | `CyclicJacobiWithoutAtomicAdd` (block reductions) | host |
| 3 | Hybrid 2.1 | `CyclicJacobiWithoutButterfly` | host |
| 4 | Hybrid 3 | `SpMV3` + `CyclicJacobiGlobalAtomicAdd` | host |
| 5 | Hybrid 3.1 | `CyclicJacobiGlobalAddWithoutButterfly` | host |
| 6 | Hybrid 3.2 | `CyclicJacobiGlobalAddLocalNorms` | host |
| 7 | Full-GPU butterfly | `CyclicJacobiCooprativBSolver` (cooperative launch) | device |
| 8 | Full-GPU add-block | `CyclicJacobiCooprativABSolver` (cooperative launch) | device |
| 9 | Full-GPU global-add-local | `CyclicJacobiCooprativGALSolver` (cooperative launch) | device |

## Build

Requirements: an NVIDIA GPU with compute capability ≥ 6.0 (needed for cooperative launch and
double-precision `atomicAdd`), the CUDA Toolkit (tested with 12.6), and GCC with OpenMP.

```bash
make                  # builds bin/jacobi_cyclic, bin/jacobi_block, bin/jacobi_nochunk (sm_61)
make SM=86            # build for another architecture (e.g. RTX 30xx)
make docker           # build inside nvidia/cuda:12.6.3-devel without a local toolkit
```

## Run

```bash
# CPU OpenMP Jacobi with 4 threads
./bin/jacobi_cyclic -f meshes/sq.msh -t 4 -s 0

# Hybrid solver 2 on the GPU (assembly uses 4 OpenMP threads)
./bin/jacobi_cyclic -f meshes/sq.msh -t 4 -s 2

# Full-GPU cooperative-groups solver
./bin/jacobi_cyclic -f meshes/sq.msh -t 4 -s 7 -o my_results.csv
```

Each run appends one CSV row to `results.csv` (or the file given with `-o`): mesh, nodes, elements,
NNZ, max row length, threads, per-stage timings, iterations, norms, and solver time.

The convergence criterion is ‖r‖₂ / ‖x‖₂ < 10⁻⁵. The CSV column layout depends on the solver,
because each solver also logs its own launch configuration and per-kernel timings.
If the directories `cyclic/`, `block/` or `results/` exist in the working directory, the GPU
solvers also append a detailed per-solver log there (for example `cyclic/2.Hybrid_2.csv`).

**Verified build (Dec 2026):** CUDA 12.6.3, GCC 13, driver 580, GeForce GTX 1060 (sm_61). On every
variant, the CPU solver and all GPU solvers converge to the same solution in the same number of
iterations. The benchmark meshes used in the paper (sq4–sq9, up to 2.1 M DOFs) are not included
in this repository and are available from the author on request.

## Results (IEEE Access 2020)

The benchmark uses square-domain meshes from 2,113 DOFs (`sq4`) up to **2,099,201 DOFs** (`sq9`,
4.2 M triangles, 347,146 Jacobi iterations). Speed-up = time of the sequential CPU Jacobi solver
(Intel Core i7-8750H, double precision) ÷ GPU solver time, with cyclic row distribution.

**Speed-up per solver on the largest mesh (sq9):**

| Solver `-s` | Quadro P4000 | GeForce GTX 1060 |
|:-:|--:|--:|
| 1 | 56.2× | 44.8× |
| 2 | **59.6×** | **45.7×** |
| 3 | 39.8× | 37.0× |
| 4 | **59.6×** | **45.6×** |
| 5 | 39.9× | 36.1× |
| 6 | 58.0× | 45.2× |
| 7 | 47.6× | 36.8× |
| 8 | 36.2× | 32.1× |
| 9 | 58.3× | 45.4× |

Key findings:

- **Up to 60× (Quadro P4000) and 46× (GTX 1060)** with solvers 2 and 4. The paper also found that
  the butterfly communication method outperformed the critical-execution methods provided by
  CUDA 10.0 (`atomicAdd`, `atomicAdd_block`, grid synchronization).
- **Cyclic (round-robin) row distribution** gives coalesced global-memory access: neighbouring
  threads read neighbouring CSR rows, so a half-warp's loads merge into one memory transaction.
- **Speed-up grows with problem size.** Larger meshes keep more threads busy and hide
  per-iteration overheads.

More detail is in [results/README.md](results/README.md).

## Acknowledgements

Supervised by **Dr. Omer Riaz**, Associate Professor, The Islamia University of Bahawalpur. The base finite-element
classes in `src/fem` (`Node`, `Element`, `Edge`, `Triangle`, `GAdapter`) are based on his FEDomain
framework. The parallel mesh reader (`Gmesh`), the sparse-matrix/CSR extensions, the OpenMP
pipeline and all CUDA solvers are my own work.

## Authorship

Dr. Maria Aslam designed and wrote all the CUDA solvers, the OpenMP pipeline and the parallel
mesh reader (2018–2019). In December 2026, Claude Code was used only to prepare this repository
for release: the Makefile, error-checking helpers, benchmark script and documentation.

## Author

**Maria Aslam**. For questions or permission to use this code, please open an issue on this
repository.
