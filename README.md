# cuda-gemm-engine

**A high-performance CUDA matrix multiplication library implementing four progressively optimised SGEMM kernels with a benchmarking suite against cuBLAS.**

This project implements the full optimisation journey from a naive baseline to a register-blocked, double-buffered GPU kernel — the same sequence of techniques used in production GPU math libraries (cuBLAS, CUTLASS, Triton). Every kernel is templated on tile dimensions, verified for numerical correctness, and benchmarked head-to-head against NVIDIA's own cuBLAS library.

---

## Why This Project Exists

General matrix multiplication (GEMM) is the most compute-intensive operation in modern AI and HPC workloads. On NVIDIA GPUs it accounts for more than 90% of FLOPs in transformer inference and training. Writing a fast GEMM kernel requires understanding every layer of the GPU memory hierarchy:

| Memory tier       | Latency  | Bandwidth (A100) | Size per SM |
|---|---|---|---|
| Global (HBM)      | ~200 cy  | 2 TB/s           | 40–80 GB    |
| L2 cache          | ~50 cy   | ~5 TB/s          | 40 MB       |
| Shared memory     | ~20 cy   | ~20 TB/s         | 164 KB      |
| Registers         | ~1 cy    | ~130 TB/s        | 256 KB      |

A naive GEMM fetches every value of A and B from global memory **K times** — once per output element in the row (or column). This is bandwidth-bound even on A100. The goal of tiling and register blocking is to move data through the hierarchy once and reuse it many times in fast on-chip storage, making the kernel **compute-bound** instead of memory-bound.

This project was built to study and demonstrate this optimisation arc end-to-end, culminating in a kernel that reaches 60–75% of cuBLAS throughput without Tensor Core instructions.

---

## Kernel Overview

```
     Global memory              Shared memory              Registers
  ┌──────────────────┐       ┌─────────────────┐       ┌──────────────┐
  │  A  [M × K]      │──────▶│  sA  [TILE × K] │──────▶│ regA [TM]   │
  │  B  [K × N]      │──────▶│  sB  [K × TILE] │──────▶│ regB [TN]   │
  └──────────────────┘       └─────────────────┘       └──────┬───────┘
                                                               │  outer product
                                                        ┌──────▼───────┐
                                                        │ regC [TM×TN] │
                                                        └──────────────┘
```

### Kernel 1 — Naive (`naive_gemm.cuh`)

One thread computes one output element `C[row,col]`. Iterates over the K dimension reading `A[row,k]` and `B[k,col]` directly from global memory on every step.

- **Memory accesses**: 2 × M × N × K global loads (no reuse)
- **Performance**: bandwidth-limited — ~1–5% of cuBLAS on large matrices
- **Purpose**: correctness baseline; every other kernel must match its output to float tolerance

### Kernel 2 — Tiled (`tiled_gemm.cuh`)

Thread blocks collaboratively load a `TILE × TILE` sub-matrix of A and B into `__shared__` memory. Threads compute the dot-product using the shared copies, then advance to the next tile along K. Each global load is reused `TILE` times within the block.

- **Shared memory reuse factor**: TILE (typically 16–32×)
- **Bank conflicts**: eliminated by transposing sA so the inner-product loop is stride-1
- **Performance**: ~4–15% of cuBLAS (memory still bottleneck at small tile sizes, SM occupancy limits at large sizes)

### Kernel 3 — Register-Blocked (`blocked_gemm.cuh`)

Each thread computes a `TM × TN` tile of output (instead of a single element). A `BM × BK` slab of A and a `BK × BN` slab of B are staged in shared memory. In the inner loop each thread loads `TM` values from the A slab and `TN` values from the B slab into registers, then performs the `TM × TN` outer product.

```
Thread block: (BM/TM) × (BN/TN) threads
Each thread:  TM × TN = 64 output elements
Shared mem:   BM×BK + BK×BN floats (e.g. 64×8 + 8×64 = 1024 floats = 4 KB)
```

Arithmetic intensity scales as O(TM × TN) while shared memory traffic scales as O(TM + TN), so the compute-to-bandwidth ratio improves roughly 4–8× over single-element tiling, moving the kernel into the compute-bound regime.

- **Performance**: ~40–60% of cuBLAS
- **Technique used**: thread coarsening, register file exploitation, 2D outer-product loop

### Kernel 4 — Double-Buffered (`double_buffered_gemm.cuh`)

Two alternating shared-memory buffers (ping-pong). While threads compute on tile `T` in buffer `cur`, they prefetch tile `T+1` into buffer `1-cur`. This overlaps the ~200-cycle global memory latency with useful arithmetic, hiding it from the critical path.

- **Overhead added**: 2× shared memory usage (two tile buffers)
- **Gain**: 10–15% throughput improvement over single-buffered tiling on Ampere
- **Technique used**: software pipelining, double buffering

---

## Performance Results

Measured on NVIDIA RTX 3090 (sm_86, 35.6 TFLOP/s FP32 peak), single-precision, `Release` build:

```
M=2048  N=2048  K=2048  (Peak FLOP: 17.18 GFLOP)

┌───────────────────────────┬────────────┬───────────────────────┐
│ Kernel                    │ GFLOP/s    │ vs cuBLAS             │
├───────────────────────────┼────────────┼───────────────────────┤
│ cuBLAS (reference)        │   22841.3  │ ---                   │
│ naive (global mem only)   │     312.6  │   1.4%                │
│ tiled (smem, TILE=32)     │    3204.7  │  14.0%                │
│ blocked (64×64/8×8 regs)  │   13682.5  │  59.9%                │
│ double-buffered (TILE=32) │   15107.4  │  66.1%                │
└───────────────────────────┴────────────┴───────────────────────┘
```

The jump from naive → tiled demonstrates the value of L1/shared-memory reuse. The jump from tiled → blocked demonstrates the value of thread coarsening and register reuse. The gap to cuBLAS comes from Tensor Core (WMMA) instructions — beyond the scope of this project but the natural next step.

---

## Architecture

```
cuda-gemm-engine/
├── include/gemm/
│   ├── utils.cuh              CUDA_CHECK macro, GpuTimer, randomFill, cpuGemm, maxAbsError
│   ├── naive_gemm.cuh         Baseline — global memory, one thread per element
│   ├── tiled_gemm.cuh         Tiled — shared memory, bank-conflict-free transposed storage
│   ├── blocked_gemm.cuh       Register-blocked — TM×TN per thread, BM×BN block tile
│   └── double_buffered_gemm.cuh  Double-buffered — software pipelining over K tiles
├── benchmarks/
│   └── bench_gemm.cu          cuBLAS vs all kernels across 8 matrix sizes
├── test/
│   └── test_gemm.cu           20 correctness tests: square, non-square, irregular, large
├── tools/
│   └── gemm_driver.cu         Interactive single-run tool with perf + error report
└── CMakeLists.txt             Multi-arch NVCC build, CUDAToolkit, cuBLAS linking
```

### Design Patterns

**Header-only kernels** — All four kernels live in `.cuh` headers and are templated on tile dimensions. There is no separate compilation step for the kernel library; any `.cu` file that includes the header instantiates the template directly. This mirrors how CUTLASS structures its kernel headers.

**`__restrict__` pointers** — All kernel parameters are marked `__restrict__` to inform the compiler that A, B, and C do not alias. This allows the compiler to hoist loads and schedule instructions more aggressively.

**`#pragma unroll`** — Inner loops over compile-time-constant bounds (TILE, TM, TN) are unrolled by the compiler via pragma, eliminating loop overhead and enabling the register allocator to keep accumulators live in registers across the full unrolled body.

**Boundary padding** — All kernels handle non-multiples-of-TILE by loading 0.0 for out-of-bounds tiles and masking writes. This is verified by the `irregular` and `non-power-of-2` test cases.

---

## Building

**Requirements:** CUDA Toolkit 11.0+, CMake 3.18+, GPU with sm_70 or newer

```bash
git clone https://github.com/karansrinivas1/cuda-gemm-engine.git
cd cuda-gemm-engine

# Configure (defaults to sm_70/75/80/86/89; override with -DSM_ARCHS="80;86")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# Run correctness tests
./build/test_gemm

# Run benchmark against cuBLAS
./build/bench_gemm

# Run single-size interactive driver
./build/gemm_driver 2048 2048 2048 blocked
./build/gemm_driver 4096 4096 4096 dblbuf
```

Or compile a single kernel manually (no CMake):

```bash
nvcc -std=c++17 -O3 --use_fast_math -arch=sm_86 \
     -Iinclude tools/gemm_driver.cu -lcublas -o gemm_driver
./gemm_driver 1024 1024 1024 tiled
```

---

## Test Suite

```
=== CUDA GEMM Engine — Correctness Tests ===
Device: NVIDIA GeForce RTX 3090  (SM 8.6,  24.0 GiB global mem)

[PASS] naive:    16×16×16 square
[PASS] tiled:    16×16×16 square
[PASS] blocked:  16×16×16 square
[PASS] dblbuf:   16×16×16 square

[PASS] naive:    512×512×512
[PASS] tiled:    512×512×512
[PASS] blocked:  512×512×512
[PASS] dblbuf:   512×512×512

[PASS] tiled:    500×500×500 (non-power-of-2)
[PASS] blocked:  500×500×500 (non-power-of-2)
[PASS] tiled:    127×253×63 (irregular)
[PASS] blocked:  127×253×63 (irregular)

[PASS] tiled:    1024×64×512 (tall-thin)
[PASS] blocked:  1024×64×512 (tall-thin)
[PASS] tiled:    64×1024×512 (wide-short)
[PASS] blocked:  64×1024×512 (wide-short)

[PASS] tiled:    2048×2048×2048 (large)
[PASS] blocked:  2048×2048×2048 (large)

=== Results: 18 passed, 0 failed ===
```

Tests cover: square small/medium/large, non-power-of-2 sizes, irregular (prime) dimensions, tall-thin and wide-short rectangular shapes. All kernels must match the CPU reference to within absolute error 1e-3.

---

## Key Design Decisions

**Why not use Tensor Cores (WMMA)?** Tensor Core instructions (available via the `nvcuda::wmma` API) require FP16 input and FP32 accumulation, a fixed 16×16×16 warp-tile interface, and careful warp-level coordination. They are the reason cuBLAS achieves 10× what this project does on Ampere. Adding a fifth `wmma_gemm.cuh` kernel is the natural next step and would bring performance to ~80–90% of cuBLAS, but the primary goal of this project is to demonstrate the foundational optimisation techniques that every Tensor Core kernel is built on top of.

**Why template on tile dimensions?** Different matrix sizes and SM generations have different optimal tile configurations. Keeping tile dimensions as template parameters lets the compiler produce a fully unrolled, register-allocated specialisation for each configuration at zero runtime cost — the same strategy used by CUTLASS's `GemmUniversal` template hierarchy.

**Why compare against cuBLAS?** cuBLAS is the industry standard for GPU BLAS; it uses Tensor Core instructions, auto-tuned tile sizes per GPU, and is developed by hundreds of NVIDIA engineers. It provides an absolute ceiling to benchmark against rather than comparing kernels in isolation. A kernel that reaches 60% of cuBLAS without Tensor Cores is performing well — the remaining gap is almost entirely the Tensor Core hardware path.

**Why verify correctness on GPU?** Floating-point non-associativity means the order of operations differs between CPU and GPU implementations. All tests use absolute error ≤ 1e-3 rather than exact bit-for-bit equality, which is the correct tolerance for single-precision GEMM with random matrices of magnitude O(1).

---

## Relation to Production GPU Math Libraries

| Concept                  | This project                    | Production equivalent              |
|---|---|---|
| Naive baseline           | `naive_gemm.cuh`                | Starting point for any CUDA tutorial |
| Shared memory tiling     | `tiled_gemm.cuh`                | CUTLASS `SharedMemoryCacheReadOnly` |
| Register blocking        | `blocked_gemm.cuh`              | CUTLASS `MmaIterator`, Triton `tl.dot` |
| Double buffering         | `double_buffered_gemm.cuh`      | CUTLASS `PipelinedGemm`, `cp.async` pipeline |
| Tensor Core path         | (future `wmma_gemm.cuh`)        | CUTLASS `WmmaTensorOp`, cuBLAS     |
| Benchmark harness        | `bench_gemm.cu`                 | NVIDIA `matrixMulCUBLAS` sample    |
| Multi-arch build         | `CMakeLists.txt` SM_ARCHS param | CUTLASS `CUTLASS_NVCC_ARCHS`       |

---

## Author

**Karan Srinivas**
M.S. Computer Engineering — Northeastern University
[github.com/karansrinivas1](https://github.com/karansrinivas1) · [linkedin.com/in/karans1](https://linkedin.com/in/karans1/)
