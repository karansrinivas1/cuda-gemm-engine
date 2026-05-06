#pragma once

#include <cuda_runtime.h>

namespace gemm {

// ---------------------------------------------------------------------------
// Register-blocked (thread-coarsened) GEMM
//
// Each thread block handles a BM×BN output tile of C.
// Each thread handles a TM×TN sub-tile of that output tile.
// A BM×BK slab of A and a BK×BN slab of B are staged in shared memory.
//
// Tile dimensions:
//   BM = 64  — block tile rows
//   BN = 64  — block tile cols
//   BK = 8   — block tile K depth
//   TM = 8   — thread tile rows  (each thread owns TM output rows)
//   TN = 8   — thread tile cols  (each thread owns TN output cols)
//
// Thread block size: (BM/TM) × (BN/TN) = 8×8 = 64 threads
//
// Why this matters:
//   Naive tiled GEMM gives each thread 1 output element.  Thread coarsening
//   gives each thread TM*TN = 64 output elements.  The arithmetic intensity
//   (FLOPs per byte loaded from shared mem) grows as O(TM*TN) while shared
//   memory loads stay O(TM+TN) — arithmetic/bandwidth ratio improves ~4–8×
//   over single-element tiling, approaching the roofline for compute-bound
//   problems.
// ---------------------------------------------------------------------------

template <int BM, int BN, int BK, int TM, int TN>
__global__ void blocked_sgemm_kernel(const float* __restrict__ A,
                                     const float* __restrict__ B,
                                     float*       __restrict__ C,
                                     int M, int N, int K) {
  static_assert(BM % TM == 0 && BN % TN == 0, "tile dims must divide block tile");

  constexpr int THREADS_M = BM / TM;
  constexpr int THREADS_N = BN / TN;

  // Thread index within the (THREADS_M × THREADS_N) grid inside this block.
  int threadRow = threadIdx.x / THREADS_N;
  int threadCol = threadIdx.x % THREADS_N;

  // Top-left corner of the output tile this block owns.
  int blockRowStart = blockIdx.y * BM;
  int blockColStart = blockIdx.x * BN;

  // Shared memory staging areas.
  __shared__ float sA[BM * BK]; // [BM][BK] row-major
  __shared__ float sB[BK * BN]; // [BK][BN] row-major

  // Per-thread accumulators (TM × TN register tile).
  float regC[TM][TN] = {};
  // Per-thread register caches for A and B values.
  float regA[TM];
  float regB[TN];

  // Number of threads per block = THREADS_M * THREADS_N.
  constexpr int BLOCK_THREADS = THREADS_M * THREADS_N;

  // Each thread loads (BM*BK / BLOCK_THREADS) elements of the A slab and
  // (BK*BN / BLOCK_THREADS) elements of the B slab per phase.
  constexpr int A_LOADS = (BM * BK + BLOCK_THREADS - 1) / BLOCK_THREADS;
  constexpr int B_LOADS = (BK * BN + BLOCK_THREADS - 1) / BLOCK_THREADS;

  int numPhases = (K + BK - 1) / BK;

  for (int phase = 0; phase < numPhases; ++phase) {
    int kStart = phase * BK;

    // -----------------------------------------------------------------------
    // Load A slab: BM rows × BK cols from global → shared
    // -----------------------------------------------------------------------
    #pragma unroll
    for (int l = 0; l < A_LOADS; ++l) {
      int idx   = threadIdx.x + l * BLOCK_THREADS;
      int aRow  = idx / BK;
      int aCol  = idx % BK;
      int gRow  = blockRowStart + aRow;
      int gCol  = kStart + aCol;
      sA[aRow * BK + aCol] = (gRow < M && gCol < K) ? A[gRow * K + gCol] : 0.f;
    }

    // -----------------------------------------------------------------------
    // Load B slab: BK rows × BN cols from global → shared
    // -----------------------------------------------------------------------
    #pragma unroll
    for (int l = 0; l < B_LOADS; ++l) {
      int idx   = threadIdx.x + l * BLOCK_THREADS;
      int bRow  = idx / BN;
      int bCol  = idx % BN;
      int gRow  = kStart + bRow;
      int gCol  = blockColStart + bCol;
      sB[bRow * BN + bCol] = (gRow < K && gCol < N) ? B[gRow * N + gCol] : 0.f;
    }

    __syncthreads();

    // -----------------------------------------------------------------------
    // Compute: TM × TN outer product for each k in [0, BK)
    // -----------------------------------------------------------------------
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      // Cache A column k into registers.
      #pragma unroll
      for (int tm = 0; tm < TM; ++tm)
        regA[tm] = sA[(threadRow * TM + tm) * BK + k];

      // Cache B row k into registers.
      #pragma unroll
      for (int tn = 0; tn < TN; ++tn)
        regB[tn] = sB[k * BN + threadCol * TN + tn];

      // Outer product accumulate.
      #pragma unroll
      for (int tm = 0; tm < TM; ++tm)
        #pragma unroll
        for (int tn = 0; tn < TN; ++tn)
          regC[tm][tn] += regA[tm] * regB[tn];
    }

    __syncthreads();
  }

  // Write TM×TN accumulator tile back to global memory.
  #pragma unroll
  for (int tm = 0; tm < TM; ++tm) {
    int gRow = blockRowStart + threadRow * TM + tm;
    #pragma unroll
    for (int tn = 0; tn < TN; ++tn) {
      int gCol = blockColStart + threadCol * TN + tn;
      if (gRow < M && gCol < N)
        C[gRow * N + gCol] = regC[tm][tn];
    }
  }
}

// Host wrapper with default tile configuration.
inline void blocked_sgemm(const float* dA, const float* dB, float* dC,
                          int M, int N, int K) {
  constexpr int BM = 64, BN = 64, BK = 8, TM = 8, TN = 8;
  constexpr int BLOCK_THREADS = (BM / TM) * (BN / TN); // 64

  dim3 block(BLOCK_THREADS);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  blocked_sgemm_kernel<BM, BN, BK, TM, TN><<<grid, block>>>(dA, dB, dC, M, N, K);
}

} // namespace gemm
