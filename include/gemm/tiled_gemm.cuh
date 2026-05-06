#pragma once

#include <cuda_runtime.h>

namespace gemm {

// ---------------------------------------------------------------------------
// Tiled GEMM — shared memory blocking
//
// Partitions A into (M/TILE × K/TILE) row-tiles and B into (K/TILE × N/TILE)
// column-tiles.  Each thread block owns one output tile of size TILE×TILE and
// streams through the K dimension one TILE-wide slab at a time, accumulating
// dot-products from values cached in __shared__ memory.
//
// Memory traffic reduction: each element of A (or B) is loaded from global
// memory once per tile phase and reused TILE times by threads in the same
// block — reducing global loads by a factor of TILE.
//
// Bank conflict avoidance: sA is transposed (stored column-major) so the
// inner loop over k reads consecutive rows of sA in the same warp lane,
// giving stride-1 shared-memory access and zero bank conflicts.
// ---------------------------------------------------------------------------

template <int TILE>
__global__ void tiled_sgemm_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float*       __restrict__ C,
                                   int M, int N, int K) {
  // Transposed storage eliminates bank conflicts in the reduction loop.
  __shared__ float sA[TILE][TILE]; // sA[k_local][row_local]
  __shared__ float sB[TILE][TILE]; // sB[k_local][col_local]

  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;

  float acc = 0.f;

  int numTiles = (K + TILE - 1) / TILE;
  for (int t = 0; t < numTiles; ++t) {
    int aCol = t * TILE + threadIdx.x; // column of A this thread loads
    int bRow = t * TILE + threadIdx.y; // row    of B this thread loads

    sA[threadIdx.x][threadIdx.y] = (row < M && aCol < K)
                                       ? A[row * K + aCol]
                                       : 0.f;
    sB[threadIdx.y][threadIdx.x] = (bRow < K && col < N)
                                       ? B[bRow * N + col]
                                       : 0.f;
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < TILE; ++k)
      acc += sA[k][threadIdx.y] * sB[k][threadIdx.x];

    __syncthreads();
  }

  if (row < M && col < N)
    C[row * N + col] = acc;
}

// Host wrapper.
template <int TILE = 32>
inline void tiled_sgemm(const float* dA, const float* dB, float* dC,
                        int M, int N, int K) {
  dim3 block(TILE, TILE);
  dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
  tiled_sgemm_kernel<TILE><<<grid, block>>>(dA, dB, dC, M, N, K);
}

} // namespace gemm
