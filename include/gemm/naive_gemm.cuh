#pragma once

#include <cuda_runtime.h>

namespace gemm {

// ---------------------------------------------------------------------------
// Kernel: one thread per output element, global memory only.
// Bandwidth bound — every A[row,k] and B[k,col] is re-loaded K times across
// the thread block (no reuse). Serves as the correctness baseline and the
// lower-bound performance reference.
// ---------------------------------------------------------------------------

__global__ void naive_sgemm_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float*       __restrict__ C,
                                   int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row >= M || col >= N) return;

  float acc = 0.f;
  for (int k = 0; k < K; ++k)
    acc += A[row * K + k] * B[k * N + col];

  C[row * N + col] = acc;
}

// Host wrapper — launches with 16×16 thread blocks.
inline void naive_sgemm(const float* dA, const float* dB, float* dC,
                        int M, int N, int K) {
  constexpr int BLOCK = 16;
  dim3 block(BLOCK, BLOCK);
  dim3 grid((N + BLOCK - 1) / BLOCK, (M + BLOCK - 1) / BLOCK);
  naive_sgemm_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
}

} // namespace gemm
