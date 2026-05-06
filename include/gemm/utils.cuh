#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// CUDA error checking
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d — %s\n",                           \
              __FILE__, __LINE__, cudaGetErrorString(err));                    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// ---------------------------------------------------------------------------
// GPU timing via CUDA events
// ---------------------------------------------------------------------------

struct GpuTimer {
  cudaEvent_t start_, stop_;

  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }

  void start() { CUDA_CHECK(cudaEventRecord(start_)); }

  /// Returns elapsed milliseconds since start().
  float stop() {
    CUDA_CHECK(cudaEventRecord(stop_));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }
};

// ---------------------------------------------------------------------------
// Performance metrics
// ---------------------------------------------------------------------------

/// Theoretical FLOP count for C = A*B: 2*M*N*K (one multiply + one add per
/// element of the inner-product sum).
inline double gemmFlops(long M, long N, long K) {
  return 2.0 * M * N * K;
}

/// Convert elapsed milliseconds to GFLOP/s.
inline double toGflops(double flops, float ms) {
  return flops / (ms * 1e-3) / 1e9;
}

// ---------------------------------------------------------------------------
// Matrix helpers (host-side)
// ---------------------------------------------------------------------------

/// Fill a row-major float matrix with values in [lo, hi).
inline void randomFill(float* mat, int rows, int cols,
                       float lo = -1.f, float hi = 1.f) {
  for (int i = 0; i < rows * cols; ++i)
    mat[i] = lo + (hi - lo) * (static_cast<float>(rand()) / RAND_MAX);
}

/// Reference CPU GEMM (row-major): C = alpha*A*B + beta*C
inline void cpuGemm(const float* A, const float* B, float* C,
                    int M, int N, int K,
                    float alpha = 1.f, float beta = 0.f) {
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float acc = 0.f;
      for (int k = 0; k < K; ++k)
        acc += A[m * K + k] * B[k * N + n];
      C[m * N + n] = alpha * acc + beta * C[m * N + n];
    }
}

/// Max absolute error between two matrices.
inline float maxAbsError(const float* ref, const float* got, int numel) {
  float err = 0.f;
  for (int i = 0; i < numel; ++i)
    err = fmaxf(err, fabsf(ref[i] - got[i]));
  return err;
}
