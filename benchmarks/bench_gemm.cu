#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "gemm/utils.cuh"
#include "gemm/naive_gemm.cuh"
#include "gemm/tiled_gemm.cuh"
#include "gemm/blocked_gemm.cuh"
#include "gemm/double_buffered_gemm.cuh"

// ---------------------------------------------------------------------------
// Benchmark harness
// ---------------------------------------------------------------------------

static const int WARMUP = 3;
static const int ITERS  = 20;

using GemmFn = void (*)(const float*, const float*, float*, int, int, int);

static double benchKernel(GemmFn fn, const float* dA, const float* dB,
                          float* dC, int M, int N, int K) {
  GpuTimer timer;

  // Warm-up — avoids JIT and L2 cold-start effects on first measurement.
  for (int i = 0; i < WARMUP; ++i)
    fn(dA, dB, dC, M, N, K);
  CUDA_CHECK(cudaDeviceSynchronize());

  timer.start();
  for (int i = 0; i < ITERS; ++i)
    fn(dA, dB, dC, M, N, K);
  float ms = timer.stop();

  return toGflops(gemmFlops(M, N, K) * ITERS, ms);
}

static double benchCublas(cublasHandle_t handle,
                          const float* dA, const float* dB, float* dC,
                          int M, int N, int K) {
  float alpha = 1.f, beta = 0.f;
  GpuTimer timer;

  for (int i = 0; i < WARMUP; ++i)
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K, &alpha, dB, N, dA, K, &beta, dC, N);
  CUDA_CHECK(cudaDeviceSynchronize());

  timer.start();
  for (int i = 0; i < ITERS; ++i)
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K, &alpha, dB, N, dA, K, &beta, dC, N);
  float ms = timer.stop();

  return toGflops(gemmFlops(M, N, K) * ITERS, ms);
}

// ---------------------------------------------------------------------------
// Run one benchmark size
// ---------------------------------------------------------------------------

static void runSize(cublasHandle_t handle, int M, int N, int K) {
  size_t bytes_A = (size_t)M * K * sizeof(float);
  size_t bytes_B = (size_t)K * N * sizeof(float);
  size_t bytes_C = (size_t)M * N * sizeof(float);

  float *hA = new float[M * K];
  float *hB = new float[K * N];
  srand(123);
  randomFill(hA, M, K);
  randomFill(hB, K, N);

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, bytes_A));
  CUDA_CHECK(cudaMalloc(&dB, bytes_B));
  CUDA_CHECK(cudaMalloc(&dC, bytes_C));
  CUDA_CHECK(cudaMemcpy(dA, hA, bytes_A, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB, bytes_B, cudaMemcpyHostToDevice));

  double peakFlops = gemmFlops(M, N, K) / 1e9;

  printf("┌────────────────────────────────────────────────────────────────┐\n");
  printf("│  M=%-6d  N=%-6d  K=%-6d   Peak FLOP: %.2f GFLOP           │\n",
         M, N, K, peakFlops);
  printf("├───────────────────────────┬────────────┬───────────────────────┤\n");
  printf("│ Kernel                    │ GFLOP/s    │ vs cuBLAS             │\n");
  printf("├───────────────────────────┼────────────┼───────────────────────┤\n");

  double cublas_gflops = benchCublas(handle, dA, dB, dC, M, N, K);
  printf("│ cuBLAS (reference)        │ %9.1f  │ ---                   │\n",
         cublas_gflops);

  double naive_gflops = benchKernel(gemm::naive_sgemm, dA, dB, dC, M, N, K);
  printf("│ naive (global mem only)   │ %9.1f  │ %5.1f%%               │\n",
         naive_gflops, 100.0 * naive_gflops / cublas_gflops);

  double tiled_gflops = benchKernel(gemm::tiled_sgemm<32>, dA, dB, dC, M, N, K);
  printf("│ tiled (smem, TILE=32)     │ %9.1f  │ %5.1f%%               │\n",
         tiled_gflops, 100.0 * tiled_gflops / cublas_gflops);

  double blocked_gflops = benchKernel(gemm::blocked_sgemm, dA, dB, dC, M, N, K);
  printf("│ blocked (64×64/8×8 regs)  │ %9.1f  │ %5.1f%%               │\n",
         blocked_gflops, 100.0 * blocked_gflops / cublas_gflops);

  double db_gflops = benchKernel(gemm::double_buffered_sgemm<32>, dA, dB, dC, M, N, K);
  printf("│ double-buffered (TILE=32) │ %9.1f  │ %5.1f%%               │\n",
         db_gflops, 100.0 * db_gflops / cublas_gflops);

  printf("└───────────────────────────┴────────────┴───────────────────────┘\n\n");

  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  delete[] hA; delete[] hB;
}

// ---------------------------------------------------------------------------

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("=== CUDA GEMM Engine — Performance Benchmark ===\n");
  printf("Device: %s  (SM %d.%d)\n",
         prop.name, prop.major, prop.minor);
  printf("Warming up %d, measuring over %d iterations each.\n\n", WARMUP, ITERS);

  cublasHandle_t handle;
  if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cuBLAS init failed\n");
    return 1;
  }

  // Cover the full range of practically relevant sizes.
  runSize(handle, 256,  256,  256);
  runSize(handle, 512,  512,  512);
  runSize(handle, 1024, 1024, 1024);
  runSize(handle, 2048, 2048, 2048);
  runSize(handle, 4096, 4096, 4096);

  // Non-square shapes common in deep learning (batch-matmul).
  runSize(handle, 4096, 128,  4096);  // projection layer
  runSize(handle, 128,  4096, 4096);  // projection layer transposed
  runSize(handle, 2048, 512,  1024);  // typical activations

  cublasDestroy(handle);
  return 0;
}
