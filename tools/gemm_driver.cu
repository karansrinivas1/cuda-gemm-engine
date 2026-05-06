#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#include "gemm/utils.cuh"
#include "gemm/naive_gemm.cuh"
#include "gemm/tiled_gemm.cuh"
#include "gemm/blocked_gemm.cuh"
#include "gemm/double_buffered_gemm.cuh"

// ---------------------------------------------------------------------------
// Standalone driver — run a single GEMM and print performance + error.
// Usage: ./gemm_driver [M N K [kernel]]
//   kernel: naive | tiled | blocked | dblbuf   (default: blocked)
// ---------------------------------------------------------------------------

static void usage(const char* argv0) {
  fprintf(stderr,
    "Usage: %s [M N K [kernel]]\n"
    "  kernel: naive | tiled | blocked | dblbuf  (default: blocked)\n"
    "Example: %s 2048 2048 2048 blocked\n", argv0, argv0);
}

int main(int argc, char** argv) {
  int M = 1024, N = 1024, K = 1024;
  const char* kernelName = "blocked";

  if (argc >= 4) {
    M = atoi(argv[1]);
    N = atoi(argv[2]);
    K = atoi(argv[3]);
  }
  if (argc >= 5) kernelName = argv[4];
  if (M <= 0 || N <= 0 || K <= 0) { usage(argv[0]); return 1; }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("Device : %s  (SM %d.%d)\n", prop.name, prop.major, prop.minor);
  printf("Matrix : C[%d×%d] = A[%d×%d] × B[%d×%d]\n", M, N, M, K, K, N);
  printf("Kernel : %s\n\n", kernelName);

  // Allocate host memory.
  float *hA = new float[M * K];
  float *hB = new float[K * N];
  float *hC = new float[M * N]();
  float *ref = new float[M * N]();

  srand(7);
  randomFill(hA, M, K);
  randomFill(hB, K, N);

  // CPU reference (only for small matrices — O(N³) is slow).
  bool doVerify = (M <= 512 && N <= 512 && K <= 512);
  if (doVerify) cpuGemm(hA, hB, ref, M, N, K);

  // Allocate device memory.
  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dC, 0, M * N * sizeof(float)));

  // Select and run kernel.
  GpuTimer timer;
  timer.start();

  if      (strcmp(kernelName, "naive")   == 0) gemm::naive_sgemm(dA, dB, dC, M, N, K);
  else if (strcmp(kernelName, "tiled")   == 0) gemm::tiled_sgemm<32>(dA, dB, dC, M, N, K);
  else if (strcmp(kernelName, "blocked") == 0) gemm::blocked_sgemm(dA, dB, dC, M, N, K);
  else if (strcmp(kernelName, "dblbuf")  == 0) gemm::double_buffered_sgemm<32>(dA, dB, dC, M, N, K);
  else { fprintf(stderr, "Unknown kernel '%s'\n", kernelName); usage(argv[0]); return 1; }

  float ms = timer.stop();

  CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));

  double gflops = toGflops(gemmFlops(M, N, K), ms);
  printf("Time   : %.3f ms\n", ms);
  printf("GFLOP/s: %.1f\n", gflops);

  if (doVerify) {
    float err = maxAbsError(ref, hC, M * N);
    printf("MaxErr : %.2e  (%s)\n", err, err < 1e-3f ? "PASS" : "FAIL");
  } else {
    printf("Verification skipped (matrix too large for CPU reference)\n");
  }

  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  delete[] hA; delete[] hB; delete[] hC; delete[] ref;
  return 0;
}
