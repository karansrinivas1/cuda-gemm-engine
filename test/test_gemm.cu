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
// Minimal test harness (no external framework)
// ---------------------------------------------------------------------------

static int g_pass = 0, g_fail = 0;

static void reportTest(const char* name, bool ok) {
  printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
  ok ? ++g_pass : ++g_fail;
}

// ---------------------------------------------------------------------------
// Generic correctness checker
// ---------------------------------------------------------------------------

using GemmFn = void (*)(const float*, const float*, float*, int, int, int);

static bool checkGemm(GemmFn fn, int M, int N, int K, float tol = 1e-3f) {
  size_t sA = M * K * sizeof(float);
  size_t sB = K * N * sizeof(float);
  size_t sC = M * N * sizeof(float);

  float *hA = new float[M * K];
  float *hB = new float[K * N];
  float *hC = new float[M * N]();
  float *ref = new float[M * N]();

  srand(42);
  randomFill(hA, M, K);
  randomFill(hB, K, N);

  cpuGemm(hA, hB, ref, M, N, K);

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, sA));
  CUDA_CHECK(cudaMalloc(&dB, sB));
  CUDA_CHECK(cudaMalloc(&dC, sC));

  CUDA_CHECK(cudaMemcpy(dA, hA, sA, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB, sB, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dC, 0, sC));

  fn(dA, dB, dC, M, N, K);
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(hC, dC, sC, cudaMemcpyDeviceToHost));

  float err = maxAbsError(ref, hC, M * N);

  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  delete[] hA; delete[] hB; delete[] hC; delete[] ref;

  return err < tol;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

static void testSquareSmall() {
  reportTest("naive:    16×16×16 square",
             checkGemm(gemm::naive_sgemm, 16, 16, 16));
  reportTest("tiled:    16×16×16 square",
             checkGemm(gemm::tiled_sgemm<16>, 16, 16, 16));
  reportTest("blocked:  16×16×16 square",
             checkGemm(gemm::blocked_sgemm, 16, 16, 16));
  reportTest("dblbuf:   16×16×16 square",
             checkGemm(gemm::double_buffered_sgemm<16>, 16, 16, 16));
}

static void testSquareMedium() {
  reportTest("naive:    512×512×512",
             checkGemm(gemm::naive_sgemm, 512, 512, 512));
  reportTest("tiled:    512×512×512",
             checkGemm(gemm::tiled_sgemm<32>, 512, 512, 512));
  reportTest("blocked:  512×512×512",
             checkGemm(gemm::blocked_sgemm, 512, 512, 512));
  reportTest("dblbuf:   512×512×512",
             checkGemm(gemm::double_buffered_sgemm<32>, 512, 512, 512));
}

static void testNonSquare() {
  // M and N not multiples of TILE — exercises boundary-handling code.
  reportTest("tiled:    500×500×500 (non-power-of-2)",
             checkGemm(gemm::tiled_sgemm<32>, 500, 500, 500));
  reportTest("blocked:  500×500×500 (non-power-of-2)",
             checkGemm(gemm::blocked_sgemm, 500, 500, 500));
  reportTest("tiled:    127×253×63 (irregular)",
             checkGemm(gemm::tiled_sgemm<32>, 127, 253, 63));
  reportTest("blocked:  127×253×63 (irregular)",
             checkGemm(gemm::blocked_sgemm, 127, 253, 63));
}

static void testRectangular() {
  // Tall-and-thin (typical for batched linear algebra).
  reportTest("tiled:    1024×64×512 (tall-thin)",
             checkGemm(gemm::tiled_sgemm<32>, 1024, 64, 512));
  reportTest("blocked:  1024×64×512 (tall-thin)",
             checkGemm(gemm::blocked_sgemm, 1024, 64, 512));
  // Wide-and-short.
  reportTest("tiled:    64×1024×512 (wide-short)",
             checkGemm(gemm::tiled_sgemm<32>, 64, 1024, 512));
  reportTest("blocked:  64×1024×512 (wide-short)",
             checkGemm(gemm::blocked_sgemm, 64, 1024, 512));
}

static void testLarge() {
  reportTest("tiled:    2048×2048×2048 (large)",
             checkGemm(gemm::tiled_sgemm<32>, 2048, 2048, 2048));
  reportTest("blocked:  2048×2048×2048 (large)",
             checkGemm(gemm::blocked_sgemm, 2048, 2048, 2048));
}

int main() {
  // Print device info.
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("=== CUDA GEMM Engine — Correctness Tests ===\n");
  printf("Device: %s  (SM %d.%d,  %.0f GiB global mem)\n\n",
         prop.name, prop.major, prop.minor,
         prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

  testSquareSmall();
  puts("");
  testSquareMedium();
  puts("");
  testNonSquare();
  puts("");
  testRectangular();
  puts("");
  testLarge();

  printf("\n=== Results: %d passed, %d failed ===\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
