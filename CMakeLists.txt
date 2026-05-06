cmake_minimum_required(VERSION 3.18)
project(cuda-gemm-engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD  17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED  ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Architecture targets
# Default covers Volta (sm_70 / V100), Turing (sm_75 / T4),
# Ampere (sm_80 / A100, sm_86 / RTX 3090), and Ada (sm_89 / RTX 4090).
# Override at configure time: cmake -DSM_ARCHS="80;86"
# ---------------------------------------------------------------------------
if(NOT DEFINED SM_ARCHS)
  set(SM_ARCHS "70;75;80;86;89")
endif()

foreach(arch IN LISTS SM_ARCHS)
  list(APPEND CUDA_ARCH_FLAGS "--generate-code=arch=compute_${arch},code=sm_${arch}")
endforeach()

add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:${CUDA_ARCH_FLAGS}>)
add_compile_options(
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<COMPILE_LANGUAGE:CUDA>:$<$<CONFIG:Release>:-O3>>
  $<$<COMPILE_LANGUAGE:CUDA>:$<$<CONFIG:Debug>:-G;-g>>
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>
)

include_directories(include)

find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# Shared header-only library target (for IDE tooling)
# ---------------------------------------------------------------------------
add_library(gemm_headers INTERFACE)
target_include_directories(gemm_headers INTERFACE include)

# ---------------------------------------------------------------------------
# gemm_driver — interactive single-run tool
# ---------------------------------------------------------------------------
add_executable(gemm_driver tools/gemm_driver.cu)
target_link_libraries(gemm_driver PRIVATE gemm_headers CUDA::cudart)

# ---------------------------------------------------------------------------
# bench_gemm — cuBLAS vs all kernel variants
# ---------------------------------------------------------------------------
add_executable(bench_gemm benchmarks/bench_gemm.cu)
target_link_libraries(bench_gemm PRIVATE gemm_headers CUDA::cudart CUDA::cublas)

# ---------------------------------------------------------------------------
# test_gemm — correctness suite
# ---------------------------------------------------------------------------
enable_testing()
add_executable(test_gemm test/test_gemm.cu)
target_link_libraries(test_gemm PRIVATE gemm_headers CUDA::cudart)
add_test(NAME gemm_correctness COMMAND test_gemm)
