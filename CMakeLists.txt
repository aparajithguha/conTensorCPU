cmake_minimum_required(VERSION 3.20)
project(ate VERSION 0.2.2 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

if(MINGW)
  # GCC on 64-bit Windows does not keep the stack 32-byte aligned for AVX
  # (GCC bug 54412); without this, AVX2 code can crash at run time.
  string(APPEND CMAKE_C_FLAGS " -Wa,-muse-unaligned-vector-move")
  string(APPEND CMAKE_CXX_FLAGS " -Wa,-muse-unaligned-vector-move")
  # Self-contained programs: no compiler DLLs to copy next to them.
  string(APPEND CMAKE_EXE_LINKER_FLAGS " -static")
endif()

# ggml is the tensor baseline. Its source is fetched by scripts/fetch_ggml.sh;
# nothing is downloaded during configure.
set(ATE_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml" CACHE PATH "ggml source folder")
if(NOT EXISTS "${ATE_GGML_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "ggml source not found. Run: sh scripts/fetch_ggml.sh (on Windows see docs/PHASE1.md)")
endif()
set(BUILD_SHARED_LIBS OFF)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
# ggml's own thread pool on every platform, and CPU only for this phase.
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_ACCELERATE OFF CACHE BOOL "" FORCE)
# Intel builds always target AVX2 explicitly, whatever machine compiles them.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64" OR CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  foreach(isa SSE42 AVX AVX2 FMA F16C BMI2)
    set(GGML_${isa} ON CACHE BOOL "" FORCE)
  endforeach()
endif()
# Faster FP32, F16, Q4_0 and Q8_0 matrix kernels, on as llama.cpp has them.
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
add_subdirectory("${ATE_GGML_DIR}" "${CMAKE_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)

add_library(ate_core STATIC
  core/json.cpp
  core/util.cpp
  hardware/scan.cpp
  benchmarks/kernels.cpp
  benchmarks/kernels_avx2.cpp
  benchmarks/bench_cpu.cpp
  benchmarks/bench_memory.cpp
  benchmarks/bench_storage.cpp
  benchmarks/bench_gpu.cpp
  benchmarks/bench_tensor.cpp
  backends/cpu/attn_decode.cpp
  backends/cpu/gemv_bf16.cpp
  backends/cpu/bf16_pack.cpp
  backends/cpu/ggml_cpu.cpp
  backends/cpu/moe.cpp
  backends/cpu/validate.cpp
  core/reference.cpp
  core/synthetic.cpp
  planner/estimate.cpp
  planner/workload.cpp)
target_include_directories(ate_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ate_core PUBLIC ggml Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
  target_link_libraries(ate_core PUBLIC pdh dxgi)
  target_compile_definitions(ate_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
  target_compile_options(ate_core PUBLIC /W3 /utf-8)
  set_source_files_properties(benchmarks/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
else()
  target_compile_options(ate_core PUBLIC -Wall -Wextra)
endif()

# Record how the binary was built, so every report carries it.
target_compile_definitions(ate_core PRIVATE
  ATE_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
  ATE_CXX_FLAGS="${CMAKE_CXX_FLAGS} release: ${CMAKE_CXX_FLAGS_RELEASE}"
  ATE_CONFIG="$<CONFIG>"
  ATE_VERSION="${PROJECT_VERSION}")

add_executable(ate cli/main.cpp)
target_link_libraries(ate PRIVATE ate_core)
if(MINGW)
  target_link_options(ate PRIVATE -municode)  # the Windows entry point is wmain
endif()

# Long-context attention: ggml's operation against ATE's kernel, on random data.
add_executable(ate-attn benchmarks/attn_long_main.cpp)
target_link_libraries(ate-attn PRIVATE ate_core)

include(CTest)
if(BUILD_TESTING)
  add_executable(ate_tests tests/test_main.cpp)
  target_link_libraries(ate_tests PRIVATE ate_core)
  add_test(NAME unit COMMAND ate_tests)
  add_test(NAME attn_decode COMMAND ate-attn --check)
  set_tests_properties(attn_decode PROPERTIES SKIP_RETURN_CODE 2)
  add_test(NAME cli_end_to_end
    COMMAND ${CMAKE_COMMAND} -DATE=$<TARGET_FILE:ate> -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli_test -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_test.cmake)
endif()

add_executable(ate-gemv benchmarks/gemv_main.cpp)
target_link_libraries(ate-gemv PRIVATE ate_core)
add_test(NAME gemv_bf16 COMMAND ate-gemv)
set_tests_properties(gemv_bf16 PROPERTIES SKIP_RETURN_CODE 2)

add_executable(ate-pack benchmarks/pack_main.cpp)
target_link_libraries(ate-pack PRIVATE ate_core Threads::Threads)
add_test(NAME bf16_pack COMMAND ate-pack --check)
set_tests_properties(bf16_pack PROPERTIES SKIP_RETURN_CODE 2)
