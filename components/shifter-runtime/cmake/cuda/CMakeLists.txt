cmake_minimum_required(VERSION 3.28)

include("${SHIFTER_SOURCE_ROOT}/cmake/cuda/Build.cmake")
add_compile_definitions(
  SHIFTER_NATIVE_HAS_TMA=${SHIFTER_NATIVE_HAS_TMA}
  SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH=${SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH}
  SHIFTER_NATIVE_HAS_E0M3=${SHIFTER_NATIVE_HAS_E0M3})

project(shifter_native LANGUAGES C CXX CUDA)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" shifter_host_processor)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
   NOT shifter_host_processor MATCHES "^(x86_64|amd64|aarch64|arm64)$")
  message(FATAL_ERROR "The native CUDA backend requires Linux on x86-64 or AArch64")
endif()
shifter_native_configure_platform()

include("${SHIFTER_SOURCE_ROOT}/cmake/cuda/Quant.cmake")

# --- Global settings ---------------------------------------------------------
option(SHIFTER_NATIVE_BUILD_MODELS "Build model mathematical support" ON)
option(SHIFTER_NATIVE_ENABLE_DISTRIBUTED "Build distributed execution and NCCL communication" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS shifter_native_link=1)
  set(CMAKE_JOB_POOL_LINK shifter_native_link)
endif()

include("${SHIFTER_SOURCE_ROOT}/cmake/cuda/Dependencies.cmake")
set(SHIFTER_CUDA_TOOLKIT_MAJOR "${CUDAToolkit_VERSION_MAJOR}" PARENT_SCOPE)
include("${SHIFTER_SOURCE_ROOT}/cmake/cuda/Targets.cmake")

# Project binaries share the same libraries and CUDA runtime. These defaults are
# set after third-party targets so their build policies remain independent.
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_LINK_DEPENDS_NO_SHARED ON)

# --- Subdirectories ----------------------------------------------------------
include("${SHIFTER_SOURCE_ROOT}/cmake/cuda/components.cmake")
target_include_directories(shifter_native_core PUBLIC "${SHIFTER_QUANT_CUDA_INCLUDE_DIR}")

# Standalone correctness probe: build and run explicitly, never during installation.
foreach(probe IN ITEMS portable_bf16_tma_fallback)
  add_executable(shifter_native_${probe}_probe EXCLUDE_FROM_ALL
    "${SHIFTER_SOURCE_ROOT}/tests/native/${probe}.cu")
  target_include_directories(shifter_native_${probe}_probe PRIVATE
    "${SHIFTER_SOURCE_ROOT}/src" "${PROJECT_BINARY_DIR}/generated")
  set_target_properties(shifter_native_${probe}_probe PROPERTIES
    CUDA_ARCHITECTURES "${SHIFTER_CUDA_ARCHITECTURES}")
endforeach()
