cmake_minimum_required(VERSION 3.28)

# The HIP backend for the Qwen4 recipe. It mirrors cmake/cuda path for path and compiles
# the SM86 code path of the mirrored sources for gfx12 (docs/release-qwen4-35b/r9700).
include("${SHIFTER_SOURCE_ROOT}/cmake/hip/Build.cmake")
add_compile_definitions(
  SHIFTER_NATIVE_HAS_TMA=0
  SHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH=0
  SHIFTER_NATIVE_HAS_E0M3=0
  SHIFTER_NATIVE_BACKEND_HIP=1)

project(shifter_native_hip LANGUAGES C CXX HIP)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The native HIP backend requires Linux")
endif()
# Our own HSA queues (native/aql) and the launch records behind HIP's (core/launch_fences.cpp). OFF is what a platform without the HSA
# runtime would run: HIP submits, with its barriers.
option(SHIFTER_HIP_OWN_QUEUES "Write launches to HSA queues of our own" ON)
if(NOT SHIFTER_HIP_OWN_QUEUES)
  add_compile_definitions(SHIFTER_HIP_NO_RECORDS)   # kernels/hip/pass/r4d/r4d_chain.h
endif()
shifter_native_configure_platform()

include("${SHIFTER_SOURCE_ROOT}/cmake/hip/Quant.cmake")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(SHIFTER_NATIVE_ENABLE_DISTRIBUTED "Build distributed execution" OFF)
if(SHIFTER_NATIVE_ENABLE_DISTRIBUTED)
  message(FATAL_ERROR "Distributed execution is not part of the HIP backend")
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS shifter_native_link=2)
  set(CMAKE_JOB_POOL_LINK shifter_native_link)
endif()

include("${SHIFTER_SOURCE_ROOT}/cmake/hip/Dependencies.cmake")
include("${SHIFTER_SOURCE_ROOT}/cmake/hip/Targets.cmake")

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_LINK_DEPENDS_NO_SHARED ON)

include("${SHIFTER_SOURCE_ROOT}/cmake/hip/components.cmake")
target_include_directories(shifter_native_core PUBLIC "${SHIFTER_QUANT_CUDA_INCLUDE_DIR}")
shifter_hip_finalize_sources()
