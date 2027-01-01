include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/projection/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/split/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/add/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/bias/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/swiglu/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pair/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/topk/sources.cmake")

target_sources(shifter_native_ops_non_rdc PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/dispatch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/a16_matrix.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/float_rows.cu")
# materialize.cu in parts of their own for the expert kernels, which compile for minutes each.
target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/materialize.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/weight_stage.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/screened_head.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/materialize_moe_a16.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/materialize_moe_a8.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/materialize_moe_a8_gate.cu")

if(SHIFTER_NATIVE_HAS_E0M3)
# Folded A4 preparation and contraction are compiled together by nvcc.
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_library(shifter_native_pquant_e0 SHARED
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/double/a4.cu"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/double/g8.cu"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen3_5/cuda/shi/static.cu")
  set_property(SOURCE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/dispatch.cu" APPEND PROPERTY COMPILE_DEFINITIONS SHIFTER_NATIVE_PQUANT_DOUBLE_A4=1)
  shifter_native_internal_includes(shifter_native_pquant_e0)
endif()
target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/library/prepare.cpp" "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/library/execute.cu")

if(SHIFTER_NATIVE_HAS_E0M3)
# Binary instruction patching requires uncompressed device code.
find_program(SHIFTER_CUDA_CUOBJDUMP NAMES cuobjdump HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
find_program(SHIFTER_CUDA_NVDISASM NAMES nvdisasm HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)     # started by cuobjdump
target_compile_options(shifter_native_pquant_e0 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--no-compress>)
set_target_properties(shifter_native_pquant_e0 PROPERTIES CUDA_ARCHITECTURES "120a-real"
  CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
target_link_libraries(shifter_native_pquant_e0 PRIVATE shifter_native_core CUDA::cudart CUDA::cuda_driver)
set_property(TARGET shifter_native_pquant_e0 APPEND PROPERTY LINK_DEPENDS
  "${SHIFTER_QUANT_CUDA_INCLUDE_DIR}/shifter_quant/cuda/tools/specialize_e0m3.py")
add_custom_command(TARGET shifter_native_pquant_e0 POST_BUILD
  COMMAND ${Python3_EXECUTABLE} "${SHIFTER_QUANT_CUDA_INCLUDE_DIR}/shifter_quant/cuda/tools/specialize_e0m3.py"
    "$<TARGET_FILE:shifter_native_pquant_e0>" "$<TARGET_FILE:shifter_native_pquant_e0>.patched"
    --cuobjdump "${SHIFTER_CUDA_CUOBJDUMP}"
  COMMAND ${CMAKE_COMMAND} -E rename "$<TARGET_FILE:shifter_native_pquant_e0>.patched"
    "$<TARGET_FILE:shifter_native_pquant_e0>")
target_link_libraries(shifter_native_ops PRIVATE shifter_native_pquant_e0)
endif()
target_link_libraries(shifter_native_ops PRIVATE CUDA::cuda_driver)
target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/a8_blas.cu")
target_link_libraries(shifter_native_ops PRIVATE CUDA::cublas CUDA::cublasLt)

# Optional activation protection; flat remains the process-start default.
target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/outliers.cu")

if(SHIFTER_NATIVE_HAS_E0M3)
target_sources(shifter_native_pquant_e0 PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen3_5/cuda/shi/triple/gate/projection.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen3_5/cuda/shi/triple/down/projection.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen3_5/cuda/shi/triple/region.cu")

else()
  add_library(shifter_native_pquant_e0 SHARED "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/ampere_a4.cu")
  shifter_native_internal_includes(shifter_native_pquant_e0)
  set_target_properties(shifter_native_pquant_e0 PROPERTIES CUDA_ARCHITECTURES "${SHIFTER_CUDA_ARCHITECTURES}" CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_link_libraries(shifter_native_pquant_e0 PRIVATE shifter_native_core CUDA::cudart)
  target_link_libraries(shifter_native_ops PRIVATE shifter_native_pquant_e0)
endif()

target_sources(shifter_native_pquant_e0 PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/products/products.cu")

# The balanced 3P kernels use the patched instruction only on its qualified
# build. The other builds use signed integer MMA with the same packed inputs.
if(SHIFTER_NATIVE_HAS_E0M3)
  target_sources(shifter_native_pquant_e0 PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/balanced_three.cu")
else()
  target_sources(shifter_native_ops_non_rdc PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/balanced_three.cu")
endif()

# Build the qualified SM8x schedules whenever the binary targets that family.
if(SHIFTER_NATIVE_HAS_SM8X_TARGET)
  set(SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR "" CACHE PATH "Local CUTLASS 4.2.1 include directory for offline builds")
  if(SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR)
    set(product_cutlass_include "${SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR}")
  else()
    include(FetchContent)
    FetchContent_Declare(shifter_cutlass
      URL https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.2.1
      URL_HASH SHA256=a4513ba33ae82fd754843c6d8437bee1ac71a6ef1c74df886de2338e3917d4df
      TLS_VERIFY TRUE
      SOURCE_SUBDIR include)
    FetchContent_MakeAvailable(shifter_cutlass)
    set(product_cutlass_include "${shifter_cutlass_SOURCE_DIR}/include")
  endif()
  if(NOT EXISTS "${product_cutlass_include}/cutlass/version.h" OR
     NOT EXISTS "${product_cutlass_include}/cutlass/gemm/threadblock/mma_multistage.h")
    message(FATAL_ERROR "SM8x builds require CUTLASS 4.2.1 headers. Set SHIFTER_NATIVE_CUTLASS_INCLUDE_DIR to a local include directory.")
  endif()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  set(product_overlay "${PROJECT_BINARY_DIR}/generated/signed_products")
  set(product_header "${product_overlay}/cutlass/gemm/threadblock/mma_multistage.h")
  set(product_generator "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/pquant/products/cutlass_overlay.py")
  add_custom_command(OUTPUT "${product_header}"
    COMMAND ${Python3_EXECUTABLE} "${product_generator}" "${product_cutlass_include}" "${product_header}"
    DEPENDS "${product_generator}" "${product_cutlass_include}/cutlass/version.h"
      "${product_cutlass_include}/cutlass/gemm/threadblock/mma_multistage.h"
    VERBATIM)
  target_sources(shifter_native_pquant_e0 PRIVATE "${product_header}")
  target_include_directories(shifter_native_pquant_e0 PRIVATE "${product_overlay}" "${product_cutlass_include}")
  target_compile_definitions(shifter_native_pquant_e0 PRIVATE SHIFTER_NATIVE_HAS_CUTLASS_PRODUCTS=1)
  target_compile_options(shifter_native_pquant_e0 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
endif()
