include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/projection/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/split/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/add/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/bias/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/swiglu/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pair/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/topk/sources.cmake")

target_sources(shifter_native_ops_non_rdc PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/dispatch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/a16_matrix.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/float_rows.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/balanced_three.cu")
target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/materialize.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/library/prepare.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/library/execute.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/a8_blas.cu"
  # Optional activation protection; flat remains the process-start default.
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/outliers.cu")
target_link_libraries(shifter_native_ops PRIVATE roc::hipblas roc::hipblaslt)

# The SHI4 A4 product library. HIP has no E0M3 instruction and no CUTLASS products, so it
# carries the portable integer-MMA implementations only (as non-SM8x CUDA builds do).
add_library(shifter_native_pquant_e0 SHARED
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/ampere_a4.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pquant/products/products.cu")
shifter_native_internal_includes(shifter_native_pquant_e0)
shifter_hip_library(shifter_native_pquant_e0)
target_link_libraries(shifter_native_pquant_e0 PRIVATE shifter_native_core)
target_link_libraries(shifter_native_ops PRIVATE shifter_native_pquant_e0)
