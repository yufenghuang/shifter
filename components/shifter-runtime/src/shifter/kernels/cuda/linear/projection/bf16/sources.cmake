target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/projection/bf16/bf16_dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/projection/bf16/shapes/n14336_k5120.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/projection/bf16/shapes/n5120_k6144.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/projection/bf16/shapes/n256_k5120.cu"
)

include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/projection/bf16/rtx5090/sources.cmake")
