target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/split/bias.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/split/bf16/shapes/n14336_k5120.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/split/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/split/linear_split.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/split/operands.cpp"
)


include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/split/bf16/rtx5090/sources.cmake")
