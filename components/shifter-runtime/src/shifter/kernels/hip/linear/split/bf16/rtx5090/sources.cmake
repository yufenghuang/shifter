target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/split/bf16/rtx5090/shapes/n1152_k2560.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/split/bf16/rtx5090/shapes/n1664_k2560.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/split/bf16/rtx5090/shapes/n13952_k2560.cu"
)
