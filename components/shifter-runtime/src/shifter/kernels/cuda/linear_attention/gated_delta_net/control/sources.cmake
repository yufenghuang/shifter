target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/bf16/n64_k2048.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/bf16/n96_k5120.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/control.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/execute.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/projection.cpp"
)

include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/rtx5090/sources.cmake")
