include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/control/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/gdn_input/sources.cmake")
target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/chunked/prepare.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/chunked/recurrence.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/gated_delta_net.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/generic.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/rtx5090/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/rtx5090/recurrent.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/replay/fold.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/replay/rtx5090/fold.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/replay/record.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/replay/rtx5090/record.cu"
)
