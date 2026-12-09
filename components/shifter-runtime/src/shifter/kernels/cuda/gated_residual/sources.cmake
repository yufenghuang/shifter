target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/gated_residual/norm_combine.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/gated_residual/norm_combine/rtx5090/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/gated_residual/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/gated_residual/mix/mix.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/gated_residual/mix/operands.cpp")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/gated_residual/mix/sources.cmake")
