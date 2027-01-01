target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/gated_residual/mix/rtx5090/select.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/gated_residual/mix/rtx5090/launch.cu"
)
