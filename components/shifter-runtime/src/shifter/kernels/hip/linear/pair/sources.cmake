target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pair/bf16/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pair/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/pair/linear_pair.cpp"
)
