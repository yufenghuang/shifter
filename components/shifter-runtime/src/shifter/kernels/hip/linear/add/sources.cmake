target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/add/linear_add.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/add/bf16/shapes/n5120_k6144.cu"
)
