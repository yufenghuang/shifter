target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/embedding/embedding.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/embedding/interpolate_add.cu"
)
