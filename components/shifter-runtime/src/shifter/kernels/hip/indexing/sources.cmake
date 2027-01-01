target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/indexing/indexing.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/indexing/features.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/indexing/batch_columns.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/indexing/gather.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/indexing/state_fields.cu"
)
