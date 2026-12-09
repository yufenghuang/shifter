target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/kv_cache/append/kv_cache_append.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/kv_cache/append/dispatch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/kv_cache/kernels/write.cu"
)

target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/kv_cache/bf16_append/bf16_append.cu"
)
