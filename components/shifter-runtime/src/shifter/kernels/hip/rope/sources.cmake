target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/rope/rmsnorm/rmsnorm_rope_2d.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/rope/apply/rope.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/rope/rmsnorm/rmsnorm_rope.cu"
)

target_sources(shifter_native_ops_non_rdc PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/rope/apply/dispatch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/rope/rmsnorm/rmsnorm_rope_2d.cu"
)
