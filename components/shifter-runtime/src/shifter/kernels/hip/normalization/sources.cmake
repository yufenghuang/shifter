target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/normalization/l2norm.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/normalization/layer_norm.cu"
)

include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/normalization/rmsnorm/sources.cmake")
