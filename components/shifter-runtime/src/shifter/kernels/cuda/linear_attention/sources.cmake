include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/causal_conv/sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/gated_delta_net/sources.cmake")
target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/short_convolution/short_convolution.cu"
)
