target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/projection/linear.cpp"
)

include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/projection/bf16/sources.cmake")
