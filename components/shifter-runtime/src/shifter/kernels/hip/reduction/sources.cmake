target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/reduction/vocabulary_logprobs.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/reduction/argmax.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/reduction/target_logprobs.cu"
)
