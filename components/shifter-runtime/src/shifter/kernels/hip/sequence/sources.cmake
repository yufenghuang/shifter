target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sequence/causal_pairs.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sequence/autoregressive_round.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sequence/masked_block.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sequence/ragged_prefix.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/sequence/verify.cu"
)
