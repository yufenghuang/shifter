target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/causal_conv/causal_conv1d_silu.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/causal_conv/launch.cu"
)
if(SHIFTER_NATIVE_TARGET_SPARK)
  target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear_attention/causal_conv/dgx_spark/split.cu")
endif()
