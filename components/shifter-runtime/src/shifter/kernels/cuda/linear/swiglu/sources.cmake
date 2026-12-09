target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/swiglu/bias.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/swiglu/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/swiglu/linear_swiglu.cpp"
)


if(SHIFTER_NATIVE_TARGET_SPARK)
  target_sources(shifter_native_ops_non_rdc PRIVATE
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/swiglu/bf16/dgx_spark/shapes/n8192_k1024_bias.cu"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/swiglu/bf16/dgx_spark/shapes/n20480_k4096.cu")
  target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/swiglu/bf16/dgx_spark/shapes/n2048_k4096.cu")
endif()
