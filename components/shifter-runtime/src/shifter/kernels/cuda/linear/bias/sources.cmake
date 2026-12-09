target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/bias/linear_bias.cpp")
if(SHIFTER_NATIVE_TARGET_SPARK)
  target_sources(shifter_native_ops_non_rdc PRIVATE
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/bias/dgx_spark/shapes/n1024_k1176.cu"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/bias/dgx_spark/shapes/n1024_k1024.cu"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/bias/dgx_spark/shapes/n1024_k4096.cu"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/linear/bias/dgx_spark/shapes/n4096_k4096.cu")
endif()
