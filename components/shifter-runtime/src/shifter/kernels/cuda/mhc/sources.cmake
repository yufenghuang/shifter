target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/mhc/entry.cpp")
if(SHIFTER_NATIVE_TARGET_SPARK)
  target_sources(shifter_native_ops PRIVATE
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/mhc/dgx_spark/select.cpp"
    "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/mhc/dgx_spark/launch.cu")
else()
  target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/mhc/unsupported.cpp")
endif()
