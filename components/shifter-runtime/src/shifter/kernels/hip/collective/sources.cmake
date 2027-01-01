if(SHIFTER_NATIVE_ENABLE_DISTRIBUTED)
  target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/collective/entry.cpp")
  target_link_libraries(shifter_native_ops PRIVATE shifter_native_distributed_cuda)
endif()
