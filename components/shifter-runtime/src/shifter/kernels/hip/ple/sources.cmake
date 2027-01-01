target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/ple/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/ple/gate.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/ple/conv.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/ple/state_extract.cu")
