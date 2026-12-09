target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/ple/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/ple/gate.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/ple/conv.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/ple/state_extract.cu")
