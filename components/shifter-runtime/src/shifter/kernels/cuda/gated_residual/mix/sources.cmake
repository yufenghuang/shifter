target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/gated_residual/mix/implementation.cpp")

include("${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/gated_residual/mix/rtx5090/sources.cmake")
