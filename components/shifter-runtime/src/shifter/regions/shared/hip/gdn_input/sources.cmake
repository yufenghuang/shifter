target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/execute.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/input_conv.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/projected_conv.cu"
)

include("${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/rtx5090/sources.cmake")

target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/pquant.cu")
target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/gdn_input/window_chain.cu")
