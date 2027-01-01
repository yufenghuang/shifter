target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/topk/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/topk/linear_topk.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/topk/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/topk/merge.cu"
)

target_sources(shifter_native_ops PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/linear/topk/pquant/sliced.cu")
