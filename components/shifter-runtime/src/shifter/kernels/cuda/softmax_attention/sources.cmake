target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/paged_attention.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/relative/relative_attention.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/plain/softmax_attention.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/causal_cache/causal_softmax_attention.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/causal_cache/bf16/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/causal_cache/int8/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/packed/packed_softmax_attention.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/context/context_softmax_attention.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/context/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/context/plan.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/sliding_window/sliding_window_attention.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/sliding_window/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/sliding_window/plan.cpp"
)

target_sources(shifter_native_ops_non_rdc PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/causal_cache/bf16/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/causal_cache/int8/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/causal_cache/int8/vector_launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/plain/softmax_attention.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/packed/launch.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/cuda/softmax_attention/dense/packed/rtx5090/uniform.cu"
)
