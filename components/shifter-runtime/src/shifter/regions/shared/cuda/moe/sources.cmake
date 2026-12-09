target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/weights.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/operands.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/grouping.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/packed_products.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/topk_softmax_route/bf16/shapes/h2048_e256_k8.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/topk_softmax_route/entry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/topk_softmax_swiglu_moe/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/topk_softmax_swiglu_moe/entry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/routed_swiglu/cuda/dispatch.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/routed_swiglu/cuda/entry.cpp"
)
target_sources(shifter_native_ops_non_rdc PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/grouped_swiglu.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/kernels/cuda/routing/route.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/kernels/cuda/groupwise_int/token_swiglu.cu"
)
include("${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/topk_softmax_route/bf16/rtx5090/sources.cmake")
