# Definitions and immutable weights are independent of execution ownership.
add_library(shifter_native_model_loading STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/registry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/frontend/resources.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/bindings.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/parallel.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/parallel_weights.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/weights.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/moe/weights.cpp")
shifter_native_internal_includes(shifter_native_model_loading)
target_link_libraries(shifter_native_model_loading PUBLIC shifter_native_artifact shifter_native_text shifter_native_ops shifter_native_deployment)
# Rank-owned storage, mathematical execution and graph preparation.
add_library(shifter_native_model_execution STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/graph.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/graph_preparation.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/vocabulary.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/parallel_execution.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/context/paged_kv.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/context/storage.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/hip/common/context/transfer.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/moe/mapped_expert_slots.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/hip/moe_execution.cpp"
)
shifter_native_internal_includes(shifter_native_model_execution)
target_link_libraries(shifter_native_model_execution
  PUBLIC shifter_native_model_loading shifter_native_ops shifter_native_runtime_support roc::hipblas)

# Expert residency and the KV block cache, for any CUDA recipe.
target_sources(shifter_native_model_loading PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/experts/bank.cpp")
target_sources(shifter_native_model_execution PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/kv_block_cache.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/experts/file_residency.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/experts/residency.cpp")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen4_moe/hip_native/qwen4_sources.cmake")
# The HIP backend carries the Qwen4 recipe only; Qwen3.5 and vision are CUDA-only.
