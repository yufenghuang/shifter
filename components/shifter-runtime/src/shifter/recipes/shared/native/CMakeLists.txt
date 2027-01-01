# Definitions and immutable weights are independent of execution ownership.
add_library(shifter_native_model_loading STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/registry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/frontend/resources.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/bindings.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/parallel.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/parallel_weights.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/vision/resources.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/weights.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/moe/weights.cpp")
shifter_native_internal_includes(shifter_native_model_loading)
target_link_libraries(shifter_native_model_loading PUBLIC shifter_native_artifact shifter_native_text shifter_native_ops shifter_native_deployment)
# Rank-owned storage, mathematical execution and graph preparation.
add_library(shifter_native_model_execution STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/graph.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/graph_preparation.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/vocabulary.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/vision/execution.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/parallel_execution.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/context/paged_kv.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/context/storage.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/context/transfer.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe/mapped_expert_slots.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/moe_execution.cpp"
)
shifter_native_internal_includes(shifter_native_model_execution)
target_link_libraries(shifter_native_model_execution
  PUBLIC shifter_native_model_loading shifter_native_ops shifter_native_runtime_support CUDA::cublas)

# Expert residency and the KV block cache, for any CUDA recipe.
target_sources(shifter_native_model_loading PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/experts/bank.cpp")
target_sources(shifter_native_model_execution PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/kv_block_cache.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/experts/file_residency.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/experts/residency.cpp")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen4_moe/native/qwen4_sources.cmake")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/loading_sources.cmake")
target_sources(shifter_native_model_loading PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/qwen/frontend/resources.cpp" "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/qwen/vision/parameters.cpp")
target_sources(shifter_native_model_execution PRIVATE "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shared/native/common/qwen/vision/vision.cpp")
include("${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/execution_sources.cmake")


# Mathematical resources and sizing only; no native sessions or request program.
target_sources(shifter_native_model_execution PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/planning.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/state/decoder_state.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/state/state_image.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/program/resources.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/program/frames.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/program/planning/startup.cpp")
