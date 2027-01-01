add_library(shifter_native_runtime_support STATIC
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/engine/context_cache/context_cost.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/engine/context_cache/context_cost_defaults.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/engine/context_cache/capture_policy.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/engine/context_cache/placement_policy.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/engine/context_capacity.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/engine/startup_memory.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/engine/public_types.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/executor/measurement.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/observability/snapshot.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/runtime/observability/execution.cpp"
)
shifter_native_internal_includes(shifter_native_runtime_support)
target_link_libraries(shifter_native_runtime_support PUBLIC shifter_native_core PRIVATE shifter_native::json)

# Only sizing and mathematical support are retained. Request orchestration is
# owned by Shifter; this subtree deliberately defines no native Engine target.
