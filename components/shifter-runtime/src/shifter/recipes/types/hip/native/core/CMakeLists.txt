add_library(shifter_native_cpu SHARED
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/cpu/system.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/cuda/native/core/cpu/task_pool.cpp"
)
shifter_native_internal_includes(shifter_native_cpu)
target_link_libraries(shifter_native_cpu PRIVATE Threads::Threads)

add_library(shifter_native_core SHARED
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/arena.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/buffer.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/chain.cpp"
  $<$<BOOL:${SHIFTER_HIP_OWN_QUEUES}>:${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/chain_announce.cpp>
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/$<IF:$<BOOL:${SHIFTER_HIP_OWN_QUEUES}>,launch_fences,no_launch_fences>.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/buffer.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/tiered.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/memory.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/transfer.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/transfer.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/device.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/device_memory.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/dtype.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/gdn_replay_records.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/cyclic_kv_cache.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/context_pool.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/paged_kv_cache.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/paged_kv_geometry.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/linear_attention_state.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/state_image.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/layout.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/tensor.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/quant_library.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/weight_view.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/weight_bank.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/types/hip/native/core/decode_graph.cpp"
)
shifter_native_internal_includes(shifter_native_core)
shifter_hip_library(shifter_native_core)
target_link_libraries(shifter_native_core PUBLIC shifter_native_cpu hip::host shifter_hip::tracing Threads::Threads)
target_link_libraries(shifter_native_core PRIVATE shifter_native_host)
target_link_libraries(shifter_native_core PRIVATE hip::host)
