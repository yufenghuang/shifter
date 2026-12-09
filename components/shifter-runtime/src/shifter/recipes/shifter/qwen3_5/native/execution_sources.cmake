target_sources(shifter_native_model_execution PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/work.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/execution/parameters.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen3_5/cuda/attention.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shared/cuda/dense_mlp.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/regions/shifter/qwen3_5/cuda/gdn.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/execution/mtp.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/execution/text.cpp"
)
