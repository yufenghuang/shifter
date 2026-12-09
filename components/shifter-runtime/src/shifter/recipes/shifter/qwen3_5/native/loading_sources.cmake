target_sources(shifter_native_model_loading PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/config.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/definition.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/model.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/load.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/expert_weights.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/execution/profile.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/load/text.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/load/mtp.cpp"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen3_5/native/load/resources.cpp"
)
