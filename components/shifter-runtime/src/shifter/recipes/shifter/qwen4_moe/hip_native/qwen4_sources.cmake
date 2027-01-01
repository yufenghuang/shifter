# Qwen4 MoE recipe sources.
set(qwen4_native "${SHIFTER_SOURCE_ROOT}/src/shifter/recipes/shifter/qwen4_moe/hip_native")
target_sources(shifter_native_model_loading PRIVATE
  "${qwen4_native}/config.cpp"
  "${qwen4_native}/load/weights.cpp")
target_sources(shifter_native_model_execution PRIVATE
  "${qwen4_native}/program.cpp"
  "${qwen4_native}/binding_record.cpp"
  "${qwen4_native}/execution/batched.cpp"
  "${qwen4_native}/execution/forward.cpp"
  "${qwen4_native}/execution/graphs.cpp"
  "${qwen4_native}/execution/layers.cpp"
  "${qwen4_native}/execution/linear.cpp"
  "${qwen4_native}/execution/mtp.cpp"
  "${qwen4_native}/execution/pass_attention.cpp"
  "${qwen4_native}/execution/round.cpp"
  "${qwen4_native}/memory/expert_tier.cpp"
  "${qwen4_native}/memory/kv_stream.cpp"
  "${qwen4_native}/memory/weight_report.cpp"
  "${qwen4_native}/state/index.cpp"
  "${qwen4_native}/state/sequences.cpp")
