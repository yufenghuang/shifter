target_sources(shifter_native_ops PRIVATE
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/add_bias.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/cast.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/scalar.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/position.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/residual_add.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/gelu.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/silu_mul.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/sigmoid_mul.cu"
  "${SHIFTER_SOURCE_ROOT}/src/shifter/kernels/hip/elementwise/sum_contributions.cu"
)
