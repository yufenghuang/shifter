#pragma once

#include "shifter/kernels/cuda/linear/split/operands.h"

#include <array>

namespace shifter_native::ops::detail::linear_split {
using SplitLaunch   = void (*)(const Tensor&, Weights, std::span<const Tensor>, MemoryArena*,
                             cudaStream_t);
using SplitCapacity = std::size_t (*)(LinearPolicy, std::int32_t, std::int32_t);

struct SplitShape {
    int first_rows, input_rows;
    std::span<const int> segments;
    SplitLaunch launch;
    SplitCapacity capacity = nullptr;
    int second_rows        = 0;
};

template <int... Rows>
inline constexpr std::array kSplitRows{Rows...};

extern const SplitShape kBf16SplitN20480K1536;
extern const SplitShape kBf16SplitN1152K2560, kBf16SplitN7296K2560;
extern const SplitShape kBf16SplitN1152K2560ThreeOutput, kBf16SplitN640K2560;
extern const SplitShape kBf16SplitN288K4096, kBf16SplitN1664K2560, kBf16SplitN13952K2560,
    kBf16SplitN14336K5120;

void launch_bf16_bias_n3072_k1024(const Tensor& x, const Weight& weight, const Tensor& bias,
                                  std::span<const Tensor> outputs, cudaStream_t stream);

const SplitShape& select_split_shape(ProjectionProfile weights,
                                     std::span<const std::int32_t> output_rows);
const SplitShape& select_split_shape(ProjectionProfile weights, std::span<const Tensor> outputs);
} // namespace shifter_native::ops::detail::linear_split
