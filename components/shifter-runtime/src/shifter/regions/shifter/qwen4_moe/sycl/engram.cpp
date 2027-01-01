#include "shifter/kernels/sycl/common/dependency.h"
#include "shifter/regions/shifter/qwen4_moe/sycl/engram.h"

#include "shifter/kernels/sycl/common/bf16.h"
#include "shifter/kernels/sycl/common/ordered_sum.h"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {
using ops::sycl_backend::bf16_bits;
using ops::sycl_backend::bf16_value;

float rounded(float value) {
    return bf16_value(bf16_bits(value));
}

float sigmoid(float value) {
    return 1.0f / (1.0f + sycl::exp(-value));
}

// ---- ESIMD window kernels (prompt chunks) ----------------------------------------------------------------------------
// The generic path above is six kernels with a work-group reduction per row and four 33 MiB intermediates. For windows of
// at least 128 tokens two ESIMD kernels do the same arithmetic (every intermediate rounded to BF16 where the generic path
// rounds it): the first owns one (token, stream) row per hardware thread, normalizes key and residual, takes the gate and
// writes the normalized gated value; the second convolves a block of tokens of 256 channels and updates the residual,
// re-deriving the gated value from the row's gate and the value. Only the normalized gated rows travel through memory.
namespace es = sycl::ext::intel::esimd;
using es::simd;
using BF16 = sycl::ext::oneapi::bfloat16;

constexpr int kEngramWidth = 2048;
constexpr int kEngramSub = 128;                 // channels per vector
constexpr int kEngramTokenBlock = 16;
constexpr int kEngramTaps = 4;

template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, N> widen_bf16(simd<std::uint16_t, N> raw) {
    simd<std::uint32_t, N> wide = raw;
    wide <<= 16;
    return wide.template bit_cast_view<float>().read();
}
template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, N> round_to_bf16(simd<float, N> value) {
    simd<BF16, N> narrow = value;
    return simd<float, N>(narrow);
}
template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<std::uint16_t, N> bf16_bits_of(simd<float, N> value) {
    simd<BF16, N> narrow = value;
    return narrow.template bit_cast_view<std::uint16_t>().read();
}
template<int N>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, 16> fold16_of(simd<float, N> value) {
    if constexpr (N == 16) {
        return value;
    } else {
        simd<float, N / 2> half = value.template select<N / 2, 1>(0) + value.template select<N / 2, 1>(N / 2);
        return fold16_of<N / 2>(half);
    }
}
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float round_scalar(float value) {
    simd<float, 8> v = value;
    simd<BF16, 8> narrow = v;
    return float(simd<float, 8>(narrow)[0]);
}
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float sqrt_exact(float value) {
    simd<float, 8> v = value;
    return es::sqrt_ieee(v)[0];
}
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float divide_exact(float a, float b) {
    simd<float, 8> x = a, y = b;
    return es::div_ieee(x, y)[0];
}
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline float sigmoid_scalar(float value) {
    simd<float, 8> v = -value;
    simd<float, 8> e = es::exp(v) + 1.0f;
    return es::inv(e)[0];
}

sycl::event engram_gate_esimd(sycl::queue& queue, StreamShape shape, const std::uint16_t* key, const std::uint16_t* value,
                              const std::uint16_t* residual, const EngramWeights& weights, float epsilon, float* gates,
                              std::uint16_t* normalized_gate, const sycl::event& dependency) {
    const std::size_t rows = std::size_t(shape.tokens) * shape.streams;
    const int streams = shape.streams;
    const float* key_gain = weights.key_gain;
    const float* query_gain = weights.query_gain;
    const float* convolution_gain = weights.convolution_gain;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{rows}, [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            constexpr int N = kEngramSub;
            constexpr int chunks = kEngramWidth / N;
            const std::size_t row = id[0];
            const std::size_t token = row / streams;
            const std::size_t stream = row - token * streams;
            const std::uint16_t* key_row = key + row * kEngramWidth;
            const std::uint16_t* residual_row = residual + row * kEngramWidth;
            const std::uint16_t* value_row = value + token * kEngramWidth;
            const float* key_gains = key_gain + stream * kEngramWidth;
            const float* query_gains = query_gain + stream * kEngramWidth;
            const float* convolution_gains = convolution_gain + stream * kEngramWidth;
            simd<float, 16> key_energy = 0.0f, query_energy = 0.0f;
            #pragma unroll 2
            for (int c = 0; c < chunks; ++c) {
                const simd<float, N> x = widen_bf16<N>(es::block_load<std::uint16_t, N>(key_row + c * N));
                const simd<float, N> y = widen_bf16<N>(es::block_load<std::uint16_t, N>(residual_row + c * N));
                key_energy += fold16_of<N>(x * x);
                query_energy += fold16_of<N>(y * y);
            }
            const float key_total = es::reduce<float>(key_energy, std::plus<>());
            const float query_total = es::reduce<float>(query_energy, std::plus<>());
            const float key_inverse = divide_exact(1.0f, sqrt_exact(key_total / float(kEngramWidth) + epsilon));
            const float query_inverse = divide_exact(1.0f, sqrt_exact(query_total / float(kEngramWidth) + epsilon));
            simd<float, 16> dot_lanes = 0.0f;
            #pragma unroll 2
            for (int c = 0; c < chunks; ++c) {
                const simd<float, N> x = widen_bf16<N>(es::block_load<std::uint16_t, N>(key_row + c * N));
                const simd<float, N> y = widen_bf16<N>(es::block_load<std::uint16_t, N>(residual_row + c * N));
                const simd<float, N> kg = es::block_load<float, N>(key_gains + c * N);
                const simd<float, N> qg = es::block_load<float, N>(query_gains + c * N);
                const simd<float, N> nk = round_to_bf16<N>(x * key_inverse * (1.0f + kg));
                const simd<float, N> nq = round_to_bf16<N>(y * query_inverse * (1.0f + qg));
                dot_lanes += fold16_of<N>(round_to_bf16<N>(nk * nq));
            }
            const float dot = es::reduce<float>(dot_lanes, std::plus<>());
            const float score = round_scalar(divide_exact(round_scalar(dot), sqrt_exact(float(kEngramWidth))));
            const float absolute = score < 0.0f ? -score : score;
            const float magnitude = round_scalar(sqrt_exact(absolute > 1.0e-6f ? absolute : 1.0e-6f));
            const float signed_magnitude = score == 0.0f ? 0.0f : (score < 0.0f ? -magnitude : magnitude);
            const float gate = round_scalar(sigmoid_scalar(signed_magnitude));
            gates[row] = gate;
            simd<float, 16> gated_energy = 0.0f;
            #pragma unroll 2
            for (int c = 0; c < chunks; ++c) {
                const simd<float, N> v = widen_bf16<N>(es::block_load<std::uint16_t, N>(value_row + c * N));
                const simd<float, N> g = round_to_bf16<N>(v * gate);
                gated_energy += fold16_of<N>(g * g);
            }
            const float gated_total = es::reduce<float>(gated_energy, std::plus<>());
            const float gated_inverse = divide_exact(1.0f, sqrt_exact(gated_total / float(kEngramWidth) + epsilon));
            std::uint16_t* out_row = normalized_gate + row * kEngramWidth;
            #pragma unroll 2
            for (int c = 0; c < chunks; ++c) {
                const simd<float, N> v = widen_bf16<N>(es::block_load<std::uint16_t, N>(value_row + c * N));
                const simd<float, N> cg = es::block_load<float, N>(convolution_gains + c * N);
                const simd<float, N> g = round_to_bf16<N>(v * gate);
                es::block_store<std::uint16_t, N>(out_row + c * N, bf16_bits_of<N>(g * gated_inverse * (1.0f + cg)));
            }
        });
    });
}

sycl::event engram_convolve_esimd(sycl::queue& queue, StreamShape shape, const std::uint16_t* value, const float* gates,
                                  const EngramWeights& weights, const std::uint16_t* normalized_gate, int dilation,
                                  const std::uint16_t* history, std::uint16_t* residual, const sycl::event& dependency) {
    const int tokens = shape.tokens, streams = shape.streams;
    const std::size_t full_width = std::size_t(streams) * kEngramWidth;
    const std::int64_t history_rows = std::int64_t(kEngramTaps - 1) * dilation;
    const int channel_blocks = int(full_width / kEngramSub);
    const int token_blocks = (tokens + kEngramTokenBlock - 1) / kEngramTokenBlock;
    const std::uint16_t* convolution = weights.convolution;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::range<1>{std::size_t(token_blocks) * channel_blocks}, [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            constexpr int N = kEngramSub;
            const int channel_block = int(id[0] % channel_blocks);
            const int token_block = int(id[0] / channel_blocks);
            const std::size_t col = std::size_t(channel_block) * N;
            const std::size_t stream = col / kEngramWidth;
            const std::size_t channel = col - stream * kEngramWidth;
            // [channel][tap] BF16 convolution weights, oldest tap first.
            simd<std::uint16_t, N * kEngramTaps> raw_weights = es::block_load<std::uint16_t, N * kEngramTaps>(convolution + col * kEngramTaps);
            simd<float, N> tap_weight[kEngramTaps];
            #pragma unroll
            for (int tap = 0; tap < kEngramTaps; ++tap) {
                simd<std::uint16_t, N> column = raw_weights.template select<N, kEngramTaps>(tap);
                tap_weight[tap] = widen_bf16<N>(column);
            }
            const int first = token_block * kEngramTokenBlock;
            const int last = std::min(first + kEngramTokenBlock, tokens);
            for (int token = first; token < last; ++token) {
                simd<float, N> sum = 0.0f;
                #pragma unroll
                for (int tap = 0; tap < kEngramTaps; ++tap) {
                    const std::int64_t time = std::int64_t(token) - std::int64_t(kEngramTaps - 1 - tap) * dilation;
                    const std::uint16_t* source = time >= 0 ? normalized_gate + std::size_t(time) * full_width + col
                                                            : history + std::size_t(history_rows + time) * full_width + col;
                    const simd<float, N> x = widen_bf16<N>(es::block_load<std::uint16_t, N>(source));
                    sum = sum + tap_weight[tap] * x;   // BF16 x BF16 is exact in FP32, so this is a fused multiply-add
                }
                const simd<float, N> activation = round_to_bf16<N>(sum);
                simd<float, N> e = es::exp(-activation) + 1.0f;
                const simd<float, N> update = round_to_bf16<N>(activation * es::inv(e));
                const float gate = gates[std::size_t(token) * streams + stream];
                const simd<float, N> v = widen_bf16<N>(es::block_load<std::uint16_t, N>(value + std::size_t(token) * kEngramWidth + channel));
                const simd<float, N> gated = round_to_bf16<N>(v * gate);
                std::uint16_t* destination = residual + std::size_t(token) * full_width + col;
                const simd<float, N> current = widen_bf16<N>(es::block_load<std::uint16_t, N>(destination));
                es::block_store<std::uint16_t, N>(destination, bf16_bits_of<N>(current + round_to_bf16<N>(gated + update)));
            }
        });
    });
}

}  // namespace

bool engram_esimd_supported(const sycl::queue& queue, StreamShape shape, int taps, bool history_prefixes) {
    static const bool disabled = std::getenv("SHIFTER_B70_NO_ENGRAM_ESIMD") != nullptr;
    if (disabled || history_prefixes || taps != kEngramTaps || shape.tokens < 128 || shape.width != kEngramWidth ||
        shape.streams <= 0)
        return false;
    const auto device = queue.get_device();
    return device.is_gpu() && device.get_info<sycl::info::device::vendor_id>() == 0x8086;
}

sycl::event apply_engram(
    sycl::queue& queue, StreamShape shape, const std::uint16_t* key, const std::uint16_t* value,
    EngramWeights weights, EngramWorkspace work, int taps, int dilation, float epsilon,
    std::uint16_t* history, std::uint16_t* residual, const sycl::event& dependency,
    std::uint16_t* history_prefixes) {
    const bool esimd = engram_esimd_supported(queue, shape, taps, history_prefixes != nullptr) && dilation >= 1 &&
                       work.normalized_key && work.normalized_gate;
    if (!key || !value || !weights.key_gain || !weights.query_gain || !weights.convolution_gain ||
        !weights.convolution || !residual || (taps > 1 && !history) || taps < 1 || dilation < 1 ||
        (!esimd && (!work.normalized_key || !work.normalized_query || !work.gate || !work.normalized_gate)))
        throw std::invalid_argument("Invalid Qwen4 Engram operands");
    if (esimd) {
        // `normalized_key` holds the per-row gates (floats) and `normalized_gate` the normalized gated rows; the query and gate
        // workspaces are not needed.
        float* gates = reinterpret_cast<float*>(work.normalized_key);
        const auto gated = engram_gate_esimd(queue, shape, key, value, residual, weights, epsilon, gates, work.normalized_gate,
                                             dependency);
        const auto convolved = engram_convolve_esimd(queue, shape, value, gates, weights, work.normalized_gate, dilation, history,
                                                     residual, gated);
        const auto full_width = std::size_t(shape.streams) * shape.width;
        const auto history_rows = std::int64_t(taps - 1) * dilation;
        const auto tokens = shape.tokens;
        std::uint16_t* normalized_gate_rows = work.normalized_gate;
        auto rewritten = queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, convolved);
            h.parallel_for(sycl::range<1>{full_width}, [=](sycl::id<1> index) {
                const auto col = index[0];
                for (std::int64_t row = 0; row < history_rows; ++row) {
                    const auto time = row + tokens - history_rows;
                    // Forward writes are safe on overlap since the old source is ahead.
                    history[std::size_t(row) * full_width + col] = time >= 0
                        ? normalized_gate_rows[std::size_t(time) * full_width + col]
                        : history[std::size_t(history_rows + time) * full_width + col];
                }
            });
        });
        static const bool times = std::getenv("SHIFTER_B70_ENGRAM_KERNEL_TIMES") != nullptr;
        if (times) {
            try {
                rewritten.wait();
                const auto span = [](const sycl::event& e) {
                    return 1e-3 * double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                         e.get_profiling_info<sycl::info::event_profiling::command_start>());
                };
                std::fprintf(stderr, "engram kernels: gate %.1f us, convolve %.1f us, history %.1f us\n", span(gated), span(convolved), span(rewritten));
            } catch (const sycl::exception&) {}
        }
        return rewritten;
    }
    const auto key_ready = normalize_streams(queue, shape, key, weights.key_gain, epsilon,
                                              work.normalized_key, dependency);
    const auto query_ready = normalize_streams(queue, shape, residual, weights.query_gain, epsilon,
                                                work.normalized_query, dependency);
    constexpr int lanes = 256;
    const auto full_width = std::size_t(shape.streams) * shape.width;
    const auto rows = std::size_t(shape.tokens) * shape.streams;
    const auto gated = queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, std::vector<sycl::event>{key_ready, query_ready});
        sycl::local_accessor<float> partials(sycl::range<1>{lanes}, h);
        h.parallel_for(sycl::nd_range<1>{{rows * lanes}, {lanes}}, [=](sycl::nd_item<1> item) {
            const auto row = item.get_group_linear_id();
            const auto base = row * shape.width;
            const auto token = row / shape.streams;
            const auto lane = item.get_local_linear_id();
            float dot = 0.0f;
            for (auto col = lane; col < std::size_t(shape.width); col += lanes)
                dot += rounded(bf16_value(work.normalized_key[base + col]) *
                               bf16_value(work.normalized_query[base + col]));
            dot = ops::sycl_backend::ordered_sum<lanes>(item, partials, dot);
            const float score = rounded(rounded(dot) / sycl::sqrt(float(shape.width)));
            const float magnitude = rounded(sycl::sqrt(sycl::fmax(sycl::fabs(score), 1.0e-6f)));
            const float gate = rounded(sigmoid(score == 0.0f ? 0.0f : sycl::copysign(magnitude, score)));
            for (auto col = lane; col < std::size_t(shape.width); col += lanes)
                work.gate[base + col] = bf16_bits(gate * bf16_value(value[token * shape.width + col]));
        });
    });
    const auto normalized = normalize_streams(queue, shape, work.gate, weights.convolution_gain,
                                               epsilon, work.normalized_gate, gated);
    const auto history_rows = std::int64_t(taps - 1) * dilation;
    const auto tokens = shape.tokens;
    // Convolution, activation and residual update of the tokens [first, last) of a channel: reads the history and the normalized
    // gate rows only.
    const auto convolve = [=](std::size_t col, int first, int last) {
        for (int token = first; token < last; ++token) {
            const auto dst = token * full_width + col;
            float sum = 0.0f;
            for (int tap = 0; tap < taps; ++tap) {
                const auto time = std::int64_t(token) - std::int64_t(taps - 1 - tap) * dilation;
                const auto x = time >= 0 ? work.normalized_gate[std::size_t(time) * full_width + col]
                                         : history[std::size_t(history_rows + time) * full_width + col];
                sum = sycl::fma(bf16_value(weights.convolution[col * taps + tap]), bf16_value(x), sum);
            }
            const float activation = rounded(sum);
            const float update = rounded(activation * sigmoid(activation));
            residual[dst] = bf16_bits(bf16_value(residual[dst]) + rounded(bf16_value(work.gate[dst]) + update));
        }
    };
    // Per-token history snapshots (verification windows) and the new history of a channel.
    const auto rewrite_history = [=](std::size_t col) {
        if (history_prefixes) {
            for (int token = 0; token < tokens; ++token)
                for (std::int64_t row = 0; row < history_rows; ++row) {
                    const auto time = std::int64_t(token) + 1 + row - history_rows;
                    history_prefixes[(std::size_t(token) * history_rows + row) * full_width + col] = time >= 0
                        ? work.normalized_gate[std::size_t(time) * full_width + col]
                        : history[std::size_t(history_rows + time) * full_width + col];
                }
        }
        for (std::int64_t row = 0; row < history_rows; ++row) {
            const auto time = row + tokens - history_rows;
            // Forward writes are safe on overlap since the old source is ahead.
            history[std::size_t(row) * full_width + col] = time >= 0
                ? work.normalized_gate[std::size_t(time) * full_width + col]
                : history[std::size_t(history_rows + time) * full_width + col];
        }
    };
    constexpr int block = 8;
    if (tokens <= block)   // a window: one work-item per channel does everything
        return queue.submit([&](sycl::handler& h) {
            shifter_native::ops::sycl_backend::depends(h, normalized);
            h.parallel_for(sycl::range<1>{full_width}, [=](sycl::id<1> index) {
                convolve(index[0], 0, tokens);
                rewrite_history(index[0]);
            });
        });
    // A prompt chunk: blocks of tokens run in parallel (a work-item per channel that walked every token took milliseconds),
    // and the history is rewritten by a second kernel once nothing reads it any more.
    const auto convolved = queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, normalized);
        h.parallel_for(sycl::range<2>{std::size_t((tokens + block - 1) / block), full_width}, [=](sycl::id<2> index) {
            const int first = int(index[0]) * block;
            convolve(index[1], first, std::min(first + block, tokens));
        });
    });
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, convolved);
        h.parallel_for(sycl::range<1>{full_width}, [=](sycl::id<1> index) { rewrite_history(index[0]); });
    });
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
