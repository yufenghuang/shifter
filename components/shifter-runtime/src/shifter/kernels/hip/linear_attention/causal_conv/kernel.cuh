#include "hip/hip_runtime.h"
#pragma once

#include "shifter/kernels/hip/linear_attention/kernels/causal_conv.cuh"
#include "shifter/recipes/types/hip/native/core/pdl.cuh"

namespace shifter_native::ops::detail {
inline constexpr int kCausalConvChannelTile = 32;

template <class Output>
__global__ void causal_conv1d_prefill_kernel(const __hip_bfloat16* x, const __hip_bfloat16* weight,
                                             const __hip_bfloat16* conv_state, Output out,
                                             std::int32_t C, std::int32_t T) {
    const std::int64_t C64      = static_cast<std::int64_t>(C);
    const std::int64_t c_blocks = common::div_up(C64, static_cast<std::int64_t>(blockDim.x));
    const std::int64_t block    = static_cast<std::int64_t>(blockIdx.x);
    const std::int32_t t        = static_cast<std::int32_t>(block / c_blocks);
    const std::int64_t c_base   = (block - static_cast<std::int64_t>(t) * c_blocks) * blockDim.x;
    const std::int64_t c64      = c_base + threadIdx.x;
    if (t >= T || c64 >= C64) { return; }

    const std::int32_t c      = static_cast<std::int32_t>(c64);
    const std::int64_t in_idx = static_cast<std::int64_t>(t) * C64 + c64;
    const __hip_bfloat16 x0    = (t >= 3) ? x[static_cast<std::int64_t>(t - 3) * C64 + c64]
                                         : conv_state[static_cast<std::int64_t>(t) * C64 + c64];
    const __hip_bfloat16 x1    = (t >= 2) ? x[static_cast<std::int64_t>(t - 2) * C64 + c64]
                                         : conv_state[static_cast<std::int64_t>(t + 1) * C64 + c64];
    const __hip_bfloat16 x2    = (t >= 1) ? x[static_cast<std::int64_t>(t - 1) * C64 + c64]
                                         : conv_state[static_cast<std::int64_t>(t + 2) * C64 + c64];
    const __hip_bfloat16 x3    = x[in_idx];

    const __hip_bfloat16 result = causal_conv4_silu(
        __bfloat162float(weight[c]), __bfloat162float(weight[C64 + c]),
        __bfloat162float(weight[2 * C64 + c]), __bfloat162float(weight[3 * C64 + c]),
        __bfloat162float(x0), __bfloat162float(x1), __bfloat162float(x2), __bfloat162float(x3));
    *out.column(c64).at(t) = result;
}

template <int TokensPerThread, class Output>
__global__ void causal_conv1d_prefill_pairs_kernel(const __hip_bfloat16* x,
                                                   const __hip_bfloat16* weight,
                                                   const __hip_bfloat16* conv_state, Output out,
                                                   std::int32_t C, std::int32_t T,
                                                   __hip_bfloat162* state_out = nullptr) {
    const std::int64_t C2 = C / 2;
    const unsigned channel_blocks = (static_cast<unsigned>(C2) + blockDim.x - 1) / blockDim.x;
    const int first = static_cast<int>(blockIdx.x / channel_blocks) * TokensPerThread;
    const std::int64_t p = (blockIdx.x % channel_blocks) * blockDim.x + threadIdx.x;
    if (p >= C2) { return; }

    const auto* input = reinterpret_cast<const __hip_bfloat162*>(x);
    const auto* weights = reinterpret_cast<const __hip_bfloat162*>(weight) + p;
    const auto* state = reinterpret_cast<const __hip_bfloat162*>(conv_state);
    auto history = [&](int offset) {
        const int row = first + offset;
        return row < 0 ? state[(row + 3LL) * C2 + p] : input[static_cast<std::int64_t>(row) * C2 + p];
    };
    auto x0 = history(-3);
    auto x1 = history(-2);
    auto x2 = history(-1);
    const auto w0 = weights[0], w1 = weights[C2], w2 = weights[2 * C2], w3 = weights[3 * C2];
    const auto column = out.column(p);
    // Publishing the trailing window here removes a separate launch. Only the first token group reads the incoming
    // window and every channel pair has exactly one such thread, which holds the old rows in registers, so the
    // in-place form (state_out aliasing conv_state) has no cross-thread hazard.
    if (state_out != nullptr && first == 0) {
        const __hip_bfloat162 old[3] = {x0, x1, x2};
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const std::int64_t seq_pos = static_cast<std::int64_t>(T) + s;
            state_out[s * C2 + p] = seq_pos < 3 ? old[seq_pos] : input[(seq_pos - 3) * C2 + p];
        }
    }
#pragma unroll
    for (int i = 0; i < TokensPerThread; ++i) {
        if (i >= T - first) { break; }
        const int t = first + i;
        const auto x3 = input[static_cast<std::int64_t>(t) * C2 + p];
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        causal_conv1d_acc_pair(w0, x0, acc0, acc1);
        causal_conv1d_acc_pair(w1, x1, acc0, acc1);
        causal_conv1d_acc_pair(w2, x2, acc0, acc1);
        causal_conv1d_acc_pair(w3, x3, acc0, acc1);
        *column.at(t) = __floats2bfloat162_rn(common::silu(acc0), common::silu(acc1));
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
}

// A wave covers one 128-channel head. Retain the convolution's BF16 rounding before
// the Q/K reduction so the result matches the separate kernels.
template<int TokensPerGroup>
__global__ void causal_conv1d_prefill_normalized_qk(const __hip_bfloat162* input, const __hip_bfloat162* weights,
    __hip_bfloat162* state, __hip_bfloat162* query, __hip_bfloat162* key, __hip_bfloat162* value, int tokens, float epsilon) {
    constexpr int q_pairs = 1024, k_pairs = 1024, v_pairs = 2048;
    constexpr int pairs = q_pairs + k_pairs + v_pairs;
    const int lane = threadIdx.x % 32;
    const int head = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int channel = head * 64 + lane * 2;
    const int first = blockIdx.y * TokensPerGroup;
    __hip_bfloat162 old0[2], old1[2], old2[2], w0[2], w1[2], w2[2], w3[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto history = [&](int offset) {
            const int row = first + offset;
            return row < 0 ? state[(row + 3) * pairs + channel + j]
                           : input[std::int64_t(row) * pairs + channel + j];
        };
        old0[j] = history(-3);
        old1[j] = history(-2);
        old2[j] = history(-1);
        w0[j] = weights[channel + j];
        w1[j] = weights[pairs + channel + j];
        w2[j] = weights[2 * pairs + channel + j];
        w3[j] = weights[3 * pairs + channel + j];
        if (first == 0) {
            const __hip_bfloat162 old[3] = {old0[j], old1[j], old2[j]};
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int row = tokens + s;
                state[s * pairs + channel + j] = row < 3 ? old[row]
                    : input[std::int64_t(row - 3) * pairs + channel + j];
            }
        }
    }
    auto* output = channel < q_pairs ? query : channel < q_pairs + k_pairs ? key : value;
    const int output_column = channel < q_pairs ? channel : channel < q_pairs + k_pairs
        ? channel - q_pairs : channel - q_pairs - k_pairs;
    const int width = channel < q_pairs ? q_pairs : channel < q_pairs + k_pairs ? k_pairs : v_pairs;
#pragma unroll
    for (int i = 0; i < TokensPerGroup; ++i) {
        const int token = first + i;
        if (token >= tokens) break;
        __hip_bfloat162 result[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const auto next = input[std::int64_t(token) * pairs + channel + j];
            float lo = 0.0f, hi = 0.0f;
            causal_conv1d_acc_pair(w0[j], old0[j], lo, hi);
            causal_conv1d_acc_pair(w1[j], old1[j], lo, hi);
            causal_conv1d_acc_pair(w2[j], old2[j], lo, hi);
            causal_conv1d_acc_pair(w3[j], next, lo, hi);
            result[j] = __floats2bfloat162_rn(common::silu(lo), common::silu(hi));
            old0[j] = old1[j];
            old1[j] = old2[j];
            old2[j] = next;
        }
        if (channel < q_pairs + k_pairs) {
            const float2 x = __bfloat1622float2(result[0]), y = __bfloat1622float2(result[1]);
            float sum = fmaf(x.x, x.x, 0.f);
            sum = fmaf(x.y, x.y, sum);
            sum = fmaf(y.x, y.x, sum);
            sum = fmaf(y.y, y.y, sum);
#pragma unroll
            for (int stride = 16; stride; stride >>= 1) sum += __shfl_down(sum, stride, 32);
            const float scale = rsqrtf(__shfl(sum, 0, 32) + epsilon);
            result[0] = __floats2bfloat162_rn(x.x * scale, x.y * scale);
            result[1] = __floats2bfloat162_rn(y.x * scale, y.y * scale);
        }
        auto* row = output + std::int64_t(token) * width + output_column;
        row[0] = result[0];
        row[1] = result[1];
    }
}

// Writes the trailing width-3 conv window after consuming the T input columns.
// The initial window is read from `conv_state_in` and the new window is written
// to `conv_state_out`; passing the same pointer for both is the in-place form.
// Separating them lets prefix-append prefill read the committed state from a
// selected GDN snapshot slot while always publishing the running state to slot 0.
// The initial values are loaded into registers before any store, so overlapping
// in/out (in == out) has no read/write hazard.
__global__ void causal_conv1d_prefill_state_kernel(const __hip_bfloat16* x,
                                                   const __hip_bfloat16* conv_state_in,
                                                   __hip_bfloat16* conv_state_out, std::int32_t C,
                                                   std::int32_t T) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t C64    = static_cast<std::int64_t>(C);

    for (std::int64_t c64 = start; c64 < C64; c64 += stride) {
        const std::int32_t c     = static_cast<std::int32_t>(c64);
        const __hip_bfloat16 old0 = conv_state_in[c];
        const __hip_bfloat16 old1 = conv_state_in[C64 + c];
        const __hip_bfloat16 old2 = conv_state_in[2 * C64 + c];

        for (std::int32_t s = 0; s < 3; ++s) {
            const std::int32_t seq_pos = T + s;
            __hip_bfloat16 v;
            if (seq_pos == 0) {
                v = old0;
            } else if (seq_pos == 1) {
                v = old1;
            } else if (seq_pos == 2) {
                v = old2;
            } else {
                v = x[static_cast<std::int64_t>(seq_pos - 3) * C64 + c];
            }
            conv_state_out[static_cast<std::int64_t>(s) * C64 + c] = v;
        }
    }
}

// Small-T ordinary form parallelized across both channels and tokens. Each CTA owns one channel
// tile for the full sequence. Loading history into shared memory before any state publication makes
// the exact-alias state form safe without a second kernel.
template <class Output>
__device__ __forceinline__ void causal_conv1d_smallt_body(const __hip_bfloat16* x, const __hip_bfloat16* weight,
                                            const __hip_bfloat16* conv_state_in,
                                            __hip_bfloat16* conv_state_out, Output out,
                                            std::int32_t C, std::int32_t T, bool save_prefixes,
                                            const shifter_native::pdl::ChainToken& chain) {
    __shared__ __hip_bfloat16 history[3][kCausalConvChannelTile];
    __shared__ __hip_bfloat16 weights[4][kCausalConvChannelTile];

    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t ty   = static_cast<std::int32_t>(threadIdx.y);
    const std::int64_t c64  = static_cast<std::int64_t>(blockIdx.x) * kCausalConvChannelTile + lane;
    const std::int64_t C64  = static_cast<std::int64_t>(C);
    const bool valid        = c64 < C64;

    if (ty == 0) {
        for (std::int32_t s = 0; s < 3; ++s) {
            history[s][lane] = valid ? conv_state_in[static_cast<std::int64_t>(s) * C64 + c64]
                                     : __float2bfloat16(0.0f);
        }
        for (std::int32_t r = 0; r < 4; ++r) {
            weights[r][lane] =
                valid ? weight[static_cast<std::int64_t>(r) * C64 + c64] : __float2bfloat16(0.0f);
        }
    }
    // The state and the weights are read; the projection's output is not yet (a link of a chain).
    shifter_native::pdl::chain_wait(chain);
    __syncthreads();
    if (!valid) { return; }

    // A block has at most four token rows (a 32 x 8 block ran three times slower than 32 x 7 on gfx1201); a thread
    // covers every blockDim.y-th token.
    for (std::int32_t t = ty; t < T; t += static_cast<std::int32_t>(blockDim.y)) {
        const std::int32_t p0 = t - 3;
        const std::int32_t p1 = t - 2;
        const std::int32_t p2 = t - 1;
        const __hip_bfloat16 x0 =
            p0 < 0 ? history[p0 + 3][lane] : x[static_cast<std::int64_t>(p0) * C64 + c64];
        const __hip_bfloat16 x1 =
            p1 < 0 ? history[p1 + 3][lane] : x[static_cast<std::int64_t>(p1) * C64 + c64];
        const __hip_bfloat16 x2 =
            p2 < 0 ? history[p2 + 3][lane] : x[static_cast<std::int64_t>(p2) * C64 + c64];
        const std::int64_t x_idx = static_cast<std::int64_t>(t) * C64 + c64;
        const __hip_bfloat16 x3   = x[x_idx];

        const __hip_bfloat16 result = causal_conv4_silu(
            __bfloat162float(weights[0][lane]), __bfloat162float(weights[1][lane]),
            __bfloat162float(weights[2][lane]), __bfloat162float(weights[3][lane]),
            __bfloat162float(x0), __bfloat162float(x1), __bfloat162float(x2), __bfloat162float(x3));
        *out.column(c64).at(t) = result;

        if (save_prefixes) {
            auto* state = conv_state_out + std::int64_t(t) * 3 * C64 + c64;
            state[0] = x1;
            state[C64] = x2;
            state[2 * C64] = x3;
        }
    }
    if (!save_prefixes && ty == 0) {
        for (std::int32_t s = 0; s < 3; ++s) {
            const std::int32_t pos = T - 3 + s;
            conv_state_out[static_cast<std::int64_t>(s) * C64 + c64] =
                pos < 0 ? history[pos + 3][lane] : x[static_cast<std::int64_t>(pos) * C64 + c64];
        }
    }
}

// A link of a chain: the body, then the completion count of the CTA.
template <class Output>
__global__ void causal_conv1d_smallt_kernel(const __hip_bfloat16* x, const __hip_bfloat16* weight,
                                            const __hip_bfloat16* conv_state_in,
                                            __hip_bfloat16* conv_state_out, Output out,
                                            std::int32_t C, std::int32_t T, bool save_prefixes,
                                            shifter_native::pdl::ChainToken chain) {
    causal_conv1d_smallt_body(x, weight, conv_state_in, conv_state_out, out, C, T, save_prefixes, chain);
    shifter_native::pdl::chain_signal(chain);
}

__global__ void causal_conv1d_decode_kernel(const __hip_bfloat16* x, const __hip_bfloat16* weight,
                                            __hip_bfloat16* conv_state, __hip_bfloat16* out,
                                            std::int32_t C) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t C64    = static_cast<std::int64_t>(C);

    for (std::int64_t c64 = start; c64 < C64; c64 += stride) {
        const std::int32_t c   = static_cast<std::int32_t>(c64);
        const __hip_bfloat16 s0 = conv_state[c];
        const __hip_bfloat16 s1 = conv_state[C64 + c];
        const __hip_bfloat16 s2 = conv_state[2 * C64 + c];
        const __hip_bfloat16 x0 = x[c];

        const __hip_bfloat16 result = causal_conv4_silu(
            __bfloat162float(weight[c]), __bfloat162float(weight[C64 + c]),
            __bfloat162float(weight[2 * C64 + c]), __bfloat162float(weight[3 * C64 + c]),
            __bfloat162float(s0), __bfloat162float(s1), __bfloat162float(s2), __bfloat162float(x0));

        out[c]                  = result;
        conv_state[c]           = s1;
        conv_state[C64 + c]     = s2;
        conv_state[2 * C64 + c] = x0;
    }
}

__global__ void causal_conv1d_decode_distinct_kernel(
    const __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ conv_state_in, __hip_bfloat16* __restrict__ conv_state_out,
    __hip_bfloat16* __restrict__ out, std::int32_t C) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t C64    = static_cast<std::int64_t>(C);

    for (std::int64_t c64 = start; c64 < C64; c64 += stride) {
        const std::int32_t c   = static_cast<std::int32_t>(c64);
        const __hip_bfloat16 s0 = conv_state_in[c];
        const __hip_bfloat16 s1 = conv_state_in[C64 + c];
        const __hip_bfloat16 s2 = conv_state_in[2 * C64 + c];
        const __hip_bfloat16 x0 = x[c];

        const __hip_bfloat16 result = causal_conv4_silu(
            __bfloat162float(weight[c]), __bfloat162float(weight[C64 + c]),
            __bfloat162float(weight[2 * C64 + c]), __bfloat162float(weight[3 * C64 + c]),
            __bfloat162float(s0), __bfloat162float(s1), __bfloat162float(s2), __bfloat162float(x0));

        out[c]                      = result;
        conv_state_out[c]           = s1;
        conv_state_out[C64 + c]     = s2;
        conv_state_out[2 * C64 + c] = x0;
    }
}

__global__ void causal_conv1d_snapshot_decode_kernel(
    const __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* source, __hip_bfloat16* snapshots,
    const std::int64_t* __restrict__ source_offsets,
    const std::int32_t* __restrict__ snapshot_base_slot, __hip_bfloat16* __restrict__ out,
    std::int32_t C, std::int64_t slot_stride) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t C64    = static_cast<std::int64_t>(C);
    const __hip_bfloat16* init = source + *source_offsets / 2;

    for (std::int64_t c64 = start; c64 < C64; c64 += stride) {
        const std::int32_t c   = static_cast<std::int32_t>(c64);
        const __hip_bfloat16 s0 = init[c];
        const __hip_bfloat16 s1 = init[C64 + c];
        const __hip_bfloat16 s2 = init[2 * C64 + c];
        const __hip_bfloat16 x0 = x[c];

        const __hip_bfloat16 result = causal_conv4_silu(
            __bfloat162float(weight[c]), __bfloat162float(weight[C64 + c]),
            __bfloat162float(weight[2 * C64 + c]), __bfloat162float(weight[3 * C64 + c]),
            __bfloat162float(s0), __bfloat162float(s1), __bfloat162float(s2), __bfloat162float(x0));

        out[c] = result;
        __hip_bfloat16* snapshot =
            snapshots + static_cast<std::int64_t>(*snapshot_base_slot) * slot_stride;
        snapshot[c]           = s1;
        snapshot[C64 + c]     = s2;
        snapshot[2 * C64 + c] = x0;
    }
}

__global__ void
causal_conv1d_sequence_snapshot_kernel(const __hip_bfloat16* x, const __hip_bfloat16* weight,
                                       const __hip_bfloat16* source, __hip_bfloat16* snapshots,
                                       const std::int64_t* source_offsets,
                                       const std::int32_t* snapshot_base_slot, __hip_bfloat16* out,
                                       std::int32_t C, std::int32_t T, std::int64_t slot_stride) {
    const std::int64_t c64 = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t C64 = static_cast<std::int64_t>(C);
    if (c64 >= C64) { return; }

    const __hip_bfloat16* init = source + *source_offsets / 2;
    __hip_bfloat16 s0          = init[c64];
    __hip_bfloat16 s1          = init[C64 + c64];
    __hip_bfloat16 s2          = init[2 * C64 + c64];
    const float w0            = __bfloat162float(weight[c64]);
    const float w1            = __bfloat162float(weight[C64 + c64]);
    const float w2            = __bfloat162float(weight[2 * C64 + c64]);
    const float w3            = __bfloat162float(weight[3 * C64 + c64]);

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int64_t out_idx = static_cast<std::int64_t>(t) * C64 + c64;
        const __hip_bfloat16 x0     = x[out_idx];

        const __hip_bfloat16 result =
            causal_conv4_silu(w0, w1, w2, w3, __bfloat162float(s0), __bfloat162float(s1),
                              __bfloat162float(s2), __bfloat162float(x0));

        out[out_idx] = result;
        s0           = s1;
        s1           = s2;
        s2           = x0;

        __hip_bfloat16* snapshot =
            snapshots + static_cast<std::int64_t>(*snapshot_base_slot + t) * slot_stride;
        snapshot[c64]           = s0;
        snapshot[C64 + c64]     = s1;
        snapshot[2 * C64 + c64] = s2;
    }
}

// Batched serial-column form. One block row owns one request and one thread owns a channel, so
// request-local state is loaded before that row publishes any snapshot. It is used for W=1 and
// for masked B=1 widths outside the parallel small-W domain.
template <bool Masked>
__global__ void causal_conv1d_batched_sequence_snapshot_kernel(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, const __hip_bfloat16* source,
    __hip_bfloat16* snapshots, const std::int32_t* valid_columns, const std::int64_t* source_offsets,
    const std::int32_t* snapshot_base_slots, __hip_bfloat16* out, std::int32_t C, std::int32_t width,
    std::int64_t slot_stride) {
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t c64   = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t C64   = static_cast<std::int64_t>(C);
    if (c64 >= C64) { return; }

    const std::int32_t valid    = Masked ? valid_columns[batch] : width;
    const __hip_bfloat16* init   = source + source_offsets[batch] / 2;
    __hip_bfloat16 s0            = init[c64];
    __hip_bfloat16 s1            = init[C64 + c64];
    __hip_bfloat16 s2            = init[2 * C64 + c64];
    const float w0              = __bfloat162float(weight[c64]);
    const float w1              = __bfloat162float(weight[C64 + c64]);
    const float w2              = __bfloat162float(weight[2 * C64 + c64]);
    const float w3              = __bfloat162float(weight[3 * C64 + c64]);
    const std::int64_t row_base = static_cast<std::int64_t>(batch) * width * C64;

    for (std::int32_t column = 0; column < width; ++column) {
        const std::int64_t out_idx = row_base + static_cast<std::int64_t>(column) * C64 + c64;
        if (column >= valid) {
            out[out_idx] = __float2bfloat16(0.0f);
            continue;
        }

        const __hip_bfloat16 x0 = x[out_idx];
        const __hip_bfloat16 result =
            causal_conv4_silu(w0, w1, w2, w3, __bfloat162float(s0), __bfloat162float(s1),
                              __bfloat162float(s2), __bfloat162float(x0));
        out[out_idx] = result;
        s0           = s1;
        s1           = s2;
        s2           = x0;

        __hip_bfloat16* snapshot =
            snapshots +
            static_cast<std::int64_t>(snapshot_base_slots[batch] + column) * slot_stride;
        snapshot[c64]           = s0;
        snapshot[C64 + c64]     = s1;
        snapshot[2 * C64 + c64] = s2;
    }
}

// A CTA caches the source field before publishing any snapshot for its channel tile.
__global__ void
causal_conv1d_snapshot_smallt_kernel(const __hip_bfloat16* x, const __hip_bfloat16* weight,
                                     const __hip_bfloat16* source, __hip_bfloat16* snapshots,
                                     const std::int64_t* source_offsets,
                                     const std::int32_t* snapshot_base_slot, __hip_bfloat16* out,
                                     std::int32_t C, std::int32_t T, std::int64_t slot_stride) {
    __shared__ __hip_bfloat16 history[3][kCausalConvChannelTile];
    __shared__ __hip_bfloat16 weights[4][kCausalConvChannelTile];

    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t t    = static_cast<std::int32_t>(threadIdx.y);
    const std::int64_t c64  = static_cast<std::int64_t>(blockIdx.x) * kCausalConvChannelTile + lane;
    const std::int64_t C64  = static_cast<std::int64_t>(C);
    const bool valid        = c64 < C64;

    if (t == 0) {
        const __hip_bfloat16* init = source + *source_offsets / 2;
        for (std::int32_t s = 0; s < 3; ++s) {
            history[s][lane] =
                valid ? init[static_cast<std::int64_t>(s) * C64 + c64] : __float2bfloat16(0.0f);
        }
        for (std::int32_t r = 0; r < 4; ++r) {
            weights[r][lane] =
                valid ? weight[static_cast<std::int64_t>(r) * C64 + c64] : __float2bfloat16(0.0f);
        }
    }
    __syncthreads();
    if (!valid) { return; }

    const std::int32_t p0 = t - 3;
    const std::int32_t p1 = t - 2;
    const std::int32_t p2 = t - 1;
    const __hip_bfloat16 x0 =
        p0 < 0 ? history[p0 + 3][lane] : x[static_cast<std::int64_t>(p0) * C64 + c64];
    const __hip_bfloat16 x1 =
        p1 < 0 ? history[p1 + 3][lane] : x[static_cast<std::int64_t>(p1) * C64 + c64];
    const __hip_bfloat16 x2 =
        p2 < 0 ? history[p2 + 3][lane] : x[static_cast<std::int64_t>(p2) * C64 + c64];
    const std::int64_t out_idx = static_cast<std::int64_t>(t) * C64 + c64;
    const __hip_bfloat16 x3     = x[out_idx];

    const __hip_bfloat16 result = causal_conv4_silu(
        __bfloat162float(weights[0][lane]), __bfloat162float(weights[1][lane]),
        __bfloat162float(weights[2][lane]), __bfloat162float(weights[3][lane]),
        __bfloat162float(x0), __bfloat162float(x1), __bfloat162float(x2), __bfloat162float(x3));
    out[out_idx] = result;

    __hip_bfloat16* snapshot =
        snapshots + static_cast<std::int64_t>(*snapshot_base_slot + t) * slot_stride;
    for (std::int32_t s = 0; s < 3; ++s) {
        const std::int32_t pos = t - 2 + s;
        snapshot[static_cast<std::int64_t>(s) * C64 + c64] =
            pos < 0 ? history[pos + 3][lane] : x[static_cast<std::int64_t>(pos) * C64 + c64];
    }
}

template <bool Masked>
__global__ void causal_conv1d_batched_snapshot_smallt_kernel(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, const __hip_bfloat16* source,
    __hip_bfloat16* snapshots, const std::int32_t* valid_columns, const std::int64_t* source_offsets,
    const std::int32_t* snapshot_base_slots, __hip_bfloat16* out, std::int32_t C, std::int32_t width,
    std::int64_t slot_stride) {
    __shared__ __hip_bfloat16 history[3][kCausalConvChannelTile];
    __shared__ __hip_bfloat16 weights[4][kCausalConvChannelTile];

    const std::int32_t batch  = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t lane   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t column = static_cast<std::int32_t>(threadIdx.y);
    const std::int64_t c64 = static_cast<std::int64_t>(blockIdx.x) * kCausalConvChannelTile + lane;
    const std::int64_t C64 = static_cast<std::int64_t>(C);
    const bool channel_valid = c64 < C64;

    if (column == 0) {
        const __hip_bfloat16* init = source + source_offsets[batch] / 2;
        for (std::int32_t s = 0; s < 3; ++s) {
            history[s][lane] = channel_valid ? init[static_cast<std::int64_t>(s) * C64 + c64]
                                             : __float2bfloat16(0.0f);
        }
        for (std::int32_t r = 0; r < 4; ++r) {
            weights[r][lane] = channel_valid ? weight[static_cast<std::int64_t>(r) * C64 + c64]
                                             : __float2bfloat16(0.0f);
        }
    }
    __syncthreads();
    if (!channel_valid) { return; }

    const std::int32_t valid    = Masked ? valid_columns[batch] : width;
    const std::int64_t row_base = static_cast<std::int64_t>(batch) * width * C64;
    const std::int64_t out_idx  = row_base + static_cast<std::int64_t>(column) * C64 + c64;
    if (column >= valid) {
        out[out_idx] = __float2bfloat16(0.0f);
        return;
    }

    const std::int32_t p0 = column - 3;
    const std::int32_t p1 = column - 2;
    const std::int32_t p2 = column - 1;
    const __hip_bfloat16 x0 =
        p0 < 0 ? history[p0 + 3][lane] : x[row_base + static_cast<std::int64_t>(p0) * C64 + c64];
    const __hip_bfloat16 x1 =
        p1 < 0 ? history[p1 + 3][lane] : x[row_base + static_cast<std::int64_t>(p1) * C64 + c64];
    const __hip_bfloat16 x2 =
        p2 < 0 ? history[p2 + 3][lane] : x[row_base + static_cast<std::int64_t>(p2) * C64 + c64];
    const __hip_bfloat16 x3 = x[out_idx];

    const __hip_bfloat16 result = causal_conv4_silu(
        __bfloat162float(weights[0][lane]), __bfloat162float(weights[1][lane]),
        __bfloat162float(weights[2][lane]), __bfloat162float(weights[3][lane]),
        __bfloat162float(x0), __bfloat162float(x1), __bfloat162float(x2), __bfloat162float(x3));
    out[out_idx] = result;

    __hip_bfloat16* snapshot =
        snapshots + static_cast<std::int64_t>(snapshot_base_slots[batch] + column) * slot_stride;
    for (std::int32_t s = 0; s < 3; ++s) {
        const std::int32_t pos = column - 2 + s;
        snapshot[static_cast<std::int64_t>(s) * C64 + c64] =
            pos < 0 ? history[pos + 3][lane]
                    : x[row_base + static_cast<std::int64_t>(pos) * C64 + c64];
    }
}

} // namespace shifter_native::ops::detail
