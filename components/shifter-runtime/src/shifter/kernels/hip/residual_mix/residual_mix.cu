#include "hip/hip_runtime.h"
#include "shifter/native/hip_include/shifter_native/ops/residual_mix.h"
#include "shifter/kernels/hip/common/cuda/pipeline.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_math_constants.h>
#include <cmath>
#include <stdexcept>

namespace shifter_native::ops {
namespace {
using Bf16 = __hip_bfloat16;
constexpr int threads = 128;
constexpr int max_depth = 64;
constexpr int warp = 32;

struct Mix {
    const Bf16 *stack, *addend, *norm_weights;
    const float* queries;
    void* output;
    int channels, tokens, depth;
    float epsilon, norm_epsilon;
    bool normalize_values;
};

__device__ float block_sum(float value, float* shared) {
    const int lane = threadIdx.x % warp;
    const int group = threadIdx.x / warp;
    for (int offset = warp / 2; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    if (lane == 0) shared[group] = value;
    __syncthreads();
    float total = 0.f;
    for (int i = 0; i < threads / warp; ++i) total += shared[i];
    __syncthreads();
    return total;
}

__device__ float source(const Mix& m, int row, int depth, int channel) {
    const auto index = std::int64_t(row) * m.channels + channel;
    float value = __bfloat162float(m.stack[std::int64_t(depth) * m.tokens * m.channels + index]);
    if (m.addend && depth == m.depth - 1) value += __bfloat162float(m.addend[index]);
    return value;
}

__device__ float mixed_value(const Mix& m, int row, int channel, const float* probabilities) {
    float value = 0.f;
    for (int d = 0; d < m.depth; ++d)
        value = fmaf(probabilities[d], source(m, row, d, channel), value);
    return value;
}

__global__ void mix_kernel(Mix m) {
    const int row = blockIdx.x;
    const int query = blockIdx.y;
    const auto* weights = m.queries + std::int64_t(query) * m.channels;
    __shared__ float shared[threads / warp];
    __shared__ float probabilities[max_depth];
    __shared__ float inverse_rms[max_depth];
    for (int d = 0; d < m.depth; ++d) {
        float dot = 0.f;
        float square = 0.f;
        for (int c = threadIdx.x; c < m.channels; c += blockDim.x) {
            const float value = source(m, row, d, c);
            dot = fmaf(value, weights[c], dot);
            square = fmaf(value, value, square);
        }
        const float norm = rsqrtf(block_sum(square, shared) / m.channels + m.epsilon);
        const float score = block_sum(dot, shared) * norm;
        if (threadIdx.x == 0) {
            probabilities[d] = score;
            inverse_rms[d] = norm;
        }
    }
    if (threadIdx.x == 0) {
        float peak = -HIP_INF_F;
        for (int d = 0; d < m.depth; ++d) peak = fmaxf(peak, probabilities[d]);
        float mass = 0.f;
        for (int d = 0; d < m.depth; ++d) {
            probabilities[d] = expf(probabilities[d] - peak);
            mass += probabilities[d];
        }
        for (int d = 0; d < m.depth; ++d)
            probabilities[d] *= (m.normalize_values ? inverse_rms[d] : 1.f) / mass;
    }
    __syncthreads();
    const auto out = (std::int64_t(query) * m.tokens + row) * m.channels;
    if (!m.norm_weights) {
        for (int c = threadIdx.x; c < m.channels; c += blockDim.x)
            static_cast<float*>(m.output)[out + c] = mixed_value(m, row, c, probabilities);
        return;
    }
    float square = 0.f;
    for (int c = threadIdx.x; c < m.channels; c += blockDim.x) {
        const float value = mixed_value(m, row, c, probabilities);
        square = fmaf(value, value, square);
    }
    const float norm = rsqrtf(block_sum(square, shared) / m.channels + m.norm_epsilon);
    for (int c = threadIdx.x; c < m.channels; c += blockDim.x) {
        const float weight = __bfloat162float(m.norm_weights[std::int64_t(query) * m.channels + c]);
        static_cast<Bf16*>(m.output)[out + c] =
            __float2bfloat16_rn(mixed_value(m, row, c, probabilities) * norm * weight);
    }
}

// At narrow widths, assign one warp to each residual source. This computes
// all scores before a single block barrier and keeps the output mix live
// through normalization, avoiding a second walk of the source rows.
constexpr int narrow_threads = 256;
constexpr int narrow_depth = narrow_threads / warp;
constexpr int narrow_max_channels = 4096;

template<bool StageRows, int FixedChannels = 0, int FixedDepth = 0, bool Addend = true>
__global__ void mix_narrow(Mix m) {
    const int channels = FixedChannels ? FixedChannels : m.channels;
    const int source_depth = FixedDepth ? FixedDepth : m.depth;
    const int row = blockIdx.x, query = blockIdx.y;
    const int depth = threadIdx.x / warp, lane = threadIdx.x % warp;
    const auto* weights = m.queries + std::int64_t(query) * channels;
    extern __shared__ __align__(16) unsigned char storage[];
    const auto* cached = reinterpret_cast<const Bf16*>(storage);
    const auto* extra = cached + source_depth * channels;
    if constexpr (StageRows) {
        // Stage immutable input rows across all threads. The warp reductions
        // below retain the same lane ownership and FP32 accumulation order.
        auto* rows = reinterpret_cast<uint4*>(storage);
        const int row_vectors = channels / 8;
        const int src_rows = source_depth + (Addend && m.addend != nullptr);
        for (int i = threadIdx.x; i < src_rows * row_vectors; i += blockDim.x) {
            const int src = i / row_vectors, vector = i % row_vectors;
            const auto* source_row = src == source_depth ? m.addend + row * channels
                : m.stack + (std::int64_t(src) * m.tokens + row) * channels;
            const auto* source_vector = reinterpret_cast<const uint4*>(source_row) + vector;
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
            common::cp_async<16,Cache::cg>(rows + i,source_vector);
#else
            rows[i] = *source_vector;
#endif
        }
        auto* weights_cache = reinterpret_cast<float*>(rows + src_rows * row_vectors);
        for (int i = threadIdx.x; i < channels / 4; i += blockDim.x) {
            auto* target = reinterpret_cast<float4*>(weights_cache) + i;
            const auto* src = reinterpret_cast<const float4*>(weights) + i;
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
            common::cp_async<16,Cache::cg>(target,src);
#else
            *target = *src;
#endif
        }
#if defined(SHIFTER_HIP_CUDA_ARCH) && SHIFTER_HIP_CUDA_ARCH >= 800
        common::cp_commit();
        common::cp_wait<0>();
#endif
        weights = weights_cache;
        __syncthreads();
    }
    const auto read = [&](int d, int c) {
        if constexpr (StageRows) {
            float value = __bfloat162float(cached[d * channels + c]);
            if (Addend && m.addend && d == source_depth - 1) value += __bfloat162float(extra[c]);
            return value;
        } else return source(m, row, d, c);
    };
    __shared__ float probability[narrow_depth];
    __shared__ float inverse_rms[narrow_depth];
    if (depth < source_depth) {
        float dot = 0.f, square = 0.f;
        #pragma unroll 8
        for (int c = lane; c < channels; c += warp) {
            float x = read(depth, c);
            dot = fmaf(x, weights[c], dot);
            square = fmaf(x, x, square);
        }
        for (int offset = warp / 2; offset; offset /= 2) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
            square += __shfl_down_sync(0xffffffff, square, offset);
        }
        if (lane == 0) {
            const float norm = rsqrtf(square / channels + m.epsilon);
            probability[depth] = dot * norm;
            inverse_rms[depth] = norm;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float peak = -HIP_INF_F, mass = 0.f;
        for (int d = 0; d < source_depth; ++d) peak = fmaxf(peak, probability[d]);
        for (int d = 0; d < source_depth; ++d) {
            probability[d] = expf(probability[d] - peak);
            mass += probability[d];
        }
        for (int d = 0; d < source_depth; ++d)
            probability[d] *= (m.normalize_values ? inverse_rms[d] : 1.f) / mass;
    }
    __syncthreads();

    const auto mix = [&](int c) {
        float value = 0.f;
        #pragma unroll 8
        for (int d = 0; d < source_depth; ++d)
            value = fmaf(probability[d], read(d, c), value);
        return value;
    };
    const auto out = (std::int64_t(query) * m.tokens + row) * channels;
    if (!m.norm_weights) {
        for (int c = threadIdx.x; c < channels; c += narrow_threads)
            static_cast<float*>(m.output)[out + c] = mix(c);
        return;
    }

    constexpr int max_channels = FixedChannels ? FixedChannels : narrow_max_channels;
    constexpr int output_per_thread = (max_channels + narrow_threads - 1) / narrow_threads;
    float mixed[output_per_thread];
    float square = 0.f;
    #pragma unroll
    for (int i = 0; i < output_per_thread; ++i) {
        const int c = threadIdx.x + i * narrow_threads;
        mixed[i] = c < channels ? mix(c) : 0.f;
        square = fmaf(mixed[i], mixed[i], square);
    }
    for (int offset = warp / 2; offset; offset /= 2)
        square += __shfl_down_sync(0xffffffff, square, offset);
    if (lane == 0) inverse_rms[depth] = square;
    __syncthreads();
    float total = 0.f;
    for (int d = 0; d < narrow_depth; ++d) total += inverse_rms[d];
    const float norm = rsqrtf(total / channels + m.norm_epsilon);
    #pragma unroll
    for (int i = 0; i < output_per_thread; ++i) {
        const int c = threadIdx.x + i * narrow_threads;
        if (c < channels) {
            const float weight = __bfloat162float(m.norm_weights[std::int64_t(query) * channels + c]);
            static_cast<Bf16*>(m.output)[out + c] = __float2bfloat16_rn(mixed[i] * norm * weight);
        }
    }
}

bool tensor_is(const Tensor& t, Device device, DType type, int x, int y, int z = 1) {
    return t.data && t.device == device && t.dtype == type && t.is_contiguous() &&
        t.ne[0] == x && t.ne[1] == y && t.ne[2] == z && t.ne[3] == 1;
}
} // namespace

void residual_mix(const Tensor& stack, const Tensor* addend, const Tensor& queries,
                  float epsilon, bool normalize_values, const Tensor* norm_weights,
                  float norm_epsilon, Tensor& output, CudaExecutionView execution) {
    const auto device = execution.device();
    const int channels = stack.ne[0], tokens = stack.ne[1], depth = stack.ne[2];
    const int count = queries.ne[1];
    const auto output_type = norm_weights ? DType::BF16 : DType::FP32;
    if (channels <= 0 || tokens <= 0 || depth <= 0 || depth > max_depth ||
        count <= 0 || count > 65535 || !std::isfinite(epsilon) || epsilon <= 0 ||
        !tensor_is(stack, device, DType::BF16, channels, tokens, depth) ||
        !tensor_is(queries, device, DType::FP32, channels, count) ||
        !tensor_is(output, device, output_type, channels, tokens, count) ||
        (addend && !tensor_is(*addend, device, DType::BF16, channels, tokens)) ||
        (norm_weights && (!std::isfinite(norm_epsilon) || norm_epsilon <= 0 ||
                          !tensor_is(*norm_weights, device, DType::BF16, channels, count))))
        throw std::invalid_argument("invalid residual mix operands");

    const Mix args{static_cast<const Bf16*>(stack.data),
                   addend ? static_cast<const Bf16*>(addend->data) : nullptr,
                   norm_weights ? static_cast<const Bf16*>(norm_weights->data) : nullptr,
                   static_cast<const float*>(queries.data), output.data, channels, tokens,
                   depth, epsilon, norm_epsilon, normalize_values};
    if (tokens <= 4 && depth <= narrow_depth && channels <= narrow_max_channels) {
        const auto bytes = std::size_t(channels) * (sizeof(float) +
            std::size_t(depth + (addend != nullptr)) * sizeof(Bf16));
        const auto addresses = reinterpret_cast<std::uintptr_t>(stack.data) |
            reinterpret_cast<std::uintptr_t>(queries.data) |
            reinterpret_cast<std::uintptr_t>(addend ? addend->data : nullptr);
        if (channels % 8 == 0 && addresses % 16 == 0 && bytes <= 40 * 1024) {
            if (channels == 2304) {
                const auto launch = [&]<int Depth>() {
                    const auto grid = dim3(tokens,count);
                    if (addend)
                        mix_narrow<true,2304,Depth,true><<<grid,narrow_threads,bytes,execution.stream()>>>(args);
                    else
                        mix_narrow<true,2304,Depth,false><<<grid,narrow_threads,bytes,execution.stream()>>>(args);
                };
                switch (depth) {
                case 1: launch.template operator()<1>(); break;
                case 2: launch.template operator()<2>(); break;
                case 3: launch.template operator()<3>(); break;
                case 4: launch.template operator()<4>(); break;
                case 5: launch.template operator()<5>(); break;
                case 6: launch.template operator()<6>(); break;
                default: launch.template operator()<0>(); break;
                }
            }
            else
                mix_narrow<true><<<dim3(tokens, count), narrow_threads, bytes, execution.stream()>>>(args);
        }
        else
            mix_narrow<false><<<dim3(tokens, count), narrow_threads, 0, execution.stream()>>>(args);
    } else
        mix_kernel<<<dim3(tokens, count), threads, 0, execution.stream()>>>(args);
    CUDA_CHECK(hipGetLastError());
}
} // namespace shifter_native::ops
