#include "shifter/regions/shifter/qwen4_moe/native/pointwise.h"
#include "shifter_quant/cuda/packed_a8_tma.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"

#include "shifter/kernels/cuda/common/cuda/reduce.cuh"
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"
#include "shifter/regions/shared/cuda/moe/kernels/cuda/routing/topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace shifter_native::models::qwen4_moe {
namespace {
using B = __nv_bfloat16;
using shifter_native::ops::common::block_reduce_sum;
constexpr int kThreads = 256;

__device__ float f(B x) { return __bfloat162float(x); }
__device__ B b(float x) { return __float2bfloat16_rn(x); }
__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
const B* bf(const Tensor& t) { return static_cast<const B*>(t.data); }
B* bf(Tensor& t) { return static_cast<B*>(t.data); }

// Match the scalar BF16 Engram GEMV: sixteen interleaved FP32 sums per row.
__global__ void engram_four_kernel(const B* __restrict__ input, const B* __restrict__ weights,
                                   B* __restrict__ output, int rows) {
    constexpr int width = 2048;
    const int lane = threadIdx.x % 16;
    const int row = blockIdx.x * 8 + threadIdx.x / 16;
    float sums[4]{};
    #pragma unroll 8
    for (int k = lane; k < width; k += 16) {
        const float weight = f(weights[row * width + k]);
        #pragma unroll
        for (int t = 0; t < 4; ++t)
            sums[t] = fmaf(weight, f(input[t * width + k]), sums[t]);
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int shift = 8; shift; shift /= 2)
            sums[t] += __shfl_xor_sync(0xffffffffu, sums[t], shift, 16);
        if (!lane) output[t * rows + row] = b(sums[t]);
    }
}

template<bool Dependent, class Fun>
__global__ void pointwise(std::int64_t size, Fun fn) {
    if constexpr (Dependent) {
        if (!threadIdx.x) pdl::trigger_dependents();
        pdl::wait_for_dependencies();
    }
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) fn(i);
}

template<class Fun>
void launch(std::int64_t size, Fun fn, CudaExecutionView exec, bool dependent = false) {
    const dim3 grid((size + kThreads - 1) / kThreads);
    if (dependent) {
        CUDA_CHECK(pdl::launch_dependent({grid, kThreads, 0, exec.stream()}, pointwise<true, Fun>, size, fn));
    } else {
        pointwise<false><<<grid, kThreads, 0, exec.stream()>>>(size, fn);
        CUDA_CHECK(cudaGetLastError());
    }
}

#include "up_mix.cuh"
#include "hc_up_tma.cuh"

struct RouterShape {
    static constexpr int experts = 256, top_k = 8;
};

__global__ void rounded_routes(const B* logits, int stride, int* ids, float* coeff, float* shared, bool overlap) {
    if (overlap && !threadIdx.x) pdl::trigger_dependents();
    const int token = blockIdx.x;
#if __CUDA_ARCH__ >= 800
    const int warp_lane = threadIdx.x;
    unsigned keys[8];
    const B* row = logits + std::int64_t(token) * stride;
    bool finite = true;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned id = warp_lane + 32 * i;
        unsigned bits = __bfloat16_as_ushort(row[id]);
        finite &= (bits & 0x7f80u) != 0x7f80u;
        if (bits == 0x8000u) bits = 0;  // Both signed zeros compare equal.
        const unsigned ordered = bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
        keys[i] = (ordered << 8) | (255u - id);
    }
    if (__all_sync(0xffffffffu, finite)) {
        unsigned id = 0;
        #pragma unroll
        for (int rank = 0; rank < 8; ++rank) {
            unsigned best = 0;
            #pragma unroll
            for (const unsigned key : keys) best = max(best, key);
            best = __reduce_max_sync(0xffffffffu, best);
            if (warp_lane == rank) id = 255u - (best & 255u);
            #pragma unroll
            for (unsigned& key : keys) if (key == best) key = 0;
        }
        const float score = f(row[id]);
        const float maximum = __shfl_sync(0xffffffffu, score, 0);
        const float numerator = warp_lane < 8 ? expf(score - maximum) : 0.f;
        float total = ops::common::warp_reduce_sum(numerator);
        total = __shfl_sync(0xffffffffu, total, 0);
        int rank = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) rank += __shfl_sync(0xffffffffu, id, i) < id;
        if (warp_lane < 8) {
            ids[token * 8 + rank] = id;
            coeff[token * 8 + rank] = numerator / total;
        }
        if (!warp_lane) shared[token] = ops::common::sigmoid(f(row[RouterShape::experts]));
        return;
    }
#endif
    __shared__ float scores[RouterShape::experts + 1], winners[RouterShape::top_k];
    for (int i = threadIdx.x; i <= RouterShape::experts; i += 32)
        scores[i] = f(logits[token * (RouterShape::experts + 1) + i]);
    __syncwarp();
    __shared__ int selected_ids[RouterShape::top_k];
    __shared__ float selected_weights[RouterShape::top_k];
    shifter_native::ops::detail::moe_cuda::routing::select_experts<RouterShape, true>(
        scores, selected_ids, selected_weights, shared + token, winners);
    __syncwarp();
    // Publish each winner once, in the expert-ID order required by the BF16 accumulation.
    const int lane = threadIdx.x;
    if (lane < RouterShape::top_k) {
        const int id = selected_ids[lane];
        int rank = 0;
        #pragma unroll
        for (int i = 0; i < RouterShape::top_k; ++i) rank += selected_ids[i] < id;
        ids[token * RouterShape::top_k + rank] = id;
        coeff[token * RouterShape::top_k + rank] = selected_weights[lane];
    }
}

// One thread per token is the general route. The fixed 256/8 kernel above
// remains the fast path and preserves its existing reduction order.
__global__ void generic_rounded_routes(const B* logits, int stride, int* ids, float* coefficients,
                                       float* shared, int experts, int paths, int tokens) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= tokens) return;
    const auto* row = logits + std::int64_t(token) * stride;
    int selected[32];
    float scores[32];
    float total = 0.f;
    for (int rank = 0; rank < paths; ++rank) {
        int best = -1;
        float value = -CUDART_INF_F;
        for (int expert = 0; expert < experts; ++expert) {
            bool used = false;
            for (int previous = 0; previous < rank; ++previous)
                used |= selected[previous] == expert;
            const float candidate = f(row[expert]);
            if (!used && (best < 0 || candidate > value)) {
                best = expert;
                value = candidate;
            }
        }
        selected[rank] = best;
        scores[rank] = value;
    }
    const float peak = scores[0];
    for (int rank = 0; rank < paths; ++rank) {
        scores[rank] = scores[rank] == peak ? 1.f : expf(scores[rank] - peak);
        total += scores[rank];
    }
    for (int rank = 0; rank < paths; ++rank) {
        int sorted_rank = 0;
        for (int other = 0; other < paths; ++other)
            sorted_rank += selected[other] < selected[rank];
        ids[token * paths + sorted_rank] = selected[rank];
        coefficients[token * paths + sorted_rank] = scores[rank] / total;
    }
    shared[token] = ops::common::sigmoid(f(row[experts]));
}

__device__ float injection_gain(B gate, int streams) {
    return 2.f * f(b(sigmoid(f(b(f(gate) / streams)))));
}

__device__ B add_injected_value(B residual, B value, float gain) {
    return b(f(residual) + f(b(gain * f(value))));
}

// Each lane transfers eight adjacent BF16 values in one aligned transaction.
struct alignas(16) StreamOctet { B x[8]; };
template<bool Inject>
__global__ void rms_stream_octets(const StreamOctet* input, const float* weights,
        StreamOctet* output, int groups, float eps, StreamOctet* residual,
        const StreamOctet* updates, const B* gates) {
    const int stream = blockIdx.x % groups;
    const auto idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    auto v = input[idx];
    if constexpr (Inject) {
        const auto u = updates[size_t(blockIdx.x / groups) * 256 + threadIdx.x];
        const float gate = injection_gain(gates[blockIdx.x], groups);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            auto* pairs = reinterpret_cast<__nv_bfloat162*>(v.x);
            const auto delta = reinterpret_cast<const __nv_bfloat162*>(u.x)[k];
            pairs[k] = __hadd2_rn(pairs[k], __hmul2_rn(__float2bfloat162_rn(gate), delta));
        }
        residual[idx] = v;
    }
    __shared__ StreamOctet rows[256];
    rows[threadIdx.x] = v;
    __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x = f(rows[(threadIdx.x >> 3) + k * 32].x[threadIdx.x & 7]);
        sum += x*x;
    }
    __shared__ float partial[8], inv;
    const float total = block_reduce_sum<256>(sum, partial);
    if (!threadIdx.x) inv = rsqrtf(total / 2048.f + eps);
    __syncthreads();
    const float* w = weights + stream * 2048 + threadIdx.x * 8;
    #pragma unroll
    for (int k=0;k<2;++k) {
        const float4 gains = reinterpret_cast<const float4*>(w)[k];
        const auto* coeff = reinterpret_cast<const float*>(&gains);
        #pragma unroll
        for (int j=0;j<4;++j) v.x[k*4+j] = b(f(v.x[k*4+j])*inv*(1.f+coeff[j]));
    }
    output[idx] = v;
}

template<bool Inject = false, int FixedWidth = 0>
__global__ void rms_segments(const B* input, const float* weight, B* output,
                             int width, int groups, float epsilon,
                             B* residual, const B* value, const B* gates) {
    if constexpr (FixedWidth) width = FixedWidth;
    const auto row = std::int64_t(blockIdx.x) * width;
    const auto gain = (blockIdx.x % groups) * width;
    float gate = 0.f;
    if constexpr (Inject) gate = injection_gain(gates[blockIdx.x], groups);
    float sum = 0;
    B values[FixedWidth ? FixedWidth / kThreads : 1];
    for (int i = threadIdx.x; i < width; i += kThreads) {
        B current = input[row + i];
        if constexpr (Inject) {
            current = add_injected_value(current, value[(blockIdx.x / groups) * width + i], gate);
            residual[row + i] = current;
        }
        if constexpr (FixedWidth) values[i / kThreads] = current;
        const float x = f(current);
        sum += x * x;
    }
    __shared__ float partial[kThreads / 32];
    __shared__ float inverse;
    const float total = block_reduce_sum<kThreads>(sum, partial);
    if (threadIdx.x == 0) inverse = rsqrtf(total / width + epsilon);
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const B current = FixedWidth ? values[i / kThreads] : input[row + i];
        output[row + i] = b(f(current) * inverse * (1.0f + weight[gain + i]));
    }
}


// Large-window hyperconnection preparation (hc_large_prepare). One block per token fuses the pending-block injection, the per-stream
// RMS normalization, the signed H512 rotation, the per-token INT8 quantization used by the down GEMM and the
// four injection dots. Warp w owns the 512-channel H512 segment w of the 8192-channel stream vector (lane l: 16
// adjacent channels), so a stream is four warps. The normalized vector is never stored: the up-mix rebuilds it
// from the updated residual and the inverse RMS written here.
struct HcLargeArgs {
    B* residual;
    const B* previous;
    const B* previous_gates;
    const float* norm;
    const std::int8_t* signs;
    const std::int8_t* inject_codes;
    const B* inject_scales;
    std::int8_t* codes;
    float* code_scales;
    float* inverse;
    B* injection;
    float epsilon;
};

__global__ __launch_bounds__(512, 2) void hc_large_prepare_kernel(const HcLargeArgs args) {
    constexpr int kWidth = 2048, kHidden = 8192, kStreams = 4;
    struct alignas(16) Pack { B v[8]; };
    const int token = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, stream = warp >> 2;
    const int col = warp * 512 + lane * 16, local = col - stream * kWidth;
    __shared__ float squares[16], peaks[16], dots[16][kStreams];

    auto* residual = args.residual + std::size_t(token) * kHidden + col;
    Pack x[2] = {reinterpret_cast<const Pack*>(residual)[0], reinterpret_cast<const Pack*>(residual)[1]};
    if (args.previous) {
        const auto* block = reinterpret_cast<const Pack*>(args.previous + std::size_t(token) * kWidth + local);
        const float gain = injection_gain(args.previous_gates[token * kStreams + stream], kStreams);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const Pack u = block[h];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                auto* pairs = reinterpret_cast<__nv_bfloat162*>(x[h].v);
                const auto delta = reinterpret_cast<const __nv_bfloat162*>(u.v)[k];
                pairs[k] = __hadd2_rn(pairs[k], __hmul2_rn(__float2bfloat162_rn(gain), delta));
            }
            reinterpret_cast<Pack*>(residual)[h] = x[h];
        }
    }
    float sum = 0.f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = f(x[h].v[i]);
            sum += v * v;
        }
    }
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (!lane) squares[warp] = sum;
    __syncthreads();
    const float total = (squares[stream * 4] + squares[stream * 4 + 1]) + (squares[stream * 4 + 2] + squares[stream * 4 + 3]);
    const float inv = rsqrtf(total / float(kWidth) + args.epsilon);
    if (!lane && !(warp & 3)) args.inverse[token * kStreams + stream] = inv;

    // Normalize (BF16 rounding), apply the rotation signs, then the in-lane and cross-lane butterflies.
    const uint4 sign_bytes = *reinterpret_cast<const uint4*>(args.signs + col);
    const auto* signs = reinterpret_cast<const std::int8_t*>(&sign_bytes);
    float values[16];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 g = reinterpret_cast<const float4*>(args.norm + col)[q];
        const float gains[4] = {g.x, g.y, g.z, g.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = q * 4 + j;
            const float n = f(b(f(x[i / 8].v[i % 8]) * inv * (1.f + gains[j])));
            values[i] = signs[i] < 0 ? -n : n;
        }
    }
    #pragma unroll
    for (int step = 1; step < 16; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) if ((i & step) == 0) {
            const float low = values[i], high = values[i + step];
            values[i] = low + high;
            values[i + step] = low - high;
        }
    }
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        #pragma unroll
        for (auto& value : values) {
            const float other = __shfl_xor_sync(0xffffffffu, value, step);
            value = (lane & step) ? other - value : value + other;
        }
    }
    constexpr float kNorm = 0.04419417382415922f;
    // Injection dots on the rotated FP32 vector against the SQ8 rows of the same rotated basis.
    #pragma unroll
    for (int row = 0; row < kStreams; ++row) {
        const uint4 packed = *reinterpret_cast<const uint4*>(args.inject_codes + std::size_t(row) * kHidden + col);
        const auto* codes = reinterpret_cast<const std::int8_t*>(&packed);
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = fmaf(values[i] * kNorm, float(codes[i]), dot);
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        if (!lane) dots[warp][row] = dot;
    }
    float peak = 0.f;
    #pragma unroll
    for (auto& value : values) {
        value = f(b(value * kNorm));
        peak = fmaxf(peak, fabsf(value));
    }
    const auto warp_peak = [](float v) {
        return __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(v)));
    };
    peak = warp_peak(peak);
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    const float scale = fmaxf(warp_peak(lane < 16 ? peaks[lane] : 0.f) / 127.f, 1.e-30f);
    if (!tid) args.code_scales[token] = scale;
    uint4 packed;
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        reinterpret_cast<signed char*>(&packed)[i] = max(-127, min(127, __float2int_rn(values[i] / scale)));
    *reinterpret_cast<uint4*>(args.codes + std::size_t(token) * kHidden + col) = packed;
    if (tid < kStreams) {
        float total_dot = 0.f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) total_dot += dots[w][tid];
        args.injection[token * kStreams + tid] = b(total_dot * f(args.inject_scales[tid]));
    }
}

__global__ void ple_gate_kernel(const B* k, const B* q, const B* v, B* update, int width, int streams) {
    const int stream = blockIdx.x % streams, token = blockIdx.x / streams;
    const auto row = (std::int64_t(token) * streams + stream) * width;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum += f(b(f(k[row + i]) * f(q[row + i])));
    __shared__ float gate;
    __shared__ float partial[kThreads / 32];
    const float total = block_reduce_sum<kThreads>(sum, partial);
    if (threadIdx.x == 0) {
        const float score = f(b(f(b(total)) / sqrtf(float(width))));
        const float gate_value = f(b(sqrtf(fmaxf(fabsf(score), 1e-6f))));
        gate = f(b(sigmoid(score == 0 ? 0 : copysignf(gate_value, score))));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        update[row + i] = b(gate * f(v[std::int64_t(token) * width + i]));
}

} // namespace

void convert_bf16(const Tensor& source, Tensor& destination, CudaExecutionView exec) {
    const auto type = source.dtype;
    const void* x = source.data;
    auto* y = bf(destination);
    launch(destination.numel(), [=] __device__ (std::int64_t i) {
        if (type == DType::FP32) y[i] = b(static_cast<const float*>(x)[i]);
        else if (type == DType::FP16) y[i] = b(__half2float(static_cast<const __half*>(x)[i]));
        else y[i] = static_cast<const B*>(x)[i];
    }, exec);
}

void transpose_bf16(const Tensor& source, Tensor& destination, CudaExecutionView exec) {
    const int width = source.ne[0], height = source.ne[1];
    const auto* x = bf(source);
    auto* y = bf(destination);
    launch(destination.numel(), [=] __device__ (std::int64_t i) {
        y[i] = x[(i % height) * width + i / height];
    }, exec);
}

template<bool Inject>
void launch_rms_segments(const Tensor& input, const Tensor& weights, Tensor& output,
                         int width, int groups, float epsilon, CudaExecutionView exec,
                         B* residual = nullptr, const B* value = nullptr, const B* gates = nullptr) {
    const dim3 grid(input.ne[1] * groups);
    const auto* gain = static_cast<const float*>(weights.data);
    if (input.ne[1] > 1 && width == 2048)
        rms_stream_octets<Inject><<<grid, kThreads, 0, exec.stream()>>>(
            reinterpret_cast<const StreamOctet*>(bf(input)), gain, reinterpret_cast<StreamOctet*>(bf(output)),
            groups, epsilon, reinterpret_cast<StreamOctet*>(residual), reinterpret_cast<const StreamOctet*>(value), gates);
    else
        rms_segments<Inject><<<grid, kThreads, 0, exec.stream()>>>(
            bf(input), gain, bf(output), width, groups, epsilon, residual, value, gates);
    CUDA_CHECK(cudaGetLastError());
}

void normalize_segments(const Tensor& input, const Tensor& weights, Tensor& output,
                        int groups, float epsilon, CudaExecutionView exec) {
    launch_rms_segments<false>(input, weights, output, input.ne[0] / groups, groups, epsilon, exec);
}

void inject_and_normalize_segments(Tensor& residual, const Tensor& value, const Tensor& gates,
                                   const Tensor& weights, Tensor& output, float epsilon,
                                   CudaExecutionView exec) {
    launch_rms_segments<true>(residual, weights, output, value.ne[0], gates.ne[0], epsilon, exec,
                              bf(residual), bf(value), bf(gates));
}

void prefill_up_mix(const Tensor& low, const Tensor& weights, const Tensor& norm, Tensor& out, CudaExecutionView exec) {
    hc_batch_mix<<<dim3(N/UM_BD,(low.ne[1]+UM_BM-1)/UM_BM),256,UM_SMEM,exec.stream()>>>(
        static_cast<const uint16_t*>(low.data),static_cast<const uint16_t*>(weights.data),bf(norm),bf(out),low.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void hc_large_prepare(Tensor& residual, const Tensor* pending_value, const Tensor* pending_gates, const float* norm,
                      const std::int8_t* signs, const std::int8_t* inject_codes, const void* inject_scales,
                      std::int8_t* codes, float* code_scales, Tensor& inverse, Tensor& injection, float epsilon,
                      CudaExecutionView exec) {
    const HcLargeArgs args{bf(residual), pending_value ? bf(*pending_value) : nullptr,
        pending_gates ? bf(*pending_gates) : nullptr, norm, signs, inject_codes,
        static_cast<const B*>(inject_scales), codes, code_scales, static_cast<float*>(inverse.data),
        bf(injection), epsilon};
    hc_large_prepare_kernel<<<residual.ne[1], 512, 0, exec.stream()>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

bool supports_hc_large_up_mix_int8(const DeviceCapabilities& device) {
#if SHIFTER_NATIVE_HAS_TMA
    return device.capability >= 90;
#else
    return device.capability >= 80;
#endif
}

void hc_large_up_mix_int8(const Tensor& low, const std::int8_t* codes, const void* code_scales, const Tensor& residual,
                          const Tensor& inverse, const float* gain, Tensor& out, MemoryArena& work, CudaExecutionView exec) {
    const int tokens = low.ne[1];
    auto scope = work.scope();
    namespace up = up_tma_port;
    auto codes_x = work.alloc_bytes(std::size_t(tokens) * LR, 256);
    auto scales_x = work.alloc_bytes(std::size_t(tokens) * sizeof(float), 256);
    up::encode_low<<<(tokens + 7) / 8, 256, 0, exec.stream()>>>(bf(low), static_cast<std::int8_t*>(codes_x.data),
                                                                 static_cast<float*>(scales_x.data), tokens);
    const up::Args args{static_cast<const float*>(scales_x.data), static_cast<const B*>(code_scales), bf(residual),
                        static_cast<const float*>(inverse.data), gain, bf(out), tokens};
    const int blocks = D / up::Rows * ((tokens + up::Tokens - 1) / up::Tokens);
#if SHIFTER_NATIVE_HAS_TMA
    shifter_native::ops::detail::PquantS8TmaDescriptors maps{};
    maps.activation[0] = shifter_native::ops::detail::tma_map_u8(static_cast<const std::uint8_t*>(codes_x.data), tokens, LR,
                                                                 up::Tokens, up::K);
    maps.weight = shifter_native::ops::detail::tma_map_u8(reinterpret_cast<const std::uint8_t*>(codes), D, LR, up::F, up::K);
    constexpr auto kernel = up::up_tma;
    const int bytes = shifter_native::ops::common::prepare_shared<up::Schedule::kSharedBytes, kernel, true>();
    kernel<<<blocks, up::Schedule::kThreads, bytes, exec.stream()>>>(maps, args);
#else
    constexpr auto kernel = up::up_staged;
    const int bytes = shifter_native::ops::common::prepare_shared<up::StagedSchedule::kSharedBytes, kernel, true>();
    kernel<<<blocks, up::StagedSchedule::kThreads, bytes, exec.stream()>>>(
        static_cast<const std::int8_t*>(codes_x.data), codes, args);
#endif
    CUDA_CHECK(cudaGetLastError());
}

void hc_large_up_mix(const Tensor& low, const Tensor& weights, const Tensor& residual, const Tensor& inverse,
                     const float* gain, Tensor& out, CudaExecutionView exec) {
    hc_batch_mix_rebuilt<<<dim3(N / UM_BD, (low.ne[1] + UM_BM - 1) / UM_BM), 256, UM_SMEM, exec.stream()>>>(
        static_cast<const uint16_t*>(low.data), static_cast<const uint16_t*>(weights.data), bf(residual),
        static_cast<const float*>(inverse.data), gain, bf(out), low.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void stream_expand(const Tensor& embedding, Tensor& residual, int streams, CudaExecutionView exec) {
    const int width = embedding.ne[0];
    const auto* x = bf(embedding);
    auto* y = bf(residual);
    launch(residual.numel(), [=] __device__ (std::int64_t i) {
        y[i] = x[(i / (width * streams)) * width + i % width];
    }, exec);
}

void stream_mix(const Tensor& normalized, const Tensor& gates, Tensor& output,
                int streams, CudaExecutionView exec) {
    const int width = output.ne[0];
    const auto* x = bf(normalized);
    const auto* a = bf(gates);
    auto* y = bf(output);
    if (streams == 4 && width == 2048 && output.ne[1] > 1) {
        launch(output.numel(), [=] __device__ (std::int64_t i) {
            constexpr int Width = 2048, Streams = 4;
            const auto start = i / Width * (Width * Streams) + i % Width;
            float total = 0;
            #pragma unroll
            for (int s = 0; s < Streams; ++s) {
                const auto p = start + s * Width;
                total += f(b(f(b(sigmoid(f(a[p])))) * f(x[p])));
            }
            y[i] = b(total / Streams);
        }, exec);
        return;
    }
    launch(output.numel(), [=] __device__ (std::int64_t i) {
        const auto start = i / width * (width * streams) + i % width;
        float total = 0;
        for (int s = 0; s < streams; ++s) {
            const auto p = start + s * width;
            total += f(b(f(b(sigmoid(f(a[p])))) * f(x[p])));
        }
        y[i] = b(total / streams);
    }, exec);
}

void stream_inject(Tensor& residual, const Tensor& value, const Tensor& gates, CudaExecutionView exec) {
    const int width = value.ne[0], streams = gates.ne[0];
    auto* h = bf(residual);
    const auto *x = bf(value), *j = bf(gates);
    launch(residual.numel(), [=] __device__ (std::int64_t i) {
        const auto stream = i / width;
        const auto token = stream / streams;
        h[i] = add_injected_value(h[i], x[token * width + i % width], injection_gain(j[stream], streams));
    }, exec);
}

void scale_silu(Tensor& tensor, float ratio, CudaExecutionView exec) {
    auto* x = bf(tensor);
    launch(tensor.numel(), [=] __device__ (std::int64_t i) {
        const float a = f(b(f(x[i]) * ratio));
        x[i] = b(a * sigmoid(a));
    }, exec);
}

void scale_sigmoid(Tensor& output, const Tensor& gate, CudaExecutionView exec) {
    const int width = output.ne[0];
    const auto* p = bf(gate);
    auto* x = bf(output);
    const bool broadcast = gate.ne[0] == 1;
    launch(output.numel(), [=] __device__ (std::int64_t i) {
        x[i] = b(f(x[i]) * f(b(sigmoid(f(p[broadcast ? i / width : i])))));
    }, exec);
}

void gdn_control(const Tensor& a, const Tensor& p, const Tensor& log, const Tensor& bias,
                 Tensor& decay, Tensor& beta, CudaExecutionView exec) {
    const int heads = a.ne[0];
    const auto *raw_a = bf(a), *raw_b = bf(p);
    const auto *raw_log = static_cast<const float*>(log.data), *raw_bias = static_cast<const float*>(bias.data);
    auto *g = static_cast<float*>(decay.data), *v = static_cast<float*>(beta.data);
    launch(decay.numel(), [=] __device__ (std::int64_t i) {
        const float x = f(raw_a[i]) + raw_bias[i % heads];
        g[i] = -expf(raw_log[i % heads]) * (x > 20.f ? x : log1pf(expf(x)));
        v[i] = f(b(sigmoid(f(raw_b[i]))));
    }, exec);
}

void split_attention_query(const Tensor& input, Tensor& query, Tensor& gate, int dim, CudaExecutionView exec) {
    const auto* x = bf(input);
    auto *q = bf(query), *g = bf(gate);
    launch(query.numel(), [=] __device__ (std::int64_t i) {
        const auto pos = (i / dim) * (2 * dim) + i % dim;
        q[i] = x[pos];
        g[i] = x[pos + dim];
    }, exec);
}

bool supports_engram_projection_window(const DeviceCapabilities& device, int input_width, int rows) {
    // These shapes and device family have been checked against scalar cuBLAS GEMV.
    return device.capability == 120 && input_width == 2048 && (rows == 8192 || rows == 2048);
}

void engram_project_four(const Tensor& input, const Tensor& weight, Tensor& output,
                         CudaExecutionView exec) {
    const int rows = output.ne[0];
    engram_four_kernel<<<rows / 8, 128, 0, exec.stream()>>>(bf(input), bf(weight), bf(output), rows);
    CUDA_CHECK(cudaGetLastError());
}

void add_ple(const Tensor& key, const Tensor& query, const Tensor& value, Tensor& update,
             int columns, CudaExecutionView exec) {
    const int width = value.ne[0], streams = key.ne[0] / width;
    ple_gate_kernel<<<columns * streams, kThreads, 0, exec.stream()>>>(
        bf(key), bf(query), bf(value), bf(update), width, streams);
    CUDA_CHECK(cudaGetLastError());
}

void dilated_silu(const Tensor& x, const Tensor& w, const Tensor& previous, Tensor& next,
                  Tensor& output, int dilation, CudaExecutionView exec) {
    const int width = x.ne[0], cols = x.ne[1], taps = w.ne[0], history = previous.ne[1];
    const auto *input = bf(x), *weight = bf(w), *past = bf(previous);
    auto *dest = bf(output), *current = bf(next);
    launch(output.numel(), [=] __device__ (std::int64_t i) {
        const auto row = i % width;
        const auto position = i / width;
        float sum = 0.f;
        for (int j = 0; j < taps; ++j) {
            const int time = int(position) - (taps - 1 - j) * dilation;
            const float value = time >= 0 ? f(input[std::int64_t(time) * width + row])
                                         : f(past[std::int64_t(history + time) * width + row]);
            sum += f(weight[row * taps + j]) * value;
        }
        const float activation = f(b(sum));
        dest[i] = b(activation * sigmoid(activation));
    }, exec);
    launch(next.numel(), [=] __device__ (std::int64_t i) {
        const int time = int(i / width) + cols - history;
        const auto row = i % width;
        current[i] = time >= 0 ? input[std::int64_t(time) * width + row]
                               : past[std::int64_t(time + history) * width + row];
    }, exec);
}

void add_rows(Tensor& output, const Tensor& input, CudaExecutionView exec) {
    auto* y = bf(output);
    const auto* x = bf(input);
    launch(output.numel(), [=] __device__ (std::int64_t i) { y[i] = b(f(y[i]) + f(x[i])); }, exec);
}

void add_shared_expert(Tensor& output, const Tensor& shared, const Tensor& coefficients,
                       CudaExecutionView exec) {
    const auto* value = bf(shared);
    const auto* scale = static_cast<const float*>(coefficients.data);
    auto* residual = bf(output);
    const int width = output.ne[0];
    launch(output.numel(), [=] __device__ (std::int64_t i) {
        const float gated = f(b(f(value[i]) * f(b(scale[i / width]))));
        residual[i] = b(f(residual[i]) + gated);
    }, exec);
}

void gather_columns(const Tensor& source, const Tensor& columns, Tensor& output, CudaExecutionView exec) {
    const int width = output.ne[0];
    const auto* x = bf(source);
    const auto* indices = static_cast<const int*>(columns.data);
    auto* y = bf(output);
    launch(output.numel(), [=] __device__ (std::int64_t i) {
        y[i] = x[std::int64_t(indices[i / width]) * width + i % width];
    }, exec);
}

void rounded_swiglu(const Tensor& gate, const Tensor& up, Tensor& output, CudaExecutionView exec,
                    bool dependent) {
    const auto *g = bf(gate), *u = bf(up);
    auto* y = bf(output);
    const int width = output.ne[0];
    const auto gs = gate.nb[1] / sizeof(B), us = up.nb[1] / sizeof(B);
    launch(output.numel(), [=] __device__ (std::int64_t i) {
        const auto col = i / width, row = i % width;
        const float a = f(g[col * gs + row]);
        y[i] = b(f(b(a * sigmoid(a))) * f(u[col * us + row]));
    }, exec, dependent);
}

bool supports_rounded_route_overlap(const DeviceCapabilities& device) {
    return pdl::supported(device.capability);
}

void select_rounded_routes(const Tensor& logits, int experts, Tensor& ids, Tensor& coefficients,
                           Tensor& shared, CudaExecutionView exec, bool overlap) {
    const int paths = ids.ne[0];
    const int stride = int(logits.nb[1] / sizeof(B));   // a row slice of a padded logits buffer keeps its stride
    if (supports_specialized_router(experts, paths)) {
        rounded_routes<<<logits.ne[1], 32, 0, exec.stream()>>>(bf(logits), stride, static_cast<int*>(ids.data),
            static_cast<float*>(coefficients.data), static_cast<float*>(shared.data), overlap);
    } else {
        if (paths < 1 || paths > 32 || paths > experts || overlap)
            throw std::invalid_argument("unsupported generic router geometry or launch mode");
        constexpr int threads = 32;
        generic_rounded_routes<<<(logits.ne[1] + threads - 1) / threads, threads, 0, exec.stream()>>>(
            bf(logits), stride, static_cast<int*>(ids.data), static_cast<float*>(coefficients.data),
            static_cast<float*>(shared.data), experts, paths, logits.ne[1]);
    }
    CUDA_CHECK(cudaGetLastError());
}

void reduce_routes(const Tensor& source, const Tensor& experts, const Tensor& coefficients,
                   Tensor& output, CudaExecutionView exec, const int* order) {
    const int width = source.ne[0], paths = experts.ne[0];
    const auto* x = bf(source);
    const auto* weights = static_cast<const float*>(coefficients.data);
    auto* y = bf(output);
    launch(output.numel(), [=] __device__ (std::int64_t i) {
        const auto first = i / width * paths;
        float sum = 0;
        for (int step = 0; step < paths; ++step) {
            const auto route = first + step;
            const auto physical = order ? order[route] : route;
            const float term = f(b(f(x[physical * width + i % width]) * f(b(weights[route]))));
            sum = f(b(sum + term));
        }
        y[i] = b(sum);
    }, exec);
}

namespace {

struct ClearTable { ClearRange range[kMaxClearRanges]; };

__global__ void clear_ranges_kernel(const __grid_constant__ ClearTable table) {
    const ClearRange range = table.range[blockIdx.y];
    auto* bytes = static_cast<unsigned char*>(range.data);
    const std::size_t vectors = range.bytes / 16;
    auto* wide = reinterpret_cast<uint4*>(bytes);
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vectors; i += stride)
        wide[i] = make_uint4(0, 0, 0, 0);
    if (blockIdx.x == 0)
        for (std::size_t i = vectors * 16 + threadIdx.x; i < range.bytes; i += blockDim.x) bytes[i] = 0;
}

} // namespace

void clear_ranges(const ClearRange* ranges, int count, CudaExecutionView exec) {
    if (count <= 0) return;
    if (count > kMaxClearRanges) throw std::invalid_argument("too many ranges to clear");
    ClearTable table{};
    for (int i = 0; i < count; ++i) table.range[i] = ranges[i];
    clear_ranges_kernel<<<dim3(64, count), 256, 0, exec.stream()>>>(table);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
// Top-1 softmax probability of the draft scores. Blocks sum exp(score - top) over strided
// 16-byte chunks; the last block to finish adds the partials in block order and resets the
// ticket, so replays are deterministic. Launches are serial on one stream.
constexpr int kConfidenceBlocks = 48, kConfidenceThreads = 256;
__device__ float confidence_partials[kConfidenceBlocks];
__device__ unsigned confidence_ticket;

__global__ void __launch_bounds__(kConfidenceThreads) draft_confidence_kernel(const B* scores, int rows, int* winner) {
    __shared__ float partial[kConfidenceThreads / 32];
    __shared__ bool last;
    const float top = f(scores[winner[0]]);
    float sum = 0.f;
    const int chunks = rows / 8, stride = gridDim.x * blockDim.x;
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* vectors = reinterpret_cast<const uint4*>(scores);
    for (int c = first; c < chunks; c += stride) {
        const uint4 v = vectors[c];
        const auto* x = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p = __bfloat1622float2(x[j]);
            sum += __expf(p.x - top) + __expf(p.y - top);
        }
    }
    for (int i = chunks * 8 + first; i < rows; i += stride) sum += __expf(f(scores[i]) - top);
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float block = 0.f;
        for (int w = 0; w < kConfidenceThreads / 32; ++w) block += partial[w];
        confidence_partials[blockIdx.x] = block;
        __threadfence();
        last = atomicAdd(&confidence_ticket, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x) return;
    __threadfence();
    float total = 0.f;
    for (int b = 0; b < int(gridDim.x); ++b) total += *static_cast<volatile float*>(&confidence_partials[b]);
    winner[1] = __float_as_int(1.f / total);
    confidence_ticket = 0;
}
} // namespace

void draft_confidence(const Tensor& scores, Tensor& winner, CudaExecutionView exec) {
    if (reinterpret_cast<std::uintptr_t>(scores.data) % 16)
        throw std::invalid_argument("draft confidence needs 16-byte aligned scores");
    draft_confidence_kernel<<<kConfidenceBlocks, kConfidenceThreads, 0, exec.stream()>>>(
        bf(scores), int(scores.ne[0]), static_cast<int*>(winner.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace shifter_native::models::qwen4_moe
