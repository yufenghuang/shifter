// Multi-column hyperconnection chain (5..160 columns), ported from NInfer's RTX 5090 small-window HC path
// (ops/gated_residual/mix/fp8/rtx5090/small.cuh: encode_segments -> down_small -> finish_small_down ->
// grouped_up_kernel). The kernels keep NInfer's schedules, TMA/mbarrier pipeline and shared layouts; the FP8
// tensor-core stage is replaced by the INT8 stage (pquant_s8_compute_stage, identical m16n8k32 fragments) and
// activations are encoded as INT8 (amax / 127) instead of E4M3 (amax / 448). Qwen4 specifics are kept: the SQ8
// down/inject weights live in the H512-rotated basis, the injection output is the raw scaled dot, and the
// low-rank activation and gates use the model's BF16 rounding.
//
// Included from materialize.cu (needs PackedHcRead, kHc* constants, hc_rotate_signed_stream, hc_weighted_value).
#pragma once

#include "shifter_quant/cuda/packed_a8_tma.cuh"
#include "shifter/kernels/cuda/common/host/launch.h"

namespace hc_small {
using namespace shifter_native::ops::detail;

constexpr int kTotal = kHcWidth * kHcStreams, kRank = kHcRank, kStreams = kHcStreams;
constexpr int kParts = 32, kSegmentK = kTotal / kParts;   // one INT8 scale per 256 rotated values
constexpr int kSmallRows = 16;
static_assert(kHcWidth / kSegmentK * kStreams == kParts && kSegmentK == 256);

// Scratch carved from PackedHcRead::rotated (FP32 [8192, columns]): INT8 down codes, segment scales,
// per-stream injection dots, INT8 up codes and their per-token scale. Partials use PackedHcRead::rotation.
struct Scratch {
    std::uint8_t* codes; float* control; float* injection; std::uint8_t* up_codes; float* up_scales; float* partials;
    __host__ __device__ static Scratch of(const PackedHcRead& a, int columns) {
        auto* base = reinterpret_cast<std::uint8_t*>(a.rotated);
        Scratch s;
        s.codes = base;
        s.control = reinterpret_cast<float*>(base + std::size_t(columns) * kTotal);
        s.injection = s.control + std::size_t(columns) * kParts;
        s.up_codes = reinterpret_cast<std::uint8_t*>(s.injection + std::size_t(columns) * 16);
        s.up_scales = reinterpret_cast<float*>(s.up_codes + std::size_t(columns) * kRank);
        s.partials = a.rotation;
        return s;
    }
};

template <int Columns>
struct SmallDownSchedule : A8TmaMmaSchedule<Columns, kSmallRows, 128, Columns / 16, kSmallRows / 16, 2, 1> {};

// K1 fuses update, normalization, and H512 rotation for each (stream, column) block.
// Each warp owns one 256-value segment of the rotated stream and publishes its INT8 codes and scale; the four
// injection dots use the rotated FP32 values against the rotated SQ8 inject codes.
__global__ void norm_rotate_encode(const PackedHcRead args, int columns) {
    using B = __nv_bfloat16;
    const int column = blockIdx.y, stream = blockIdx.x;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    constexpr int hidden = kTotal;
    if (!tid) pdl::trigger_dependents();
    __shared__ __align__(16) B z[kHcWidth];
    __shared__ __align__(16) float rotated[kHcWidth];
    __shared__ float sums[8], inv, dots[8][4];
    const int base = stream * kHcWidth;
    const uint2 signs = reinterpret_cast<const uint2*>(args.down.signs + base)[tid];
    struct alignas(16) Pack { B v[8]; };
    const int offset = tid * 8, index = base + offset;
    const float4 gain0 = *reinterpret_cast<const float4*>(args.norm + index);
    const float4 gain1 = *reinterpret_cast<const float4*>(args.norm + index + 4);
    uint2 inject[kStreams];
    #pragma unroll
    for (int r = 0; r < kStreams; ++r)
        inject[r] = *reinterpret_cast<const uint2*>(args.inject.codes + std::size_t(r) * hidden + index);
    pdl::wait_for_dependencies();
    auto* residual = static_cast<B*>(args.residual) + std::size_t(column) * hidden;
    Pack values = reinterpret_cast<const Pack*>(residual + base)[tid], normalized_block{};
    const float norms[] = {gain0.x, gain0.y, gain0.z, gain0.w, gain1.x, gain1.y, gain1.z, gain1.w};
    float sum = 0.f;
    if (args.previous) {
        const auto block = reinterpret_cast<const Pack*>(static_cast<const B*>(args.previous) + std::size_t(column) * kHcWidth)[tid];
        const float gate = round_bf16(float(static_cast<const B*>(args.previous_gates)[column * kStreams + stream]) / kStreams);
        const float factor = 2.f * round_bf16(1.f / (1.f + expf(-gate)));
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            values.v[i] = __float2bfloat16_rn(float(values.v[i]) + round_bf16(factor * float(block.v[i])));
        *reinterpret_cast<Pack*>(residual + index) = values;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = float(values.v[i]), b = float(values.v[i + 1]);
        sum += a * a + b * b;
    }
    sum = common::block_reduce_sum<256>(sum, sums);
    if (!tid) inv = rsqrtf(sum / kHcWidth + args.epsilon);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) normalized_block.v[i] = __float2bfloat16_rn(float(values.v[i]) * inv * (1.f + norms[i]));
    *reinterpret_cast<Pack*>(static_cast<B*>(args.normalized) + std::size_t(column) * hidden + index) = normalized_block;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned bits = i < 4 ? signs.x : signs.y;
        normalized_block.v[i] = __ushort_as_bfloat16(__bfloat16_as_ushort(normalized_block.v[i]) ^ (((bits >> (8 * (i % 4))) & 128u) << 8));
    }
    *reinterpret_cast<Pack*>(z + offset) = normalized_block;
    __syncthreads();
    hc_rotate_signed_stream(z, rotated);
    __syncthreads();
    float v[8], amax = 0.f, dot[kStreams]{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = offset + i;
        v[i] = rotated[j ^ (((j >> 5) & 3) << 2)];
        amax = fmaxf(amax, fabsf(v[i]));
        #pragma unroll
        for (int r = 0; r < kStreams; ++r)
            dot[r] = fmaf(v[i], float(static_cast<std::int8_t>((i < 4 ? inject[r].x : inject[r].y) >> (8 * (i % 4)))), dot[r]);
    }
    amax = common::warp_max(amax);   // one warp = one 256-value segment
    const auto s = Scratch::of(args, columns);
    const float scale = amax > 0.f ? amax / 127.f : 0.f, inverse = scale > 0.f ? 1.f / scale : 0.f;
    unsigned packed[2]{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = int(fminf(fmaxf(rintf(v[i] * inverse), -127.f), 127.f));
        packed[i / 4] |= unsigned(q & 255) << (8 * (i % 4));
    }
    *reinterpret_cast<uint2*>(s.codes + std::size_t(column) * hidden + index) = make_uint2(packed[0], packed[1]);
    if (!lane) s.control[column * kParts + stream * (kHcWidth / kSegmentK) + warp] = scale;
    #pragma unroll
    for (int r = 0; r < kStreams; ++r) {
        const float d = common::warp_sum(dot[r]);
        if (!lane) dots[warp][r] = d;
    }
    __syncthreads();
    if (tid < kStreams) {
        float d = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) d += dots[w][tid];
        s.injection[column * 16 + stream * kStreams + tid] = d;
    }
}

// K2: every CTA owns one 16-row block and one 256-wide
// K partition and publishes raw partials token-major: partials[(token * kParts + part) * kRank + row].
template <int Columns>
__global__ __launch_bounds__(SmallDownSchedule<Columns>::kThreads, 1)
void down_small(const __grid_constant__ PquantS8TmaDescriptors maps, float* partials, int columns) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    using S = SmallDownSchedule<Columns>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK, Stages = S::kStages;
    constexpr int Steps = kSegmentK / K;
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x = storage;
    auto* w = x + Stages * Columns * K;
    auto* full = reinterpret_cast<std::uint64_t*>(storage + S::kStorageBytes);
    auto* empty = full + Stages;
    const int row = blockIdx.x / kParts * Rows;
    const int part = blockIdx.x % kParts, first_k = part * Steps;
    const int token0 = blockIdx.y * Columns;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            common::cta_mbarrier_init(full + stage, 1);
            common::cta_mbarrier_init(empty + stage, S::kConsumerWarps);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (threadIdx.x < S::kProducerThreads) {
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int kt = 0; kt < Steps; ++kt) {
                const int stage = kt % Stages;
                common::cta_mbarrier_wait(empty + stage, 1U ^ ((kt / Stages) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (Columns + Rows) * K);
                // The weights never depend on the producer kernel; the codes do.
                common::tma_load_2d(w + stage * Rows * K, &maps.weight, (first_k + kt) * K, row, full + stage);
                if (kt == 0) pdl::wait_for_dependencies();
                common::tma_load_2d(x + stage * Columns * K, &maps.activation[0], (first_k + kt) * K, token0, full + stage);
            }
        }
        return;
    }
    const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
    int sum[S::kMmaTokens][S::kMmaRows][4]{};
    #pragma unroll
    for (int kt = 0; kt < Steps; ++kt) {
        const int stage = kt % Stages;
        common::cta_mbarrier_wait(full + stage, (kt / Stages) & 1U);
        pquant_s8_compute_stage<S>(x + stage * Columns * K, w + stage * Rows * K, sum, warp, lane);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) common::cta_mbarrier_arrive(empty + stage);
    }
    #pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
        #pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            constexpr int TokenStride = kParts * kRank;
            auto* out = partials + (std::size_t(token0 + token) * kParts + part) * kRank + row + r;
            if (token0 + token < columns)
                *reinterpret_cast<float2*>(out) = make_float2(float(sum[mt][mr][0]), float(sum[mt][mr][1]));
            if (token0 + token + 8 < columns)
                *reinterpret_cast<float2*>(out + 8 * TokenStride) = make_float2(float(sum[mt][mr][2]), float(sum[mt][mr][3]));
        }
    }
}

// K3: one 256-wide group per token reduces the partition partials with
// their scales, apply the Qwen4 low-rank activation, encode it as INT8 for the up projection, publish the gates.
__global__ __launch_bounds__(kRank) void finish_small_down(const PackedHcRead args, int columns) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int tid = threadIdx.x, token = blockIdx.x;
    const float weight_scale = float(static_cast<const __nv_bfloat16*>(args.down.scales)[tid]);
    const float inject_scale = tid < kStreams ? float(static_cast<const __nv_bfloat16*>(args.inject.scales)[tid]) : 0.f;
    pdl::wait_for_dependencies();
    const auto s = Scratch::of(args, columns);
    float sum = 0.f;
    #pragma unroll
    for (int part = 0; part < kParts; ++part)
        sum = fmaf(s.partials[(std::size_t(token) * kParts + part) * kRank + tid], s.control[token * kParts + part], sum);
    const float a = round_bf16(round_bf16(sum * weight_scale) / kStreams);
    const __nv_bfloat16 low = __float2bfloat16_rn(a * (1.f / (1.f + expf(-a))));
    const float value = __bfloat162float(low);
    __shared__ float peaks[kRank / 32];
    const float peak = common::warp_max(fabsf(value));
    if (!(tid % 32)) peaks[tid / 32] = peak;
    __syncthreads();
    float maximum = peaks[0];
    #pragma unroll
    for (int w = 1; w < kRank / 32; ++w) maximum = fmaxf(maximum, peaks[w]);
    const float scale = maximum > 0.f ? maximum / 127.f : 0.f, inverse = scale > 0.f ? 1.f / scale : 0.f;
    s.up_codes[std::size_t(token) * kRank + tid] =
        static_cast<std::uint8_t>(static_cast<std::int8_t>(fminf(fmaxf(rintf(value * inverse), -127.f), 127.f)));
    if (!tid) s.up_scales[token] = scale;
    if (tid < kStreams) {
        float dot = 0.f;
        #pragma unroll
        for (int stream = 0; stream < kStreams; ++stream) dot += s.injection[token * 16 + stream * kStreams + tid];
        static_cast<__nv_bfloat16*>(args.injection)[token * kStreams + tid] = __float2bfloat16_rn(dot * inject_scale);
    }
}

template <int Tokens>
struct GroupedUpSchedule
    : A8MmaSchedule<Tokens, 32, kRank, Tokens / 16, 64 / Tokens, 2, 2, Cache::cg, Cache::ca,
                    MmaFragmentPipeline::PingPong, MmaRaster::TokenFast> {
    static constexpr int kStages = 1;   // one K group (the whole rank)
    static constexpr int kScaleOffset = (Tokens + 32) * kRank;
    static constexpr int kWeightScaleOffset = kScaleOffset + Tokens * 4;
    static constexpr int kNormalizedOffset = kWeightScaleOffset + 32 * 2;
    static constexpr int kSharedBytes = kNormalizedOffset + Tokens * 32 * 2;
};

template <int Tokens>
__device__ __forceinline__ int up_at(int r, int t) { return ((r / 8) * (Tokens / 8) + t / 8) * 64 + (t % 8) * 8 + r % 8; }

// K4: 32 SQ8 up rows (8 features x 4 streams) per CTA against
// a Tokens-wide tile of INT8 low-rank codes; blockIdx.y walks token tiles.
template <int Tokens>
__global__ __launch_bounds__(128, 2) void grouped_up_kernel(const PackedHcRead args, int columns) {
    using S = GroupedUpSchedule<Tokens>;
    constexpr int Rows = S::kBlockRows, Group = kRank, Threads = S::kThreads, F = Rows / kStreams;
    extern __shared__ __align__(128) unsigned char shared[];
    auto* x = shared;
    auto* w = x + Tokens * Group;
    auto* scales = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<__nv_bfloat16*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<__nv_bfloat16*>(shared + S::kNormalizedOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows, token0 = blockIdx.y * Tokens;
    const auto s = Scratch::of(args, columns);
    const auto* z = static_cast<const __nv_bfloat16*>(args.normalized);
    #pragma unroll
    for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
        const int row = tid / (Group / 16) + i * Threads / (Group / 16);
        const int k = tid % (Group / 16) * 16;
        const int parent = row / F * kHcWidth + row_begin / kStreams + row % F;
        common::cp_async<16, Cache::cg>(w + row * Group + mma_shared_byte<S>(row, k), args.up.codes + std::size_t(parent) * kRank + k);
    }
    if (tid < kStreams)
        common::cp_async<16, Cache::ca>(row_scales + tid * F, static_cast<const __nv_bfloat16*>(args.up.scales) + tid * kHcWidth + row_begin / kStreams);
    if (!tid) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    #pragma unroll
    for (int i = 0; i < Tokens * (Group / 16) / Threads; ++i) {
        const int row = tid / (Group / 16) + i * Threads / (Group / 16);
        const int k = tid % (Group / 16) * 16;
        const bool valid = token0 + row < columns;
        common::cp_async_zfill<16, Cache::ca>(x + row * Group + mma_shared_byte<S>(row, k),
                                              s.up_codes + std::size_t(valid ? token0 + row : 0) * kRank + k, valid ? 16 : 0);
    }
    if (tid < Tokens / 4) {
        const int bytes = min(16, max(0, (columns - token0 - tid * 4) * 4));
        common::cp_async_zfill<16, Cache::ca>(scales + tid * 4, s.up_scales + (bytes ? token0 + tid * 4 : 0), bytes);
    }
    if (tid < Tokens * kStreams) {
        const int t = tid / kStreams, stream = tid % kStreams;
        const bool valid = token0 + t < columns;
        common::cp_async_zfill<16, Cache::ca>(normalized + up_at<Tokens>(stream * F, t),
                                              z + std::size_t(valid ? token0 + t : 0) * kTotal + stream * kHcWidth + row_begin / kStreams,
                                              valid ? 16 : 0);
    }
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();
    int value[S::kMmaTokens][S::kMmaRows][4]{};
    pquant_s8_compute_stage<S>(x, w, value, warp, lane);
    __syncthreads();   // the operand tiles become the gate storage
    auto* c = reinterpret_cast<float*>(shared);
    const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
    const auto store = [&](int r, int t, int mt, int mr, int e) {
        if (token0 + t >= columns) return;
        const float scale = scales[t];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float gate = float(value[mt][mr][e + j]) * scale * __bfloat162float(row_scales[r + j]);
            c[up_at<Tokens>(r + j, t)] = hc_weighted_value(gate, normalized[up_at<Tokens>(r + j, t)]);
        }
    };
    #pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int t = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
        #pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane & 3);
            store(r, t, mt, mr, 0);
            store(r, t + 8, mt, mr, 2);
        }
    }
    __syncthreads();
    auto* output = static_cast<__nv_bfloat16*>(args.output);
    for (int tile = warp; tile < Tokens / 8 * (F / 8); tile += Threads / 32) {
        const int t = tile / (F / 8) * 8 + (lane >> 2), d = tile % (F / 8) * 8 + 2 * (lane & 3);
        if (token0 + t < columns) {
            float2 sum{0, 0};
            #pragma unroll
            for (int st = 0; st < kStreams; ++st) {
                const auto v = *reinterpret_cast<const float2*>(c + up_at<Tokens>(st * F + d, t));
                sum.x += v.x;
                sum.y += v.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(output + std::size_t(token0 + t) * kHcWidth + row_begin / kStreams + d) =
                __floats2bfloat162_rn(sum.x / kStreams, sum.y / kStreams);
        }
    }
}

template <int Columns>
cudaError_t launch_down(const PackedHcRead& args, int columns, cudaStream_t stream) {
    using D = SmallDownSchedule<Columns>;
    const auto s = Scratch::of(args, columns);
    PquantS8TmaDescriptors maps{};
    maps.activation[0] = tma_map_u8(s.codes, columns, kTotal, D::kBlockTokens, D::kBlockK);
    maps.weight = tma_map_u8(reinterpret_cast<const std::uint8_t*>(args.down.codes), kRank, kTotal, D::kBlockRows, D::kBlockK);
    constexpr auto kernel = down_small<Columns>;
    const int bytes = common::prepare_shared<D::kSharedBytes, kernel, true>();
    return pdl::launch_dependent({dim3(kRank / D::kBlockRows * kParts, (columns + Columns - 1) / Columns), D::kThreads,
                                  std::size_t(bytes), stream}, kernel, maps, s.partials, columns);
}

template <int Tokens>
cudaError_t launch_up(const PackedHcRead& args, int columns, cudaStream_t stream) {
    using S = GroupedUpSchedule<Tokens>;
    constexpr auto kernel = grouped_up_kernel<Tokens>;
    const int bytes = common::prepare_shared<S::kSharedBytes, kernel, true>();
    return pdl::launch_dependent({dim3(kTotal / S::kBlockRows, (columns + Tokens - 1) / Tokens), S::kThreads,
                                  std::size_t(bytes), stream}, kernel, args, columns);
}

inline cudaError_t chain(const PackedHcRead& args, int columns, cudaStream_t stream) {
    auto status = pdl::launch_dependent({dim3(kStreams, columns), 256, 0, stream}, norm_rotate_encode, args, columns);
    if (status != cudaSuccess) return status;
    status = columns <= 16 ? launch_down<16>(args, columns, stream) : launch_down<32>(args, columns, stream);
    if (status != cudaSuccess) return status;
    status = pdl::launch_dependent({dim3(columns), kRank, 0, stream}, finish_small_down, args, columns);
    if (status != cudaSuccess) return status;
    return columns <= 16 ? launch_up<16>(args, columns, stream) : launch_up<32>(args, columns, stream);
}
}  // namespace hc_small
