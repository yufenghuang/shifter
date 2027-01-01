#include "hip/hip_runtime.h"
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/kernels/hip/linear/pquant/a8.h"
#include "shifter/kernels/hip/linear/pquant/a16.cuh"
#include "shifter/kernels/hip/common/numeric/hadamard.cuh"
#include <hip/hip_cooperative_groups.h>
#include "shifter/recipes/types/hip/native/core/device_capabilities.h"
namespace shifter_native::ops::detail {
// Each domain owns its represented BF16 pre-scale. Rotation rounds to BF16
// before the existing post-rotation CI and flat A8 quantization.
template<int K>
__global__ __launch_bounds__(256,1) void quantize_balanced_h512_a8(
    PquantOperands p,PquantA8Workspace a,PquantDomains domains,
    const __hip_bfloat16* signs,const __hip_bfloat16* pre_scales,int compact_domain_rows
#ifdef SHIFTER_BALANCED_PREPARE_DEBUG
    ,float* debug=nullptr
#endif
    ) {
    __shared__ __hip_bfloat16 rotated[K];
    __shared__ float peaks[8],scale;
    const int token=blockIdx.x,domain=blockIdx.y,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const bool compact=compact_domain_rows!=0;
    const auto* pre=pre_scales+(compact ? 2LL*(domains.begin[domain]/compact_domain_rows) : std::int64_t(domains.begin[domain]/128))*K;
    const auto* ci=compact ? pre-K : p.scales+std::int64_t(domains.begin[domain]/128)*(128+K)+128;
    for(int base=warp*512;base<K;base+=4096){
        float values[16];
        signed_h512_warp<512>([&](int c){return __bfloat162float(p.x[std::int64_t(token)*K+base+c])*__bfloat162float(pre[base+c]);},signs+base,values);
        #pragma unroll
        for(int j=0;j<16;++j)rotated[base+j*32+lane]=__float2bfloat16_rn(values[j]);
    }
    __syncthreads();
    float peak=0.f;
    for(int col=tid;col<K;col+=256)peak=fmaxf(peak,fabsf(__bfloat162float(rotated[col])*__bfloat162float(ci[col])));
    for(int off=16;off;off/=2)peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,off));
    if(!lane)peaks[warp]=peak;
    __syncthreads();
    if(!tid){float maximum=0;for(int j=0;j<8;++j)maximum=fmaxf(maximum,peaks[j]);scale=fmaxf(maximum/127.f,1.e-30f);a.scales[domain*p.tokens+token]=scale;}
    __syncthreads();
    const float inverse=1.f/scale;
    for(int col=tid;col<K;col+=256){
        const float z=__bfloat162float(rotated[col])*__bfloat162float(ci[col]);
#ifdef SHIFTER_BALANCED_PREPARE_DEBUG
        if(debug){const auto at=(std::int64_t(domain)*p.tokens+token)*K+col;debug[3*at]=__bfloat162float(rotated[col]);debug[3*at+1]=z;debug[3*at+2]=z*inverse;}
#endif
        a.codes[(std::int64_t(domain)*p.tokens+token)*K+col]=static_cast<signed char>(max(-127,min(127,__float2int_rn(z*inverse))));
    }
}

// Each warp owns complete H512 groups and retains the rounded, CI-scaled
// values until the token peak is known. Only warp maxima cross shared memory.
struct BalancedA8Transform {
    const __hip_bfloat16* signs;
    const __hip_bfloat16* pre;
    const __hip_bfloat16* post;
};

__device__ __forceinline__ float balanced_bf16_lane(uint2 packed, int lane) {
    const unsigned word = lane < 2 ? packed.x : packed.y;
    return __uint_as_float(lane % 2 ? word & 0xffff0000u : word << 16);
}

// Four neighboring BF16 values per lane permit vector loads and a single INT8
// quad store. Keep the same increasing-index order of butterfly stages.
template<int Strips>
__device__ __forceinline__ void balanced_a8_hadamard_vector(
        const __hip_bfloat16* input, BalancedA8Transform transform, int base, float (&values)[4 * Strips]) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int strip = 0; strip < Strips; ++strip) {
        const int i = base + strip * 128 + lane * 4;
        const uint2 x = *reinterpret_cast<const uint2*>(input + i);
        const uint2 pre = *reinterpret_cast<const uint2*>(transform.pre + i);
        const uint2 signs = *reinterpret_cast<const uint2*>(transform.signs + i);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = (balanced_bf16_lane(x, j) * balanced_bf16_lane(pre, j)) * balanced_bf16_lane(signs, j);
        const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
        values[strip * 4] = a + c;
        values[strip * 4 + 1] = b + d;
        values[strip * 4 + 2] = a - c;
        values[strip * 4 + 3] = b - d;
    }
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
#pragma unroll
        for (int j = 0; j < 4 * Strips; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, values[j], step);
            values[j] = (lane & step) ? other - values[j] : values[j] + other;
        }
    }
#pragma unroll
    for (int stride = 1; stride < Strips; stride *= 2) {
#pragma unroll
        for (int strip = 0; strip < Strips; ++strip) {
            if (strip & stride) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lo = strip * 4 + j, hi = lo + stride * 4;
                const float a = values[lo], b = values[hi];
                values[lo] = a + b;
                values[hi] = a - b;
            }
        }
    }
}

__device__ __forceinline__ void balanced_a8_h512_vector(
        const __hip_bfloat16* input, BalancedA8Transform transform, int base, float (&values)[16]) {
    balanced_a8_hadamard_vector<4>(input, transform, base, values);
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int strip = 0; strip < 4; ++strip) {
        const int i = base + strip * 128 + lane * 4;
        const uint2 post = *reinterpret_cast<const uint2*>(transform.post + i);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float& v = values[strip * 4 + j];
            v = __bfloat162float(__float2bfloat16_rn(v * 0.04419417382415922f)) * balanced_bf16_lane(post, j);
        }
    }
}

template<int K, int Threads, bool Vectorized>
__device__ __forceinline__ void balanced_a8_registers(
    const __hip_bfloat16* input, int tokens, PquantA8Workspace a, BalancedA8Transform transform) {
    constexpr int Warps = Threads / 32;
    constexpr int Rounds = (K / 512 + Warps - 1) / Warps;
    static_assert(K % 512 == 0 && Threads % 32 == 0 && Warps <= 32);
    const int token = blockIdx.x, domain = blockIdx.y;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float values[Rounds][16], peak = 0.f;
#pragma unroll
    for (int round = 0; round < Rounds; ++round) {
        const int base = (round * Warps + warp) * 512;
        if (base >= K) continue;
        const auto* row = input + std::int64_t(token) * K;
        auto& v = values[round];
        if constexpr (Vectorized) {
            balanced_a8_h512_vector(row, transform, base, v);
        } else {
            signed_h512_warp<512>([&](int j) {
                return __bfloat162float(row[base + j]) * __bfloat162float(transform.pre[base + j]);
            }, transform.signs + base, v);
#pragma unroll
            for (int j = 0; j < 16; ++j)
                v[j] = __bfloat162float(__float2bfloat16_rn(v[j])) *
                       __bfloat162float(transform.post[base + j * 32 + lane]);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
    }
    __shared__ float warp_peaks[Warps];
    for (int offset = 16; offset; offset /= 2)
        peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, offset));
    if (lane == 0) warp_peaks[warp] = peak;
    __syncthreads();
    peak = lane < Warps ? warp_peaks[lane] : 0.f;
    for (int offset = 16; offset; offset /= 2)
        peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, offset));
    const float scale = fmaxf(__shfl_sync(0xffffffffu, peak, 0) / 127.f, 1.e-30f);
    if (threadIdx.x == 0) a.scales[domain * tokens + token] = scale;
    const float inverse = 1.f / scale;
    auto* dest = a.codes + (std::int64_t(domain) * tokens + token) * K;
#pragma unroll
    for (int round = 0; round < Rounds; ++round) {
        const int base = (round * Warps + warp) * 512;
        if (base >= K) continue;
        const auto code = [&](int j) {
            return max(-127, min(127, __float2int_rn(values[round][j] * inverse)));
        };
        if constexpr (Vectorized) {
#pragma unroll
            for (int strip = 0; strip < 4; ++strip) {
                unsigned packed = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    packed |= (static_cast<unsigned>(code(strip * 4 + j)) & 255u) << (8 * j);
                *reinterpret_cast<unsigned*>(dest + base + strip * 128 + lane * 4) = packed;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j)
                dest[base + j * 32 + lane] = static_cast<signed char>(code(j));
        }
    }
}

template<int K, int Threads, bool Vectorized = false>
__global__ void quantize_balanced_h512_a8_registers(
    PquantOperands p, PquantA8Workspace a, PquantDomains domains,
    const __hip_bfloat16* signs, const __hip_bfloat16* pre_scales, int compact_domain_rows) {
    const int domain = blockIdx.y;
    const int first_row = domains.begin[domain];
    const auto* pre = pre_scales + (compact_domain_rows ? 2LL * (first_row / compact_domain_rows)
                                                        : std::int64_t(first_row / 128)) * K;
    const auto* ci = compact_domain_rows ? pre - K : p.scales + std::int64_t(first_row / 128) * (128 + K) + 128;
    balanced_a8_registers<K, Threads, Vectorized>(p.x, p.tokens, a, {signs, pre, ci});
}

struct BalancedA8Transforms {
    BalancedA8Transform values[6];
};

template<int K, int Threads>
__global__ void quantize_grouped_balanced_a8(const __hip_bfloat16* input, int tokens,
                                             PquantA8Workspace a, BalancedA8Transforms transforms) {
    balanced_a8_registers<K, Threads, true>(input, tokens, a, transforms.values[blockIdx.y]);
}

// Separate warps compute the low butterfly stages of one H512 group.
// Shared memory combines their high stages before the cooperative peak pass.
template<int K, int Parts, int GroupsPerBlock>
__global__ void quantize_balanced_h512_a8_cooperative(
        const __hip_bfloat16* input, int tokens, PquantA8Workspace a,
        BalancedA8Transforms transforms, float* peaks) {
    constexpr int Groups = K / 512, PartSize = 512 / Parts, Strips = PartSize / 128;
    const int token = blockIdx.x, domain = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile = warp / Parts, part = warp % Parts;
    const int group = blockIdx.y * GroupsPerBlock + tile;
    const int base = group * 512 + part * PartSize;
    const int start = base + lane * 4, plane = domain * tokens + token;
    const auto transform = transforms.values[domain];
    __shared__ float shared_tiles[GroupsPerBlock][Parts][PartSize];
    auto& transformed = shared_tiles[tile];
    float values[Strips * 4];
    balanced_a8_hadamard_vector<Strips>(input + std::int64_t(token) * K, transform, base, values);
#pragma unroll
    for (int j = 0; j < Strips * 4; ++j)
        transformed[part][lane * 4 + (j / 4) * 128 + j % 4] = values[j];
    __syncthreads();

    float peak = 0.f;
#pragma unroll
    for (int strip = 0; strip < Strips; ++strip) {
        const int column = lane * 4 + strip * 128;
        const uint2 post = *reinterpret_cast<const uint2*>(transform.post + start + strip * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = column + j;
            const float a = transformed[0][i], b = transformed[1][i];
            float v = part & 1 ? a - b : a + b;
            if constexpr (Parts == 4) {
                const float c = transformed[2][i], d = transformed[3][i];
                const float high = part & 1 ? c - d : c + d;
                v = part & 2 ? v - high : v + high;
            }
            v = __bfloat162float(__float2bfloat16_rn(v * 0.04419417382415922f)) *
                balanced_bf16_lane(post, j);
            values[strip * 4 + j] = v;
            peak = fmaxf(peak, fabsf(v));
        }
    }

    // Non-negative IEEE float bit patterns are ordered as unsigned integers.
    peak = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(peak)));
    if (lane == 0) peaks[(plane * Groups + group) * Parts + part] = peak;
    cooperative_groups::this_grid().sync();

    peak = 0.f;
    for (int i = lane; i < Groups * Parts; i += 32)
        peak = fmaxf(peak, peaks[plane * Groups * Parts + i]);
    peak = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(peak)));
    const float scale = fmaxf(peak / 127.f, 1.e-30f);
    if (group == 0 && threadIdx.x == 0) a.scales[plane] = scale;
    const float inverse = 1.f / scale;
    auto* output = a.codes + std::int64_t(plane) * K + start;
#pragma unroll
    for (int strip = 0; strip < Strips; ++strip) {
        unsigned code = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int value = max(-127, min(127, __float2int_rn(values[strip * 4 + j] * inverse)));
            code |= (static_cast<unsigned>(value) & 255u) << (8 * j);
        }
        *reinterpret_cast<unsigned*>(output + strip * 128) = code;
    }
}

template<int K>
bool launch_balanced_h512_a8_cooperative(
        const __hip_bfloat16* input, int tokens, PquantA8Workspace a, int domains,
        BalancedA8Transforms transforms, MemoryArena& ws, hipStream_t stream) {
    constexpr int Groups = K / 512, Parts = Groups > 32 ? 4 : 2;
    constexpr int GroupsPerBlock = Groups % 2 == 0 ? 2 : 1;
    constexpr int BlocksPerDomain = Groups / GroupsPerBlock, Threads = 32 * Parts * GroupsPerBlock;
    constexpr auto kernel = quantize_balanced_h512_a8_cooperative<K, Parts, GroupsPerBlock>;
    const std::size_t bytes = tokens * domains * Groups * Parts * sizeof(float);
    if (ws.capacity() - ws.used() < bytes + 255) return false;

    int device;
    CUDA_CHECK(hipGetDevice(&device));
    thread_local int cached_device = -1;
    thread_local int resident_blocks = 0;
    if (cached_device != device) {
        int supported, sm_count, blocks_per_sm = 0;
        CUDA_CHECK(hipDeviceGetAttribute(&supported, hipDeviceAttributeCooperativeLaunch, device));
        sm_count = usable_multiprocessors(device);
        if (supported)
            CUDA_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, Threads, 0));
        resident_blocks = sm_count * blocks_per_sm;
        cached_device = device;
    }
    if (resident_blocks < tokens * domains * BlocksPerDomain) return false;

    auto scratch = ws.scope();
    auto* peaks = static_cast<float*>(ws.alloc_bytes(bytes, 256).data);
    void* args[] = {&input, &tokens, &a, &transforms, &peaks};
    CUDA_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
                                          dim3(tokens, BlocksPerDomain, domains), Threads, args, 0, stream));
    return true;
}
}
