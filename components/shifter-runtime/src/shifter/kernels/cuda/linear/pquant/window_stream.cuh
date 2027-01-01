#pragma once
#include "shifter/recipes/types/cuda/native/core/pdl.cuh"
#include "shifter/kernels/cuda/common/cuda/mma.cuh"
#include "shifter/kernels/cuda/linear/pquant/a16.cuh"
#include "shifter_quant/cuda/pipeline.cuh"
#include <type_traits>

// Window projections by blocks that stay on their SM and stream weight tiles into shared memory: the next tile loads
// while this one is multiplied, and the first tiles load before the kernel ahead has ended. `channel_bf16_window`
// starts a new block for every tile instead, which pays a launch and a round trip to memory for each wave of tiles.
namespace shifter_native::ops::detail {
inline constexpr int kWindowTileRows = 16, kWindowColumns = 8;
template<int Columns = kWindowColumns> using WindowPartial = float[kWindowTileRows][Columns];

// Four INT8 codes of a word as two BF16 pairs (codes 0 and 1, codes 2 and 3), exact. The exponent byte of 128 over a
// code's low seven bits is 128 plus those bits, over its sign bit alone it is 128, or 256 for a negative code: the
// difference is the code. Byte permutes and a BF16x2 subtract run at full rate, int-to-float conversions do not.
__device__ __forceinline__ void channel_codes_bf16x4(unsigned four, unsigned& low, unsigned& high) {
    constexpr unsigned kExponent = 0x43434343u;
    const unsigned value = four & 0x7f7f7f7fu, sign = four & 0x80808080u;
    const auto pair = [&](unsigned select) {
        const unsigned a = __byte_perm(value, kExponent, select), b = __byte_perm(sign, kExponent, select);
        const __nv_bfloat162 r = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
        return *reinterpret_cast<const unsigned*>(&r);
    };
    low = pair(0x4140u);
    high = pair(0x4342u);
}
__device__ __forceinline__ void group_barrier(int id, int threads) {
    asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void request(void* destination, const void* source, int bytes, std::uint64_t* barrier) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    common::cta_mbarrier_arrive_expect_tx(barrier, bytes);
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
        "r"(common::smem_addr(destination)), "l"(source), "r"(bytes), "r"(common::smem_addr(barrier)) : "memory");
}
#endif
// Without bulk copies the threads of a slot share its request: thread `id` of `threads` asks for every sixteenth byte run of
// its own. await_requests() returns when this thread's runs are in shared memory; the slot's barrier covers the others'.
__device__ __forceinline__ void request_shared(void* destination, const void* source, int bytes, int id, int threads) {
    #pragma unroll 4
    for (int at = id * 16; at < bytes; at += threads * 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"(common::smem_addr(static_cast<char*>(destination) + at)), "l"(static_cast<const char*>(source) + at));
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void await_requests() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
// channel_bf16_window's product for one warp: 256 columns of 16 rows against eight activation columns.
template<int K, class Activation>
__device__ __forceinline__ void window_product(const unsigned char* codes, Activation activation, int warp, int tokens,
                                               float (&c)[4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, k0 = warp * 256 + 16 * t;
    const bool live = g < tokens;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const auto wa = *reinterpret_cast<const uint4*>(codes + g * K + k0 + 64 * s);
        const auto wb = *reinterpret_cast<const uint4*>(codes + (g + 8) * K + k0 + 64 * s);
        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0;
        if (live) {
            const __nv_bfloat16* xs = activation(g) + k0 + 64 * s;
            x0 = *reinterpret_cast<const uint4*>(xs);
            x1 = *reinterpret_cast<const uint4*>(xs + 8);
        }
        const unsigned a[4] = {wa.x, wa.y, wa.z, wa.w}, b[4] = {wb.x, wb.y, wb.z, wb.w};
        const unsigned x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            unsigned a0, a1, a2, a3;        // rows g and g + 8: codes 4m, 4m + 1, then 4m + 2, 4m + 3
            channel_codes_bf16x4(a[m], a0, a2);
            channel_codes_bf16x4(b[m], a1, a3);
            common::mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, x[2 * m], x[2 * m + 1]);
        }
    }
}
template<int Columns>
__device__ __forceinline__ void keep(float (&partial)[kWindowTileRows][Columns], const float (&c)[4], int first = 0) {
    const int lane = threadIdx.x & 31, g = lane >> 2, col = first + 2 * (lane & 3);
    *reinterpret_cast<float2*>(&partial[g][col]) = make_float2(c[0], c[1]);
    *reinterpret_cast<float2*>(&partial[g + 8][col]) = make_float2(c[2], c[3]);
}
template<int K>
__device__ __forceinline__ float output_scale(const __nv_bfloat16* scales, int row) {
    return __bfloat162float(scales[std::int64_t(row / 128) * (128 + K) + row % 128]);
}

template<int K>
struct WindowStreamShared {
    static constexpr int kTileBytes = kWindowTileRows * K, kGroupWarps = K / 256;
    __nv_bfloat16 x[kWindowColumns][K];
    unsigned char ring[2][kTileBytes];       // one slot for each half of the warps; spent codes make room for partial sums
    std::uint64_t full[2];
};

// `channel_bf16_window` for up to 32 columns, the same products in the same order. Each pass takes eight columns over the
// codes a slot holds. The sums of a pass stay in registers until the last one has spent the codes.
template<int K, int Passes, class Output, class Epilogue>
__global__ __launch_bounds__(K / 4, 1) void channel_window_stream(PquantOperands p, Output out, Epilogue ep) {
#if SHIFTER_NATIVE_HAS_TMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using Shared = WindowStreamShared<K>;
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<Shared*>(storage);
    constexpr int kGroup = K / 8;
    const int id = threadIdx.x, group = id / kGroup, gid = id % kGroup, G = gridDim.x, tiles = p.rows / kWindowTileRows;
    if (!id) {
        common::cta_mbarrier_init(&s.full[0], 1);
        common::cta_mbarrier_init(&s.full[1], 1);
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();
    const auto fetch = [&](int tile) {
        request(s.ring[group], p.codes + std::int64_t(tile) * Shared::kTileBytes, Shared::kTileBytes, &s.full[group]);
    };
    int tile = blockIdx.x + group * G;
    if (!gid && tile < tiles) fetch(tile);
    pdl::wait_for_dependencies();            // the codes do not depend on the kernel before this one, the activations do
    if (!id) pdl::trigger_dependents();
    if (p.rotated) {                         // the last four stages of rotate_h512_bf16: a warp takes 512 values of a column
        #pragma unroll 1
        for (int n = id / 32; n < p.tokens * (K / 512); n += K / 128) {
            const int t = n / (K / 512), at = n % (K / 512) * 512 + id % 32;
            float v[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = p.rotated[std::int64_t(t) * K + at + 32 * i];
            #pragma unroll
            for (int stride = 1; stride < 16; stride *= 2)
                #pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (!(i & stride)) {
                        const float a = v[i], b = v[i + stride];
                        v[i] = a + b;
                        v[i + stride] = a - b;
                    }
            #pragma unroll
            for (int i = 0; i < 16; ++i) s.x[t][at + 32 * i] = __float2bfloat16_rn(v[i] * 0.04419417382415922f);
        }
    } else {
        #pragma unroll 1
        for (int t = 0; t < min(p.tokens, kWindowColumns); ++t)
            *reinterpret_cast<uint2*>(&s.x[t][4 * id]) = *reinterpret_cast<const uint2*>(p.x + std::int64_t(t) * K + 4 * id);
    }
    __syncthreads();
    #pragma unroll 1
    for (unsigned round = 0; tile < tiles; ++round, tile += 2 * G) {
        common::cta_mbarrier_wait(&s.full[group], round & 1u);
        constexpr int kColumns = Passes * kWindowColumns;
        float c[Passes][4] = {};
        window_product<K>(s.ring[group], [&](int t) { return s.x[t]; }, gid / 32, p.tokens, c[0]);
        #pragma unroll
        for (int i = 1; i < Passes; ++i) {
            const int first = i * kWindowColumns;
            if (first < p.tokens)
                window_product<K>(s.ring[group], [&](int t) { return p.x + std::int64_t(first + t) * K; }, gid / 32, p.tokens - first, c[i]);
        }
        auto* partial = reinterpret_cast<WindowPartial<kColumns>*>(s.ring[group]);
        group_barrier(1 + group, kGroup);
        #pragma unroll
        for (int i = 0; i < Passes; ++i) keep(partial[gid / 32], c[i], i * kWindowColumns);
        group_barrier(1 + group, kGroup);
        if (gid < kWindowTileRows) {
            const int row = tile * kWindowTileRows + gid;
            const float scale = output_scale<K>(p.scales, row);
            #pragma unroll 1
            for (int first = 0; first < p.tokens; first += kWindowColumns) {
                float v[kWindowColumns];
                #pragma unroll
                for (int t = 0; t < kWindowColumns; ++t) {
                    float sum = 0.f;
                    #pragma unroll
                    for (int w = 0; w < Shared::kGroupWarps; ++w) sum += partial[w][gid][first + t];
                    v[t] = sum * scale;
                }
                linear_finish_row(out, ep, row, first, v, min(kWindowColumns, p.tokens - first));
            }
        }
        group_barrier(1 + group, kGroup);
        if (!gid && tile + 2 * G < tiles) fetch(tile + 2 * G);
    }
#endif
}

// False if this card or shape does better with a block a tile.
template<int K>
bool channel_window_stream_supported(const void* codes, int rows, int tokens) {
#if SHIFTER_NATIVE_HAS_TMA
    int device, major, sms;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return pdl::supported(major * 10) && tokens <= 4 * kWindowColumns && rows / kWindowTileRows >= 2 * sms &&
           reinterpret_cast<std::uintptr_t>(codes) % 16 == 0;
#else
    return false;
#endif
}

template<int K, class Output, class Epilogue>
bool launch_channel_window_stream(PquantOperands p, Output out, Epilogue ep, cudaStream_t stream) {
#if SHIFTER_NATIVE_HAS_TMA
    int device, sms;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    constexpr int bytes = sizeof(WindowStreamShared<K>);
    static_assert(bytes <= 101376, "the smallest shared memory of a card with grid dependencies");
    if (!channel_window_stream_supported<K>(p.codes, p.rows, p.tokens)) return false;
    const auto kernel = p.tokens <= kWindowColumns ? channel_window_stream<K, 1, Output, Epilogue> :
        p.tokens <= 2 * kWindowColumns ? channel_window_stream<K, 2, Output, Epilogue> : channel_window_stream<K, 4, Output, Epilogue>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    CUDA_CHECK(pdl::launch_dependent({dim3(sms), dim3(K / 4), bytes, stream}, kernel, p, out, ep));
    return true;
#else
    return false;
#endif
}
}
