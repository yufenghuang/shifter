#pragma once

#include "shifter_quant/hip/memory.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shifter_native::ops::common {

// gfx12 has no asynchronous global-to-LDS copy exposed to HIP. The cp.async family is
// therefore a synchronous copy through registers: commit and wait become no-ops, and the
// callers' existing __syncthreads() publishes the data. Results are identical; overlap of
// copy and compute is recovered in the native kernels that replace the hot paths.

namespace pipeline_detail {
template <int Bytes>
__device__ __forceinline__ void copy(void* destination, const void* source) {
    if constexpr (Bytes == 16) {
        *static_cast<uint4*>(destination) = *static_cast<const uint4*>(source);
    } else if constexpr (Bytes == 8) {
        *static_cast<uint2*>(destination) = *static_cast<const uint2*>(source);
    } else {
        *static_cast<unsigned*>(destination) = *static_cast<const unsigned*>(source);
    }
}

template <int Bytes>
__device__ __forceinline__ void copy_zfill(void* destination, const void* source, int valid) {
    if (valid >= Bytes) {
        copy<Bytes>(destination, source);
        return;
    }
    auto* out      = static_cast<unsigned char*>(destination);
    const auto* in = static_cast<const unsigned char*>(source);
    if (valid <= 0) {
        if constexpr (Bytes == 16) *static_cast<uint4*>(destination) = make_uint4(0, 0, 0, 0);
        else if constexpr (Bytes == 8) *static_cast<uint2*>(destination) = make_uint2(0, 0);
        else *static_cast<unsigned*>(destination) = 0;
        return;
    }
#pragma unroll
    for (int i = 0; i < Bytes; ++i) out[i] = i < valid ? in[i] : 0;
}
} // namespace pipeline_detail

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async supports 4, 8, or 16 bytes");
    static_assert(Policy != Cache::cg || Bytes == 16, "cp.async.cg requires a 16-byte copy");
    pipeline_detail::copy<Bytes>(smem_dst, gmem_src);
}

// Copy one vector and hint at the following bytes of the same K stream.
__device__ __forceinline__ void cp_async_l2_256(void* dst, const void* src) {
    pipeline_detail::copy<16>(dst, src);
}

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async_zfill(void* smem_dst, const void* gmem_src,
                                               int src_bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16,
                  "cp_async_zfill supports 4, 8, or 16 bytes");
    static_assert(Policy != Cache::cg || Bytes == 16, "cp.async.cg requires a 16-byte copy");
    pipeline_detail::copy_zfill<Bytes>(smem_dst, gmem_src, src_bytes);
}

template <Cache Policy>
__device__ __forceinline__ void cp_async_cache_hint(void* destination, const void* source,
                                                    int valid_bytes, std::uint64_t) {
    pipeline_detail::copy_zfill<16>(destination, source, valid_bytes);
}

__device__ __forceinline__ void cp_commit() {}

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "cp_wait group count must fit the PTX immediate");
}

template <int Bytes>
__device__ __forceinline__ void pipe_copy(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "pipe_copy supports 4, 8, or 16 bytes");
    pipeline_detail::copy<Bytes>(smem_dst, gmem_src);
}

__device__ __forceinline__ void pipe_commit() {}

template <int Groups>
__device__ __forceinline__ void pipe_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "pipe_wait group count must fit the PTX immediate");
}

// CTA mbarriers without transaction counts are emulated in LDS (cuda_compat.cuh).
// Tensor-memory-accelerator loads and transaction barriers exist only on SM90+ builds
// (SHIFTER_NATIVE_HAS_TMA). The HIP backend compiles the SM86 path, so these are never
// reached; they trap if a host plan selects them by mistake.
__device__ __forceinline__ void cta_mbarrier_init(std::uint64_t* barrier, std::uint32_t arrivals) {
    shifter_hip_compat::mbarrier_init(smem_addr(barrier), arrivals);
}
__device__ __forceinline__ void cta_mbarrier_wait(std::uint64_t* barrier, std::uint32_t phase) {
    shifter_hip_compat::mbarrier_wait(smem_addr(barrier), phase);
}
__device__ __forceinline__ void cta_mbarrier_arrive(std::uint64_t* barrier) {
    shifter_hip_compat::mbarrier_arrive(smem_addr(barrier));
}
__device__ __forceinline__ void cta_mbarrier_arrive_expect_tx(std::uint64_t*, std::uint32_t) { __builtin_trap(); }
__device__ __forceinline__ void cta_mbarrier_fence_init() { __syncthreads(); }
__device__ __forceinline__ void tma_load_2d(void*, const CUtensorMap*, int, int, std::uint64_t*) { __builtin_trap(); }
__device__ __forceinline__ void tma_load_3d(void*, const CUtensorMap*, int, int, int, std::uint64_t*) { __builtin_trap(); }
__device__ __forceinline__ void tma_load_4d(void*, const CUtensorMap*, int, int, int, int, std::uint64_t*) { __builtin_trap(); }

} // namespace shifter_native::ops::common
