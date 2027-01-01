// Block timestamps of the routed gate/down launches, for a diagnostic build (-DROUTED_DBG). Each block's thread 0 appends
// {entry, after the chain wait, end} (the 100 MHz wall clock) to a ring in pinned host memory that routed-gate-a16-shim.cpp
// dumps to /dev/shm/routed-dbg.bin every few seconds. Empty macros otherwise, so the shipped kernels are unchanged.
#pragma once
#ifdef ROUTED_DBG
#include <hip/hip_runtime.h>
unsigned long long* routed_dbg_device_ring();  // host side, the shim
namespace routed_dbg {
constexpr unsigned kHalfEntries = 1u << 18;
__device__ unsigned g_count;
__device__ __forceinline__ unsigned long long now() { return wall_clock64(); }
__device__ __forceinline__ void put(unsigned long long* ring, unsigned base, unsigned kind, unsigned block,
                                    unsigned long long a, unsigned long long b, unsigned long long c) {
    if (!ring) return;
    const unsigned i = base + (atomicAdd(&g_count, 1u) & (kHalfEntries - 1));
    unsigned long long* e = ring + static_cast<size_t>(i) * 4;
    e[0] = a; e[1] = b; e[2] = c;
    e[3] = (1ull << 63) | (static_cast<unsigned long long>(kind) << 32) | block;
}
}  // namespace routed_dbg
#define DBG_PARAM , unsigned long long* __restrict__ dbg_ring = nullptr
#define DBG_PARAM_REQ , unsigned long long* __restrict__ dbg_ring
#define DBG_FWD , dbg_ring
#define DBG_ARG , routed_dbg_device_ring()
#define DBG_BEGIN const unsigned long long dbg_t0 = routed_dbg::now(); unsigned long long dbg_t1 = 0;
#define DBG_WAITED dbg_t1 = routed_dbg::now();
#define DBG_END(base, kind, block) if (threadIdx.x == 0) routed_dbg::put(dbg_ring, base, kind, block, dbg_t0, dbg_t1, routed_dbg::now());
#else
#define DBG_PARAM
#define DBG_PARAM_REQ
#define DBG_FWD
#define DBG_ARG
#define DBG_BEGIN
#define DBG_WAITED
#define DBG_END(base, kind, block)
#endif
