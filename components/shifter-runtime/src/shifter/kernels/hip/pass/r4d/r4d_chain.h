// Modified for Shifter: R4dTail marks a kernel that reads the record.
// r4d_chain.h -- a chained launch's wait and completion (RadKernelChainFn, abi/rad_abi.h).
//
// Between two dependent kernels on one queue the packet processor waits for the first to finish
// before it launches the second (the AQL barrier bit): on 4x R9700, ~1.3 ms of a 14 ms DFlash2 step
// on the 31B. A chained launch drops the bit. The engine writes a record into the
// kernel's argument slot, and the kernel waits for its queue's completion counter to reach the
// blocks issued before it, then adds its own blocks as they finish. A kernel's chained form
// (`CHAIN` true) brackets its body with r4d_chain_wait / r4d_chain_done; the plain form never reads
// the record, so a launch from outside the engine (r4d_selftest, rad-kbench) is untouched.
//
// Every block must reach r4d_chain_done exactly once, so a kernel whose blocks return early keeps
// its body in a __device__ function called from the chained wrapper.
//
// The wait's acquire has to cover every read behind it, and an agent-scope fence does not: it
// invalidates the vector caches, while a load whose address every lane shares is a scalar load,
// served from the scalar data cache. A GEMM reads its rows' scales that way, the routed kernels
// their counts and offsets, the head its activation (r4dchain_lm_wmma, 16 words a load). What that
// cache holds is what a launch read from the same arena address a layer earlier. The packet
// processor's acquire empties it when it launches the kernel, which is before the kernels in front
// have written; r4d_chain_wait therefore empties it behind the fence itself (r4d_chain_acquire).
// With the packets' acquire on, a probe of 1024-block readers saw one launch in 1800 read a stale
// value without it.
#pragma once
#include <hip/hip_runtime.h>
#include "rad_abi.h"

/* A kernel template's chain parameter, for a kernel that brackets its own body: `r4dchain`
 * instantiates the chained form and puts the name the backend knows a chained kernel by into the
 * instantiation's symbol, R4dUnchained the plain form. */
struct r4dchain     { static constexpr bool on = true; };
struct R4dUnchained { static constexpr bool on = false; };

struct R4dChainRec {
    unsigned long long  magic, target;
    unsigned long long* ctr;
    unsigned long long  check;
};

// The last parameter of a kernel that waits and signals by the record. It carries nothing: the record lies at byte RAD_CHAIN_KARG_OFF of
// the launch's argument slot, written there by whoever submits (aql/radiance/device/aql.cpp, or core/launch_fences.cpp behind HIP).
enum class R4dTail : unsigned char { };

// The record, or null where it is not the engine's. Read from the argument segment (scalar loads)
// at both ends of the kernel, so nothing is held across the body: a register-heavy body (the
// split-KV decode attention) would otherwise pay for the pointer.
__device__ __forceinline__ const R4dChainRec* r4d_chain_rec() {
#ifdef SHIFTER_HIP_NO_RECORDS   // nobody writes one in this build, and its place may lie on an unmapped page behind HIP's own arguments
    return nullptr;
#endif
    const R4dChainRec* r = (const R4dChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                RAD_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    const unsigned long long* ctr = r->ctr;
    if (magic != RAD_CHAIN_MAGIC ||
        check != (magic ^ target ^ (unsigned long long)(uintptr_t)ctr ^ RAD_CHAIN_CHECK))
        return nullptr;
    return r;
}

#ifdef R4D_CHAIN_LOG
/* Diagnostic builds (-DR4D_CHAIN_LOG=TAG, one tag a library): while a sampler launch keeps a log open (the words behind the
 * counter: log address, count at its start, magic), thread 0 of every block writes the time it begins to wait, the time its wait
 * ends and the time it is done, 32 bytes a block at log[tag][blocks in front + block]. */
constexpr unsigned long long kR4dLogMagic = 0x53484946544c4f47ull;
constexpr unsigned kR4dLogBlocks = 2048;
__device__ __forceinline__ void r4d_chain_log(int word) {
    if (threadIdx.x) return;
    const unsigned long long now = wall_clock64();
    const R4dChainRec* r = (const R4dChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() + RAD_CHAIN_KARG_OFF);
    if (r->magic != RAD_CHAIN_MAGIC) return;
    unsigned long long* const ctr = r->ctr;
    const unsigned long long magic = __hip_atomic_load(ctr + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (magic != kR4dLogMagic) return;
    unsigned long long* const log = (unsigned long long*)__hip_atomic_load(ctr + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned long long base = __hip_atomic_load(ctr + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned long long at = r->target - base + blockIdx.x + (unsigned long long)blockIdx.y * gridDim.x;
    if (at >= kR4dLogBlocks) return;
    volatile unsigned long long* const e = log + ((unsigned long long)(R4D_CHAIN_LOG) * kR4dLogBlocks + at) * 4;
    e[word] = now;
    // Where the block's first wave runs: shader engine, array, workgroup processor, SIMD (hardware register HW_ID1).
    const unsigned id = __builtin_amdgcn_s_getreg(23 | 0 << 6 | 31 << 11);
    const unsigned place = (id >> 18 & 7) << 7 | (id >> 16 & 1) << 6 | (id >> 10 & 15) << 2 | (id >> 8 & 3);
    if (word != 1) e[3] = (unsigned long long)(gridDim.x * gridDim.y) << 32 | (unsigned long long)place << 16 | (r->target - base);
}
/* A wave's own time at a point of the body: word `wave` of the block's entry under tag 1 (no library uses that tag). */
__device__ __forceinline__ void r4d_chain_log_wave() {
    if (threadIdx.x & 31) return;
    const unsigned long long now = wall_clock64();
    const R4dChainRec* r = (const R4dChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() + RAD_CHAIN_KARG_OFF);
    if (r->magic != RAD_CHAIN_MAGIC) return;
    unsigned long long* const ctr = r->ctr;
    if (__hip_atomic_load(ctr + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != kR4dLogMagic) return;
    unsigned long long* const log = (unsigned long long*)__hip_atomic_load(ctr + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned long long base = __hip_atomic_load(ctr + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned long long at = r->target - base + blockIdx.x;
    if (at >= kR4dLogBlocks || (threadIdx.x >> 5) > 3) return;
    volatile unsigned long long* const e = log + (1ull * kR4dLogBlocks + at) * 4;
    e[threadIdx.x >> 5] = now;
}
/* Wave 0's time at up to four points of the body: word `at_word` of the block's entry under tag 1. */
__device__ __forceinline__ void r4d_chain_log_point(int at_word) {
    if (threadIdx.x) return;
    const unsigned long long now = wall_clock64();
    const R4dChainRec* r = (const R4dChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() + RAD_CHAIN_KARG_OFF);
    if (r->magic != RAD_CHAIN_MAGIC) return;
    unsigned long long* const ctr = r->ctr;
    if (__hip_atomic_load(ctr + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != kR4dLogMagic) return;
    unsigned long long* const log = (unsigned long long*)__hip_atomic_load(ctr + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned long long base = __hip_atomic_load(ctr + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const unsigned long long at = r->target - base + blockIdx.x;
    if (at >= kR4dLogBlocks) return;
    volatile unsigned long long* const e = log + (1ull * kR4dLogBlocks + at) * 4;
    e[at_word] = now;
}
#else
__device__ __forceinline__ void r4d_chain_log_point(int) {}
__device__ __forceinline__ void r4d_chain_log(int) {}
__device__ __forceinline__ void r4d_chain_log_wave() {}
#endif

// Before the first read of an operand: one lane waits for the counter to reach the target.
// Every resident block polls the same word, so a wide kernel launched behind a long one (a GEMM
// behind a junction's all-reduce) would put hundreds of loads into one L2 channel every few dozen
// clocks for as long as the wait lasts, slowing whatever else that channel serves. The first
// R4D_CHAIN_FAST polls are ~64 clocks apart, the rest R4D_CHAIN_SLOW x 64: a long wait ends at most
// that much late and puts 1/R4D_CHAIN_SLOW of the load on the channel.
//
// A grid of a few blocks puts little on the channel however often it polls, and a decode step is
// mostly such grids behind one another (a reduction's four blocks, a quantiser's, a router's
// seventeen), each ending its wait up to a slow period late: so up to R4D_CHAIN_TINY blocks keep
// the fast period for the whole wait and up to R4D_CHAIN_SMALL poll every R4D_CHAIN_MID x 64 clocks,
// which is at most the load a 256-block grid puts there at the slow period. Qwen3.8-Flash-Next at
// tp 2, chain 3 with coupling, ~670 dependent launches a verify pass: -0.32% a step; every grid at
// 8 or 4 instead of 16 gave -0.16% and -0.25% for two and four times the polls of the wide ones.
#ifndef R4D_CHAIN_FAST
#define R4D_CHAIN_FAST 8
#endif
#ifndef R4D_CHAIN_SLOW
#define R4D_CHAIN_SLOW 16
#endif
/* The acquire behind a chained wait: the vector caches by the fence, the scalar data cache by
 * hand, which the fence leaves (see the head of this file). Every wave, for the compute unit it
 * runs on. The compiler does not track inline-asm s_dcache_inv as an SMEM op and inserts no wait
 * before later scalar loads, so drain kmcnt explicitly before any scalar load runs. */
__device__ __forceinline__ void r4d_chain_acquire(bool scalar = true) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (scalar) {
#if defined(__GFX12__)
        asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__)
        asm volatile("s_gl1_inv\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#else
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    }
}

#ifndef R4D_CHAIN_TINY
#define R4D_CHAIN_TINY 16
#endif
#ifndef R4D_CHAIN_SMALL
#define R4D_CHAIN_SMALL 64
#endif
#ifndef R4D_CHAIN_MID
#define R4D_CHAIN_MID 4
#endif
// ---- The kernel's own code, kept near while its blocks wait (ours).
// A decode pass runs each kernel for a few microseconds and then streams tens of megabytes of weights through the 8 MB L2, so the next
// time the kernel runs its 10 to 38 KB of code are no longer there, nor in the 32 KB instruction cache two compute units share: its
// waves then stop at every few lines of code for a read from the card's memory. Two remedies, both during and at the end of the wait:
//   R4D_CODE_WARM   the first wave of a few blocks reads one byte of every line of the code (as data) when it begins to wait and every
//                   few microseconds while it waits, so the code stays in the L2;
//   R4D_CODE_AHEAD  every block's first wave asks for the code behind the wait into the instruction cache when the wait ends.
// The extent of the code is the kernel descriptor's prefetch size (128-byte lines, at most 255), which the compiler sets to the code size.
#ifndef R4D_CODE_WARM
#define R4D_CODE_WARM 0
#endif
#ifndef R4D_CODE_AHEAD
#define R4D_CODE_AHEAD 0
#endif
struct R4dCode { const unsigned char* at; unsigned lines; };
__device__ __forceinline__ R4dCode r4d_code_extent() {
    const char* const packet = (const char*)__builtin_amdgcn_dispatch_ptr();
    const char* const kd = *(const char* const*)(packet + 32);                 // hsa_kernel_dispatch_packet_t::kernel_object
    const long long entry = *(const long long*)(kd + 16);                      // kernel_code_entry_byte_offset
    const unsigned rsrc3 = *(const unsigned*)(kd + 44);                        // compute_pgm_rsrc3, INST_PREF_SIZE in bits 11:4
    const unsigned long long at = (unsigned long long)kd + entry;
    const unsigned long long lo = (unsigned)__builtin_amdgcn_readfirstlane((int)(unsigned)at);
    const unsigned long long hi = (unsigned)__builtin_amdgcn_readfirstlane((int)(unsigned)(at >> 32));
    return {(const unsigned char*)(hi << 32 | lo), (unsigned)__builtin_amdgcn_readfirstlane((int)(rsrc3 >> 4 & 255u))};
}
// One wave: a byte of each line.
__device__ __forceinline__ void r4d_code_touch(const R4dCode& c) {
    const unsigned lane = threadIdx.x & 31;
    #pragma unroll 1
    for (unsigned k = 0; k < c.lines; k += 32)
        if (k + lane < c.lines) {
            unsigned v;
            asm volatile("global_load_u8 %0, %1, %2" : "=&v"(v) : "v"((k + lane) * 128u), "s"(c.at) : "memory");
        }
    asm volatile("s_wait_loadcnt 0x0" ::: "memory");
}
template <int KB> __device__ __forceinline__ void r4d_code_ahead() {
    if constexpr (KB >= 4)  asm volatile("s_prefetch_inst_pc_rel 0x0, null, 31");
    if constexpr (KB >= 8)  asm volatile("s_prefetch_inst_pc_rel 0x1000, null, 31");
    if constexpr (KB >= 12) asm volatile("s_prefetch_inst_pc_rel 0x2000, null, 31");
    if constexpr (KB >= 16) asm volatile("s_prefetch_inst_pc_rel 0x3000, null, 31");
    if constexpr (KB >= 20) asm volatile("s_prefetch_inst_pc_rel 0x4000, null, 31");
    if constexpr (KB >= 24) asm volatile("s_prefetch_inst_pc_rel 0x5000, null, 31");
    if constexpr (KB >= 28) asm volatile("s_prefetch_inst_pc_rel 0x6000, null, 31");
}

// The wait itself; `Scalar` false leaves the scalar data cache alone (see r4d_chain_wait_vec).
template <bool Scalar>
__device__ __forceinline__ void r4d_chain_wait_impl() {
    const R4dChainRec* r = r4d_chain_rec();
    if (!r) return;
    r4d_chain_log(0);
#if R4D_CODE_WARM
    if (blockIdx.x < R4D_CODE_WARM && threadIdx.x < 32) {
        // This wave polls with all its lanes and touches the code every 4 us of waiting.
        const R4dCode code = r4d_code_extent();
        const unsigned long long target = r->target;
        unsigned long long* const ctr = r->ctr;
        r4d_code_touch(code);
        unsigned long long t0 = wall_clock64();
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(1);
            const unsigned long long now = wall_clock64();
            if (now - t0 > 400) { r4d_code_touch(code); t0 = now; }
        }
    } else
#endif
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        const unsigned long long target = r->target;
        unsigned long long* ctr = r->ctr;
        const unsigned nblk = gridDim.x * gridDim.y * gridDim.z;
        int n = 0;
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            if (n < R4D_CHAIN_FAST) {
                __builtin_amdgcn_s_sleep(1);
                ++n;
            } else if (nblk <= R4D_CHAIN_TINY) {
                __builtin_amdgcn_s_sleep(1);
            } else if (nblk <= R4D_CHAIN_SMALL) {
                __builtin_amdgcn_s_sleep(R4D_CHAIN_MID);
            } else {
                __builtin_amdgcn_s_sleep(R4D_CHAIN_SLOW);
            }
        }
    }
    __syncthreads();
#if R4D_CODE_AHEAD
    r4d_code_ahead<R4D_CODE_AHEAD>();
#endif
    r4d_chain_acquire(Scalar);
    r4d_chain_log(1);
}

// The wait every kernel uses unless it has been shown not to need the scalar half of the acquire.
#ifdef R4D_CHAIN_SURVEY_NO_SCALAR
// Audit builds only (tests/chain_scalar_audit.py): every wait skips the instruction, so the audit
// lists the kernels that do scalar loads behind it.
__device__ __forceinline__ void r4d_chain_wait() { r4d_chain_wait_impl<false>(); }
#else
__device__ __forceinline__ void r4d_chain_wait() { r4d_chain_wait_impl<true>(); }
#endif

// The wait of a kernel that reads nothing a launch in front wrote through a scalar load: no
// operand or scale of it is a value all lanes share and the compiler loads through the scalar
// data cache. Then the fence's vector-cache acquire is all the wait needs and `s_dcache_inv`
// (a scalar-cache flush and the refetch of every kernel argument after it) is left out. The
// kernel's instantiations all have to be free of such loads: tests/chain_scalar_audit.py
// compiles every unit and fails on a kernel that skips the instruction and has one, and
// R4D_CHAIN_SCINV_ALWAYS builds the library with the instruction behind every wait again.
#ifdef R4D_CHAIN_SCINV_ALWAYS
__device__ __forceinline__ void r4d_chain_wait_vec() { r4d_chain_wait_impl<true>(); }
#else
__device__ __forceinline__ void r4d_chain_wait_vec() { r4d_chain_wait_impl<false>(); }
#endif

// Returns the validated counter pointer directly from the kernarg segment so r4d_chain_done()
// never re-loads r->ctr through a merged pointer register behind the acquire.
__device__ __forceinline__ unsigned long long* r4d_chain_ctr_checked() {
#ifdef SHIFTER_HIP_NO_RECORDS
    return nullptr;
#endif
    const R4dChainRec* r = (const R4dChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                RAD_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    unsigned long long* const ctr = r->ctr;
    if (magic != RAD_CHAIN_MAGIC ||
        check != (magic ^ target ^ (unsigned long long)(uintptr_t)ctr ^ RAD_CHAIN_CHECK))
        return nullptr;
    return ctr;
}

// After the block's last write: release, then one add a block.
__device__ __forceinline__ void r4d_chain_done() {
    unsigned long long* const ctr = r4d_chain_ctr_checked();
    if (!ctr) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    r4d_chain_log(2);
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        __hip_atomic_fetch_add(ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

/* A chained launch only at steps of up to 32 token rows: above that the waiting blocks hold room
 * a wide predecessor needs. */
constexpr long long kR4dChainMaxRows = 32;
inline bool r4d_chain_rows_ok(long long rows) { return rows <= kR4dChainMaxRows; }
