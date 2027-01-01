// A list of weights read into the on-die cache with a bounded number of bytes in flight.
//
// The card's memory streams at its full rate with about 256 KB in flight (16 blocks of 4 waves, 8 loads of 512 bytes a wave: 630
// of 640 GB/s), and a small dependent load of another kernel then takes 0.19 us instead of 0.15. With the megabytes that an
// unpaced read-ahead puts into the queues the same load takes 2 to 4 us (hip/mem.hip). So this read may run beside kernels that
// depend on the latency of small loads: the recurrent update, the mixers, the router and the gather.
//
// The kernel waits for what is in front of it, reports its blocks done at once (nothing behind it reads what it writes: it writes
// nothing) and then reads.
#include "shifter/kernels/hip/pass/pass.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace shifter_native::ops::pass {
namespace {
constexpr int Lists = ReadAhead::kLists, Chunk = 512;
struct StreamList {
    const char* p[Lists];
    unsigned end[Lists];      // chunks up to and including this entry
};
static_assert(sizeof(StreamList) == Lists * 12);
typedef unsigned u4 __attribute__((ext_vector_type(4)));

// Far: the lines go to the 64 MB cache only; the 8 MB L2 in front of it keeps the activations of the kernels running beside.
template<int Depth, bool Far> __device__ __forceinline__ void ask(const char* base, unsigned at) {
    u4 v;
    if constexpr (Far)
        asm volatile("global_load_b128 %0, %1, %2 th:TH_LOAD_NT_RT\n\ts_wait_loadcnt %3" : "=&v"(v) : "v"(at), "s"(base), "n"(Depth - 1) : "memory");
    else
        asm volatile("global_load_b128 %0, %1, %2\n\ts_wait_loadcnt %3" : "=&v"(v) : "v"(at), "s"(base), "n"(Depth - 1) : "memory");
}

template<class Chain, int Depth, bool Far>
__global__ __launch_bounds__(128) void stream_ahead(StreamList s, unsigned total, unsigned delay, R4dTail) {
    if constexpr (Chain::on) {
        r4d_chain_wait_vec();
        r4d_chain_done();
    }
    if (delay) {
        const unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < delay) __builtin_amdgcn_s_sleep(4);
    }
    const unsigned waves = gridDim.x * 4, lane = (threadIdx.x & 31) * 16;
    const unsigned wave = __builtin_amdgcn_readfirstlane(blockIdx.x * 4 + threadIdx.x / 32);
    int k = 0;
    unsigned begin = 0, end = s.end[0];
    const char* base = s.p[0];
    for (unsigned c = wave; c < total; c += waves) {
        while (c >= end) { begin = end; ++k; end = s.end[k]; base = s.p[k]; }
        ask<Depth, Far>(base + static_cast<size_t>(c - begin) * Chunk, lane);
    }
    asm volatile("s_wait_loadcnt 0x0" ::: "memory");
}

// A diagnostic link (the experiment's): one wave polls the chain's counter and logs every change with its time, so the true end of every
// link is known even where a long read-ahead in front hides it from the packet processor's stamps.
// Run r of 36: log + r * 4096 = {id, ticks, entries, start}, then {time << 32 | blocks done since this launch was issued}.
constexpr unsigned SampleRuns = 36, SampleWords = 4096, SampleCount = 256 * SampleWords;
__global__ __launch_bounds__(32) void chain_sampler(unsigned long long* log, unsigned ticks, R4dTail) {
    const R4dChainRec* rec = r4d_chain_rec();
    if (threadIdx.x || !rec) return;
    unsigned long long* const ctr = rec->ctr;
    const unsigned long long target = rec->target;
    const unsigned long long run = __hip_atomic_fetch_add(log + SampleCount, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) % SampleRuns;
    volatile unsigned long long* out = log + run * SampleWords;
    out[2] = 0;
    const unsigned long long t0 = wall_clock64();
    unsigned long long now = t0;
    unsigned long long last = ~0ull;
    unsigned n = 0;
    bool counted = false;
    while ((now = wall_clock64()) - t0 < ticks && n < SampleWords - 4) {
        const unsigned long long v = __hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (n && v == last) continue;
        if (v >= target && !counted) { counted = true; __hip_atomic_fetch_add(ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); }
        last = v;
        out[4 + n++] = (now - t0) << 32 | ((v - target) & 0xffffffffull);
    }
    if (!counted) {
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
        __hip_atomic_fetch_add(ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    out[0] = 0; out[1] = ticks; out[3] = t0;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    out[2] = n;
}
} // namespace

hipError_t sample_chain(int layer, hipStream_t stream) {
    static const int at = [] { const char* e = std::getenv("SHIFTER_SAMPLE"); return e ? std::atoi(e) : -1; }();
    if (layer != at) return hipSuccess;
    static unsigned long long* const log = [] () -> unsigned long long* {
        const char* path = std::getenv("SHIFTER_SAMPLE_OUT");
        const std::size_t bytes = (std::size_t(SampleCount) + 8) * 8;
        void *host = nullptr, *device = nullptr;
        if (!path || hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) return nullptr;
        std::memset(host, 0, bytes);
        if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) return nullptr;
        std::thread([=] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if (std::FILE* f = std::fopen(path, "wb")) { std::fwrite(host, 1, bytes, f); std::fclose(f); }
            }
        }).detach();
        return static_cast<unsigned long long*>(device);
    }();
    if (!log) return hipSuccess;
    return R4D_EMIT(stream, chain_sampler, dim3(1), dim3(32), 0, log, 90000u) ? hipErrorLaunchFailure : hipSuccess;
}

void ReadAhead::add(const void* weight, std::size_t bytes) {
    if (!weight || bytes < Chunk || lists == kLists) return;
    from[lists] = weight;
    chunks[lists++] = unsigned(bytes / Chunk);
}

hipError_t read_ahead(const ReadAhead& list, hipStream_t stream) {
    if (!list.lists) return hipSuccess;
    StreamList s{};
    unsigned total = 0;
    for (int i = 0; i < Lists; ++i) {
        if (i < list.lists) { s.p[i] = static_cast<const char*>(list.from[i]); total += list.chunks[i]; }
        s.end[i] = total;
    }
    R4D_BESIDE(stream);
    // 16 blocks of 4 waves with 4 loads of 512 bytes each in flight.
    return R4D_EMIT(stream, (stream_ahead<r4dchain, 4, false>), dim3(16), dim3(128), 0, s, total, list.delay_us * 100u) ? hipErrorLaunchFailure
                                                                                                                      : hipSuccess;
}
} // namespace shifter_native::ops::pass
