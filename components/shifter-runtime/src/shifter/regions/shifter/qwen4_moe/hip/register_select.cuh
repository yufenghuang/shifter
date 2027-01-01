// SPDX-License-Identifier: Apache-2.0
// Index block selection with the scores of a row held in registers.
// It keeps the blocks that qsa_select keeps (the 512 best, of equal ones the lower ids) and lists them in the order of their ids.
#pragma once

#include "hip/hip_runtime.h"

#include <cstdint>

namespace shifter_native::models::qwen4_moe::register_select {
namespace {
constexpr int kKeep = 512, kRatio = 4;
constexpr int kStride = kKeep * kRatio + kRatio;    // a list: 2,048 tokens, up to three of the block still open, how many are valid
constexpr int kExchanges = 64, kBand = 512;
// The pilot wants about 380 keys above its upper threshold and about 680 above its lower one, so that the 512th lies between them.
constexpr int kAboveHigh = 380, kAboveLow = 680;

__device__ __forceinline__ unsigned uniform(unsigned value) { return __builtin_amdgcn_readfirstlane(value); }
__device__ __forceinline__ unsigned lanes(bool flag) { return static_cast<unsigned>(__ballot_sync(~0u, flag)); }
__device__ __forceinline__ unsigned count(bool flag) { return static_cast<unsigned>(__popc(lanes(flag))); }

// The sum over a wave of values below 2^Bits, and in `before` the sum over the lanes below.
template<int Bits>
__device__ __forceinline__ unsigned wave_sum(unsigned value, unsigned& before) {
    unsigned total = 0;
    before = 0;
#pragma unroll
    for (int b = 0; b < Bits; ++b) {
        const unsigned set = lanes((value >> b) & 1u);
        total += static_cast<unsigned>(__popc(set)) << b;
        before += __builtin_amdgcn_mbcnt_lo(set, 0u) << b;
    }
    return total;
}

struct Shared {
    unsigned sums[kExchanges][2];       // a pair for every exchange of the waves
    unsigned by_wave[2][32];
    unsigned band[kBand], band_used;
    unsigned agreed[3];
};

struct Pair { unsigned a, b; };

template<int Waves>
struct Group {
    Shared& shared;
    int lane, wave, round = 0;

    // Two values of every wave, summed over the waves.
    __device__ __forceinline__ Pair sum(unsigned a, unsigned b) {
        if constexpr (Waves == 1) return {a, b};
        auto* slot = shared.sums[round++];
        if (lane == 0) {
            atomicAdd(slot, a);
            atomicAdd(slot + 1, b);
        }
        __syncthreads();
        return {uniform(slot[0]), uniform(slot[1])};
    }
    // The sum of a value over the waves below.
    __device__ __forceinline__ unsigned below(unsigned value, int slot) {
        if constexpr (Waves == 1) return 0;
        if (lane == 0) shared.by_wave[slot][wave] = value;
        __syncthreads();
        unsigned ignored;
        return wave_sum<13>(lane < wave ? shared.by_wave[slot][lane] : 0u, ignored);
    }
};

// One block takes one row. Lane l of wave w holds the scores of blocks (w * Slices + s) * 128 + 4 * l + c, as keys: their bits + 1, and 0 for blocks that the row does
// not see. The 512th key is found bit by bit. From four waves on, two thresholds from a quarter of the keys first narrow it down to a short band around the 512th;
// a row whose band misses it (many equal scores, or an unlucky sample) takes the search over all keys, so the pilot decides about the time only.
template<int Waves, int Slices>
__global__ __launch_bounds__(32 * Waves) void select_row(const float* __restrict__ scores, int stride, int* __restrict__ selected, int first) {
    static_assert(Waves <= 32);
    constexpr int Keys = 4 * Slices;
    __shared__ Shared shared;
    const int row = blockIdx.x, thread = threadIdx.x, lane = thread % 32, wave = thread / 32;
    const int visible = first + row + 1, complete = visible / kRatio, keep = min(complete, kKeep);
    int* const out = selected + std::size_t(row) * kStride;
    if (thread < kRatio - 1) out[keep * kRatio + thread] = thread < visible % kRatio ? complete * kRatio + thread : -1;
    if (thread == 0) out[kStride - 1] = keep * kRatio + visible % kRatio;
    for (int i = keep * kRatio + kRatio - 1 + thread; i < kStride - 1; i += 32 * Waves) out[i] = -1;
    if (complete <= kKeep) {
        for (int i = thread; i < keep * kRatio; i += 32 * Waves) out[i] = i;
        return;
    }

    const auto* quads = reinterpret_cast<const float4*>(scores + std::size_t(row) * stride);
    unsigned keys[Keys];
#pragma unroll
    for (int s = 0; s < Slices; ++s) {
        const int quad = (wave * Slices + s) * 32 + lane;
        const float4 v = 4 * quad < complete ? quads[quad] : float4{};
        const float x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) keys[4 * s + c] = 4 * quad + c < complete ? (x[c] > 0.f ? __float_as_uint(x[c]) + 1u : 1u) : 0u;
    }
    if constexpr (Waves > 1) {
        for (int i = thread; i < 2 * kExchanges; i += 32 * Waves) shared.sums[i / 2][i % 2] = 0;
        if (thread == 0) shared.band_used = 0;
        __syncthreads();
    }
    Group<Waves> group{shared, lane, wave};

    unsigned threshold = 0;             // the 512th key
    Pair at{0, 0};                      // how many keys lie above it, and how many reach it
    bool found = false;
    if constexpr (Waves >= 4) {
        const auto sample = [&](int s) { return keys[4 * s + (4 - s % 4) % 4]; };
        unsigned sampled = 0;
#pragma unroll
        for (int s = 0; s < Slices; ++s) sampled += count(sample(s) != 0);
        sampled = group.sum(sampled, 0).a;
        const unsigned rank_high = kAboveHigh * sampled / unsigned(complete), rank_low = (kAboveLow * sampled + complete - 1) / unsigned(complete);
        unsigned high = 0, low = 0;
        if (sampled >= 256 && rank_high >= 16 && rank_low > rank_high) {
            for (int bit = 30; bit >= 15; --bit) {
                const unsigned next_high = high | 1u << bit, next_low = low | 1u << bit;
                unsigned a = 0, b = 0;
#pragma unroll
                for (int s = 0; s < Slices; ++s) {
                    a += count(sample(s) >= next_high);
                    b += count(sample(s) >= next_low);
                }
                const Pair reach = group.sum(a, b);
                if (reach.a >= rank_high) high = next_high;
                if (reach.b >= rank_low) low = next_low;
            }
            unsigned a = 0, b = 0;
#pragma unroll
            for (int i = 0; i < Keys; ++i) {
                a += count(keys[i] >= high);
                b += count(keys[i] >= low);
            }
            const Pair reach = group.sum(a, b);
            found = reach.a < unsigned(keep) && reach.b >= unsigned(keep) && reach.b - reach.a <= kBand;
            if (found) {
                // The keys of the band go to shared memory, where the first wave finds the one wanted.
                unsigned base = 0;
                if (lane == 0) base = atomicAdd(&shared.band_used, b - a);
                base = uniform(base);
#pragma unroll
                for (int s = 0; s < Slices; ++s) {
                    unsigned mask = 0, before;
#pragma unroll
                    for (int c = 0; c < 4; ++c) mask |= unsigned(keys[4 * s + c] >= low && keys[4 * s + c] < high) << c;
                    const unsigned mine = wave_sum<3>(__popc(mask), before);
                    unsigned place = base + before;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        if (mask >> c & 1u) shared.band[place++] = keys[4 * s + c];
                    base += mine;
                }
                __syncthreads();
                if (wave == 0) {
                    const unsigned size = reach.b - reach.a, need = keep - reach.a;
                    unsigned band[kBand / 32];
#pragma unroll
                    for (int j = 0; j < kBand / 32; ++j) band[j] = unsigned(32 * j + lane) < size ? shared.band[32 * j + lane] : 0u;
                    // All keys of the band share the bits above the first one in which its ends differ.
                    const int top = 31 - __clz(low ^ (high - 1));
                    unsigned best = top < 0 ? low : low >> top >> 1 << top << 1;
                    for (int bit = top; bit >= 0; --bit) {
                        const unsigned next = best | 1u << bit;
                        unsigned reached = 0;
#pragma unroll
                        for (int j = 0; j < kBand / 32; ++j) reached += count(band[j] >= next);
                        if (reached >= need) best = next;
                    }
                    unsigned above = 0, reached = 0;
#pragma unroll
                    for (int j = 0; j < kBand / 32; ++j) {
                        above += count(band[j] > best);
                        reached += count(band[j] >= best);
                    }
                    if (lane == 0) {
                        shared.agreed[0] = best;
                        shared.agreed[1] = reach.a + above;
                        shared.agreed[2] = reach.a + reached;
                    }
                }
                __syncthreads();
                threshold = uniform(shared.agreed[0]);
                at = {uniform(shared.agreed[1]), uniform(shared.agreed[2])};
            }
        }
    }
    if (!found) {
        for (int bit = 30; bit >= 0; --bit) {
            const unsigned next = threshold | 1u << bit;
            unsigned a = 0;
#pragma unroll
            for (int i = 0; i < Keys; ++i) a += count(keys[i] >= next);
            if (group.sum(a, 0).a >= unsigned(keep)) threshold = next;
        }
        unsigned a = 0, b = 0;
#pragma unroll
        for (int i = 0; i < Keys; ++i) {
            a += count(keys[i] > threshold);
            b += count(keys[i] >= threshold);
        }
        at = group.sum(a, b);
    }

    // Of the keys equal to the 512th only the first ones may fit.
    const unsigned wanted = keep - at.a;
    const bool all_equal = at.b - at.a == wanted;
    unsigned taken = 0;
    if (!all_equal) {
        unsigned equal = 0;
#pragma unroll
        for (int i = 0; i < Keys; ++i) equal += count(keys[i] == threshold);
        taken = group.below(equal, 0);
    }
    const unsigned sure = threshold + !all_equal;
    unsigned masks[Slices], winners = 0;
#pragma unroll
    for (int s = 0; s < Slices; ++s) {
        unsigned mask = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) mask |= unsigned(keys[4 * s + c] >= sure) << c;
        if (!all_equal) {
            unsigned equal = 0, before;
#pragma unroll
            for (int c = 0; c < 4; ++c) equal |= unsigned(keys[4 * s + c] == threshold) << c;
            const unsigned mine = wave_sum<3>(__popc(equal), before);
            unsigned rank = taken + before;
#pragma unroll
            for (int c = 0; c < 4; ++c)
                if (equal >> c & 1u) mask |= unsigned(rank++ < wanted) << c;
            taken += mine;
        }
        masks[s] = mask;
        winners += __popc(mask);
    }
    unsigned ignored;
    unsigned written = group.below(wave_sum<7>(winners, ignored), 1);
#pragma unroll
    for (int s = 0; s < Slices; ++s) {
        unsigned before;
        const unsigned mine = wave_sum<3>(__popc(masks[s]), before);
        unsigned place = written + before;
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (masks[s] >> c & 1u) {
                const int token = (((wave * Slices + s) * 32 + lane) * 4 + c) * kRatio;
                reinterpret_cast<int4*>(out)[place++] = make_int4(token, token + 1, token + 2, token + 3);
            }
        written += mine;
    }
}

constexpr int kMaxBlocks = 65536;

// `scores`: rows of `stride` floats, a multiple of four. Row r belongs to the token first + r.
void launch(const float* scores, int stride, int blocks, int rows, int* selected, int first, hipStream_t stream) {
    const auto run = [&]<int Waves, int Slices>() { select_row<Waves, Slices><<<rows, 32 * Waves, 0, stream>>>(scores, stride, selected, first); };
    if (blocks <= 1024) run.template operator()<1, 8>();
    else if (blocks <= 1536) run.template operator()<1, 12>();
    else if (blocks <= 2048) run.template operator()<1, 16>();
    else if (blocks <= 3072) run.template operator()<2, 12>();
    else if (blocks <= 4096) run.template operator()<2, 16>();
    else if (blocks <= 6144) run.template operator()<4, 12>();
    else if (blocks <= 8192) run.template operator()<4, 16>();
    else if (blocks <= 12288) run.template operator()<8, 12>();
    else if (blocks <= 16384) run.template operator()<8, 16>();
    else if (blocks <= 24576) run.template operator()<16, 12>();
    else if (blocks <= 32768) run.template operator()<16, 16>();
    else if (blocks <= 49152) run.template operator()<32, 12>();
    else run.template operator()<32, 16>();
}
} // namespace
} // namespace shifter_native::models::qwen4_moe::register_select
