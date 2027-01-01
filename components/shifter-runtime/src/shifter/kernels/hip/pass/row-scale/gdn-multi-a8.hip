// Multi-row (2..8 decode rows) SQ8 GDN projections: the same packed weight fragments and signed-H512
// INT8 arithmetic as the width-one kernels, with the rows placed in the matrix operation's row slots
// so the weights are read once for the whole step (the width-one kernels fill slot 0 only).
//
// Radiance's int8 fragment multiply is D[slot][weight row] = sum_k A[slot][k] * W[k][weight row]
// over 16 slots: lane (L & 15) feeds activation slot (L & 15) and receives accumulator element j of
// weight row (L & 15) for slot j (lanes below 16 carry slots 0..7). Each slot is a decode row with
// its own activation scale (row-int8.cuh).
//
// Changed for Shifter: weights are read from the one resident copy, which lies in rows; one activation scale a row and INT32 sums over the
// whole K instead of a scale per 128 columns and FP32 sums over them.
#include <hip/hip_runtime.h>
#include <utility>
#include <hip/hip_bf16.h>
#include "prepare-v.cuh"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "../gdn-place.cuh"

#include <cstdint>
#include <cstdlib>

namespace {
constexpr int Group = 128, MaxRows = 16, Waves = 4, Threads = Waves * 32, RowsPerTile = 16;
using B = __hip_bfloat16;
// An accumulator slot as the integer it is. By value: a bit cast of the vector's element itself reads element 0 whatever the index.
__device__ __forceinline__ int sum_of(float slot) { return __builtin_bit_cast(int, slot); }

// QKV/z: N=12288, K=2048. A wave owns a 16-row weight tile over the whole K. Every workgroup
// rotates and quantises the step's rows into LDS (as the width-one kernel does for its row).
constexpr int InWidth = 2048, InRows = 12288;

#ifndef GDN_IN_RING
#define GDN_IN_RING 12
#endif
// The weights are constants of the model, so the first kRing supertiles of the wave's tile (32 bytes a lane each, 1 KB a
// wave) are requested BEFORE the wait on the launch in front: they arrive while the hyperconnection read is still running
// and the K loop starts with them in registers. Each consumed stage is replaced by the one kRing steps on, so a lane keeps
// kRing requests in flight to the end.
// MR: 8 or 16 rows. The matrix operation has sixteen row slots; lanes 16 to 31 hold the sums of slots 8 to 15. Sixteen rows take blocks of
// twice the waves, so that as many weight tiles stay resident beside twice the codes.
template<class Chain, bool Tiled, int MR>
__global__ __launch_bounds__(MR / 8 * Threads) void gdn_sq8_in_a8_multi(
    const uint16_t* input, const int8_t* signs, const uint8_t* packed, const B* row_scales,
    B* output, B* gates, unsigned rows, R4dTail) {
    using namespace r4d_fp8;
    constexpr int kRing = GDN_IN_RING, kSteps = InWidth / kSuperK, kChunks = (kSteps + kRing - 1) / kRing;
    static_assert(kRing <= kSteps && shifter_row_int8::kFitsInt32<InWidth>);
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int row = (blockIdx.x * (MR / 8 * Waves) + wave) * RowsPerTile;
    const auto* weight = GdnPlace<Tiled>::base(packed, row, InWidth, lane);
    Stage8 ring[kRing];
    #pragma unroll
    for (int s = 0; s < kRing; ++s) ring[s] = stage8_load(weight + GdnPlace<Tiled>::step(s), true);
    const int own = lane % RowsPerTile, first_slot = lane / RowsPerTile * 8;
    const float row_scale = first_slot < MR ? __bfloat162float(row_scales[row + own]) : 0.f;
    if constexpr (Chain::on) r4d_chain_wait();
    __shared__ __align__(16) int8_t codes[MR * InWidth];
    __shared__ float scales[MR], peaks[MR][InWidth / 512];
    // Four rows at a time: a wave holds their rotated values until the rows' peaks are known.
    #pragma unroll 1
    for (int t = 0; t < static_cast<int>(rows); t += MR / 2)
        shifter_gdn_out_a8::prepare_rows<4, InWidth>(input, InWidth, signs, codes, scales, peaks, t + wave / Waves * 4, 1, wave % Waves, rows);
    __syncthreads();

    const unsigned slot = frag_c(lane);
    const bool live = slot < rows;
    f8v integer = acc_zero();
    #pragma unroll 1
    for (int c = 0; c < kChunks; ++c) {
        #pragma unroll
        for (int idx = 0; idx < kRing; ++idx) {
            const int step = c * kRing + idx, k = step * kSuperK;
            if (step < kSteps) {
                #pragma unroll
                for (int frag = 0; frag < kSuperK / kFragK; ++frag) {
                    i2v activation = {};
                    if (live)
                        activation = *reinterpret_cast<const i2v*>(
                            codes + slot * InWidth + k + GdnPlace<Tiled>::column(frag, lane));
                    integer = mma_i8(activation, frag_of(ring[idx], frag), integer);
                }
                // The slot is refilled only after its four fragments are issued, so the new request reuses its registers
                // (a scheduler that hoists it keeps two copies of every stage and spills).
                asm volatile("" : "+v"(integer) :: "memory");
                const int next = step + kRing;
                if (next < kSteps) ring[idx] = stage8_load(weight + GdnPlace<Tiled>::step(next), true);
            }
        }
    }
    if (first_slot < MR) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = first_slot + j;
            if (static_cast<unsigned>(t) < rows)
                *(row < 8192 ? output + static_cast<size_t>(t) * 8192 + row + own : gates + static_cast<size_t>(t) * 4096 + row - 8192 + own) =
                    __float2bfloat16_rn(shifter_row_int8::scaled_dot(sum_of(integer[j]), scales[t], row_scale));
        }
    }
    if constexpr (Chain::on) r4d_chain_done();
}

// Output projection: N=2048, K=4096 over the codes and the row scales ([rows]) the producer's epilogue wrote.
// A workgroup owns a 16-row weight tile; its waves split the K groups and reduce through LDS.
constexpr int OutWidth = 4096, OutRows = 2048, OutGroups = OutWidth / Group;

// The wave's whole weight share is 16 supertiles (groups wave, wave + 4, ... of 128 columns, two 64-column steps each: 512 bytes
// a lane), requested together. The first `Pre` of them are requested BEFORE the wait on the launch in front, so those bytes of
// the 8.4 MB projection arrive while the recurrent update runs; measured at width 8, all sixteen (GDN_OUT_PREFETCH=1) only move
// the time into the recurrent update (it is bound by the state's traffic, so the weights' bytes lengthen it by as much as the out
// kernel gains). A few of them are read in the update's tail, where its memory traffic thins out. The default requests them all
// right behind the wait; SHIFTER_GDN_OUT_PRE (0, 2, 4, 8, 16) picks the count at launch.
#ifndef GDN_OUT_PREFETCH
#define GDN_OUT_PREFETCH 0
#endif
// Slack > 0 (SHIFTER_GDN_OUT_SLACK, in blocks; default 32, 0 requests them after the full wait): the rest of the weights are
// requested when at most `Slack` blocks of the launches in front are still unfinished, not after the wait for all of them, so
// they arrive while the last blocks of the recurrent update run (its memory traffic thins out there) and not before them (where
// they lengthen it). Engine, widths 4 and 8 (step3-tracker.md rows 128-129): 16, 32 and 64 are alike; 32 is the default.
template<int Slack>
__device__ __forceinline__ void chain_wait_slack() {
    const R4dChainRec* r = r4d_chain_rec();
    if (!r) return;
    if (threadIdx.x == 0) {
        const unsigned long long target = r->target;
        unsigned long long* ctr = r->ctr;
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + Slack < target) __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
}

// Pace > 0: the weights are requested `Pace` supertiles a wave at a time, the next ones when those have arrived. The whole
// projection asked for at once is 8.4 MB in the memory queues, and every small load of the recurrent update in front (its rows,
// its heads' meeting point) then waits behind them; 1 to 2 MB in flight keep the memory as busy.
template<class Chain, bool Tiled, int Pre, int Slack, int Pace = 0, int MR = 8>
__global__ __launch_bounds__(Threads) void gdn_sq8_out_a8_multi(
    const int8_t* input, const float* input_scales, const uint8_t* packed, const B* row_scales,
    B* output, unsigned rows, unsigned delay_ticks, R4dTail) {
    using namespace r4d_fp8;
    constexpr int kStages = OutGroups / Waves * (Group / kSuperK);
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int base_row = blockIdx.x * RowsPerTile;
    const auto* weight = GdnPlace<Tiled>::base(packed, base_row, OutWidth, lane);
    Stage8 stage[kStages];
    const auto request = [&]<int Lo, int Hi>() {
        #pragma unroll
        for (int gi = 0; gi < OutGroups / Waves; ++gi)
            #pragma unroll
            for (int step = 0; step < Group / kSuperK; ++step) {
                const int index = gi * (Group / kSuperK) + step;
                if (index >= Lo && index < Hi) {
                    const int k = (wave + gi * Waves) * Group + step * kSuperK;
                    stage[index] = stage8_load(weight + GdnPlace<Tiled>::step(k / kSuperK), true);
                }
            }
    };
    request.template operator()<0, Pre>();
    // The rows' scales are the only bytes this kernel would otherwise read from the card's memory behind the wait. A small cold read
    // among streamed reads can be held back by the memory controller for 10 us, and one such block ends the launch that much late.
    float early_scale = __bfloat162float(row_scales[base_row + threadIdx.x % RowsPerTile]);
    if constexpr (Chain::on && Slack > 0) {
        chain_wait_slack<Slack>();
        // Hold the weight requests back `delay_ticks` (10 ns each) after the slack condition holds, so that the recurrent update's
        // own loads (its state's, a few dependent round trips) are not queued behind the projection's 8.4 MB. At one sequence
        // the update is 32 blocks, so the slack condition holds as soon as it starts; the request then falls in the middle of its
        // ~28 us window, while the multiplications run (step3-tracker.md, row 137).
        if (delay_ticks) {
            if (threadIdx.x == 0) {
                const unsigned long long t0 = wall_clock64();
                while (wall_clock64() - t0 < delay_ticks) __builtin_amdgcn_s_sleep(4);
            }
            __syncthreads();
        }
        if constexpr (Pace > 0) {
            const auto step = [&]<int I>() {
                request.template operator()<Pre + I * Pace, Pre + (I + 1) * Pace>();
                asm volatile("s_wait_loadcnt 0x0" ::: "memory");
            };
            [&]<int... I>(std::integer_sequence<int, I...>) { (step.template operator()<I>(), ...); }(
                std::make_integer_sequence<int, (kStages - Pre + Pace - 1) / Pace>{});
        } else {
            request.template operator()<Pre, kStages>();
        }
        r4d_chain_wait();
    } else {
        if constexpr (Chain::on) r4d_chain_wait();
        request.template operator()<Pre, kStages>();
    }
    asm volatile("" : "+v"(early_scale));
    __shared__ int partial[Waves][MR][RowsPerTile];
    static_assert(shifter_row_int8::kFitsInt32<OutWidth>);
    const unsigned slot = frag_c(lane);
    const bool live = slot < rows;
    f8v integer = acc_zero();
    #pragma unroll
    for (int gi = 0; gi < OutGroups / Waves; ++gi) {
        const int group = wave + gi * Waves;
        const int base = group * Group;
        #pragma unroll
        for (int step = 0; step < Group / kSuperK; ++step) {
            const int k = base + step * kSuperK;
            #pragma unroll
            for (int frag = 0; frag < kSuperK / kFragK; ++frag) {
                i2v activation = {};
                if (live)
                    activation = *reinterpret_cast<const i2v*>(
                        input + static_cast<size_t>(slot) * OutWidth + k + GdnPlace<Tiled>::column(frag, lane));
                integer = mma_i8(activation, frag_of(stage[gi * (Group / kSuperK) + step], frag), integer);
            }
        }
        // The next group's activation reads stay behind this group's multiplies (hoisted, they hold sixteen groups of operands).
        asm volatile("" : "+v"(integer) :: "memory");
#ifdef R4D_CHAIN_LOG
        if (gi == 0 || gi == 2 || gi == 5) { asm volatile("s_wait_loadcnt 0x0" ::: "memory"); r4d_chain_log_point(gi == 0 ? 0 : gi == 2 ? 1 : 2); }
#endif
    }
    if (lane / RowsPerTile * 8 < MR) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) partial[wave][lane / RowsPerTile * 8 + j][lane % RowsPerTile] = sum_of(integer[j]);
    }
    r4d_chain_log_point(3);
    __syncthreads();
    const unsigned row = threadIdx.x % RowsPerTile;
    #pragma unroll
    for (unsigned t = threadIdx.x / RowsPerTile; t < MR; t += Threads / RowsPerTile) {
        if (t >= rows) break;
        int sum = 0;
        #pragma unroll
        for (int w = 0; w < Waves; ++w) sum += partial[w][t][row];
        const int channel = base_row + row;
        output[static_cast<size_t>(t) * OutRows + channel] =
            __float2bfloat16_rn(shifter_row_int8::scaled_dot(sum, input_scales[t], early_scale));
    }
    if constexpr (Chain::on) r4d_chain_done();
}

// A strided weight read into the on-die cache: `len` bytes at byte `skip` of each of `count` chunks (`pitch` bytes apart) of the
// weight at `base`, with plain loads (they allocate in the 64 MB Infinity Cache; the persistent kernels' non-temporal loads hit
// those lines). Nothing is written. Chained form: the blocks count themselves done at once (nothing behind this launch reads
// what it writes), so the launches behind it do not wait for the reads; `delay` (microseconds) holds the reads back so the
// latency-bound kernels it runs beside get their first loads through before the memory system fills.
// The GDN input projection's weight is 768 chunks of 32 KB (one 16-row tile a wave, step s of the K loop at byte 1024 s): the
// bytes worth staging are the steps behind the register ring, which are the ones requested after the wait.
template<class Chain>
__global__ __launch_bounds__(256) void xlayer_prefetch(const uint4* base, unsigned count, unsigned pitch, unsigned skip,
                                                       unsigned len, unsigned delay, R4dTail) {
    if constexpr (Chain::on) {
        r4d_chain_wait_vec();
        r4d_chain_done();
    }
    if (delay) {
        const unsigned long long t0 = wall_clock64();
        while (wall_clock64() - t0 < static_cast<unsigned long long>(delay) * 100ull) __builtin_amdgcn_s_sleep(8);
    }
    const unsigned words = len / 16, pitch_words = pitch / 16, skip_words = skip / 16;
    const unsigned total = count * words, stride = gridDim.x * 256u;
    unsigned acc = 0;
    // One flat grid-stride run over the chunks' words (a single chunk is the plain contiguous read).
    #pragma unroll 4
    for (unsigned w = blockIdx.x * 256u + threadIdx.x; w < total; w += stride) {
        const unsigned c = w / words, i = w - c * words;
        const uint4 v = base[static_cast<size_t>(c) * pitch_words + skip_words + i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    asm volatile("" :: "v"(acc));
}
} // namespace

namespace row_scale {}
using namespace row_scale;
namespace row_scale {
int emit_xlayer_prefetch(RadStream stream, bool chain, const void* base, unsigned count, unsigned pitch, unsigned skip,
                         unsigned len, unsigned blocks, unsigned delay) {
    if (!base || (reinterpret_cast<std::uintptr_t>(base) & 15u) || ((pitch | skip | len) & 15u) || count < 1 ||
        skip + len > pitch || blocks < 1 || blocks > 1024) return RAD_E_INVAL;
    const dim3 grid(blocks), block(256);
    const uint4* words = static_cast<const uint4*>(base);
    if (chain)
        return R4D_EMIT(stream, (xlayer_prefetch<r4dchain>), grid, block, 0, words, count, pitch, skip, len, delay);
    return R4D_EMIT(stream, (xlayer_prefetch<R4dUnchained>), grid, block, 0, words, count, pitch, skip, len, delay);
}

int emit_gdn_sq8_in_a8_multi(RadStream stream, bool chain, const uint16_t* input,
                             const int8_t* signs, const uint8_t* packed, const B* scales,
                             B* output, B* gates, unsigned rows, bool tiled) {
    if (rows < 1 || rows > MaxRows) return RAD_E_SHAPE;
    const int wide = rows > 8 ? 2 : 1;
    const dim3 grid(InRows / (RowsPerTile * Waves * wide)), block(Threads * wide);
#define GDN_IN_EMIT(C, T) wide == 2 ? GDN_IN_ROWS(C, T, 16) : GDN_IN_ROWS(C, T, 8)
#define GDN_IN_ROWS(C, T, MR) R4D_EMIT(stream, (gdn_sq8_in_a8_multi<C, T, MR>), grid, block, 0, input, signs, packed, scales, output, gates, rows)
    if (!chain) return tiled ? (GDN_IN_EMIT(R4dUnchained, true)) : (GDN_IN_EMIT(R4dUnchained, false));
    return tiled ? (GDN_IN_EMIT(r4dchain, true)) : (GDN_IN_EMIT(r4dchain, false));
#undef GDN_IN_ROWS
#undef GDN_IN_EMIT
}

// `delay_us`: microseconds the weight requests wait (see the kernel), plus 100 times the supertiles a wave requests at a time (0: all of
// them); 0 is the plain projection.
template <bool Tiled>
int emit_gdn_sq8_out_a8_multi_dly(RadStream stream, bool chain, const int8_t* input, const float* input_scales, const uint8_t* packed,
                                  const B* row_scales, B* output, unsigned rows, unsigned delay_us) {
    if (rows < 1 || rows > MaxRows || delay_us > 1000) return RAD_E_SHAPE;
    const dim3 grid(OutRows / RowsPerTile), block(Threads);
    const unsigned pace = delay_us / 100u, delay_ticks = delay_us % 100u * 100u;
#define GDN_OUT_EMIT(C, S, P) R4D_EMIT(stream, (gdn_sq8_out_a8_multi<C, Tiled, 0, S, P>), grid, block, 0, input, input_scales, packed, row_scales, \
                                       output, rows, delay_ticks)
    if (rows > 8)
        return chain ? R4D_EMIT(stream, (gdn_sq8_out_a8_multi<r4dchain, Tiled, 0, 32, 0, 16>), grid, block, 0, input, input_scales, packed, row_scales, output, rows, delay_ticks)
                     : R4D_EMIT(stream, (gdn_sq8_out_a8_multi<R4dUnchained, Tiled, 0, 0, 0, 16>), grid, block, 0, input, input_scales, packed, row_scales, output, rows, delay_ticks);
    if (!chain) return GDN_OUT_EMIT(R4dUnchained, 0, 0);
    return pace == 0 ? GDN_OUT_EMIT(r4dchain, 32, 0) : pace == 1 ? GDN_OUT_EMIT(r4dchain, 32, 1) : pace == 2 ? GDN_OUT_EMIT(r4dchain, 32, 2)
         : pace == 4 ? GDN_OUT_EMIT(r4dchain, 32, 4) : GDN_OUT_EMIT(r4dchain, 32, 8);
#undef GDN_OUT_EMIT
}
} // namespace row_scale
