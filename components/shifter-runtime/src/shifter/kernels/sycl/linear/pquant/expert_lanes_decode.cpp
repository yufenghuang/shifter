#include "shifter/kernels/sycl/linear/pquant/expert_lanes_decode.h"

#include "shifter/kernels/sycl/common/dependency.h"

#include <sycl/ext/intel/esimd.hpp>

#include <bit>
#include <stdexcept>

// See expert_lanes_decode.h. The lane layout (moe_prefill_esimd.cpp) stores a block of 16 weight rows as, per 128-column
// iteration, a few dwords per row arranged [dword][row in block]; one 64-byte block load therefore yields the same dword
// of sixteen rows, and a 16-fold replicated codebook in SLM turns every lookup into a conflict-free gather whose result is
// one VNNI dword (four INT8 weights) of the DPAS B operand. The activation tokens are the DPAS A operand (repeat count 4),
// so a thread produces up to four tokens x sixteen rows per DPAS.
//
// A work-group handles one path (all its threads share the expert), so the codebook copy in SLM is made once per group.
namespace shifter_native::ops::sycl_backend {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using BF = sycl::ext::oneapi::bfloat16;
using u32x16 = simd<std::uint32_t, 16>;

constexpr int kRepeat = 4;                 // tokens per DPAS (the decode window holds at most four)
constexpr int kGateUpIterations = 16;      // 128-column iterations of a 2,048-column row
constexpr int kDownIterations = 4;         // ... of a 512-column row
constexpr int kGateUpSlices = 32;          // 16 gate + 16 up rows each
constexpr int kDownSlices = 64;            // 32 rows each
constexpr int kGateUpTableDwords = 256 * 16;

inline constexpr auto kCached = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};

// The expert ids of a window (the buffer holds at least 32 ints), -1 beyond `paths`.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<int, 32> load_ids(const int* experts, int paths) {
    simd<int, 32> ids = es::block_load<int, 32>(experts);
    ids.merge(simd<int, 32>(-1), simd<int, 32>(0, 1) >= paths);
    return ids;
}

// Copy `dwords` of the replicated codebook into SLM (all loads of a thread in flight before its first store).
template<int DWORDS, int THREADS>
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void fill_table(const std::uint32_t* table, int tid) {
    constexpr int kChunks = DWORDS / (64 * THREADS);
    static_assert(kChunks >= 1 && kChunks * 64 * THREADS == DWORDS, "codebook copy must divide evenly");
    simd<std::uint32_t, 64> staged[kChunks];
    #pragma unroll
    for (int i = 0; i < kChunks; ++i) staged[i] = es::block_load<std::uint32_t, 64>(table + (i * THREADS + tid) * 64);
    #pragma unroll
    for (int i = 0; i < kChunks; ++i) es::slm_block_store<std::uint32_t, 64>((i * THREADS + tid) * 256, staged[i]);
}

SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline simd<float, 16> bf16_row_scale(const std::uint16_t* scales) {
    u32x16 raw = es::block_load<std::uint16_t, 16>(scales);
    raw <<= 16;
    return raw.template bit_cast_view<float>().read();
}

// ---- gate / up (SIQ300, 12 bits per four-weight field) -------------------------------------------------------------

// Field f (0..7) of a 32-column step (dwords D0 D1 S of sixteen rows): one VNNI dword per row.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void decode_field12(
    simd<std::uint32_t, 48>& w, int f, simd<std::uint32_t, 128>& bits, const u32x16& lane4) {
    u32x16 d = w.template select<16, 1>(f < 4 ? 0 : 16);
    const u32x16 s = w.template select<16, 1>(32);
    const u32x16 offset = u32x16(d.template bit_cast_view<std::uint8_t>().template select<16, 4>(f & 3)) * 64u + lane4;
    const u32x16 magnitude = es::slm_gather<std::uint32_t, 16>(offset);
    const u32x16 x = (s >> f) & 0x01010101u;
    bits.template select<16, 1>(16 * f) = (magnitude ^ (x * 255u)) + x;
}

// R tokens per DPAS (1 or 4), KS threads splitting the 16 column iterations of one 16+16-row slice, IPW slices per work-group.
template<int R, int KS, int IPW, int PF>
sycl::event gate_up_launch(sycl::queue& queue, const std::uint32_t* packed, const std::uint32_t* table,
                           const std::uint16_t* row_scales, const std::int8_t* codes, const float* scales, int tokens,
                           const int* experts, int paths, std::uint16_t* output, const sycl::event& dependency) {
    static_assert(KS == 1 || KS == 2, "the accumulation order is fixed: two halves of the columns, added at the end");
    constexpr int T = KS * IPW, kBlockDwords = kGateUpIterations * 12 * 16, kHalf = kGateUpIterations / 2;
    constexpr int kSplitBytes = KS > 1 ? IPW * KS * R * 32 * 4 : 0;
    const std::size_t groups = (std::size_t(paths) * kGateUpSlices) / IPW;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{groups * T, T}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            es::slm_init<kGateUpTableDwords * 4 + kSplitBytes>();
            static_assert(kGateUpSlices % IPW == 0, "all threads of a work-group must share a path");
            const int tid = int(item.get_local_linear_id());
            const int slot = tid / KS, ks = tid % KS;
            const int linear = int(item.get_group_linear_id()) * IPW + slot;
            const int path = linear / kGateUpSlices, slice = linear % kGateUpSlices;
            const auto ids = load_ids(experts, paths);
            const int expert = ids[path];
            const std::uint32_t equal = es::pack_mask(ids == expert);
            if ((equal & ((1u << path) - 1u)) != 0) return;     // an earlier path owns this expert (uniform over the group)
            fill_table<kGateUpTableDwords, T>(table, tid);
            es::barrier();
            simd<float, R * 16> facc[2] = {simd<float, R * 16>(0.0f), simd<float, R * 16>(0.0f)};
            const u32x16 lane4(0, 4);
            const std::uint32_t* tile[2] = {packed + std::int64_t(expert * 64 + slice) * kBlockDwords,
                                            packed + std::int64_t(expert * 64 + 32 + slice) * kBlockDwords};
            // Results must not depend on the window size, so the sum is always (columns 0-1023) + (columns 1024-2047), each
            // accumulated in order: one thread flushes its accumulator at the half, or two threads take one half each.
            const int first = KS == 1 ? 0 : ks * kHalf, last = KS == 1 ? kGateUpIterations : first + kHalf;
            simd<float, R * 16> lo[2];
            #pragma unroll
            for (int p = 0; p < PF; ++p)
                #pragma unroll
                for (int n = 0; n < 2; ++n)
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) es::prefetch<std::uint32_t, 64>(tile[n] + (first + p) * 192 + c * 64, kCached);
            #pragma unroll 1
            for (int it = first; it < last; ++it) {
                if constexpr (KS == 1) {
                    if (it == kHalf) {
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) { lo[n] = facc[n]; facc[n] = 0.0f; }
                    }
                }
                if (PF > 0 && it + PF < last) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n)
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) es::prefetch<std::uint32_t, 64>(tile[n] + (it + PF) * 192 + c * 64, kCached);
                }
                simd<std::uint32_t, 192> w[2];
                #pragma unroll
                for (int n = 0; n < 2; ++n)
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) w[n].template select<64, 1>(64 * c) = es::block_load<std::uint32_t, 64>(tile[n] + it * 192 + c * 64);
                simd<std::int32_t, R * 16> acc[2] = {simd<std::int32_t, R * 16>(0), simd<std::int32_t, R * 16>(0)};
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    // Rows beyond `tokens` read as zero (2D block loads zero-fill outside the surface).
                    const simd<std::int8_t, R * 32> a = es::load_2d<std::int8_t, 32, R, 1>(
                        codes, 2047u, unsigned(tokens) - 1u, 2047u, unsigned(it * 128 + step * 32), 0u);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        simd<std::uint32_t, 48> ws = w[n].template select<48, 1>(48 * step);
                        simd<std::uint32_t, 128> bits;
                        #pragma unroll
                        for (int f = 0; f < 8; ++f) decode_field12(ws, f, bits, lane4);
                        acc[n] = xmx::dpas<8, R, std::int32_t, std::int32_t, std::int8_t, std::int8_t>(
                            acc[n], bits.template bit_cast_view<std::int8_t>().read(), a);
                    }
                }
                #pragma unroll
                for (int t = 0; t < R; ++t) {
                    if (t >= tokens) break;
                    const float scale = scales[t * 16 + it];
                    #pragma unroll
                    for (int n = 0; n < 2; ++n)
                        facc[n].template select<16, 1>(16 * t) += simd<float, 16>(acc[n].template select<16, 1>(16 * t)) * scale;
                }
            }
            if constexpr (KS == 1) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) facc[n] = lo[n] + facc[n];
            } else {
                // The second half is handed to the first thread through SLM.
                const int base = kGateUpTableDwords * 4 + slot * KS * R * 32 * 4;
                if (ks > 0) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) es::slm_block_store<float, R * 16>(base + (R * 32 + n * R * 16) * 4, facc[n]);
                }
                es::barrier();
                if (ks != 0) return;
                #pragma unroll
                for (int n = 0; n < 2; ++n) facc[n] = facc[n] + es::slm_block_load<float, R * 16>(base + (R * 32 + n * R * 16) * 4);
            }
            // Row scales, SwiGLU (BF16 roundings as in the row-major kernel) and one 32-byte store per token that picked the expert.
            const int row0 = slice * 16;
            const simd<float, 16> gate_scale = bf16_row_scale(row_scales + std::int64_t(expert) * 1024 + row0);
            const simd<float, 16> up_scale = bf16_row_scale(row_scales + std::int64_t(expert) * 1024 + 512 + row0);
            #pragma unroll
            for (int t = 0; t < R; ++t) {
                if (t >= tokens) break;
                const std::uint32_t hit = es::pack_mask(es::block_load<int, 8>(experts + 8 * t) == expert);
                if (hit == 0) continue;
                const int member = std::countr_zero(hit);
                simd<float, 16> gate = simd<float, 16>(simd<BF, 16>(facc[0].template select<16, 1>(16 * t) * gate_scale));
                const simd<float, 16> up = simd<float, 16>(simd<BF, 16>(facc[1].template select<16, 1>(16 * t) * up_scale));
                simd<float, 16> active = gate / (1.0f + es::exp2(gate * -1.4426950408889634f));
                active = simd<float, 16>(simd<BF, 16>(active));
                simd<BF, 16> out = active * up;
                es::block_store<std::uint16_t, 16>(output + std::size_t(8 * t + member) * 512 + row0,
                                                   out.template bit_cast_view<std::uint16_t>().read());
            }
        });
    });
}

// ---- down (SIQ350: 14 bits, SIQ425: 17 bits per field) --------------------------------------------------------------

// SIQ350: dwords D0 D1 S per step, then H0 H1 for the iteration (two high index bits per field, two steps per dword).
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void decode_field14(
    simd<std::uint32_t, 48>& ds, simd<std::uint32_t, 16>& h, int f, int step, simd<std::uint32_t, 128>& bits, const u32x16& lane4) {
    u32x16 d = ds.template select<16, 1>(f < 4 ? 0 : 16);
    const u32x16 s = ds.template select<16, 1>(32);
    u32x16 offset = u32x16(d.template bit_cast_view<std::uint8_t>().template select<16, 4>(f & 3)) * 64u + lane4;
    const int shift = 2 * f + 16 * (step & 1);        // the two high index bits, moved to bits 14-15 (x 16384 = 256 entries)
    offset += (shift <= 14 ? (h << (14 - shift)) : (h >> (shift - 14))) & 0xC000u;
    const u32x16 magnitude = es::slm_gather<std::uint32_t, 16>(offset);
    const u32x16 x = (s >> f) & 0x01010101u;
    bits.template select<16, 1>(16 * f) = (magnitude ^ (x * 255u)) + x;
}

// SIQ425: per step A0 A1 B0 B1 (first-book pair indices, low bits of the second-book pair indices), then H for the iteration.
SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline void decode_field17(
    simd<std::uint32_t, 64>& ws, simd<std::uint32_t, 16>& h, int f, int step, simd<std::uint32_t, 128>& bits, const u32x16& lane4) {
    u32x16 a = ws.template select<16, 1>(16 * (f >> 2));
    u32x16 b = ws.template select<16, 1>(32 + 16 * (f >> 2));
    const int shift = 8 * step + f;                   // ninth index bit of the second pair, moved to bit 14
    const u32x16 high = (shift <= 14 ? (h << (14 - shift)) : (h >> (shift - 14))) & 0x4000u;
    const u32x16 first = es::slm_gather<std::uint32_t, 16>(u32x16(a.template bit_cast_view<std::uint8_t>().template select<16, 4>(f & 3)) * 64u + lane4);
    const u32x16 second = es::slm_gather<std::uint32_t, 16>(u32x16(b.template bit_cast_view<std::uint8_t>().template select<16, 4>(f & 3)) * 64u + lane4 + high + 16384u);
    bits.template select<16, 1>(16 * f) = first | second;
}

template<int BITS, int R, int KS, int IPW>
sycl::event down_launch(sycl::queue& queue, const std::uint32_t* packed, const std::uint32_t* table,
                        const std::uint16_t* row_scales, const std::int8_t* codes, const float* scales,
                        const int* experts, int paths, std::uint16_t* output, const sycl::event& dependency) {
    static_assert(KS == 1 || KS == 2, "the accumulation order is fixed: two halves of the columns, added at the end");
    constexpr int T = KS * IPW, kHalf = kDownIterations / 2;
    constexpr int kTableDwords = BITS == 14 ? 1024 * 16 : 768 * 16;
    constexpr int kIterDwords = BITS * 16;            // dwords of one 128-column iteration of a 16-row block
    constexpr int kBlockDwords = kDownIterations * kIterDwords;
    constexpr int kSplitBytes = KS > 1 ? IPW * KS * R * 32 * 4 : 0;
    const std::size_t groups = (std::size_t(paths) * kDownSlices) / IPW;
    return queue.submit([&](sycl::handler& h) {
        shifter_native::ops::sycl_backend::depends(h, dependency);
        h.parallel_for(sycl::nd_range<1>{groups * T, T}, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            es::slm_init<kTableDwords * 4 + kSplitBytes>();
            static_assert(kDownSlices % IPW == 0, "all threads of a work-group must share a path");
            const int tid = int(item.get_local_linear_id());
            const int slot = tid / KS, ks = tid % KS;
            const int linear = int(item.get_group_linear_id()) * IPW + slot;
            const int path = linear / kDownSlices, slice = linear % kDownSlices;
            const auto ids = load_ids(experts, paths);
            const int expert = ids[path];
            const std::uint32_t members = es::pack_mask(ids == expert);
            if ((members & ((1u << path) - 1u)) != 0) return;   // an earlier path owns this expert (uniform over the group)
            fill_table<kTableDwords, T>(table, tid);
            es::barrier();
            int member_path[R];
            {
                std::uint32_t m = members;
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    member_path[j] = m ? std::countr_zero(m) : -1;
                    if (m) m &= m - 1;
                }
            }
            simd<float, R * 16> facc[2] = {simd<float, R * 16>(0.0f), simd<float, R * 16>(0.0f)};
            const u32x16 lane4(0, 4);
            const std::uint32_t* tile[2] = {packed + std::int64_t(expert * 128 + slice * 2) * kBlockDwords,
                                            packed + std::int64_t(expert * 128 + slice * 2 + 1) * kBlockDwords};
            const int first = KS == 1 ? 0 : ks * kHalf, last = KS == 1 ? kDownIterations : first + kHalf;
            simd<float, R * 16> lo[2];
            #pragma unroll 1
            for (int it = first; it < last; ++it) {
                if constexpr (KS == 1) {
                    if (it == kHalf) {
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) { lo[n] = facc[n]; facc[n] = 0.0f; }
                    }
                }
                simd<std::uint32_t, kIterDwords> w[2];
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    #pragma unroll
                    for (int c = 0; c < (BITS == 14 ? 3 : 4); ++c) w[n].template select<64, 1>(64 * c) = es::block_load<std::uint32_t, 64>(tile[n] + it * kIterDwords + c * 64);
                    if constexpr (BITS == 14) w[n].template select<32, 1>(192) = es::block_load<std::uint32_t, 32>(tile[n] + it * kIterDwords + 192);
                    else w[n].template select<16, 1>(256) = es::block_load<std::uint32_t, 16>(tile[n] + it * kIterDwords + 256);
                }
                simd<std::int32_t, R * 16> acc[2] = {simd<std::int32_t, R * 16>(0), simd<std::int32_t, R * 16>(0)};
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    simd<std::int8_t, R * 32> a = 0;
                    #pragma unroll
                    for (int j = 0; j < R; ++j)
                        if (member_path[j] >= 0)
                            a.template select<32, 1>(32 * j) = es::block_load<std::int8_t, 32>(codes + std::size_t(member_path[j]) * 512 + it * 128 + step * 32);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        simd<std::uint32_t, 128> bits;
                        if constexpr (BITS == 14) {
                            simd<std::uint32_t, 48> ds = w[n].template select<48, 1>(48 * step);
                            simd<std::uint32_t, 16> hh = w[n].template select<16, 1>(192 + 16 * (step >> 1));
                            #pragma unroll
                            for (int f = 0; f < 8; ++f) decode_field14(ds, hh, f, step, bits, lane4);
                        } else {
                            simd<std::uint32_t, 64> ws = w[n].template select<64, 1>(64 * step);
                            simd<std::uint32_t, 16> hh = w[n].template select<16, 1>(256);
                            #pragma unroll
                            for (int f = 0; f < 8; ++f) decode_field17(ws, hh, f, step, bits, lane4);
                        }
                        acc[n] = xmx::dpas<8, R, std::int32_t, std::int32_t, std::int8_t, std::int8_t>(
                            acc[n], bits.template bit_cast_view<std::int8_t>().read(), a);
                    }
                }
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    const float scale = member_path[j] >= 0 ? scales[member_path[j] * 4 + it] : 0.0f;
                    #pragma unroll
                    for (int n = 0; n < 2; ++n)
                        facc[n].template select<16, 1>(16 * j) += simd<float, 16>(acc[n].template select<16, 1>(16 * j)) * scale;
                }
            }
            if constexpr (KS == 1) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) facc[n] = lo[n] + facc[n];
            } else {
                const int base = kTableDwords * 4 + slot * KS * R * 32 * 4;
                if (ks > 0) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) es::slm_block_store<float, R * 16>(base + (R * 32 + n * R * 16) * 4, facc[n]);
                }
                es::barrier();
                if (ks != 0) return;
                #pragma unroll
                for (int n = 0; n < 2; ++n) facc[n] = facc[n] + es::slm_block_load<float, R * 16>(base + (R * 32 + n * R * 16) * 4);
            }
            const int row0 = slice * 32;
            const simd<float, 16> row_scale[2] = {bf16_row_scale(row_scales + std::int64_t(expert) * 2048 + row0),
                                                  bf16_row_scale(row_scales + std::int64_t(expert) * 2048 + row0 + 16)};
            #pragma unroll
            for (int j = 0; j < R; ++j) {
                if (member_path[j] < 0) continue;
                simd<std::uint16_t, 32> out;
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    simd<BF, 16> value = facc[n].template select<16, 1>(16 * j) * row_scale[n];
                    out.template select<16, 1>(16 * n) = value.template bit_cast_view<std::uint16_t>().read();
                }
                es::block_store<std::uint16_t, 32>(output + std::size_t(member_path[j]) * 2048 + row0, out);
            }
        });
    });
}

}  // namespace

bool expert_lanes_decode_supported(PackedRowEncoding encoding, int width, int rows_per_expert, int paths) {
    if (paths <= 0 || paths > 32 || paths % 8 != 0) return false;
    switch (encoding) {
        case PackedRowEncoding::SIQ300: return width == 2048 && rows_per_expert == 1024;
        case PackedRowEncoding::SIQ350:
        case PackedRowEncoding::SIQ425: return width == 512 && rows_per_expert == 2048;
        default: return false;
    }
}

sycl::event expert_gate_up_lanes(sycl::queue& queue, const std::uint32_t* packed, const std::uint32_t* table,
                                 const std::uint16_t* row_scales, A8Block input, int tokens, const int* experts,
                                 int paths, std::uint16_t* output, const sycl::event& dependency) {
    if (!expert_lanes_decode_supported(PackedRowEncoding::SIQ300, 2048, 1024, paths) || tokens != paths / 8 || tokens > kRepeat ||
        !packed || !table || !row_scales || !input.codes || !input.scales || !experts || !output)
        throw std::invalid_argument("Invalid lane-layout expert gate/up operands");
    // A one-token window has only eight experts to read: split their columns over more threads to fill the device. Every window
    // size uses the same repeat count (the compiler contracts multiply-adds differently for other shapes, which would make
    // a token's result depend on its window) and the same order of summation (see the halves in gate_up_launch).
    if (tokens == 1) return gate_up_launch<kRepeat, 2, 4, 1>(queue, packed, table, row_scales, input.codes, input.scales, tokens, experts, paths, output, dependency);
    return gate_up_launch<kRepeat, 1, 16, 1>(queue, packed, table, row_scales, input.codes, input.scales, tokens, experts, paths, output, dependency);
}

sycl::event expert_down_lanes(sycl::queue& queue, PackedRowEncoding encoding, const std::uint32_t* packed,
                              const std::uint32_t* table, const std::uint16_t* row_scales, A8Block input,
                              const int* experts, int paths, std::uint16_t* output, const sycl::event& dependency) {
    if (!expert_lanes_decode_supported(encoding, 512, 2048, paths) || !packed || !table || !row_scales || !input.codes ||
        !input.scales || !experts || !output)
        throw std::invalid_argument("Invalid lane-layout expert down operands");
    const bool one_token = paths <= 8;
    if (encoding == PackedRowEncoding::SIQ350) {
        if (one_token) return down_launch<14, kRepeat, 2, 16>(queue, packed, table, row_scales, input.codes, input.scales, experts, paths, output, dependency);
        return down_launch<14, kRepeat, 1, 32>(queue, packed, table, row_scales, input.codes, input.scales, experts, paths, output, dependency);
    }
    if (one_token) return down_launch<17, kRepeat, 2, 16>(queue, packed, table, row_scales, input.codes, input.scales, experts, paths, output, dependency);
    return down_launch<17, kRepeat, 1, 32>(queue, packed, table, row_scales, input.codes, input.scales, experts, paths, output, dependency);
}

}  // namespace shifter_native::ops::sycl_backend
