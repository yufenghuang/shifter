// moe_gemm16 (entry moe_gemm): the Xe2 16-lane grouped routed-expert INT8 GEMMs of the
// capped (staged-expert) prefill. Variants: sg16_moe_gate_b14/b17 (MODE 5), sg16_moe_up_b14/b17 (MODE 4, gate input in
// binding 2), sg16_moe_pair_b14/b17 (MODE 6, gate + up banks, SwiGLU epilogue), sg16_moe_down_b4 (MODE 3, SQ4).
// 256 threads = 16 subgroups of 16 lanes; subgroup w owns weight rows 8w..8w+7 of the workgroup's 128 and all job tokens.
//
// The cooperative-matrix multiply-add is the OpenCL DPAS builtin intel_sub_group_i8_i8_matrix_mad_k32 (SIMD16, M = 8,
// K = 32), integer and exact, so only the operand placement has to match:
//   A: element r of lane L = bytes 2L, 2L + 1 of row r. The original decodes the word (row 2q + L / 8, bytes 4 (L % 8) ..+3)
//      per lane (the ANV fragment layout); this kernel decodes rows 4 (L & 1) + q of word L / 2 instead, so a lane pair swaps
//      halves (a_operand). The decoded values and the products are the same, only which lane decodes which word differs.
//   B: dword i of lane L = K bytes 4i..4i+3 of token column L: one token's 32 staged bytes.
//   C: element i of lane L = row i, token L (the original's epilogue layout).
// (joint_matrix element fills produce wrong data on this IGC, D57; the builtin takes registers directly.)
#include "../expert_lanes.h"
#include "moerouter_common.h"
#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"

#include <sycl/sycl.hpp>

#ifdef __SYCL_DEVICE_ONLY__
typedef short mg16_short8 __attribute__((ext_vector_type(8)));
typedef int mg16_int8 __attribute__((ext_vector_type(8)));
__attribute__((sycl_device)) mg16_int8 intel_sub_group_i8_i8_matrix_mad_k32(mg16_short8 a, mg16_int8 b, mg16_int8 acc);
#endif

namespace {

using namespace mr;

#ifdef __SYCL_DEVICE_ONLY__
using short8 = mg16_short8;
using int8v = mg16_int8;
inline int8v mma(short8 a, int8v b, int8v c) { return intel_sub_group_i8_i8_matrix_mad_k32(a, b, c); }
#else
struct short8 { short v[8]; short& operator[](int i) { return v[i]; } short operator[](int i) const { return v[i]; } };
struct int8v { int v[8]; int& operator[](int i) { return v[i]; } int operator[](int i) const { return v[i]; } };
inline int8v mma(short8, int8v, int8v c) { return c; }
#endif

struct Projection {
    u32 columns, rows, rowOffset, bits, rowStride, blockStride, scaleStride, usesSigns, tokens, mappedRows, outputStride, outputOffset;
};

constexpr u32 THREADS = 256, TR = 128, KC = 64, STEPS = KC / 32, PIECES = KC / 16, SLOTS = THREADS / PIECES;
constexpr u32 META = 66;

inline u32 ldb(const u32* bank, u32 byteAt) { return bank[byteAt >> 2]; }   // ByteAddressBuffer.Load (4-aligned)
inline float bf16f(u32 bits16) { return asf(bits16 << 16); }

inline u32 negate_bytes(u32 x, u32 s) {
    const u32 t = (s * 0x00204081u) & 0x01010101u;
    const u32 nm = (t << 8) - t;
    const u32 y = (0x80808080u - x) ^ 0x80808080u;
    return (y & nm) | (x & ~nm);
}

template<u32 FMT> struct Tables { const u32* book; const u32* book1; const u32* book2; };

// Four packed weight bytes (columns column..column+3) of one physical row.
template<u32 FMT>
inline u32 direct_word(const Projection& a, const Tables<FMT>& tb, u32 physicalRow, u32 column, const u32* bank) {
    if constexpr (FMT == 4) {
        const u32 group = (column & 31u) >> 2;
        const u32 block = physicalRow * a.rowStride + (column >> 5u) * 18u;
        const u32 nibbleAt = block + 2u * group;
        const u32 stateAt = block + 16u + (group >> 2u);
        const u32 nibbles = (ldb(bank, nibbleAt & ~3u) >> ((nibbleAt & 3u) * 8)) & 65535u;
        const u32 state = (ldb(bank, stateAt & ~3u) >> ((stateAt & 3u) * 8u + (group & 3u) * 2u)) & 3u;
        u32 x = (nibbles | (nibbles << 8)) & 0x00ff00ffu;
        x = (x | (x << 4)) & 0x0f0f0f0fu;
        const u32 bias = 128u - ((16u - (state & 1u)) << (state >> 1));
        return (((x ^ 0x08080808u) << (1 + (state >> 1))) + bias * 0x01010101u) ^ 0x80808080u;
    } else {
        const u32 bit = (column >> 2) * FMT;
        const u32 at = physicalRow * a.rowStride + ((bit >> 5) << 2);
        const u32 shift = bit & 31u;
        u32 field = ldb(bank, at) >> shift;
        if (shift + FMT > 32) field |= ldb(bank, at + 4) << (32 - shift);
        if constexpr (FMT == 14) {
            field &= 0x3fffu;
            return negate_bytes(tb.book[field & 1023u], field >> 10);
        } else {
            field &= 0x1ffffu;
            return tb.book1[field & 255u] | (tb.book2[field >> 8] << 16u);
        }
    }
}

// D67: the same words of the LANE layout of a bank ([block of 16 rows][iteration of 128 columns][dword][row in block], the encoding
// of kernels/sycl/linear/pquant/moe_prefill_esimd.cpp): `row` is the row within the expert's planes (a multiple of 16 rows per expert).
// FMT 14: D = dwords 3s + (in_step >> 2) (index byte), S = 3s + 2 (sign bits 8b + in_step), H = 12 + (s >> 1) (two high index bits);
// FMT 17: A = 4s + (in_step >> 2), B = 4s + 2 + (in_step >> 2), H = 16 (bit 8s + in_step); FMT 4: nibbles 4s + (g >> 1) (stored
// nibble ^ 8), states 16 + (s >> 1) (16 bits per step). The other formats: moefuse_lane_formats.h. COLUMNS: 2048 (gate, up) or 512 (down).
template<u32 FMT, u32 COLUMNS> struct LaneShape { static constexpr u32 DW = shifter_lanes::dwords(FMT), ROWDW = COLUMNS / 128 * DW; };

template<u32 FMT, u32 COLUMNS>
inline u32 lane_word(const Tables<FMT>& tb, const u32* bank, u32 row, u32 column) {
    using S = LaneShape<FMT, COLUMNS>;
    const u32 it = column >> 7, field = (column >> 2) & 31u, step = field >> 3, in_step = field & 7u;
    const u32* b = bank + std::size_t(row >> 4) * (16 * S::ROWDW) + it * (S::DW * 16) + (row & 15u);
    if constexpr (FMT == 8) {
        return b[(8 * step + in_step) * 16];
    } else if constexpr (FMT == 12) {
        const u32 index = (b[(3 * step + (in_step >> 2)) * 16] >> (8 * (in_step & 3u))) & 255u;
        const u32 flags = (b[(3 * step + 2) * 16] >> in_step) & 0x01010101u;
        return negate_bytes(tb.book[index], (flags * 0x00204081u >> 21) & 15u);
    } else if constexpr (FMT < 8) {
        const u32 g = field & 7u, step4 = (column >> 5) & 3u;
        u32 above = 0;
        if constexpr (FMT == 5) above = b[(18 + step4) * 16];
        if constexpr (FMT == 6) above = b[(18 + 2 * step4 + (g >> 2)) * 16];
        const u32 state = (b[(16 + (step4 >> 1)) * 16] >> (16 * (step4 & 1u) + 2 * g)) & 3u;
        using namespace shifter_native::ops::sycl_backend;
        return sq_weights<FMT, u32>(sq_lane_codes<FMT, u32>(b[(4 * step4 + (g >> 1)) * 16], above, g), state);
    } else if constexpr (FMT == 14) {
        const u32 index = ((b[(3 * step + (in_step >> 2)) * 16] >> (8 * (in_step & 3u))) & 255u) |
                          (((b[(12 + (step >> 1)) * 16] >> (2 * in_step + 16 * (step & 1u))) & 3u) << 8);
        const u32 flags = (b[(3 * step + 2) * 16] >> in_step) & 0x01010101u;
        return negate_bytes(tb.book[index], (flags * 0x00204081u >> 21) & 15u);
    } else {
        const u32 a = (b[(4 * step + (in_step >> 2)) * 16] >> (8 * (in_step & 3u))) & 255u;
        const u32 c = ((b[(4 * step + 2 + (in_step >> 2)) * 16] >> (8 * (in_step & 3u))) & 255u) | (((b[16 * 16] >> (8 * step + in_step)) & 1u) << 8);
        return tb.book1[a] | (tb.book2[c] << 16u);
    }
}

template<u32 FMT, u32 COLUMNS>
inline int lane_outlier(const Tables<FMT>& tb, const u32* bank, u32 row, u32 col) {
    using S = LaneShape<FMT, COLUMNS>;
    const u32 it = col >> 7, field = (col >> 2) & 31u, step = field >> 3, in_step = field & 7u, lane = col & 3u;
    const u32* b = bank + std::size_t(row >> 4) * (16 * S::ROWDW) + it * (S::DW * 16) + (row & 15u);
    if constexpr (FMT == 5 || FMT == 6 || FMT == 8 || FMT == 12) {
        return int(lane_word<FMT, COLUMNS>(tb, bank, row, col & ~3u) << (24 - 8 * lane)) >> 24;
    } else if constexpr (FMT == 4) {
        const u32 g = field & 7u, step4 = (col >> 5) & 3u;
        const u32 stored = (b[(4 * step4 + (g >> 1)) * 16] >> (8 * lane + 4 * (g & 1u))) & 15u;
        const u32 state = (b[(16 + (step4 >> 1)) * 16] >> (16 * (step4 & 1u) + 2 * g)) & 3u;
        return ((int(stored) - 8) * 2 + int(state & 1u)) * (1 << (state >> 1));
    } else if constexpr (FMT == 14) {
        const u32 index = ((b[(3 * step + (in_step >> 2)) * 16] >> (8 * (in_step & 3u))) & 255u) |
                          (((b[(12 + (step >> 1)) * 16] >> (2 * in_step + 16 * (step & 1u))) & 3u) << 8);
        const int mag = int((tb.book[index] >> (8 * lane)) & 255u);
        return ((b[(3 * step + 2) * 16] >> (8 * lane + in_step)) & 1u) != 0 ? -mag : mag;
    } else {
        const u32 a = (b[(4 * step + (in_step >> 2)) * 16] >> (8 * (in_step & 3u))) & 255u;
        const u32 c = ((b[(4 * step + 2 + (in_step >> 2)) * 16] >> (8 * (in_step & 3u))) & 255u) | (((b[16 * 16] >> (8 * step + in_step)) & 1u) << 8);
        const u32 e = (col & 2u) != 0 ? tb.book2[c] : tb.book1[a];
        return int(((e >> (8 * (col & 1u))) & 255u) ^ 128u) - 128;
    }
}

// Exact outlier weight (the original's outlierLoad + outlierDecode).
template<u32 FMT>
inline int outlier_weight(const Projection& a, const Tables<FMT>& tb, u32 prow, u32 col, const u32* bank) {
    if constexpr (FMT == 4) {
        const u32 rowBase = prow * a.rowStride + (col >> 5) * 18;
        const u32 nib = rowBase + ((col & 31u) >> 1), st = rowBase + 16 + ((col & 31u) >> 4);
        const u32 ax = ldb(bank, nib & ~3u), bx = ldb(bank, st & ~3u);
        const u32 lane = col & 31u;
        const u32 base = (ax >> (8 * (nib & 3u) + 4 * (lane & 1u))) & 15u;
        const u32 state = (bx >> (8 * (st & 3u) + 2 * ((lane >> 2) & 3u))) & 3u;
        return ((int(base ^ 8u) - 8) * 2 + int(state & 1u)) * (1 << (state >> 1));
    } else {
        const u32 bit = (col >> 2) * FMT;
        const u32 at = prow * a.rowStride + ((bit >> 5) << 2);
        const u32 x = ldb(bank, at), y = ldb(bank, at + 4);
        const u32 sh = bit & 31u;
        u32 f = (x >> sh) | ((y << 1) << (31u - sh));
        if constexpr (FMT == 14) {
            f &= 0x3FFFu;
            const u32 lane = col & 3u;
            const int mag = int((tb.book[f & 1023u] >> (8 * lane)) & 255u);
            return ((f >> (10 + lane)) & 1u) != 0 ? -mag : mag;
        } else {
            f &= 0x1FFFFu;
            const u32 e1 = tb.book1[f & 255u], e2 = tb.book2[f >> 8];
            const u32 e = (col & 2u) != 0 ? e2 : e1;
            const u32 code = (e >> (8 * (col & 1u))) & 255u;
            return int(code ^ 128u) - 128;
        }
    }
}

// The builtin's A operand. Lane L decodes rows 4 (L & 1) + i (i < 4) of word L / 2 (K bytes 2L & ~3 ..+3); the builtin wants, for
// every row r, the half (L & 1) of that word, so the two lanes of a pair swap the halves of their four rows: four xor-1 shuffles
// instead of eight indexed ones (an indexed shuffle is an indirect register move; 690 vs 945 us for a 256-expert gate GEMM).
inline short8 a_operand(const sycl::sub_group& sg, const u32 (&word)[4], u32 lane) {
    short8 a;
    const u32 odd = lane & 1u;
#pragma unroll
    for (u32 i = 0; i < 4; ++i) {
        const u32 own = (word[i] >> (16u * odd)) & 0xffffu;
        const u32 send = (word[i] >> (16u * (odd ^ 1u))) & 0xffffu;
        const u32 got = sycl::permute_group_by_xor(sg, send, 1u);
        a[i] = short(odd ? got : own);
        a[4 + i] = short(odd ? own : got);
    }
    return a;
}

template<u32 FMT, u32 MODE, bool LANES = false>
void moe_gemm16(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr bool PAIR = MODE == 6;
    constexpr u32 COLUMNS = MODE == 3 ? 512 : 2048, BOOK = FMT == 14 ? 1024 : FMT == 12 ? 256 : 0;
    constexpr u32 TT = PAIR ? 64 : 128, FRAG = PAIR ? 4 : 8, PASSES = TT / SLOTS;
    const Projection args = d.constants<Projection>();
    const u32* weights = d.binding<const u32>(0);
    const u32* scales = d.binding<const u32>(1);
    const u32* signs = d.binding<const u32>(2);     // MODE 6: the up bank; MODE 4: the gate input (gin16)
    const u32* codes = d.binding<const u32>(3);
    const u32* prepared = d.binding<const u32>(4);
    u32* result = d.binding<u32>(5);
    const u32* firstBook = d.binding<const u32>(6);
    const u32* secondBook = d.binding<const u32>(7);
    const u32* rowMap = d.binding<const u32>(8);
    const u32* upScales = PAIR ? d.binding<const u32>(9) : nullptr;
    // Indirect on the device: x = the row tiles (two per tile for the pair), y = the host's job bound (routes / 128 + experts).
    const u32* indirect = d.indirect;
    const shifter_sycl::Groups groups = indirect ? shifter_sycl::Groups{((args.rows + TR - 1) / TR) * (PAIR ? 2u : 1u),
                                                                        (args.tokens + 127) / 128 + 256, 1}
                                                 : d.groups;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> bTile(2 * STEPS * TT * 8, h);       // [buffer][step][token slot][8 dwords]
        sycl::local_accessor<u32, 1> ids(TT, h), routes(TT, h);
        sycl::local_accessor<u32, 1> book(BOOK ? BOOK : 1, h), book1(FMT == 17 ? 256 : 1, h), book2(FMT == 17 ? 512 : 1, h);
        // 128 registers (the default): occupancy decides this kernel, the 256-register mode is 1.4x slower at 256 experts.
        h.parallel_for(shifter_sycl::range(groups, THREADS), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const u32 thread = u32(it.get_local_linear_id());
            const u32 gx = u32(it.get_group(2)), gy = u32(it.get_group(1));
            if (indirect && (gx >= indirect[0] || gy >= indirect[1])) return;
            // prefillJob / prefillWeightExpert (prefill_place)
            const u32 capacity = args.outputOffset & 0x3fffffffu;
            const u32 index = (args.outputOffset & 0x80000000u) != 0u ? capacity - 1u - gy : gy;
            const u32 job = rowMap[256 * (args.tokens / 8 + 1) + index];
            const u32 expert = job & 255u, firstToken = (job >> 8) * 128 + (PAIR ? (gx & 1) * TT : 0);
            u32 weightExpert = expert;
            if ((args.outputOffset & 0x40000000u) != 0u) {
                const u32 place = rowMap[args.rowOffset + expert];
                weightExpert = place & 0x7fffffffu;
                if (((place ^ args.outputOffset) & 0x80000000u) != 0u) return;
            }
            if (PAIR && rowMap[expert] <= firstToken) return;
            const u32 firstRow = (PAIR ? gx / 2 : gx) * TR;
            // The expert's planes. mappedRows is the original's mode (3-5, the MODE template here) except on the bank dispatch of the
            // SYCL engine's block ring (D61), where it is the bytes between experts (each expert's planes together, as in RAM);
            // otherwise experts are rows x row bytes apart, one plane per buffer.
            const u32 expertStride = args.mappedRows > 255u ? args.mappedRows : 0u;
            const u32 expertWords = expertStride ? weightExpert * (expertStride >> 2) : weightExpert * args.rows * (args.rowStride >> 2);
            const u32* expertWeights = weights + expertWords;
            const u32* expertSigns = PAIR ? signs + expertWords : signs;
            const u32 scaleWords = expertStride ? weightExpert * (expertStride >> 2) : weightExpert * args.rows / 2;
            const u32* expertScales = scales + scaleWords;
            const u32* expertUpScales = PAIR ? upScales + scaleWords : upScales;
            const u32 visible = sycl::min(rowMap[expert] - firstToken, TT);
            const u32 wave = thread / 16, lane = thread & 15u;

            if (thread < visible) {
                const u32 assignment = rowMap[256 + expert * (args.tokens / 8) + firstToken + thread];
                routes[thread] = assignment;
                ids[thread] = MODE == 3 ? assignment : assignment / 8;
            }
            if constexpr (BOOK != 0) {
#pragma unroll
                for (u32 k = 0; k < BOOK / THREADS; ++k) book[thread + k * THREADS] = firstBook[thread + k * THREADS];
            } else if constexpr (FMT == 17) {
                for (u32 i = thread; i < 256; i += THREADS) book1[i] = (firstBook[i >> 1] >> ((i & 1) * 16)) & 0xFFFFu;
                for (u32 i = thread; i < 512; i += THREADS) book2[i] = (secondBook[i >> 1] >> ((i & 1) * 16)) & 0xFFFFu;
            }
            sycl::group_barrier(it.get_group());
            const Tables<FMT> tb{&book[0], &book1[0], &book2[0]};

            int8v acc[8];
#pragma unroll
            for (u32 i = 0; i < 8; ++i)
#pragma unroll
                for (u32 e = 0; e < 8; ++e) acc[i][e] = 0;
            const u32 nj = (visible + 15) / 16;

            auto accumulate = [&](auto nfTag) {
                constexpr u32 NF = decltype(nfTag)::value;
                const u32 chunks = args.columns / KC;
                const u32 piece = thread % PIECES;
                const u32 stepOf = piece >> 1, halfOf = piece & 1u;
                const u32 slot0 = thread / PIECES;
                u32 staged[PASSES][4];
#pragma unroll
                for (u32 i = 0; i < PASSES; ++i) {
                    const u32 slot = slot0 + SLOTS * i;
                    const u32 at = (ids[slot < visible ? slot : 0] * args.columns + piece * 16) >> 2;
#pragma unroll
                    for (u32 z = 0; z < 4; ++z) staged[i][z] = codes[at + z];
                }
                // [buffer][step][token slot][8 dwords]: each lane reads its token's 8 dwords as one vector load (a lane-contiguous
                // [fragment][dword][lane] layout measured slower).
                const auto bAt = [&](u32 buffer, u32 step, u32 slot, u32 dword) {
                    return (((buffer * STEPS + step) * TT + slot) * 2 + (dword >> 2)) * 4 + (dword & 3u);
                };
#pragma unroll
                for (u32 i = 0; i < PASSES; ++i)
#pragma unroll
                    for (u32 z = 0; z < 4; ++z) bTile[bAt(0, stepOf, slot0 + SLOTS * i, halfOf * 4 + z)] = staged[i][z];
                sycl::group_barrier(it.get_group());

                const u32 weightRow = firstRow + wave * 8 + (lane & 1u) * 4u;   // within the expert; see a_operand
                const u32 weightColumn = (lane >> 1) * 4u;
                for (u32 c = 0; c < chunks; ++c) {
                    const u32 cur = c & 1u;
                    const bool more = c + 1 < chunks;
                    if (more) {
#pragma unroll
                        for (u32 i = 0; i < PASSES; ++i) {
                            const u32 slot = slot0 + SLOTS * i;
                            const u32 at = (ids[slot < visible ? slot : 0] * args.columns + piece * 16 + (c + 1) * KC) >> 2;
#pragma unroll
                            for (u32 z = 0; z < 4; ++z) staged[i][z] = codes[at + z];
                        }
                    }
                    for (u32 s = 0; s < STEPS; ++s) {
                        const u32 column = c * KC + s * 32 + weightColumn;
                        u32 w[4];
#pragma unroll
                        for (u32 q = 0; q < 4; ++q) {
                            if constexpr (LANES) w[q] = lane_word<FMT, COLUMNS>(tb, expertWeights, weightRow + q, column);
                            else if constexpr (FMT == 4 || FMT >= 14) w[q] = direct_word<FMT>(args, tb, weightRow + q, column, expertWeights);
                        }
                        const short8 a = a_operand(sg, w, lane);
                        short8 u;
                        if constexpr (PAIR) {
#pragma unroll
                            for (u32 q = 0; q < 4; ++q) {
                                if constexpr (LANES) w[q] = lane_word<FMT, COLUMNS>(tb, expertSigns, weightRow + q, column);
                                else if constexpr (FMT == 4 || FMT >= 14) w[q] = direct_word<FMT>(args, tb, weightRow + q, column, expertSigns);
                            }
                            u = a_operand(sg, w, lane);
                        }
#pragma unroll
                        for (u32 j = 0; j < NF; ++j) {
                            int8v b;
#pragma unroll
                            for (u32 i = 0; i < 8; ++i) b[i] = int(bTile[bAt(cur, s, j * 16 + lane, i)]);
                            acc[j] = mma(a, b, acc[j]);
                            if constexpr (PAIR) acc[4 + j] = mma(u, b, acc[4 + j]);
                        }
                    }
                    if (more) {
                        const u32 next = cur ^ 1u;
#pragma unroll
                        for (u32 i = 0; i < PASSES; ++i)
#pragma unroll
                            for (u32 z = 0; z < 4; ++z) bTile[bAt(next, stepOf, slot0 + SLOTS * i, halfOf * 4 + z)] = staged[i][z];
                    }
                    sycl::group_barrier(it.get_group());
                }
            };
            if constexpr (PAIR) {
                if (nj > 2) accumulate(std::integral_constant<u32, 4>{});
                else accumulate(std::integral_constant<u32, 2>{});
            } else {
                if (nj > 4) accumulate(std::integral_constant<u32, 8>{});
                else if (nj > 2) accumulate(std::integral_constant<u32, 4>{});
                else if (nj > 1) accumulate(std::integral_constant<u32, 2>{});
                else accumulate(std::integral_constant<u32, 1>{});
            }

            const auto weight_of = [&](const u32* bank, u32 row, u32 column) -> int {
                if constexpr (LANES) return lane_outlier<FMT, COLUMNS>(tb, bank, row, column);
                else return outlier_weight<FMT>(args, tb, row, column, bank);
            };
            // Epilogue: lane n holds token slot j * 16 + n of fragment j and output rows row0 .. row0 + 7.
            const u32 row0 = firstRow + wave * 8;
            const u32 physical = row0;   // within the expert
            float rs[8];
#pragma unroll
            for (u32 p = 0; p < 4; ++p) {
                const u32 sw = expertScales[physical / 2 + p];   // scales.Load4(physical * 2): physical is a multiple of 8
                rs[2 * p] = bf16f(sw & 0xffffu);
                rs[2 * p + 1] = bf16f(sw >> 16u);
            }
#pragma unroll
            for (u32 j = 0; j < FRAG; ++j) {
                const u32 t = j * 16 + lane;
                if (!(j < nj && t < visible)) continue;
                const u32 meta = ids[t] * META;
                const float tsc = asf(prepared[meta]);
                const u32 cnt = prepared[meta + 1];
                float v[8], up[8];
#pragma unroll
                for (u32 e = 0; e < 8; ++e) v[e] = float(acc[j][e]) * tsc;
                if constexpr (PAIR) {
#pragma unroll
                    for (u32 e = 0; e < 8; ++e) up[e] = float(acc[4 + j][e]) * tsc;
                }
                for (u32 o = 0; o < cnt; ++o) {
                    const u32 column = prepared[meta + 2 + o * 2];
                    const float value = asf(prepared[meta + 3 + o * 2]);
#pragma unroll
                    for (u32 e = 0; e < 8; ++e) {
                        const int weight = weight_of(expertWeights, physical + e, column);
                        v[e] = sycl::fma(value, float(weight), v[e]);
                    }
                    if constexpr (PAIR) {
#pragma unroll
                        for (u32 e = 0; e < 8; ++e) {
                            const int weight = weight_of(expertSigns, physical + e, column);
                            up[e] = sycl::fma(value, float(weight), up[e]);
                        }
                    }
                }
                float r[8];
#pragma unroll
                for (u32 e = 0; e < 8; ++e) r[e] = v[e] * rs[e];
                const u32 at = routes[t] * args.rows + row0;
                if constexpr (PAIR) {
#pragma unroll
                    for (u32 i = 0; i < 8; ++i) {
                        const float gate = round_bf16(r[i]);
                        const float scale = bf16f((expertUpScales[physical / 2 + i / 2] >> (16 * (i & 1))) & 65535u);
                        r[i] = round_bf16(vdiv(gate, 1.0f + vexp(-gate))) * round_bf16(up[i] * scale);
                    }
                } else if constexpr (MODE == 4) {
#pragma unroll
                    for (u32 i = 0; i < 8; ++i) {
                        const u32 word = signs[at / 2 + i / 2];
                        const float gate = asf((i & 1) == 0 ? (word << 16) : (word & 0xFFFF0000u));
                        const float upv = round_bf16(r[i]);
                        r[i] = round_bf16(round_bf16(vdiv(gate, 1.0f + vexp(-gate))) * upv);
                    }
                }
#pragma unroll
                for (u32 p = 0; p < 4; ++p)
                    result[at / 2 + p] = (asu(round_bf16(r[2 * p])) >> 16) | asu(round_bf16(r[2 * p + 1]));
            }
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(sg16_moe_gate_b14) { moe_gemm16<14, 5>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_gate_b14)
SHIFTER_SYCL_KERNEL(sg16_moe_gate_b17) { moe_gemm16<17, 5>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_gate_b17)
SHIFTER_SYCL_KERNEL(sg16_moe_up_b14) { moe_gemm16<14, 4>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_up_b14)
SHIFTER_SYCL_KERNEL(sg16_moe_up_b17) { moe_gemm16<17, 4>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_up_b17)
SHIFTER_SYCL_KERNEL(sg16_moe_pair_b14) { moe_gemm16<14, 6>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_pair_b14)
SHIFTER_SYCL_KERNEL(sg16_moe_pair_b17) { moe_gemm16<17, 6>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_pair_b17)
SHIFTER_SYCL_KERNEL(sg16_moe_down_b4) { moe_gemm16<4, 3>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_down_b4)

// D67: the same GEMMs over expert banks stored in the lane layout (selected by the native layer for a converted bank)
SHIFTER_SYCL_KERNEL(sg16_moe_gate_b14_lanes) { moe_gemm16<14, 5, true>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_gate_b14_lanes)
SHIFTER_SYCL_KERNEL(sg16_moe_gate_b17_lanes) { moe_gemm16<17, 5, true>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_gate_b17_lanes)
SHIFTER_SYCL_KERNEL(sg16_moe_up_b14_lanes) { moe_gemm16<14, 4, true>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_up_b14_lanes)
SHIFTER_SYCL_KERNEL(sg16_moe_up_b17_lanes) { moe_gemm16<17, 4, true>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_up_b17_lanes)
SHIFTER_SYCL_KERNEL(sg16_moe_pair_b14_lanes) { moe_gemm16<14, 6, true>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_pair_b14_lanes)
SHIFTER_SYCL_KERNEL(sg16_moe_pair_b17_lanes) { moe_gemm16<17, 6, true>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_pair_b17_lanes)
SHIFTER_SYCL_KERNEL(sg16_moe_down_b4_lanes) { moe_gemm16<4, 3, true>(queue, d); }
SHIFTER_SYCL_DEVICE_INDIRECT(sg16_moe_down_b4_lanes)

// The formats that exist only as lanes, by format: gate and up, their pair, down.
#define SHIFTER_MOE_GEMM(name, FMT, MODE) \
    SHIFTER_SYCL_KERNEL(name) { moe_gemm16<FMT, MODE, true>(queue, d); } \
    SHIFTER_SYCL_DEVICE_INDIRECT(name)
SHIFTER_MOE_GEMM(sg16_moe_gate_b4_lanes, 4, 5)
SHIFTER_MOE_GEMM(sg16_moe_up_b4_lanes, 4, 4)
SHIFTER_MOE_GEMM(sg16_moe_pair_b4_lanes, 4, 6)
SHIFTER_MOE_GEMM(sg16_moe_gate_b5_lanes, 5, 5)
SHIFTER_MOE_GEMM(sg16_moe_up_b5_lanes, 5, 4)
SHIFTER_MOE_GEMM(sg16_moe_pair_b5_lanes, 5, 6)
SHIFTER_MOE_GEMM(sg16_moe_gate_b6_lanes, 6, 5)
SHIFTER_MOE_GEMM(sg16_moe_up_b6_lanes, 6, 4)
SHIFTER_MOE_GEMM(sg16_moe_pair_b6_lanes, 6, 6)
SHIFTER_MOE_GEMM(sg16_moe_gate_b8_lanes, 8, 5)
SHIFTER_MOE_GEMM(sg16_moe_up_b8_lanes, 8, 4)
SHIFTER_MOE_GEMM(sg16_moe_pair_b8_lanes, 8, 6)
SHIFTER_MOE_GEMM(sg16_moe_gate_b12_lanes, 12, 5)
SHIFTER_MOE_GEMM(sg16_moe_up_b12_lanes, 12, 4)
SHIFTER_MOE_GEMM(sg16_moe_pair_b12_lanes, 12, 6)
SHIFTER_MOE_GEMM(sg16_moe_down_b5_lanes, 5, 3)
SHIFTER_MOE_GEMM(sg16_moe_down_b6_lanes, 6, 3)
SHIFTER_MOE_GEMM(sg16_moe_down_b8_lanes, 8, 3)
SHIFTER_MOE_GEMM(sg16_moe_down_b14_lanes, 14, 3)
SHIFTER_MOE_GEMM(sg16_moe_down_b17_lanes, 17, 3)
