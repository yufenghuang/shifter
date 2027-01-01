// moe_gate_up_xmx of moefuse: routed + shared gate/up/swiglu on the Xe2 XMX engines,
// 128 threads = 8 subgroups of 16 lanes (required subgroup size 16), FP16 8x16x16 DPAS. Variants (all XDEDUP + XPACK_GATE_INPUT):
//   moefuse_gate_up_b14_xmxd_packed   row-major b14 banks, separate gate / up books
//   moefuse_gate_up_b14_xmxp_packed   XPLANE=1 XBOOK1=1 XLDS=1: plane layout, one book for gate and up
//   moefuse_gate_up_b17_xmxp_packed   XPLANE=1 FMT17=1
//   moefuse_gate_up_b14_split         VERIFIER_SPLIT_GATE_UP=1: subgroups 0-3 gate, 4-7 up of four 16-row tiles (grid x = 8)
//   moefuse_gate_up_b17_split         + FMT17=1
// and the same kernels reading the LANE layout of the bank (name + "_lanes", D67; see moefuse_down_lanes.cpp): the bank is
// [block of 16 rows][iteration of 128 columns][14 / 17 dwords][row in block] with the encoding of the native prefill GEMM
// (kernels/sycl/linear/pquant/moe_prefill_esimd.cpp), so a sub-group's 16 rows are one 64-byte line per dword; the fragments
// are the same f16 pairs, built from the lane fields, and the K order of the DPAS chain is unchanged (K16 steps 0..127).
// Grid (4 * S, 8 * tokens + 8 / S), push flags = S. The cooperative-matrix multiply-add is the OpenCL DPAS builtin
// intel_sub_group_f16_f16_matrix_mad_k16 (SIMD16, M = 8): its register layouts are those of the cooperative matrix fragments
// (A: element r of lane L = A[r][L]; B: dword i of lane L = (B[2i][L], B[2i+1][L]); C: element i of lane L = C[i][L]).
#include "moefuse_lane_formats.h"
#include "moefuse_access.h"
#include "moefuse_gate_up_int8.h"

#include <sycl/sycl.hpp>

#ifdef __SYCL_DEVICE_ONLY__
typedef short moefuse_short8 __attribute__((ext_vector_type(8)));
typedef int moefuse_int8 __attribute__((ext_vector_type(8)));
typedef float moefuse_float8 __attribute__((ext_vector_type(8)));
__attribute__((sycl_device)) moefuse_float8 intel_sub_group_f16_f16_matrix_mad_k16(moefuse_short8 a, moefuse_int8 b, moefuse_float8 acc);
#endif

namespace {

using namespace moefuse;

#ifdef __SYCL_DEVICE_ONLY__
using short8 = moefuse_short8;
using int8v = moefuse_int8;
using float8 = moefuse_float8;
inline float8 mma(short8 a, int8v b, float8 c) { return intel_sub_group_f16_f16_matrix_mad_k16(a, b, c); }
#else
struct short8 { short v[8]; short& operator[](int i) { return v[i]; } short operator[](int i) const { return v[i]; } };
struct int8v { int v[8]; int& operator[](int i) { return v[i]; } int operator[](int i) const { return v[i]; } };
struct float8 { float v[8]; float& operator[](int i) { return v[i]; } float operator[](int i) const { return v[i]; } };
inline float8 mma(short8, int8v, float8 c) { return c; }
#endif

// The threads of a group exchange through local memory only. A barrier over global memory too would wait for every load in flight.
inline void local_barrier(const sycl::nd_item<3>& it) { it.barrier(sycl::access::fence_space::local_space); }

struct u2 { u32 x, y; };
struct Books { const u2* a14; const u2* b14; const u32* a17a; const u32* a17b; const u32* b17a; const u32* b17b; };

// Eight 16-bit words a lane from one sub-group block read at p (4-byte aligned, the same for all lanes): word k of lane l
// is p[16 k + l]
#ifdef __SYCL_DEVICE_ONLY__
typedef std::uint16_t moefuse_ushort8 __attribute__((ext_vector_type(8)));
using ushort8 = moefuse_ushort8;
inline ushort8 block_read8(const std::uint16_t* p) {
    return __spirv_SubgroupBlockReadINTEL<ushort8>(sycl::address_space_cast<sycl::access::address_space::global_space,
                                                   sycl::access::decorated::yes>(const_cast<std::uint16_t*>(p)).get_decorated());
}
#else
struct ushort8 { std::uint16_t v[8]; std::uint16_t operator[](int i) const { return v[i]; } };
inline ushort8 block_read8(const std::uint16_t*) { return {}; }
#endif

template<int GB> struct Fmt {
    static constexpr u32 STEPS = GB == 17 ? 8 : 4;        // K16 steps per block
    static constexpr u32 WORDS = GB == 17 ? 17 : 7;       // dwords per block and row
    static constexpr u32 BLOCKS = 128 / STEPS;
    static constexpr u32 BYTES = 4 * WORDS;
    static constexpr u32 STRIDE = GB == 17 ? 1088 : 896;
};

// field f (BITS wide) of the bit stream of one block; the bits above the field are the next fields' bits
template<u32 BITS, u32 N> inline u32 field_at(const u32 (&w)[N], u32 f) {
    const u32 P = BITS * f;
    u32 c = w[P / 32] >> (P % 32);
    if ((P % 32) + BITS > 32) c |= w[P / 32 + 1] << (32 - (P % 32));
    return c;
}

// B fragment of K16 step `st`: dword 2j / 2j + 1 = the f16 pairs of columns 4j, 4j + 1 / 4j + 2, 4j + 3 of this lane's row
template<int GB, bool UP> inline int8v fragment(const Books& bk, const u32 (&w)[Fmt<GB>::WORDS], u32 st);

// The same fragment of K16 step `st` (0..7) of a 128-column iteration from its lane-layout dwords w[0..GB): fields 8s .. 8s + 7 of
// step s = st / 2 are in D0 D1 S (+ H) of the step; the K16 half takes four of them.
template<int GB, bool UP> inline int8v fragment_lanes(const Books& bk, const u32 (&w)[shifter_lanes::dwords(GB)], u32 st) {
    int8v b;
    const u32 step = st >> 1, half = st & 1;
    if constexpr (GB < 12) {
        // The byte u = weight + 128 under the exponent of 1024 is the f16 value 1024 + u: one subtraction converts two weights exactly.
        using F = LaneFormat<GB>;
        u32 words[F::QUARTER];
#pragma unroll
        for (u32 i = 0; i < F::QUARTER; ++i) words[i] = w[F::at(step, F::quarter(half, i))];
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            const u32 u = biased_bytes<GB>(words, step, half, j);
            const auto pair = [](u32 two) {
                return sycl::bit_cast<int>(sycl::bit_cast<sycl::half2>(two | 0x64006400u) - sycl::half2(sycl::half(1152.0f)));
            };
            b[2 * j] = pair((u & 0xffu) | ((u & 0xff00u) << 8));
            b[2 * j + 1] = pair(((u >> 16) & 0xffu) | ((u >> 8) & 0xff0000u));
        }
        return b;
    }
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        u32 p0, p1;
        const u32 in_step = 4 * half + j;
        if constexpr (GB == 17) {
            const u32 a = (w[4 * step + half] >> (8 * j)) & 255u;
            const u32 c = ((w[4 * step + 2 + half] >> (8 * j)) & 255u) | (((w[16] >> (8 * step + in_step)) & 1u) << 8);
            p0 = UP ? bk.b17a[a] : bk.a17a[a];
            p1 = UP ? bk.b17b[c] : bk.a17b[c];
        } else {
            u32 index = (w[3 * step + half] >> (8 * j)) & 255u;
            if constexpr (GB == 14) index |= ((w[12 + (step >> 1)] >> (2 * in_step + 16 * (step & 1))) & 3u) << 8;
            const u2 m = UP ? bk.b14[index] : bk.a14[index];
            // The sign of weight b of this field is bit in_step of byte b of the sign word. With the bytes in the order
            // b0 b2 b1 b3 one shift puts the signs of weights 0 and 1 (of 2 and 3) on bits 15 and 31 of the f16 pair.
            const u32 signs = w[3 * step + 2];
            const u32 swapped = (signs & 0xff0000ffu) | ((signs >> 8) & 0x0000ff00u) | ((signs << 8) & 0x00ff0000u);
            p0 = m.x | ((swapped << (15u - in_step)) & 0x80008000u);
            p1 = m.y | ((swapped << (7u - in_step)) & 0x80008000u);
        }
        b[2 * j] = int(p0);
        b[2 * j + 1] = int(p1);
    }
    return b;
}

template<int GB, bool UP> inline int8v fragment(const Books& bk, const u32 (&w)[Fmt<GB>::WORDS], u32 st) {
    int8v b;
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        u32 p0, p1;
        if constexpr (GB == 17) {
            const u32 c = field_at<17, 17>(w, 4 * st + j);
            p0 = UP ? bk.b17a[c & 255u] : bk.a17a[c & 255u];
            p1 = UP ? bk.b17b[(c >> 8) & 511u] : bk.a17b[(c >> 8) & 511u];
        } else {
            const u32 c = field_at<14, 7>(w, 4 * st + j);
            const u2 m = UP ? bk.b14[c & 1023u] : bk.a14[c & 1023u];
            p0 = m.x | (((c & 0xC00u) * 0x100020u) & 0x80008000u);
            p1 = m.y | (((c & 0x3000u) * 0x40008u) & 0x80008000u);
        }
        b[2 * j] = int(p0);
        b[2 * j + 1] = int(p1);
    }
    return b;
}

inline u32 popcount(u32 x) { return u32(sycl::popcount(x)); }
inline u32 lowbit(u32 x) { return u32(sycl::ctz(x)); }

// the token list of a job: the set bits of `mask` ascending, entries past the live tokens repeat the last one
inline void job_tokens(u32 mask, u32 (&tk)[8]) {
    u32 m = mask, last = 0;
#pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        if (m != 0) { last = lowbit(m); m &= m - 1; }
        tk[i] = last;
    }
}

// A fragment of the packed rotated inputs (kind 3, f16 pairs, 1024 words a token): rows 0 .. 2 NP - 1 = tokens tk[r]
template<u32 NP> inline short8 packed_a(const std::uint16_t* xh, const u32 (&xrow)[8], u32 kstep, u32 lane) {
    short8 a;
#pragma unroll
    for (u32 r = 0; r < 8; ++r) a[r] = r < 2 * NP ? short(xh[2 * (xrow[r] + kstep * 8) + lane]) : short(0);
    return a;
}

// routedTileXmxD<NP>: expert-batched routed tile, one 16-row tile per subgroup, gate and up together
template<int GB, u32 NP, bool PLANE, bool BOOK1>
inline void routed_tile_d(const u32* gate_bank, const u32* up_bank, const u32* aux, u32* scratch, const Books& bk, u32 e,
                          u32 mask, u32 routes, u32 j0, u32 lane) {
    using F = Fmt<GB>;
    u32 gAt, uAt, WSTRIDE, BSTRIDE;   // in dwords
    if constexpr (PLANE) {
        gAt = ((e * 32 + j0 / 16) * (16 * F::STRIDE) + lane * 4) >> 2;
        uAt = gAt;
        WSTRIDE = 16; BSTRIDE = 16 * F::WORDS;
    } else {
        const u32 row = e * FF + j0 + lane;
        gAt = (row * F::STRIDE) >> 2;
        uAt = gAt;
        WSTRIDE = 1; BSTRIDE = F::WORDS;
    }
    const u32 n = popcount(mask);
    u32 tk[8];
    job_tokens(mask, tk);
    u32 xrow[8];
#pragma unroll
    for (u32 r = 0; r < 8; ++r) xrow[r] = SCR_XR + 3 * 16384 + tk[r] * (D / 2);
    const std::uint16_t* xh = reinterpret_cast<const std::uint16_t*>(scratch);
    const u32 hl = lane >> 1;   // dword of this lane's column in a K16 step
    float8 accG = {0, 0, 0, 0, 0, 0, 0, 0}, accU = {0, 0, 0, 0, 0, 0, 0, 0};
    u32 wg[F::WORDS], wu[F::WORDS];
#pragma unroll
    for (u32 i = 0; i < F::WORDS; ++i) { wg[i] = gate_bank[gAt + WSTRIDE * i]; wu[i] = up_bank[uAt + WSTRIDE * i]; }
#pragma unroll 1
    for (u32 blk = 0; blk < F::BLOCKS; ++blk) {
        u32 ng[F::WORDS], nu[F::WORDS];
        const u32 nb = sycl::min(blk + 1, F::BLOCKS - 1);
#pragma unroll
        for (u32 i = 0; i < F::WORDS; ++i) {
            ng[i] = gate_bank[gAt + nb * BSTRIDE + WSTRIDE * i];
            nu[i] = up_bank[uAt + nb * BSTRIDE + WSTRIDE * i];
        }
#pragma unroll
        for (u32 st = 0; st < F::STEPS; ++st) {
            short8 a;
#pragma unroll
            for (u32 r = 0; r < 8; ++r)
                a[r] = r < 2 * NP ? short(xh[2 * (xrow[r] + (blk * F::STEPS + st) * 8 + hl) + (lane & 1)]) : short(0);
            accG = mma(a, fragment<GB, false>(bk, wg, st), accG);
            accU = mma(a, fragment<GB, !BOOK1>(bk, wu, st), accU);
        }
#pragma unroll
        for (u32 i = 0; i < F::WORDS; ++i) { wg[i] = ng[i]; wu[i] = nu[i]; }
    }
    const u32 r = j0 + lane;
    const float sg = scale_at(aux, AUX_SC_GATE, e * FF + r), su = scale_at(aux, AUX_SC_UP, e * FF + r);
#pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        if (i < n) {
            const u32 route = (routes >> (4 * tk[i])) & 15u;
            scratch[SCR_ACT + (tk[i] * 9 + route) * FF + r] = asu(swiglu_of(accG[i], accU[i], sg, su));
        }
    }
}

// routedTileXmxD over the lane layout: tile = 16 rows of one expert = one block of the bank, iteration `it` of 128 columns is
// GB dwords of 16 lanes, word i at (it * GB + i) * 16. The next iteration's words are loaded while this one multiplies.
template<int GB, u32 NP, bool BOOK1>
inline void routed_tile_lanes(const u32* gate_bank, const u32* up_bank, const u32* aux, u32* scratch, const Books& bk, u32 e,
                              u32 mask, u32 routes, u32 j0, u32 lane) {
    constexpr u32 DW = shifter_lanes::dwords(GB);
    const u32 at = ((e * 32 + j0 / 16) * 16 * DW * 16) + lane;      // dwords
    const u32 n = popcount(mask);
    u32 tk[8];
    job_tokens(mask, tk);
    u32 xrow[8];
#pragma unroll
    for (u32 r = 0; r < 8; ++r) xrow[r] = SCR_XR + 3 * 16384 + tk[r] * (D / 2);
    const std::uint16_t* xh = reinterpret_cast<const std::uint16_t*>(scratch);
    const u32 hl = lane >> 1;   // dword of this lane's column in a K16 step
    float8 accG = {0, 0, 0, 0, 0, 0, 0, 0}, accU = {0, 0, 0, 0, 0, 0, 0, 0};
    u32 wg[DW], wu[DW];
#pragma unroll
    for (u32 i = 0; i < DW; ++i) { wg[i] = gate_bank[at + 16 * i]; wu[i] = up_bank[at + 16 * i]; }
#pragma unroll 1
    for (u32 it = 0; it < 16; ++it) {
        u32 ng[DW], nu[DW];
        const u32 nx = at + sycl::min(it + 1, 15u) * (DW * 16);
#pragma unroll
        for (u32 i = 0; i < DW; ++i) { ng[i] = gate_bank[nx + 16 * i]; nu[i] = up_bank[nx + 16 * i]; }
#pragma unroll
        for (u32 st = 0; st < 8; ++st) {
            short8 a;
#pragma unroll
            for (u32 r = 0; r < 8; ++r)
                a[r] = r < 2 * NP ? short(xh[2 * (xrow[r] + (it * 8 + st) * 8 + hl) + (lane & 1)]) : short(0);
            accG = mma(a, fragment_lanes<GB, false>(bk, wg, st), accG);
            accU = mma(a, fragment_lanes<GB, !BOOK1>(bk, wu, st), accU);
        }
#pragma unroll
        for (u32 i = 0; i < DW; ++i) { wg[i] = ng[i]; wu[i] = nu[i]; }
    }
    const u32 r = j0 + lane;
    const float sg = scale_at(aux, AUX_SC_GATE, e * FF + r), su = scale_at(aux, AUX_SC_UP, e * FF + r);
#pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        if (i < n) {
            const u32 route = (routes >> (4 * tk[i])) & 15u;
            scratch[SCR_ACT + (tk[i] * 9 + route) * FF + r] = asu(swiglu_of(accG[i], accU[i], sg, su));
        }
    }
}

// splitProjection<Up, Pairs> over the lane layout (expert_row = expert * 512 + row of the bank)
template<int GB, bool UP, u32 NP>
inline float8 split_projection_lanes(const u32* bank, const u32* scratch, const Books& bk, u32 expert_row, const u32 (&xrow)[8], u32 lane) {
    constexpr u32 DW = shifter_lanes::dwords(GB);
    const u32 at = ((expert_row >> 4) * 16 * DW * 16) + (expert_row & 15u);
    const std::uint16_t* xh = reinterpret_cast<const std::uint16_t*>(scratch);
    u32 words[DW];
#pragma unroll
    for (u32 i = 0; i < DW; ++i) words[i] = bank[at + 16 * i];
    float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (u32 it = 0; it < 16; ++it) {
        u32 next[DW];
        const u32 nx = at + sycl::min(it + 1, 15u) * (DW * 16);
#pragma unroll
        for (u32 i = 0; i < DW; ++i) next[i] = bank[nx + 16 * i];
        // the iteration's 128 columns of each token row: column 16 step + l is word `step` of lane l
        ushort8 xs[2 * NP];
#pragma unroll
        for (u32 r = 0; r < 2 * NP; ++r) xs[r] = block_read8(xh + 2 * (xrow[r] + it * 64));
#pragma unroll
        for (u32 step = 0; step < 8; ++step) {
            short8 a;
#pragma unroll
            for (u32 r = 0; r < 8; ++r) a[r] = r < 2 * NP ? short(xs[r < 2 * NP ? r : 0][step]) : short(0);
            acc = mma(a, fragment_lanes<GB, UP>(bk, words, step), acc);
        }
#pragma unroll
        for (u32 i = 0; i < DW; ++i) words[i] = next[i];
    }
    return acc;
}

// splitProjection<Up, Pairs>: one projection (gate or up) of a 16-row tile, row-major bank
template<int GB, bool UP, u32 NP>
inline float8 split_projection(const u32* bank, const u32* scratch, const Books& bk, u32 expert_row, const u32 (&xrow)[8], u32 lane) {
    using F = Fmt<GB>;
    const u32 base = (expert_row * F::STRIDE) >> 2;
    const std::uint16_t* xh = reinterpret_cast<const std::uint16_t*>(scratch);
    const u32 hl = lane >> 1;
    u32 words[F::WORDS];
#pragma unroll
    for (u32 i = 0; i < F::WORDS; ++i) words[i] = bank[base + i];
    float8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (u32 block = 0; block < F::BLOCKS; ++block) {
        u32 next[F::WORDS];
        const u32 at = base + F::WORDS * sycl::min(block + 1, F::BLOCKS - 1);
#pragma unroll
        for (u32 i = 0; i < F::WORDS; ++i) next[i] = bank[at + i];
#pragma unroll
        for (u32 step = 0; step < F::STEPS; ++step) {
            short8 a;
#pragma unroll
            for (u32 r = 0; r < 8; ++r)
                a[r] = r < 2 * NP ? short(xh[2 * (xrow[r] + (block * F::STEPS + step) * 8 + hl) + (lane & 1)]) : short(0);
            acc = mma(a, fragment<GB, UP>(bk, words, step), acc);
        }
#pragma unroll
        for (u32 i = 0; i < F::WORDS; ++i) words[i] = next[i];
    }
    return acc;
}

template<int GB, u32 NP, bool LANES>
inline void split_gate_up(const sycl::nd_item<3>& it, const u32* gate_bank, const u32* up_bank, const u32* aux, u32* scratch,
                          const Books& bk, float* gate_tile, u32 expert, u32 mask, u32 routes, u32 row, u32 sgi, u32 lane) {
    const u32 active = popcount(mask);
    u32 tk[8];
    job_tokens(mask, tk);
    u32 xrow[8];
#pragma unroll
    for (u32 r = 0; r < 8; ++r) xrow[r] = SCR_XR + 3 * 16384 + tk[r] * (D / 2);
    const u32 expert_row = expert * FF + row + lane;
    const bool up = sgi >= 4;
    float8 acc;
    if constexpr (LANES) {
        // one loop for gate and up, the bank and its books chosen at run time: half the code a core has to fetch while the weights stream
        const bool up_group = it.get_sub_group().get_group_linear_id() >= 4;       // == up; uniform for the compiler
        const Books own{up_group ? bk.b14 : bk.a14, nullptr, up_group ? bk.b17a : bk.a17a, up_group ? bk.b17b : bk.a17b, nullptr, nullptr};
        acc = split_projection_lanes<GB, false, NP>(up_group ? up_bank : gate_bank, scratch, own, expert_row, xrow, lane);
    } else {
        if (up) acc = split_projection<GB, true, NP>(up_bank, scratch, bk, expert_row, xrow, lane);
        else acc = split_projection<GB, false, NP>(gate_bank, scratch, bk, expert_row, xrow, lane);
    }
    local_barrier(it);                          // every subgroup is done with the books the gate tile overwrites
    if (!up) {
#pragma unroll
        for (u32 i = 0; i < 8; ++i) gate_tile[sgi * 128 + i * 16 + lane] = acc[i];
    }
    local_barrier(it);
    if (up) {
        const float sgs = scale_at(aux, AUX_SC_GATE, expert_row), ups = scale_at(aux, AUX_SC_UP, expert_row);
#pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            if (i < active) {
                const u32 route = (routes >> (4 * tk[i])) & 15u;
                const float g = gate_tile[(sgi - 4) * 128 + i * 16 + lane];
                scratch[SCR_ACT + (tk[i] * 9 + route) * FF + row + lane] = asu(swiglu_of(g, acc[i], sgs, ups));
            }
        }
    }
}

// B fragment of 16 columns from column k0 of the shared expert's row at byte `row`, any format
template<int S> inline int8v shared_fragment(const u32* shared_w, u32 row, u32 k0) {
    int8v b;
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        const f4 w = shared_field<S>(shared_w, row, k0 >> 7, ((k0 & 127u) >> 2) + j);
        b[2 * j] = int(f32_to_f16(w.x) | (f32_to_f16(w.y) << 16));
        b[2 * j + 1] = int(f32_to_f16(w.z) | (f32_to_f16(w.w) << 16));
    }
    return b;
}

// sharedTileXmx: 16 rows of the shared expert (SF: its format, 0: `shared_bits`), K split 8 ways over the subgroups, activations of kind 1 (gate) / 2 (up)
template<int SF, bool WIDE = false>
inline void shared_tile(const sycl::nd_item<3>& it, const u32* shared_w, const u32* aux, u32* scratch, float* sh_sums,
                        u32 shared_bits, u32 tokens, u32 tile, u32 sgi, u32 lane, u32 tid, u32 token0 = 0) {
    const u32 row = tile * 16 + lane;
    const u32 gAt = (SH_GATE + row * 2048) >> 2, uAt = (SH_UP + row * 2048) >> 2;
    const float* scr = reinterpret_cast<const float*>(scratch);
    const u32 last = tokens - 1;
    float8 accG = {0, 0, 0, 0, 0, 0, 0, 0}, accU = {0, 0, 0, 0, 0, 0, 0, 0};
    auto act = [&](u32 kind, u32 k0) {
        short8 a;
#pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const float x = scr[(WIDE ? wide::XR + kind * wide::XR_KIND : SCR_XR + kind * 16384) + sycl::min(token0 + r, last) * D + k0 + lane];
            a[r] = short(sycl::bit_cast<std::uint16_t>(sycl::half(x)));
        }
        return a;
    };
    auto i8frag = [&](const u32 (&raw)[4]) {
        int8v b;
#pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            const u32 w = raw[i / 2], sh = 16 * (i & 1);
            const u32 lo = f32_to_f16(float(i32(w << (24 - sh)) >> 24)), hi = f32_to_f16(float(i32(w << (16 - sh)) >> 24));
            b[i] = int(lo | (hi << 16));
        }
        return b;
    };
    if constexpr (SF == 8) {
#pragma unroll 1
    for (u32 k = sgi * 256; k < sgi * 256 + 256; k += 64) {
        u32 rg[4][4], ru[4][4];
#pragma unroll
        for (u32 t = 0; t < 4; ++t)
#pragma unroll
            for (u32 c = 0; c < 4; ++c) { rg[t][c] = shared_w[gAt + (k >> 2) + 4 * t + c]; ru[t][c] = shared_w[uAt + (k >> 2) + 4 * t + c]; }
#pragma unroll
        for (u32 t = 0; t < 4; ++t) {
            accG = mma(act(1, k + 16 * t), i8frag(rg[t]), accG);
            accU = mma(act(2, k + 16 * t), i8frag(ru[t]), accU);
        }
    }
    } else with_shared<SF>(shared_bits, [&]<int S>() {
        const u32 g0 = SH_GATE + row * shared_row(S, D), u0 = shared_up(S) + row * shared_row(S, D);
#pragma unroll 1
        for (u32 k = sgi * 256; k < sgi * 256 + 256; k += 16) {
            accG = mma(act(1, k), shared_fragment<S>(shared_w, g0, k), accG);
            accU = mma(act(2, k), shared_fragment<S>(shared_w, u0, k), accU);
        }
    });
#pragma unroll
    for (u32 i = 0; i < 8; ++i) {
        sh_sums[(sgi * 2) * 128 + i * 16 + lane] = accG[i];
        sh_sums[(sgi * 2 + 1) * 128 + i * 16 + lane] = accU[i];
    }
    local_barrier(it);
    if (tid < 128) {
        const u32 t = token0 + tid / 16, nn = tid % 16, out_row = tile * 16 + nn;
        float vg = 0, vu = 0;
#pragma unroll
        for (u32 q = 0; q < 8; ++q) { vg += sh_sums[(q * 2) * 128 + tid]; vu += sh_sums[(q * 2 + 1) * 128 + tid]; }
        if (t < tokens)
            scratch[(WIDE ? wide::ACT : SCR_ACT) + (t * 9 + 8) * FF + out_row] =
                asu(swiglu_of(vg, vu, scale_at(aux, AUX_SC_SG, out_row), scale_at(aux, AUX_SC_SU, out_row)));
    }
}

template<int GB, bool PLANE, bool BOOK1, bool SPLIT, bool LANES = false, int SF = 8>
void gate_up_xmx(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 BOOK_U1 = aux_book_u1<GB>();
    const auto args = d.constants<Args>();
    const u32* gate_bank = d.binding<const u32>(0);
    const u32* up_bank = d.binding<const u32>(1);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    queue.submit([&](sycl::handler& h) {
        constexpr std::size_t n14a = GB == 14 ? 1024 : GB == 12 ? 256 : 1, n14b = BOOK1 ? 1 : n14a;
        constexpr std::size_t n17a = GB == 17 ? 256 : 1, n17b = GB == 17 ? 512 : 1;
        // The split kernel keeps one area of local memory a group, at most 16 KB: an Xe2 core holds 128 KB, and above 16 KB fewer
        // than eight of its 8-thread groups are resident. A group of the shared expert uses it for the partial sums; a group of a
        // routed expert for the gate books, then the up books (words below), and the gate tile over the books after their last use.
        constexpr std::size_t SUM_WORDS = 8 * 2 * 128;
        constexpr std::size_t B14A = 0, B14B = B14A + 2 * n14a, A17A = 0, A17B = A17A + n17a, B17A = A17B + n17b, B17B = B17A + n17a;
        constexpr std::size_t BOOK_WORDS = GB == 17 ? B17B + n17b : B14B + 2 * n14b;
        constexpr std::size_t SPLIT_WORDS = BOOK_WORDS > SUM_WORDS ? BOOK_WORDS : SUM_WORDS;
        static_assert(!SPLIT || SPLIT_WORDS * 4 <= 16384);
        sycl::local_accessor<u2, 1> la14(SPLIT ? 1 : n14a, h), lb14(SPLIT ? 1 : n14b, h);
        sycl::local_accessor<u32, 1> la17a(SPLIT ? 1 : n17a, h), la17b(SPLIT ? 1 : n17b, h), lb17a(SPLIT ? 1 : n17a, h), lb17b(SPLIT ? 1 : n17b, h);
        sycl::local_accessor<float, 1> sums(SPLIT ? 1 : SUM_WORDS, h);
        sycl::local_accessor<u32, 1> area(SPLIT ? SPLIT_WORDS : 1, h);
        const auto body = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const u32 tid = id.index, sgi = tid / 16, lane = tid & 15;
            const u32 S = args.flags, SHY = 8 / S;
            const u32 slot = id.gy - SHY;
            const u32 rec = args.routeBase;
            // A thread must end with no load in flight (another launch takes over its registers). The compiler issues these four
            // ahead of the branch below for the shared expert's threads too, so every thread uses them here: the use waits,
            // and the store it guards goes to the group's own local memory before anything is kept there.
            const u32 n_dist = scratch[rec + REC_NDIST];
            const u32 e = scratch[rec + REC_DIST + slot];
            const u32 job_mask = scratch[rec + REC_MASK + slot];
            const u32 job_routes = scratch[rec + REC_ROUTES + slot];
            if ((n_dist ^ e ^ job_mask ^ job_routes) == 0x6d2b79f5u) area[0] = 0;
            if (id.gy < SHY) {
                float* shared_sums = SPLIT ? reinterpret_cast<float*>(&area[0]) : &sums[0];
                shared_tile<SF>(it, shared_w, aux, scratch, shared_sums, args.sharedBits, args.tokens, id.gy * (4 * S) + id.gx, sgi, lane, tid);
                return;
            }
            if (slot >= n_dist) return;
            const u32 j0 = (id.gx * (8 / S) + sgi / S) * 16;
            u32* la = &area[0];
            u2* a14 = SPLIT ? reinterpret_cast<u2*>(la + B14A) : &la14[0];
            u2* b14 = BOOK1 ? a14 : SPLIT ? reinterpret_cast<u2*>(la + B14B) : &lb14[0];
            u32* a17a = SPLIT ? la + A17A : &la17a[0];
            u32* a17b = SPLIT ? la + A17B : &la17b[0];
            u32* b17a = SPLIT ? la + B17A : &lb17a[0];
            u32* b17b = SPLIT ? la + B17B : &lb17b[0];
            const Books bk{a14, b14, a17a, a17b, b17a, b17b};
            if constexpr (GB == 17) {
                u32 ba[3], bb[3];
#pragma unroll
                for (u32 i = 0; i < 3; ++i) { ba[i] = ld(aux, AUX_BOOK_G + 4 * (tid + 128 * i)); bb[i] = ld(aux, BOOK_U1 + 4 * (tid + 128 * i)); }
                auto fill17 = [&](const u32 (&w)[3], u32* fa, u32* fb) {
                    fa[2 * tid] = f16pair_of_bytes(w[0] & 255u, (w[0] >> 8) & 255u);
                    fa[2 * tid + 1] = f16pair_of_bytes((w[0] >> 16) & 255u, w[0] >> 24);
#pragma unroll
                    for (u32 k = 1; k < 3; ++k) {
                        const u32 ei = 2 * (tid + 128 * (k - 1));
                        fb[ei] = f16pair_of_bytes(w[k] & 255u, (w[k] >> 8) & 255u);
                        fb[ei + 1] = f16pair_of_bytes((w[k] >> 16) & 255u, w[k] >> 24);
                    }
                };
                fill17(ba, a17a, a17b);
                fill17(bb, b17a, b17b);
            } else if constexpr (GB >= 12) {
                constexpr u32 PARTS = shifter_lanes::book_words(GB) / 128;
                u32 ba[PARTS], bb[PARTS];
#pragma unroll
                for (u32 i = 0; i < PARTS; ++i) {
                    ba[i] = ld(aux, AUX_BOOK_G + 4 * (tid + 128 * i));
                    if constexpr (!BOOK1) bb[i] = ld(aux, BOOK_U1 + 4 * (tid + 128 * i));
                }
#pragma unroll
                for (u32 i = 0; i < PARTS; ++i) {
                    a14[tid + 128 * i] = u2{f16pair_of_mags(ba[i] & 255u, (ba[i] >> 8) & 255u), f16pair_of_mags((ba[i] >> 16) & 255u, ba[i] >> 24)};
                    if constexpr (!BOOK1)
                        b14[tid + 128 * i] = u2{f16pair_of_mags(bb[i] & 255u, (bb[i] >> 8) & 255u), f16pair_of_mags((bb[i] >> 16) & 255u, bb[i] >> 24)};
                }
            }
            if constexpr (GB >= 12) local_barrier(it);
            const u32 job_count = popcount(job_mask);
            if constexpr (SPLIT) {
                const u32 row = (id.gx * 4 + (sgi & 3u)) * 16;
                float* gt = reinterpret_cast<float*>(la);
                if (job_count <= 2) split_gate_up<GB, 1, LANES>(it, gate_bank, up_bank, aux, scratch, bk, gt, e, job_mask, job_routes, row, sgi, lane);
                else if (job_count <= 4) split_gate_up<GB, 2, LANES>(it, gate_bank, up_bank, aux, scratch, bk, gt, e, job_mask, job_routes, row, sgi, lane);
                else split_gate_up<GB, 4, LANES>(it, gate_bank, up_bank, aux, scratch, bk, gt, e, job_mask, job_routes, row, sgi, lane);
            } else if constexpr (LANES) {
                if (job_count <= 2) routed_tile_lanes<GB, 1, BOOK1>(gate_bank, up_bank, aux, scratch, bk, e, job_mask, job_routes, j0, lane);
                else if (job_count <= 4) routed_tile_lanes<GB, 2, BOOK1>(gate_bank, up_bank, aux, scratch, bk, e, job_mask, job_routes, j0, lane);
                else routed_tile_lanes<GB, 4, BOOK1>(gate_bank, up_bank, aux, scratch, bk, e, job_mask, job_routes, j0, lane);
            } else {
                if (job_count <= 2) routed_tile_d<GB, 1, PLANE, BOOK1>(gate_bank, up_bank, aux, scratch, bk, e, job_mask, job_routes, j0, lane);
                else if (job_count <= 4) routed_tile_d<GB, 2, PLANE, BOOK1>(gate_bank, up_bank, aux, scratch, bk, e, job_mask, job_routes, j0, lane);
                else routed_tile_d<GB, 4, PLANE, BOOK1>(gate_bank, up_bank, aux, scratch, bk, e, job_mask, job_routes, j0, lane);
            }
        };
        namespace ix = sycl::ext::intel::experimental;
        if constexpr (GB > 5 && GB < 12)     // two iterations of 26 or 32 words a row stay in registers
            h.parallel_for(shifter_sycl::range(d.groups, 128), sycl::ext::oneapi::experimental::properties{ix::grf_size<256>}, body);
        else h.parallel_for(shifter_sycl::range(d.groups, 128), body);
    });
}

// ---- 9 to 32 tokens (scratch layout moefuse::wide) ----
// The groups, registers and arithmetic of the narrow kernel over the router's work list, whose jobs have at most eight tokens: in a pass of 32
// rows three of 81 experts have more, and are read once for each eight. Grid (8, 4 * pieces + jobs): the shared expert's 32 tiles for
// each eight tokens, neighbours in the order of the groups, so that a tile's weights are still in the L2 for its second piece; then a row of
// groups a job. The host does not know how many jobs there are; groups past the last return at once.
template<int GB, u32 NP>
inline void job_gate_up(const sycl::nd_item<3>& it, const u32* gate_bank, const u32* up_bank, const u32* aux, u32* scratch, const Books& bk,
                        float* gate_tile, u32 expert, u32 active, const u32 (&pairs)[4], u32 row, u32 sgi, u32 lane) {
    u32 pair[8], xrow[8];
#pragma unroll
    for (u32 r = 0; r < 8; ++r) {
        pair[r] = (pairs[r / 2] >> (16 * (r & 1u))) & 0xffffu;
        xrow[r] = wide::XH + ((pair[r] * 7282u) >> 16) * (D / 2);           // the token: pair / 9 for pairs below 16384
    }
    const u32 expert_row = expert * FF + row + lane;
    const bool up = sgi >= 4, up_group = it.get_sub_group().get_group_linear_id() >= 4;          // the same; the second is uniform for the compiler
    const Books own{up_group ? bk.b14 : bk.a14, nullptr, up_group ? bk.b17a : bk.a17a, up_group ? bk.b17b : bk.a17b, nullptr, nullptr};
    const float8 acc = split_projection_lanes<GB, false, NP>(up_group ? up_bank : gate_bank, scratch, own, expert_row, xrow, lane);
    local_barrier(it);                          // every subgroup is done with the books the gate tile overwrites
    if (!up) {
#pragma unroll
        for (u32 i = 0; i < 8; ++i) gate_tile[sgi * 128 + i * 16 + lane] = acc[i];
    }
    local_barrier(it);
    if (!up) return;
    const float sgs = scale_at(aux, AUX_SC_GATE, expert_row), ups = scale_at(aux, AUX_SC_UP, expert_row);
#pragma unroll
    for (u32 i = 0; i < 8; ++i)
        if (i < active)
            scratch[wide::ACT + pair[i] * FF + row + lane] = asu(swiglu_of(gate_tile[(sgi - 4) * 128 + i * 16 + lane], acc[i], sgs, ups));
}

template<int GB, int SF>
void gate_up_jobs(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 BOOK_U1 = aux_book_u1<GB>();
    const u32 tokens = d.constants<Args>().tokens, shared_bits = d.constants<Args>().sharedBits;
    const u32* gate_bank = d.binding<const u32>(0);
    const u32* up_bank = d.binding<const u32>(1);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    const u32 pieces = (tokens + 7) / 8, shared_rows = 4 * pieces;
    const u32 step = pieces == 3 ? 21846u : 65536u / pieces;                 // group / pieces for the groups of the shared expert (below 128)
    const shifter_sycl::Groups groups{8, shared_rows + 8 * tokens, 1};
    queue.submit([&](sycl::handler& h) {
        // local memory of a group as in gate_up_xmx: partial sums, or the gate books, then the up books, and the gate tile over them
        constexpr std::size_t n14 = GB == 14 ? 1024 : GB == 12 ? 256 : 0, n17a = GB == 17 ? 256 : 0, n17b = GB == 17 ? 512 : 0;
        constexpr std::size_t BOOK = GB == 17 ? n17a + n17b : 2 * n14, SUM_WORDS = 8 * 2 * 128, AREA = 2 * BOOK > SUM_WORDS ? 2 * BOOK : SUM_WORDS;
        static_assert(AREA * 4 <= 16384);
        sycl::local_accessor<u32, 1> area(AREA, h);
        const auto body = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const u32 tid = id.index, sgi = tid / 16, lane = tid & 15;
            const u32 slot = id.gy - shared_rows;                       // shared groups: a wrapped number, whose words are still in the scratch
            // used by every thread in front of the branch: none may end with a load in flight (gate_up_xmx)
            const u32* job = scratch + (wide::WORK + slot * wide::WORK_WORDS);
            const u32 n_jobs = scratch[wide::REC_NWORK], e = job[0], active = job[1];
            const u32 pairs[4] = {job[2], job[3], job[4], job[5]};
            const std::uint64_t arguments = reinterpret_cast<std::uint64_t>(gate_bank) ^ reinterpret_cast<std::uint64_t>(up_bank) ^
                reinterpret_cast<std::uint64_t>(shared_w) ^ reinterpret_cast<std::uint64_t>(aux);
            if ((n_jobs ^ e ^ active ^ pairs[0] ^ pairs[1] ^ pairs[2] ^ pairs[3]) == 0x6d2b79f5u || arguments == 0x5eed5eed5eedull) area[0] = 0;
            u32* la = &area[0];
            if (id.gy < shared_rows) {
                const u32 group = id.gy * 8 + id.gx, tile = (group * step) >> 16;
                shared_tile<SF, true>(it, shared_w, aux, scratch, reinterpret_cast<float*>(la), shared_bits, tokens, tile, sgi, lane, tid, (group - tile * pieces) * 8);
                return;
            }
            if (slot >= n_jobs) return;
            const auto fill = [&](u32 book, u32* to) {
                if constexpr (GB == 12 || GB == 14) {
                    u2* f14 = reinterpret_cast<u2*>(to);
#pragma unroll
                    for (u32 i = 0; i < shifter_lanes::book_words(GB) / 128; ++i) {
                        const u32 v = ld(aux, book + 4 * (tid + 128 * i));
                        f14[tid + 128 * i] = u2{f16pair_of_mags(v & 255u, (v >> 8) & 255u), f16pair_of_mags((v >> 16) & 255u, v >> 24)};
                    }
                } else if constexpr (GB == 17) {
#pragma unroll
                    for (u32 i = 0; i < 3; ++i) {
                        const u32 v = ld(aux, book + 4 * (tid + 128 * i));
                        u32* at = i == 0 ? to + 2 * tid : to + n17a + 2 * (tid + 128 * (i - 1));
                        at[0] = f16pair_of_bytes(v & 255u, (v >> 8) & 255u);
                        at[1] = f16pair_of_bytes((v >> 16) & 255u, v >> 24);
                    }
                }
            };
            if constexpr (GB >= 12) {
                fill(AUX_BOOK_G, la);
                fill(BOOK_U1, la + BOOK);
                local_barrier(it);
            }
            const Books bk{reinterpret_cast<u2*>(la), reinterpret_cast<u2*>(la + BOOK), la, la + n17a, la + BOOK, la + BOOK + n17a};
            const u32 row = (id.gx * 4 + (sgi & 3u)) * 16;
            float* tile = reinterpret_cast<float*>(la);
            if (active <= 2) job_gate_up<GB, 1>(it, gate_bank, up_bank, aux, scratch, bk, tile, e, active, pairs, row, sgi, lane);
            else if (active <= 4) job_gate_up<GB, 2>(it, gate_bank, up_bank, aux, scratch, bk, tile, e, active, pairs, row, sgi, lane);
            else job_gate_up<GB, 4>(it, gate_bank, up_bank, aux, scratch, bk, tile, e, active, pairs, row, sgi, lane);
        };
        namespace ix = sycl::ext::intel::experimental;
        if constexpr (GB > 5 && GB < 12)     // as in gate_up_xmx
            h.parallel_for(shifter_sycl::range(groups, 128), sycl::ext::oneapi::experimental::properties{ix::grf_size<256>}, body);
        else h.parallel_for(shifter_sycl::range(groups, 128), body);
    });
}

template<int GB, int SF>
void gate_up_split_lanes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    if constexpr ((SF == 8 && (GB == 14 || GB == 17)) || GB == 4 || GB == 5)
        if (gate_up_int8(queue, d, GB)) return;
    const u32 tokens = d.constants<Args>().tokens;
    if (tokens <= 8) return gate_up_xmx<GB, false, false, true, true, SF>(queue, d);
    if (tokens > wide::TOKENS) throw std::invalid_argument("the fused expert kernel takes at most 32 tokens");
    gate_up_jobs<GB, SF>(queue, d);
}

}  // namespace

SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_xmxd_packed) { gate_up_xmx<14, false, false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_xmxp_packed) { gate_up_xmx<14, true, true, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_xmxp_packed) { gate_up_xmx<17, true, false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_split) { gate_up_xmx<14, false, false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_split) { gate_up_xmx<17, false, false, true>(queue, d); }

// lane-layout banks (D67)
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_xmxd_packed_lanes) { gate_up_xmx<14, false, false, false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_xmxp_packed_lanes) { gate_up_xmx<14, false, true, false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_xmxp2_packed_lanes) { gate_up_xmx<14, false, false, false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_xmxd_packed_lanes) { gate_up_xmx<17, false, false, false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_xmxp_packed_lanes) { gate_up_xmx<17, false, false, false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_split_lanes) { gate_up_split_lanes<14, 8>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_split_lanes) { gate_up_split_lanes<17, 8>(queue, d); }
static const shifter_sycl::RegisterLinkUse gate_up_b14_link{"moefuse_gate_up_b14_split_lanes", [](const shifter_sycl::Dispatch& d) { return moefuse::gate_up_int8_link(d, 14); }};
static const shifter_sycl::RegisterLinkUse gate_up_b17_link{"moefuse_gate_up_b17_split_lanes", [](const shifter_sycl::Dispatch& d) { return moefuse::gate_up_int8_link(d, 17); }};
// the other formats, any shared expert format
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b4_split_lanes) { gate_up_split_lanes<4, 0>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b5_split_lanes) { gate_up_split_lanes<5, 0>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b6_split_lanes) { gate_up_split_lanes<6, 0>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b8_split_lanes) { gate_up_split_lanes<8, 0>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b12_split_lanes) { gate_up_split_lanes<12, 0>(queue, d); }

// access declarations (kernel.h): the split kernels over both bank layouts
static const shifter_sycl::RegisterAccess gate_up_b14_split_access{"moefuse_gate_up_b14_split", &moefuse::access::gate_up_split<14>};
static const shifter_sycl::RegisterAccess gate_up_b17_split_access{"moefuse_gate_up_b17_split", &moefuse::access::gate_up_split<17>};
static const shifter_sycl::RegisterAccess gate_up_b4_split_lanes_access{"moefuse_gate_up_b4_split_lanes", &moefuse::access::gate_up_split<4>};
static const shifter_sycl::RegisterAccess gate_up_b5_split_lanes_access{"moefuse_gate_up_b5_split_lanes", &moefuse::access::gate_up_split<5>};
static const shifter_sycl::RegisterAccess gate_up_b6_split_lanes_access{"moefuse_gate_up_b6_split_lanes", &moefuse::access::gate_up_split<6>};
static const shifter_sycl::RegisterAccess gate_up_b8_split_lanes_access{"moefuse_gate_up_b8_split_lanes", &moefuse::access::gate_up_split<8>};
static const shifter_sycl::RegisterAccess gate_up_b12_split_lanes_access{"moefuse_gate_up_b12_split_lanes", &moefuse::access::gate_up_split<12>};
static const shifter_sycl::RegisterAccess gate_up_b14_split_lanes_access{"moefuse_gate_up_b14_split_lanes", &moefuse::access::gate_up_split<14>};
static const shifter_sycl::RegisterAccess gate_up_b17_split_lanes_access{"moefuse_gate_up_b17_split_lanes", &moefuse::access::gate_up_split<17>};
