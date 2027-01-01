// The routed down projection and the MoE join on the Xe2 XMX engines, expert-major (B70 decode, passes of 1 to 8 rows).
//
// The per-token kernel (moefuse_down_lanes.cpp) runs one job per (row, routed expert): an expert routed by k rows of a pass has
// its weights read and decoded k times. Eight rows make 64 jobs a layer while only 31 experts are distinct (measured mean, B70,
// SQ3_K_XL). Here a work-group owns one 16-row block of the 2048 output rows and its threads walk the distinct experts of the
// pass, then the shared expert: each expert's block is read and decoded once and multiplies the hidden rows of all of its tokens
// in one DPAS a 16-column step (A: up to eight token rows, B: the 16 output rows of the block). The per-(route, token) products
// wait in shared memory; then the group joins the routes of every token.
//
// Arithmetic: the SQ weights are integers in [-32, 30] and the hidden rows BF16, both exact in BF16 (A16: BF16 operands, FP32
// sums). A routed weight w enters the DPAS as w + 96 (BF16 0x4200 | (2 w + 192): the decoded byte is the whole operand, with no
// int8 to float to BF16 conversion), and a second DPAS adds -96 A for every row. The sums add in another order than the
// per-token kernel's chains of FMAs, so an output can differ by rounding. Everything after the sums is the per-token kernel's:
// the expert row scale in FP32, the join's BF16 steps in route order, the shared expert last.
#include "moefuse_down_xmx.h"
#include "moefuse_common.h"
#include "shifter/native/host/sycl_overrides.h"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace moefuse {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using es::simd;
using u16 = std::uint16_t;
using bf16 = sycl::ext::oneapi::bfloat16;

#define XMX_INLINE SYCL_ESIMD_FUNCTION __attribute__((always_inline)) inline

constexpr int ROWS = 16;                                  // output rows of a work-group: one block of the lane layout
constexpr int ITERATIONS = FF / 128;                      // 4 iterations of 128 hidden columns
constexpr int SQ4_ROW = 18;                               // dwords of a row in an iteration (moefuse_lane_formats.h)
constexpr int ITER_WORDS = ROWS * SQ4_ROW;                // 288 dwords: a block's iteration
constexpr int BLOCK_WORDS = ITERATIONS * ITER_WORDS;      // 1152 dwords: a block
constexpr int BLOCKS = D / ROWS;                          // 128 blocks of an expert
constexpr int ROUTES = 9;                                 // eight routed experts and the shared one
constexpr int SLM_BYTES = ROUTES * 8 * ROWS * 4;          // products by (route, token): 16 floats each

// ---- the hidden rows of one pair: the 128 columns of iteration `it` as BF16 ----
template<bool PACKED>
XMX_INLINE simd<bf16, 128> hidden_rows(const u32* scratch, u32 pair, int it) {
    if constexpr (PACKED) {            // BF16 pairs in column order (moe_rotate_gate_output_bf16)
        simd<u32, 64> raw = es::block_load<u32, 64>(scratch + SCR_ACTR + pair * (FF / 2) + it * 64);
        return simd<bf16, 128>(raw.template bit_cast_view<bf16>());
    } else {                           // floats that hold BF16 values (moe_rotate_wide): their upper halves
        const u32* p = scratch + SCR_ACTR + pair * FF + it * 128;
        simd<u32, 128> w;
        w.template select<64, 1>(0) = es::block_load<u32, 64>(p);
        w.template select<64, 1>(64) = es::block_load<u32, 64>(p + 64);
        simd<u16, 128> high = w.template bit_cast_view<u16>().template select<128, 2>(1);
        return simd<bf16, 128>(high.template bit_cast_view<bf16>());
    }
}

XMX_INLINE void load_iteration(simd<u32, ITER_WORDS>& w, const u32* from) {
#pragma unroll
    for (int i = 0; i < 4; ++i) w.template select<64, 1>(64 * i) = es::block_load<u32, 64>(from + 64 * i);
    w.template select<32, 1>(256) = es::block_load<u32, 32>(from + 256);
}

// Four biased codes a byte (the stored nibbles) and their two state bits (bit 0 = b, bit 1 = h) to the bytes 2 w + 192 of the
// weights w = (2 (code - 8) + b) << h of sq_codes.h (sq_weights<4>): no byte carries into the next.
XMX_INLINE simd<u32, 64> sq4_codes(simd<u32, 64> nibbles, simd<u32, 64> state) {
    const simd<u32, 64> high = (state >> 1u) & 1u;
    const simd<u32, 64> bias = (192u - ((16u - (state & 1u)) << (high + 1u))) * 0x01010101u;
    return (nibbles << (high + 2u)) + bias;
}

// The 32 weights of column step s (fields 0..7) of the sixteen rows: lo[d][row] holds the four weights of field 2d as bytes
// 2 w + 192, hi[d][row] those of field 2d + 1.
XMX_INLINE void decode_step(simd<u32, ITER_WORDS>& w, int s, simd<u32, 64>& lo, simd<u32, 64>& hi) {
    const simd<u32, 64> codes = w.template select<64, 1>(64 * s);
    const simd<u32, 16> states = w.template select<16, 1>((16 + s / 2) * ROWS);
    const simd<u32, 64> all = states.template replicate<4>();
    simd<u32, 64> shift;
#pragma unroll
    for (int d = 0; d < 4; ++d) shift.template select<16, 1>(16 * d) = simd<u32, 16>(16u * (s & 1) + 4u * d);
    lo = sq4_codes(codes & 0x0f0f0f0fu, all >> shift);
    hi = sq4_codes((codes >> 4u) & 0x0f0f0f0fu, all >> (shift + 2u));
}

// DPAS operand B of fields 4h .. 4h + 3, [k pair sd][row][2] with sd = 2j + c for column pair c of field 4h + j: BF16 w + 96,
// which is 0x4200 | (2 w + 192). `b` keeps 0x42 in its high bytes; only the low bytes are written here.
XMX_INLINE void operand_codes(simd<u16, 256>& b, simd<u32, 64>& lo, simd<u32, 64>& hi, int h) {
    auto low = b.template bit_cast_view<std::uint8_t>();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = 2 * h + j / 2;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            if ((j & 1) == 0)
                low.template select<32, 2>(64 * (2 * j + c)) =
                    lo.template bit_cast_view<std::uint8_t, 64, 4>().template select<16, 1, 2, 1>(16 * d, 2 * c);
            else
                low.template select<32, 2>(64 * (2 * j + c)) =
                    hi.template bit_cast_view<std::uint8_t, 64, 4>().template select<16, 1, 2, 1>(16 * d, 2 * c);
        }
    }
}

XMX_INLINE simd<float, ROWS> bf16_round(simd<float, ROWS> v) {          // round_bf16
    simd<u32, ROWS> bits = v.template bit_cast_view<u32>();
    bits = (bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u;
    return bits.template bit_cast_view<float>();
}

XMX_INLINE simd<float, ROWS> row_scales(const u32* aux, u32 base, u32 row) {    // scale_at of 16 rows from `row` (32-byte aligned)
    const auto* p = reinterpret_cast<const u16*>(aux) + base / 2 + row;
    simd<u32, ROWS> bits = es::convert<u32>(es::block_load<u16, ROWS>(p));
    bits <<= 16u;
    return bits.template bit_cast_view<float>();
}

// The rows of one job: the tokens of `mask` in order, their scratch pairs (token * 9 + route) and product slots (route * 8 +
// token); entries past the n tokens are unused.
template<int RC>
XMX_INLINE int job_rows(u32 mask, u32 routes, u32 (&pair)[RC], u32 (&slot)[RC]) {
    u32 left = mask;
#pragma unroll
    for (int i = 0; i < RC; ++i) {
        const u32 token = left != 0 ? es::fbl<u32>(left) : 0u;
        const u32 route = (routes >> (4u * token)) & 15u;
        pair[i] = token * 9 + route;
        slot[i] = route * 8 + token;
        left &= left - 1u;
    }
    return int(es::cbit<u32>(mask));
}

// the columns 16 at .. 16 at + 15 of the RC rows in `a` (128 columns a row)
template<int RC>
XMX_INLINE simd<bf16, RC * 16> rows_at(simd<bf16, RC * 128>& a, int at) {
    simd<bf16, RC * 16> ak;
#pragma unroll
    for (int t = 0; t < RC; ++t) ak.template select<16, 1>(16 * t) = a.template select<16, 1>(128 * t + 16 * at);
    return ak;
}

XMX_INLINE const u32* bank_at(const u32* down, u32 expert, u32 block) {    // block `block` of an expert's lane layout
    return down + (std::size_t(expert) * BLOCKS + block) * BLOCK_WORDS;
}

template<int RC, int THREADS, bool PACKED>
void launch_down(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Args>();
    const u32* down = d.binding<const u32>(2);
    const u32* shared_down = d.binding<const u32>(3) + SH_DOWN / 4;
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    float* out_rows = d.binding<float>(8);
    const u32 tokens = args.tokens, rec = args.routeBase;
    queue.parallel_for(sycl::nd_range<1>(std::size_t(BLOCKS) * THREADS, THREADS), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_BYTES>();
        const u32 block = u32(item.get_group(0)), tid = u32(item.get_local_id(0));
        const u32 row0 = block * ROWS;
        const u32 nd = es::block_load<u32, 1>(scratch + rec + REC_NDIST)[0];
        const simd<u32, 64> dist = es::block_load<u32, 64>(scratch + rec + REC_DIST);
        const simd<u32, 64> masks = es::block_load<u32, 64>(scratch + rec + REC_MASK);
        const simd<u32, 64> route_words = es::block_load<u32, 64>(scratch + rec + REC_ROUTES);
        // ---- jobs tid, tid + THREADS, ... of the list: the distinct experts, then the shared expert (index nd) ----
        simd<u32, ITER_WORDS> w[2];
        simd<u16, 256> b(u16(0x4200));                // the routed operand: high bytes fixed, low bytes per step
        simd<u16, 256> minus(u16(0xC2C0));            // BF16 -96 for every row and column
        bool loaded = false;                          // w[0] holds iteration 0 of the next routed job
#pragma unroll 1
        for (u32 j = tid; j <= nd; j += THREADS) {
            simd<float, RC * ROWS> acc = 0.0f;
            simd<bf16, RC * 128> a;
            u32 pair[RC], slot[RC];
            int n;
            simd<float, ROWS> scale;
            if (j < nd) {
                const u32 expert = dist[j];
                n = job_rows<RC>(masks[j], route_words[j], pair, slot);
                const u32* at = bank_at(down, expert, block);
                const u32 next_j = j + THREADS;
                const u32* next_at = next_j < nd ? bank_at(down, dist[next_j], block) : nullptr;
                if (!loaded) load_iteration(w[0], at);
#pragma unroll
                for (int it = 0; it < ITERATIONS; ++it) {
                    // the next iteration (or the next expert's first) is in flight while this one is decoded and multiplied
                    if (it + 1 < ITERATIONS) load_iteration(w[(it + 1) & 1], at + (it + 1) * ITER_WORDS);
                    else if (next_at != nullptr) load_iteration(w[0], next_at);
#pragma unroll
                    for (int t = 0; t < RC; ++t)
                        if (t < n) a.template select<128, 1>(128 * t) = hidden_rows<PACKED>(scratch, pair[t], it);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        simd<u32, 64> lo, hi;
                        decode_step(w[it & 1], s, lo, hi);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            operand_codes(b, lo, hi, h);
                            simd<bf16, RC * 16> ak = rows_at<RC>(a, 2 * s + h);
                            acc = xmx::dpas<8, RC, float>(acc, simd<bf16, 256>(b.template bit_cast_view<bf16>()), ak);
                            acc = xmx::dpas<8, RC, float>(acc, simd<bf16, 256>(minus.template bit_cast_view<bf16>()), ak);
                        }
                    }
                }
                loaded = next_at != nullptr;
                scale = row_scales(aux, AUX_SC_DOWN, expert * D + row0);
            } else {
                // the shared expert: SQ8 rows of 512 bytes; lane = output row, one gather of four dwords a lane per 16 columns
                n = job_rows<RC>((1u << tokens) - 1u, 0x88888888u, pair, slot);
                const u32* rows = shared_down + std::size_t(row0) * (FF / 4);
                const simd<u32, 16> lane_offsets(0, 512);
#pragma unroll
                for (int it = 0; it < ITERATIONS; ++it) {
                    simd<u32, 64> words[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) words[k] = es::gather<u32, 64, 4>(rows + it * 32 + 4 * k, lane_offsets);
#pragma unroll
                    for (int t = 0; t < RC; ++t)
                        if (t < n) a.template select<128, 1>(128 * t) = hidden_rows<PACKED>(scratch, pair[t], it);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        // words[k][c][row]: the bytes of columns 4c .. 4c + 3 of the step
                        simd<u16, 128> bk;
#pragma unroll
                        for (int c = 0; c < 4; ++c)
#pragma unroll
                            for (int p = 0; p < 2; ++p)
                                bk.template select<16, 1>(16 * (2 * c + p)) =
                                    words[k].template bit_cast_view<u16>().template select<16, 2>(32 * c + p);
                        const simd<std::int8_t, 256> bytes = bk.template bit_cast_view<std::int8_t>();
                        acc = xmx::dpas<8, RC, float>(acc, es::convert<bf16>(bytes), rows_at<RC>(a, k));
                    }
                }
                scale = row_scales(aux, AUX_SC_SD, row0);
            }
#pragma unroll
            for (int t = 0; t < RC; ++t) {
                if (t >= n) continue;
                const simd<float, ROWS> v = acc.template select<ROWS, 1>(ROWS * t) * scale;
                es::slm_block_store<float, ROWS>(slot[t] * ROWS * 4, v);
            }
        }
        es::barrier();

        // ---- the join: token row tid, sixteen output rows; the routes in order, then the shared expert ----
        if (tid >= tokens) return;
        const float* coefficients = reinterpret_cast<const float*>(scratch) + rec + REC_COEF;
        simd<float, 80> coef;
        coef.template select<64, 1>(0) = es::block_load<float, 64>(coefficients);
        coef.template select<16, 1>(64) = es::block_load<float, 16>(coefficients + 64);
        simd<float, ROWS> sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const simd<float, ROWS> routed = bf16_round(es::slm_block_load<float, ROWS>((r * 8 + tid) * ROWS * 4));
            const float c = coef[tid * 9 + r];
            sum = bf16_round(sum + bf16_round(routed * bf16_round(simd<float, ROWS>(c))));
        }
        const float c_shared = coef[tid * 9 + 8];
        const simd<float, ROWS> shared = bf16_round(es::slm_block_load<float, ROWS>((8 * 8 + tid) * ROWS * 4));
        const simd<float, ROWS> out = bf16_round(sum + bf16_round(shared * bf16_round(simd<float, ROWS>(c_shared))));
        es::block_store(out_rows + tid * D + row0, out);
    });
}

// ---- the ticket form (passes of 2 to 8 rows) ----
// The same products and join with the jobs handed out as threads become free. In launch_down thread nd % 8 has the shared expert, twice an
// expert's bytes, on top of two or three routed ones, and the group waits for it at the join. Here the shared jobs start first, a
// ticket in the group's shared memory gives out the routed ones, and a group owns G blocks. A job's own arithmetic is launch_down's, so
// the output is the same bit for bit.
// ROTATE: the launch also does moe_rotate_gate_output_bf16's work: every group rotates the pairs into its shared memory while its first weights
// are on their way, and that launch falls away (down_form().rotate).
// `ahead` > 0: with a job's first weights its thread asks the L2 for the job `ahead` tickets later.
constexpr auto TO_L2 = es::properties{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>};

XMX_INLINE void ask_block(const u32* from) {                  // one block of an expert into the L2, in whole 256-byte loads inside it
#pragma unroll
    for (int i = 0; i < BLOCK_WORDS / 64; ++i) es::prefetch<u32, 64>(from + 64 * i, TO_L2);
}

// Signs, Hadamard-512 and the rounding of moe_rotate_gate_output_bf16, bit for bit. A stage adds and subtracts neighbours and puts the
// sums in the lower half, the differences in the upper: nine of them take the index bits from the lowest to the highest, as that
// kernel does, and leave every element in its place. `plain` (PLAIN_SIGN): an input that is rounded only.
XMX_INLINE void rotate_pair(const u32* scratch, const u32* aux, u32 pair, u32 to) {
    const bool shared = pair % 9 == 8;
    simd<float, FF> v, y;
#pragma unroll
    for (int i = 0; i < 8; ++i) v.template select<64, 1>(64 * i) = es::block_load<float, 64>(reinterpret_cast<const float*>(scratch) + SCR_ACT + pair * FF + 64 * i);
    const auto* from = reinterpret_cast<const std::uint8_t*>(aux) + (shared ? AUX_SIGN_SD : AUX_SIGN_RD);
    simd<std::uint8_t, FF> signs;
#pragma unroll
    for (int i = 0; i < 2; ++i) signs.template select<256, 1>(256 * i) = es::block_load<std::uint8_t, 256>(from + 256 * i);
    esx::wait(signs.template select<64, 1>(256));             // unused where the input is plain: no load may be left on its way
    if (!shared || signs.template bit_cast_view<u32>()[0] != PLAIN_SIGN) {
        simd<u32, FF> flip = es::convert<u32>(signs);
        v.template bit_cast_view<u32>() ^= (flip >> 7u) << 31u;
        const auto stage = [](simd<float, FF>& out, simd<float, FF>& in) SYCL_ESIMD_FUNCTION {
            out.template select<256, 1>(0) = in.template select<256, 2>(0) + in.template select<256, 2>(1);
            out.template select<256, 1>(256) = in.template select<256, 2>(0) - in.template select<256, 2>(1);
        };
#pragma unroll
        for (int two = 0; two < 4; ++two) { stage(y, v); stage(v, y); }
        stage(y, v);
        v = y * H512;
    }
    simd<bf16, FF> rounded = es::convert<bf16>(v);
    simd<u32, FF / 2> words = rounded.template bit_cast_view<u32>();
#pragma unroll
    for (int i = 0; i < 4; ++i) es::slm_block_store<u32, 64>(to + 256 * i, simd<u32, 64>(words.template select<64, 1>(64 * i)));
}

template<int RC, int G, bool ROTATE>
void launch_down_ticket(sycl::queue& queue, const shifter_sycl::Dispatch& d, u32 ahead) {
    constexpr int THREADS = 8 * G, PRODUCTS = ROUTES * 8 * ROWS * 4, S_TICKET = G * PRODUCTS, S_ROWS = S_TICKET + 64;
    constexpr int SLM = S_ROWS + (ROTATE ? RC * 9 * int(FF) * 2 : 0);
    const auto args = d.constants<Args>();
    const u32* down = d.binding<const u32>(2);
    const u32* shared_down = d.binding<const u32>(3) + SH_DOWN / 4;
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    float* out_rows = d.binding<float>(8);
    const u32 tokens = args.tokens, rec = args.routeBase;
    if (reinterpret_cast<std::uintptr_t>(shared_down) % 64) throw std::runtime_error("the shared down weights are not on a 64-byte boundary");
    queue.parallel_for(sycl::nd_range<1>(std::size_t(BLOCKS / G) * THREADS, THREADS), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const u32 block0 = u32(item.get_group(0)) * G, tid = u32(item.get_local_id(0));
        const u32 jobs = es::block_load<u32, 1>(scratch + rec + REC_NDIST)[0] * G;       // routed: expert j / G, block j % G
        const simd<u32, 64> dist = es::block_load<u32, 64>(scratch + rec + REC_DIST);
        const simd<u32, 64> masks = es::block_load<u32, 64>(scratch + rec + REC_MASK);
        const simd<u32, 64> route_words = es::block_load<u32, 64>(scratch + rec + REC_ROUTES);
        // what the join needs, asked for with the record: nothing global is waited for behind the products
        const bool joins = tid / G < tokens;
        simd<float, 9> coef;
        if (joins) coef = es::block_load<float, 9>(reinterpret_cast<const float*>(scratch) + rec + REC_COEF + (tid / G) * 9, es::properties{es::alignment<4>});
        const auto at_job = [&](u32 j) SYCL_ESIMD_FUNCTION { return bank_at(down, dist[j / G], block0 + j % G); };
        const auto take = [&]() SYCL_ESIMD_FUNCTION { return es::slm_atomic_update<es::atomic_op::inc, u32, 1>(simd<u32, 1>(u32(S_TICKET)))[0]; };
        const auto store = [&](simd<float, RC * ROWS>& acc, simd<u16, ROWS>& half, u32 b, u32 (&slot)[RC], int n) SYCL_ESIMD_FUNCTION {
            simd<u32, ROWS> bits = es::convert<u32>(half);
            bits <<= 16u;
            const simd<float, ROWS> scale = bits.template bit_cast_view<float>();
#pragma unroll
            for (int t = 0; t < RC; ++t) {
                if (t >= n) continue;
                const simd<float, ROWS> v = acc.template select<ROWS, 1>(ROWS * t) * scale;
                es::slm_block_store<float, ROWS>(b * PRODUCTS + slot[t] * ROWS * 4, v);
            }
        };
        const auto load_rows = [&](simd<bf16, RC * 128>& a, u32 (&pair)[RC], int n, int it) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int t = 0; t < RC; ++t) {
                if (t >= n) continue;
                if constexpr (ROTATE) {
                    simd<u32, 64> raw = es::slm_block_load<u32, 64>(S_ROWS + pair[t] * FF * 2 + it * 256);
                    a.template select<128, 1>(128 * t) = raw.template bit_cast_view<bf16>();
                } else a.template select<128, 1>(128 * t) = hidden_rows<true>(scratch, pair[t], it);
            }
        };
        const bool shares = tid < u32(G);                    // threads 0..G-1 begin with the shared expert's blocks
        simd<u32, ITER_WORDS> w[2];
        simd<u32, 128> words[2][4];                          // the shared rows: eight columns of dwords by sixteen rows a message
        const u32* rows = shared_down;
        const auto load_shared = [&](int it) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int k = 0; k < 4; ++k)
                words[it & 1][k] = es::load_2d<u32, 8, ROWS, 1, true, false>(rows, FF - 1, D - 1, FF - 1, it * 32 + 8 * k, (block0 + tid) * ROWS);
        };
        const auto look_ahead = [&](u32 j) SYCL_ESIMD_FUNCTION { if (ahead != 0 && j + ahead < jobs) ask_block(at_job(j + ahead)); };
        u32 j = tid - G;                                     // the first routed jobs are the other threads'
        if (shares) load_shared(0);
        else if (j < jobs) { load_iteration(w[0], at_job(j)); look_ahead(j); }
        if (tid == 0) es::slm_block_store<u32, 1>(S_TICKET, simd<u32, 1>(u32(THREADS - G)));
        if constexpr (ROTATE) {
#pragma unroll 1
            for (u32 pair = tid; pair < tokens * 9; pair += THREADS) rotate_pair(scratch, aux, pair, S_ROWS + pair * FF * 2);
        }
        es::barrier();
        // A job's scales come with its weights: waited for behind its products they would cost a round trip in which one iteration is on its way.
        const auto scales_at = [&](u32 base, u32 row) SYCL_ESIMD_FUNCTION { return es::block_load<u16, ROWS>(reinterpret_cast<const u16*>(aux) + base / 2 + row); };
        simd<u16, ROWS> half;
        u32 pair[RC], slot[RC];
        if (shares) {
            half = scales_at(AUX_SC_SD, (block0 + tid) * ROWS);
            simd<float, RC * ROWS> acc = 0.0f;
            simd<bf16, RC * 128> a;
            const int n = job_rows<RC>((1u << tokens) - 1u, 0x88888888u, pair, slot);
#pragma unroll
            for (int it = 0; it < ITERATIONS; ++it) {
                if (it + 1 < ITERATIONS) load_shared(it + 1);
                else if ((j = take()) < jobs) { load_iteration(w[0], at_job(j)); look_ahead(j); }
                load_rows(a, pair, n, it);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    simd<u32, 64> four = words[it & 1][k / 2].template select<64, 1>(64 * (k & 1));      // [c][row]: columns 4c .. 4c + 3
                    simd<u16, 128> bk;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
#pragma unroll
                        for (int p = 0; p < 2; ++p)
                            bk.template select<16, 1>(16 * (2 * c + p)) = four.template bit_cast_view<u16>().template select<16, 2>(32 * c + p);
                    const simd<std::int8_t, 256> bytes = bk.template bit_cast_view<std::int8_t>();
                    acc = xmx::dpas<8, RC, float>(acc, es::convert<bf16>(bytes), rows_at<RC>(a, k));
                }
            }
            store(acc, half, tid, slot, n);
        }
        simd<u16, 256> b(u16(0x4200));                       // as in launch_down
        simd<u16, 256> minus(u16(0xC2C0));
#pragma unroll 1
        while (j < jobs) {                                   // w[0] holds iteration 0 of job j
            simd<float, RC * ROWS> acc = 0.0f;
            simd<bf16, RC * 128> a;
            const u32 slot_of = j / G, mine = j % G, expert = dist[slot_of];
            const int n = job_rows<RC>(masks[slot_of], route_words[slot_of], pair, slot);
            const u32* at = at_job(j);
            half = scales_at(AUX_SC_DOWN, expert * D + (block0 + mine) * ROWS);
            u32 next = jobs;
#pragma unroll
            for (int it = 0; it < ITERATIONS; ++it) {
                if (it + 1 < ITERATIONS) load_iteration(w[(it + 1) & 1], at + (it + 1) * ITER_WORDS);
                else if ((next = take()) < jobs) { load_iteration(w[0], at_job(next)); look_ahead(next); }
                load_rows(a, pair, n, it);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    simd<u32, 64> lo, hi;
                    decode_step(w[it & 1], s, lo, hi);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        operand_codes(b, lo, hi, h);
                        simd<bf16, RC * 16> ak = rows_at<RC>(a, 2 * s + h);
                        acc = xmx::dpas<8, RC, float>(acc, simd<bf16, 256>(b.template bit_cast_view<bf16>()), ak);
                        acc = xmx::dpas<8, RC, float>(acc, simd<bf16, 256>(minus.template bit_cast_view<bf16>()), ak);
                    }
                }
            }
            store(acc, half, mine, slot, n);
            j = next;
        }
        // a thread without a job has not used these: no thread may end with a load on its way
        esx::wait(dist); esx::wait(masks); esx::wait(route_words); esx::wait(coef); esx::wait(half);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 5; ++k) esx::wait(w[i].template select<16, 1>(64 * k));
#pragma unroll
            for (int k = 0; k < 4; ++k) esx::wait(words[i][k].template select<16, 1>(0));
        }
        es::barrier();

        // ---- the join of launch_down: thread tid has block tid % G and token tid / G ----
        const u32 mine = tid % G, token = tid / G;
        if (!joins) return;
        simd<float, ROWS> part[9];                           // all asked for before the first is used
#pragma unroll
        for (int r = 0; r < 9; ++r) part[r] = es::slm_block_load<float, ROWS>(mine * PRODUCTS + (r * 8 + token) * ROWS * 4);
        simd<float, ROWS> sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 9; ++r) {                        // the routes in order, then the shared expert
            const float c = coef[r];
            sum = bf16_round(sum + bf16_round(bf16_round(part[r]) * bf16_round(simd<float, ROWS>(c))));
        }
        es::block_store(out_rows + token * D + (block0 + mine) * ROWS, sum);
    });
}

template<bool PACKED>
void launch_down_rows(sycl::queue& queue, const shifter_sycl::Dispatch& d, u32 tokens) {
    // one thread per job at width 1 (eight experts and the shared one); eight threads share the jobs of wider passes
    if (tokens == 1) launch_down<1, 9, PACKED>(queue, d);
    else if (tokens == 2) launch_down<2, 8, PACKED>(queue, d);
    else if (tokens <= 4) launch_down<4, 8, PACKED>(queue, d);
    else launch_down<8, 8, PACKED>(queue, d);
}

}  // namespace

bool down_xmx_enabled() {
    static const bool enabled = [] {
        const shifter::host::SyclOverrides options;
        const char* v = options.sycl_moe_down.get();
        return !(v && std::string(v) == "scalar");
    }();
    return enabled;
}

static const std::vector<DownForm>& all_down_forms() {
    // SHIFTER_B70_DOWN: unset = "j"; "0" the BF16 kernel behind a rotation launch; "<G>[r][a<n>]" the ticket form with G (1 or 4) blocks a group, r = the rotation inside, a<n> = n
    // tickets read ahead; "i" the INT8 form (moefuse_down_int8.cpp), rotation inside, "j" with 128 registers, "k" with 128 and half the threads: the one that takes links. Several with commas: a replay takes them in turn (replay_variant), the engine the first.
    static const std::vector<DownForm> forms = [] {
        std::vector<DownForm> out;
        const char* v = shifter::host::sycl_diagnostics.moe_down.get();
        for (const char* p = v ? v : ""; *p;) {
            DownForm f;
            if (*p == 'i' || *p == 'j' || *p == 'k') f.int8 = f.rotate = true, f.blocks = 4, f.registers = *p == 'i' ? 256 : 128, f.threads = *p++ == 'j' ? 64 : 32;
            else f.blocks = int(std::strtol(p, const_cast<char**>(&p), 10));
            if (*p == 'r') f.rotate = true, ++p;
            if (*p == 'a') f.ahead = std::uint32_t(std::strtoul(p + 1, const_cast<char**>(&p), 10));
            if ((*p && *p != ',') || (f.blocks != 0 && f.blocks != 1 && f.blocks != 4) || (f.rotate && f.blocks != 4))
                throw std::invalid_argument("SHIFTER_B70_DOWN: i, j, k, or 0, 1 or 4, then r (with 4) and a<n>");
            out.push_back(f);
            if (*p == ',') ++p;
        }
        if (out.empty()) {                                    // the fastest measured: INT8, rotation inside, 128 registers ("j")
            DownForm f;
            f.int8 = f.rotate = true, f.blocks = 4, f.registers = 128, f.threads = 64;
            out.push_back(f);
        }
        return out;
    }();
    return forms;
}
const DownForm& down_form() { return all_down_forms()[std::size_t(shifter_sycl::replay_variant()) % all_down_forms().size()]; }
std::size_t down_forms() { return all_down_forms().size(); }
bool down_int8_format(std::uint32_t bits, std::uint32_t shared) {
    if (!down_xmx_enabled() || down_forms() != 1) return false;
    const DownForm& form = all_down_forms()[0];
    return form.int8 && form.registers == 128 && form.threads == 64 && shared == 8 && (bits == 4 || bits == 5 || bits == 6 || bits == 8);
}
bool down_may_rotate() {
    if (!down_xmx_enabled()) return false;
    for (const DownForm& f : all_down_forms()) if (f.rotate) return true;
    return false;
}

bool down_join_xmx(sycl::queue& queue, const shifter_sycl::Dispatch& d, bool packed) {
    const u32 tokens = d.constants<Args>().tokens;
    if (tokens > 8 && tokens <= wide::TOKENS && packed && (d.constants<Args>().flags & ROTATE_HERE)) return down_join_int8_wide(queue, d), true;
    if (tokens == 0 || tokens > 8) return false;
    if (const DownForm& form = down_form(); form.blocks && packed && (tokens >= 2 || (d.constants<Args>().flags & ROTATE_HERE))) {
        const bool rotate = form.rotate && (d.constants<Args>().flags & ROTATE_HERE);
        if (form.int8) return (form.registers == 256 ? down_join_int8 : form.threads == 32 || d.link ? down_join_int8_linked : down_join_int8_t64)(queue, d, rotate), true;
        const auto rows = [&]<int G, bool ROTATE>() {
            if (tokens == 2) launch_down_ticket<2, G, ROTATE>(queue, d, form.ahead);
            else if (tokens <= 4) launch_down_ticket<4, G, ROTATE>(queue, d, form.ahead);
            else launch_down_ticket<8, G, ROTATE>(queue, d, form.ahead);
        };
        if (form.blocks == 1) rows.template operator()<1, false>();
        else if (rotate) rows.template operator()<4, true>();
        else rows.template operator()<4, false>();
        return true;
    }
    if (packed) launch_down_rows<true>(queue, d, tokens);
    else launch_down_rows<false>(queue, d, tokens);
    return true;
}

}  // namespace moefuse
