// DFlash2 drafter's Xe2 XMX kernels (16-lane subgroup, one 8x16x16 fp16 DPAS tile per step), written in ESIMD:
//   d2_gemv_xe2   xe2_d2_gemv_{fc,q8,dyn,gu,down,sel}  (KS = 4; fc K=10240 Q8, q8 K=2048 Q8, dyn K=2048 bf16,
//                                          gu K=2048 Q8 gate/up, down K=6144 Q8, sel K=2048 bf16)
//   d2_attn_xe2   xe2_d2_attn_chunks
// The original kernels build their CoopMats slot by slot in registers: A slots (2p, 2p+1) of lane l are the two halves of dword l of register p
// (row-major 8x16: rows 2p and 2p+1), B slot j of lane n is half (j & 1) of dword n of register j / 2 (k pairs interleaved), C slot m of
// lane n is C[m][n]. The ESIMD kernels fill the same registers and call xmx::dpas on them, so the DPAS sequence and the k order are the
// kernel's and results are bit-identical (SPMD joint_matrix cannot do this on the B70: element access to a fragment crashes IGC).
#include "dflash_common.h"
#include "esimd_common.h"
#include "shifter/kernels/sycl/linear/pquant/sq_codes.h"
#include <array>
#include <cstdlib>

using namespace d2;
using namespace esx;

namespace {

constexpr u32 CHUNK = 32, NCHUNK = 65, NQ = 64;
constexpr float NEG = -3.0e38f;
constexpr float SCALE = 0.08838834764831845f;

inline int imax(int a, int b) { return a > b ? a : b; }
inline int imin(int a, int b) { return a < b ? a : b; }

struct GemvPush { u32 jobs, njobs, xOff, ldx; };

// The A fragment of the GEMV: the eight token rows of the fp16 activations at xOff (row stride ldx halves), columns k .. k + 15, in one 2D
// block load of 8 rows of 32 bytes, row by row: register p holds rows 2p and 2p + 1, exactly the original's activation(). The original's fp16
// reads flush subnormals; d2_rotate, which writes the inputs of the SQ4 matrices, has flushed them already.
template<bool FLUSH>
SYCL_ESIMD_FUNCTION inline es::simd<u32, 64> activation(const u32* ws, u32 xOff, u32 ldx, u32 k) {
    const u32* rows = reinterpret_cast<const u32*>(reinterpret_cast<const std::uint8_t*>(ws) + xOff);
    const es::simd<u32, 64> a = es::load_2d<u32, 8, 8, 1>(rows, ldx * 2 - 1, 7, ldx * 2 - 1, k / 2, 0);
    if constexpr (FLUSH) return flush_f16_pairs(es::simd<u32, 64>(a));
    return a;
}

// The B fragment of the Q8 weights: raw holds four dword registers (SoA, register q lane l = the codes k0 + 4q .. 4q + 3 of row l, stored in the
// byte order k0 k2 k1 k3); the original makes slot 4q + t of lane l from byte kPerm[t] of that dword, minus 128.
SYCL_ESIMD_FUNCTION inline es::simd<half, 256> q8_b(es::simd<u32, 64> raw) {
    raw ^= 0x80808080u;   // int(code) - 128 == int8(code ^ 0x80)
    es::simd<std::int8_t, 256> bytes = raw.template bit_cast_view<std::int8_t>();
    es::simd<half, 256> b;
    constexpr u32 kPerm[4] = {0, 2, 1, 3};
#pragma unroll
    for (u32 q = 0; q < 4; ++q)
#pragma unroll
        for (u32 t = 0; t < 4; ++t) {
            es::simd<std::int8_t, 16> codes = bytes.template select<16, 4>(q * 64 + kPerm[t]);
            VH h = codes;
            b.template select<16, 2>((2 * q + (t >> 1)) * 32 + (t & 1)) = h;
        }
    return b;
}

// The B fragment of SQ4 weights: raw register q, lane l = the signed 4-bit codes of columns k0 + 8q .. + 7 of row l, `states` two bits
// for every four columns. It is built two columns a register: register d holds, per lane, the weights of columns 2d and 2d + 1 as two
// halves, the two nibbles of byte d % 4 of the dword of columns 8 (d / 4) on. A code is a signed nibble, so n ^ 8 is code + 8 and the
// weight (2 code + s0) << s1 of sq_codes.h is ((n ^ 8) << (1 + s1)) + ((s0 - 16) << s1) on 16-bit halves, with s0 and s1 the state of the
// four columns of d's group. The values are those of the INT8 codes of the same file, so both forms sum the same numbers.
SYCL_ESIMD_FUNCTION inline es::simd<half, 256> sq4_b(es::simd<u32, 32> raw, VU states) {
    es::simd<half, 256> b;
    using V16 = es::simd<std::int16_t, 32>;
    const V16 packed = states.template bit_cast_view<std::int16_t>();
    const V16 state = packed.template replicate_vs_w_hs<16, 2, 2, 0>(0);    // the lane's state byte in both of its halves
    auto bytes = raw.template bit_cast_view<std::uint8_t>();
#pragma unroll
    for (u32 g = 0; g < 4; ++g) {
        const V16 s0 = (state >> (2 * g)) & 1, s1 = (state >> (2 * g + 1)) & 1;
        const V16 shift = s1 + std::int16_t(1), bias = (s0 - std::int16_t(16)) << s1;
#pragma unroll
        for (u32 h = 0; h < 2; ++h) {
            const u32 d = 2 * g + h;
            // each lane's byte d % 4 alone: the shifted copy of the odd column's nibble must not meet other bits of the dword
            const VU x = es::simd<std::uint8_t, 16>(bytes.template select<16, 4>((d / 4) * 64 + d % 4));
            VU nibbles = ((x | (x << 12)) & 0x000f000fu) ^ 0x00080008u;
            const V16 n = nibbles.template bit_cast_view<std::int16_t>();
            const V16 w = (n << shift) + bias;
            b.template select<32, 1>(d * 32) = es::simd<half, 32>(w);
        }
    }
    return b;
}

enum class Form { bf16, q8, sq4 };

// SQ4 weights are in tiles of 16 rows (sycl_dflash2.py `_tiles16`): a tile's codes as [K / 8 dword columns][16 rows] and its states as
// [K / 64 dword columns][16 rows], so that a step reads its 16 rows' codes in one 128-byte block and their states in one 64-byte block.
// The rows of one group are one tile.
// SEQ dispatches (1, 2 or 4) that differ only in their workspace, one a sequence, run as one: every weight is read once for all of them, and
// each sequence's sums are formed in the order of a launch of its own.
template<u32 K, u32 KS, Form FORM, bool GU, u32 SEQ = 1>
void gemv(sycl::queue& queue, const shifter_sycl::Dispatch* ds) {
    const shifter_sycl::Dispatch& d = ds[0];
    constexpr bool Q8 = FORM != Form::bf16, SQ4 = FORM == Form::sq4;      // Q8: a scale a row
    constexpr u32 Tokens = 8, Waves = GU ? 2 * KS : KS;
    constexpr u32 STEPS = K / (KS * 16);
    constexpr u32 DEPTH = Q8 && SEQ < 4 ? 4 : 2;   // steps in flight per wave (four sequences hold more registers)
    static_assert(STEPS % DEPTH == 0);
    const Bind b(d);
    const auto pc = d.constants<GemvPush>();
    const u32* jobs = reinterpret_cast<const u32*>(b.jobs);
    const u32* weights = reinterpret_cast<const u32*>(b.w);
    std::array<std::uint8_t*, SEQ> ws;
    for (u32 q = 0; q < SEQ; ++q) ws[q] = reinterpret_cast<std::uint8_t*>(Bind(ds[q]).ws);
    queue.parallel_for(shifter_sycl::range(d.groups, Waves), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        constexpr u32 PART = Waves * Tokens * 16 * 4;          // shared memory of one sequence
        es::slm_init<SEQ * PART>();
        const u32 first = u32(it.get_group(2)) * 16, wave = u32(it.get_local_id(2));
        const VU lane(0, 1);
        const u32 table = pc.jobs / 4;
        u32 job = 0, previous = 0;
        if constexpr (GU) {
            job = wave / KS;
        } else {
            u32 rowsEnd = jobs[table];
            while (first >= rowsEnd && job + 1 < pc.njobs) {
                previous = rowsEnd;
                ++job;
                rowsEnd = jobs[table + job * 8];
            }
        }
        const u32 wByte = jobs[table + job * 8 + 1];
        const u32 local = first - previous;
        // byte offset of this lane's weight row (SQ4: K / 2 bytes, Q8: K bytes, bf16: 2K bytes) in step i = + k / 2, + k, + 2k
        const VU rowBase = VU(wByte) + (VU(local) + lane) * (Q8 ? K : 2 * K);          // Q8 and BF16: row by row
        const u32 codeTile = wByte + local * (K / 2), stateTile = SQ4 ? jobs[table + job * 8 + 5] + local * (K / 16) : 0u;
        const u32 slice = wave % KS;

        using Raw = std::conditional_t<SQ4, es::simd<u32, 32>, std::conditional_t<Q8, es::simd<u32, 64>, es::simd<u32, 128>>>;
        Raw raw[DEPTH];
        VU states[SQ4 ? DEPTH : 1];
        es::simd<u32, 64> act[DEPTH][SEQ];
        auto load = [&](u32 i, u32 slot) SYCL_ESIMD_FUNCTION {
            const u32 k = slice * 16 + i * (KS * 16);
#pragma unroll
            for (u32 q = 0; q < SEQ; ++q) act[slot][q] = activation<!SQ4>(reinterpret_cast<const u32*>(ws[q]), pc.xOff, pc.ldx, k);
            if constexpr (SQ4) {
                raw[slot] = es::block_load<u32, 32>(weights, codeTile + (k / 8) * 64u);
                states[slot] = es::block_load<u32, 16>(weights, stateTile + (k / 64) * 64u) >> (8 * (k / 16 & 3u));
            } else if constexpr (Q8) raw[slot] = es::gather<u32, 64, 4>(weights, VU(rowBase + k));
            else raw[slot] = es::gather<u32, 128, 8>(weights, VU(rowBase + 2 * k));
        };
#pragma unroll
        for (u32 s = 0; s < DEPTH; ++s) load(s, s);
        es::simd<float, 128> acc[SEQ];
#pragma unroll
        for (u32 q = 0; q < SEQ; ++q) acc[q] = 0.0f;
        for (u32 i0 = 0; i0 < STEPS; i0 += DEPTH) {
#pragma unroll
            for (u32 s = 0; s < DEPTH; ++s) {
                es::simd<half, 256> bm;
                if constexpr (SQ4) {
                    bm = sq4_b(raw[s], states[s]);
                } else if constexpr (Q8) {
                    bm = q8_b(raw[s]);
                } else {
#pragma unroll
                    for (u32 w = 0; w < 8; ++w) {
                        const VU pair = raw[s].template select<16, 1>(w * 16);
                        bf16_b_pair(bm, w, pair);
                    }
                }
#pragma unroll
                for (u32 q = 0; q < SEQ; ++q) {
                    const es::simd<half, 128> a = act[s][q].template bit_cast_view<half>();
                    acc[q] = xmx::dpas<8, 8, float>(acc[q], bm, a);
                }
                if (i0 + s + DEPTH < STEPS) load(i0 + s + DEPTH, s);
            }
        }
#pragma unroll
        for (u32 s = 0; s < DEPTH; ++s) {
            settle(raw[s]);
#pragma unroll
            for (u32 q = 0; q < SEQ; ++q) settle(act[s][q]);
            if constexpr (SQ4) settle(states[s]);
        }
        // partial[(wave * Tokens + token) * 16 + lane] = C[token][lane]
#pragma unroll
        for (u32 q = 0; q < SEQ; ++q) es::slm_block_store<float, 128>(q * PART + wave * 512, acc[q]);
        es::fence<es::memory_kind::local>();
        es::barrier();
        if constexpr (GU) {
            // 64 work items: (token, column pair); wave w < 4 covers tokens 2w, 2w + 1
            if (wave < Tokens / 2) {
                const u32 gateScale = jobs[table + 2], gateOut = jobs[table + 3], upScale = jobs[table + 8 + 2];
                const u32 stride = jobs[table + 4];
                const VU token = VU(2 * wave) + (lane >> 3);   // wave w < 4 covers tokens 2w, 2w + 1
                const VU col = (lane & 7u) << 1;
                const VU at = (token * 16u + col) * 4u;
                VF sgx, sgy, sux, suy;
                if constexpr (Q8) {
                    const VU scaleAt = (VU(local) + col) * 4u;
                    sgx = es::gather<float, 16>(reinterpret_cast<const float*>(b.w + gateScale), scaleAt);
                    sgy = es::gather<float, 16>(reinterpret_cast<const float*>(b.w + gateScale), VU(scaleAt + 4));
                    sux = es::gather<float, 16>(reinterpret_cast<const float*>(b.w + upScale), scaleAt);
                    suy = es::gather<float, 16>(reinterpret_cast<const float*>(b.w + upScale), VU(scaleAt + 4));
                }
#pragma unroll
                for (u32 q = 0; q < SEQ; ++q) {
                    VF gx(0.0f), gy(0.0f), ux(0.0f), uy(0.0f);
#pragma unroll
                    for (u32 split = 0; split < KS; ++split) {
                        gx += es::slm_gather<float, 16>(VU(at + q * PART + split * 512));
                        gy += es::slm_gather<float, 16>(VU(at + q * PART + split * 512 + 4));
                        ux += es::slm_gather<float, 16>(VU(at + q * PART + (KS + split) * 512));
                        uy += es::slm_gather<float, 16>(VU(at + q * PART + (KS + split) * 512 + 4));
                    }
                    if constexpr (Q8) { gx *= sgx; gy *= sgy; ux *= sux; uy *= suy; }
                    const VF one(1.0f);
                    const VF rx = gx / (one + es::exp(VF(-gx))) * ux, ry = gy / (one + es::exp(VF(-gy))) * uy;
                    // pack2h: f32tof16 keeps fp16 subnormals (measured), unlike a half(x) conversion feeding a DPAS
                    VH hx = round_bf16_v(rx), hy = round_bf16_v(ry);
                    es::simd<std::uint16_t, 32> packed;
                    packed.template select<16, 2>(0) = hx.template bit_cast_view<std::uint16_t>();
                    packed.template select<16, 2>(1) = hy.template bit_cast_view<std::uint16_t>();
                    const VU word = packed.template bit_cast_view<u32>();
                    es::scatter(reinterpret_cast<u32*>(ws[q] + gateOut), VU((token * stride + local + col) * 2u), word);
                }
            }
        } else if (wave < Tokens) {             // a thread that writes nothing begins no load: it would end with the load outstanding
            const u32 stride = jobs[table + job * 8 + 4], scaleByte = jobs[table + job * 8 + 2], outByte = jobs[table + job * 8 + 3];
            for (u32 token = wave; token < Tokens; token += Waves) {
                VF scale;
                if constexpr (Q8) scale = es::block_load<float, 16>(reinterpret_cast<const float*>(b.w + scaleByte) + local);
#pragma unroll
                for (u32 q = 0; q < SEQ; ++q) {
                    VF value(0.0f);
#pragma unroll
                    for (u32 split = 0; split < KS; ++split) value += es::slm_block_load<float, 16>(q * PART + split * 512 + token * 64);
                    if constexpr (Q8) value *= scale;
                    es::block_store<float, 16>(reinterpret_cast<float*>(ws[q] + outByte) + token * stride + local, value);
                }
            }
        }
    });
}

}  // namespace

namespace {
// KS, the waves that split K in one 16-row work-group: SHIFTER_D2_KS_<KIND> = 4, 8 or 16 (gu: 4 or 8). The grid does not depend on it.
// Defaults (D81, gemvbench, 5 cold layers): the original's KS = 4 leaves 32 to 160 work-groups on 32 Xe cores; 16 waves (8 for q8, whose
// 2560-row qkv is slower at 16) take dyn 14.3 -> 5.5 us, down 34.1 -> 25.4, fc 61.1 -> 43.2, qkv 11.2 -> 8.8, o 10.9 -> 7.8, sel 12.0 -> 4.8; gu
// (384 groups) is the same at 4 and 8. Only the order of the split-K partial sums changes (rel. 4e-7).
template<u32 K, u32 DEFAULT, Form FORM, bool GU, u32 SEQ = 1>
void gemv_ks(sycl::queue& queue, const shifter_sycl::Dispatch* ds, const char* variable) {
    static const u32 ks = [&] {
        const char* v = std::getenv(variable);
        return v ? u32(std::atoi(v)) : DEFAULT;
    }();
    if (ks == 16 && !GU) gemv<K, 16, FORM, GU, SEQ>(queue, ds);
    else if (ks == 8) gemv<K, 8, FORM, GU, SEQ>(queue, ds);
    else gemv<K, 4, FORM, GU, SEQ>(queue, ds);
}
}  // namespace

namespace {
// Whether the dispatches differ in nothing but the workspace of their sequence.
inline bool one_matrix(const shifter_sycl::Dispatch* ds, std::size_t count) {
    const Bind first(ds[0]);
    const auto pc = ds[0].constants<GemvPush>();
    for (std::size_t i = 1; i < count; ++i) {
        const Bind b(ds[i]);
        const auto other = ds[i].constants<GemvPush>();
        if (b.jobs != first.jobs || b.w != first.w || other.jobs != pc.jobs || other.njobs != pc.njobs || other.xOff != pc.xOff || other.ldx != pc.ldx ||
            ds[i].indirect || ds[i].groups.x != ds[0].groups.x || ds[i].groups.y != ds[0].groups.y || ds[i].groups.z != ds[0].groups.z) return false;
    }
    return !ds[0].indirect;
}
}  // namespace
// A matrix product of the drafter: alone, and for the sequences that draft together.
#define D2_GEMV(name, call)                                                                                                       \
    SHIFTER_SYCL_KERNEL(name) { constexpr u32 SEQ = 1; const shifter_sycl::Dispatch* at = &d; call; }                             \
    SHIFTER_SYCL_MULTI(name) {                                                                                                    \
        const bool shared = one_matrix(ds, count);                                                                                \
        for (const shifter_sycl::Dispatch *at = ds, *end = ds + count; at != end;) {                                              \
            const std::size_t left = std::size_t(end - at);                                                                       \
            if (shared && left >= 4) { constexpr u32 SEQ = 4; call; at += 4; }                                                    \
            else if (shared && left >= 2) { constexpr u32 SEQ = 2; call; at += 2; }                                               \
            else { constexpr u32 SEQ = 1; call; at += 1; }                                                                        \
        }                                                                                                                         \
    }
D2_GEMV(xe2_d2_gemv_fc, (gemv_ks<10240, 16, Form::q8, false, SEQ>(queue, at, "SHIFTER_D2_KS_FC")))
D2_GEMV(xe2_d2_gemv_q8, (gemv_ks<2048, 8, Form::q8, false, SEQ>(queue, at, "SHIFTER_D2_KS_Q8")))
D2_GEMV(xe2_d2_gemv_dyn, (gemv_ks<2048, 16, Form::bf16, false, SEQ>(queue, at, "SHIFTER_D2_KS_DYN")))
D2_GEMV(xe2_d2_gemv_gu, (gemv_ks<2048, 4, Form::q8, true, SEQ>(queue, at, "SHIFTER_D2_KS_GU")))
D2_GEMV(xe2_d2_gemv_down, (gemv_ks<6144, 16, Form::q8, false, SEQ>(queue, at, "SHIFTER_D2_KS_DOWN")))
D2_GEMV(xe2_d2_gemv_sel, (gemv_ks<2048, 16, Form::bf16, false, SEQ>(queue, at, "SHIFTER_D2_KS_SEL")))
// The projections of a drafter that keeps its BF16 weights (FP16 matrix products, FP32 sums). Those with 2,048 columns, except the
// gate/up pair, are xe2_d2_gemv_dyn.
D2_GEMV(xe2_d2_gemv_fc_bf16, (gemv<10240, 16, Form::bf16, false, SEQ>(queue, at)))
D2_GEMV(xe2_d2_gemv_gu_bf16, (gemv<2048, 4, Form::bf16, true, SEQ>(queue, at)))
D2_GEMV(xe2_d2_gemv_down_bf16, (gemv<6144, 16, Form::bf16, false, SEQ>(queue, at)))
// The SQ4 file's own codes and states in tiles of 16 rows, split as the INT8 kernels are.
D2_GEMV(xe2_d2_gemv_sq4, (gemv<2048, 8, Form::sq4, false, SEQ>(queue, at)))
D2_GEMV(xe2_d2_gemv_fc_sq4, (gemv<10240, 16, Form::sq4, false, SEQ>(queue, at)))
D2_GEMV(xe2_d2_gemv_gu_sq4, (gemv<2048, 4, Form::sq4, true, SEQ>(queue, at)))
D2_GEMV(xe2_d2_gemv_down_sq4, (gemv<6144, 16, Form::sq4, false, SEQ>(queue, at)))

// ---- xe2_d2_attn_chunks: grid (65, 2) x 8 subgroups of 16 (subgroup r = draft row r, group y = KV head, group x = 32-position chunk) -------
// Per subgroup: the scores of its eight query heads against the chunk's 32 keys (two C tiles, 8 DPAS steps of 16 head dims), the
// per-head chunk maximum / sum, and the 8 head x 128 dim partial values through two P x V DPAS steps per 16 dims. The original stages the K and
// V tiles in shared memory and builds the B fragments with element reads. Here the K fragments are gathered straight from the ring (lane =
// key: dword e of the gathered row is register e), the V fragments are written to shared memory once per work-group already interleaved as
// the B layout wants them (register r = keys 2r and 2r + 1 of one 16-key tile, lane = dim), so a fragment is one 512-byte block load.
SHIFTER_SYCL_KERNEL(xe2_d2_attn_chunks) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    const u32* ctl = reinterpret_cast<const u32*>(b.ctl);
    const u32* keyRing = reinterpret_cast<const u32*>(b.kv + pc.u[2]);
    const u32* valueRing = reinterpret_cast<const u32*>(b.kv + pc.u[3]);
    const u32* query = reinterpret_cast<const u32*>(b.ws + pc.u[0]);
    const u32 scoreBase = pc.u[1], valueBase = pc.u[1] + 2 * NCHUNK * NQ * 8;
    const u32 causal = pc.u[4];     // the checkpoint's dflash.attention.causal: a block position sees the block only up to itself
    std::byte* ws = b.ws;
    queue.parallel_for(shifter_sycl::range(d.groups, 8), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<2 * 8 * 128 * 4>();   // V fragments: [tile][16-dim block][register][lane]
        const u32 chunk = u32(it.get_group(2)), kv = u32(it.get_group(1)), row = u32(it.get_local_id(2));
        const int hist = int(ctl[CTL_HIST / 4]), first = int(ctl[CTL_FIRST / 4]);
        const int begin = imax(imax(hist - int(WINDOW - 1), 0), first) + int(chunk * CHUNK);
        const int end = imin(begin + int(CHUNK), hist + 8);
        if (begin >= end) return;
        const VU lane(0, 1);

        // K: lane = key, tile 0 = positions begin .. begin + 15, tile 1 = the next 16; keys past `end` read key 0's row (their scores are masked)
        VU keyWord[2];
#pragma unroll
        for (u32 t = 0; t < 2; ++t) {
            const VU position = VU(u32(begin) + 16 * t) + lane;
            const VU ring = pick(position < u32(end), position & (KVRING - 1), VU(0));
            keyWord[t] = ring * 128u + kv * 64u;
        }
        auto key_fragment = [&](u32 t, u32 s) SYCL_ESIMD_FUNCTION { return flush_f16_pairs(es::gather<u32, 128, 8>(keyRing, VU((keyWord[t] + s * 8) * 4u))); };
        // the A fragment of step s: the queries of heads kv * 8 + m (rows m) of draft row `row`, dims 16 s .. 16 s + 15
        auto query_fragment = [&](u32 s) SYCL_ESIMD_FUNCTION {
            es::simd<u32, 64> a;
#pragma unroll
            for (u32 p = 0; p < 4; ++p) {
                const VU head = VU(row * 16 + kv * 8 + 2 * p) + (lane >> 3);
                a.template select<16, 1>(p * 16) = es::gather<u32, 16>(query, (head * 128u + s * 16u + ((lane & 7u) << 1)) * 2u);
            }
            return flush_f16_pairs(a);
        };
        constexpr u32 AHEAD = 2;
        es::simd<u32, 128> keyLeft[8], keyRight[8];
        es::simd<u32, 64> queryTile[8];
#pragma unroll
        for (u32 s = 0; s < AHEAD; ++s) {
            keyLeft[s] = key_fragment(0, s);
            keyRight[s] = key_fragment(1, s);
            queryTile[s] = query_fragment(s);
        }

        // V: this subgroup converts key pairs kp0, kp0 + 2, ... (kp0 = row / 4) of the 32-dim column chunk c = row % 4 into the B layout
        {
            const u32 c = row & 3, kp0 = row >> 2;
            es::simd<u32, 16> x[8], y[8];
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                const u32 kp = kp0 + 2 * i;
                const int p0 = begin + int(2 * kp), p1 = p0 + 1;
                x[i] = 0;
                y[i] = 0;
                if (p0 < end) x[i] = es::block_load<u32, 16>(valueRing + (u32(p0) & (KVRING - 1)) * 128 + kv * 64 + 16 * c);
                if (p1 < end) y[i] = es::block_load<u32, 16>(valueRing + (u32(p1) & (KVRING - 1)) * 128 + kv * 64 + 16 * c);
            }
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                x[i] = flush_f16_pairs(x[i]);
                y[i] = flush_f16_pairs(y[i]);
            }
#pragma unroll
            for (u32 i = 0; i < 8; ++i) {
                const u32 kp = kp0 + 2 * i, tile = kp >> 3, reg = kp & 7;
                VU o0 = (x[i] & 0xffffu) | (y[i] << 16);              // dims 2l:     keys 2kp (low half), 2kp + 1 (high half)
                VU o1 = (x[i] >> 16) | (y[i] & 0xffff0000u);          // dims 2l + 1
                es::simd<u32, 16> low, high;                                  // lanes 0-7 = dims 0-15 of the chunk, lanes 8-15 = dims 16-31
                low.template select<8, 2>(0) = o0.template select<8, 1>(0);
                low.template select<8, 2>(1) = o1.template select<8, 1>(0);
                high.template select<8, 2>(0) = o0.template select<8, 1>(8);
                high.template select<8, 2>(1) = o1.template select<8, 1>(8);
                es::slm_block_store<u32, 16>(((tile * 8 + 2 * c) * 128 + reg * 16) * 4, low);
                es::slm_block_store<u32, 16>(((tile * 8 + 2 * c + 1) * 128 + reg * 16) * 4, high);
            }
        }

        // scores: left = keys 0..15, right = keys 16..31, C[head][key]
        es::simd<float, 128> left(0.0f), right(0.0f);
#pragma unroll
        for (u32 s = 0; s < 8; ++s) {
            if (s + AHEAD < 8) {
                keyLeft[s + AHEAD] = key_fragment(0, s + AHEAD);
                keyRight[s + AHEAD] = key_fragment(1, s + AHEAD);
                queryTile[s + AHEAD] = query_fragment(s + AHEAD);
            }
            const es::simd<half, 128> a = queryTile[s].template bit_cast_view<half>();
            const es::simd<half, 256> bl = keyLeft[s].template bit_cast_view<half>();
            const es::simd<half, 256> br = keyRight[s].template bit_cast_view<half>();
            left = xmx::dpas<8, 8, float>(left, bl, a);
            right = xmx::dpas<8, 8, float>(right, br, a);
        }

        // softmax statistics of the chunk per head (lane = key)
        const int start = imax(begin, imax(imax(hist + int(row) - int(WINDOW - 1), 0), first));
        const int stop = causal ? imin(end, hist + int(row) + 1) : end;   // the V fragments of later rows stay: their weight is zero
        const es::simd<int, 16> positionLeft = es::simd<int, 16>(begin) + es::simd<int, 16>(0, 1);
        const es::simd<int, 16> positionRight = positionLeft + 16;
        const es::simd_mask<16> liveLeft = (positionLeft >= start) & (positionLeft < stop);
        const es::simd_mask<16> liveRight = (positionRight >= start) & (positionRight < stop);
        VF pl[8], pr[8];
        float* stats = reinterpret_cast<float*>(ws + scoreBase + (kv * NCHUNK + chunk) * NQ * 8);
#pragma unroll
        for (u32 head = 0; head < 8; ++head) {
            const VF sl = pick(liveLeft, VF(left.template select<16, 1>(head * 16) * SCALE), VF(NEG));
            const VF sr = pick(liveRight, VF(right.template select<16, 1>(head * 16) * SCALE), VF(NEG));
            const float peak = es::hmax<float>(es::max(sl, sr));
            pl[head] = pick(sl > NEG, VF(es::exp(VF(sl - peak))), VF(0.0f));
            pr[head] = pick(sr > NEG, VF(es::exp(VF(sr - peak))), VF(0.0f));
            const VF sum = wave_sum16(VF(pl[head] + pr[head]));
            const float total = sum[0];
            es::simd<float, 2> stat;
            stat[0] = peak;
            stat[1] = total;
            es::block_store<float, 2>(stats + (row * 8 + head) * 2, stat);
        }
        // the P fragments (A: 8 heads x 16 keys): lane l of register i holds heads 2i / 2i + 1 (l < 8 / l >= 8), keys 2 (l & 7), + 1
        auto probability_tile = [&](const VF (&p)[8]) SYCL_ESIMD_FUNCTION {
            es::simd<half, 128> a;
            const VI16 index = VI16(((lane >> 3) << 4) + ((lane & 7u) << 1));
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                es::simd<float, 32> both;
                both.template select<16, 1>(0) = p[2 * i];
                both.template select<16, 1>(16) = p[2 * i + 1];
                const VF lo = both.iselect(index), hi = both.iselect(VI16(index + 1));
                es::simd<half, 32> pair;
                pair.template select<16, 2>(0) = to_half(round_bf16_v(lo));
                pair.template select<16, 2>(1) = to_half(round_bf16_v(hi));
                a.template select<32, 1>(i * 32) = pair;
            }
            return a;
        };
        const es::simd<half, 128> probLeft = probability_tile(pl), probRight = probability_tile(pr);
        es::fence<es::memory_kind::local>();
        es::barrier();   // every subgroup's share of the V fragments is in shared memory
        float* values = reinterpret_cast<float*>(ws + valueBase + (kv * NCHUNK + chunk) * NQ * 128 * 4);
#pragma unroll
        for (u32 db = 0; db < 8; ++db) {
            es::simd<u32, 128> vlw = es::slm_block_load<u32, 128>(db * 512), vrw = es::slm_block_load<u32, 128>((8 + db) * 512);
            const es::simd<half, 256> vl = vlw.template bit_cast_view<half>(), vr = vrw.template bit_cast_view<half>();
            es::simd<float, 128> acc(0.0f);
            acc = xmx::dpas<8, 8, float>(acc, vl, probLeft);
            acc = xmx::dpas<8, 8, float>(acc, vr, probRight);
#pragma unroll
            for (u32 head = 0; head < 8; ++head)
                es::block_store<float, 16>(values + (row * 8 + head) * 128 + db * 16, acc.template select<16, 1>(head * 16));
        }
    });
}
