// gdn_delta_m8 (the 32-token delta rule of the GDN prefill): prepareDelta32 and walkDelta32, in ESIMD.
//
// The original runs wave32 cooperative matrices (8x16 A, 16x16 B, 8x16 C, fp16 x fp16 -> fp32) and fills their elements by lane formulas
// that are the Xe2 DPAS register layout of a SIMD32 subgroup: A element e of lane l = row 4 (e / 2) + l / 8, column 2 (l % 8) + e % 2;
// B element e = row 4 (e / 2) + 2 (l / 16) + e % 2 (VNNI), column l % 16; C element e = row 2 e + l / 16, column l % 16. So every
// coopMatMulAdd is one 8-deep DPAS on the logical matrices, which xmx::dpas<8, 8> computes here with the same operands (A row-major,
// B in VNNI pairs) and the same accumulation chain. One ESIMD work-item takes the place of one 32-lane wave.
//
// fp16 rules (measured on the B70, decisions D56): half(x) feeding a DPAS flushes fp16 subnormals (to_half / flush_f16_pairs); the
// packet's f32tof16 keeps them (plain simd<half> conversion).
#include "esimd_common.h"
#include "../kernel.h"

using namespace esx;

namespace {

struct Geometry {
    U32 qkHeads, valueHeads, valueWidth, tokens;
    float queryScale, epsilon;
};

constexpr U32 STRIDE = 7232;   // packet words per (chunk, head)

using V32 = es::simd<float, 32>;
using U32x32 = es::simd<U32, 32>;
using L32 = es::simd<std::uint16_t, 32>;

// WaveActiveSum over 32 lanes: distances 1, 2, 4, 8, 16 (every lane ends with the same total)
SYCL_ESIMD_FUNCTION inline V32 wave_sum32(V32 v) {
    const L32 lane(0, 1);
    v += v.iselect(L32(lane ^ 1));
    v += v.iselect(L32(lane ^ 2));
    v += v.iselect(L32(lane ^ 4));
    v += v.iselect(L32(lane ^ 8));
    v += v.iselect(L32(lane ^ 16));
    return v;
}

// f32tof16 of the packet: round to nearest even, subnormals kept
template<int N> SYCL_ESIMD_FUNCTION inline es::simd<U32, N> f16_bits(es::simd<float, N> x) {
    es::simd<half, N> h = x;
    es::simd<std::uint16_t, N> b = h.template bit_cast_view<std::uint16_t>();
    return es::simd<U32, N>(b);
}

// Both 16-column halves of an 8-row packet tile pair (columns at .. at + 7 and at + 8 .. at + 15, rows pitch words apart) from whole
// 64-byte rows: one 512-byte block when the rows are contiguous (pitch 16), else eight row loads. 8-word row loads wrote half a GRF
// each and serialized (the walk spent more time on them than the original on the whole kernel).
template<U32 PITCH> SYCL_ESIMD_FUNCTION inline void load_a_pair(const U32* packet, U32 at, es::simd<half, 128>& a0, es::simd<half, 128>& a1) {
    constexpr auto aligned = es::properties{es::alignment<64>};
    es::simd<U32, 128> w;
    if constexpr (PITCH == 16) {
        w = es::block_load<U32, 128>(packet + at, aligned);
    } else {
#pragma unroll
        for (U32 r = 0; r < 8; ++r) w.template select<16, 1>(r * 16) = es::block_load<U32, 16>(packet + at + r * PITCH, aligned);
    }
    w = flush_f16_pairs<128>(w);
    es::simd<U32, 64> h0, h1;
#pragma unroll
    for (U32 r = 0; r < 8; ++r) {
        h0.template select<8, 1>(r * 8) = w.template select<8, 1>(r * 16);
        h1.template select<8, 1>(r * 8) = w.template select<8, 1>(r * 16 + 8);
    }
    a0 = h0.template bit_cast_view<half>();
    a1 = h1.template bit_cast_view<half>();
}

}  // namespace

// ---- prepareDelta32: grid (chunks, 32 heads), 8 waves --------------------------------------------------------------------------
SHIFTER_SYCL_KERNEL(prepareDelta32) {
    const auto g = d.constants<Geometry>();
    const float* queries = d.binding<const float>(0);
    const float* keys = d.binding<const float>(1);
    const float* decayLog = d.binding<const float>(3);
    const float* beta = d.binding<const float>(4);
    U32* packet = d.binding<U32>(7);
    (void)g;
    queue.parallel_for(shifter_sycl::range(d.groups, 8), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        constexpr U32 QM = 0, KM = 4096 * 4, LOWER = 8192 * 4, LP = (8192 + 1024) * 4;
        es::slm_init<(8192 + 1024 + 32) * 4>();
        const U32 w = U32(it.get_local_id(2)), chunk = U32(it.get_group(2)), head = U32(it.get_group(1));
        const U32 p = (chunk * 32 + head) * STRIDE, t0 = chunk * 32;
        const U32x32 lane(0, 1);
        if (w == 0) {
            const V32 dl = es::gather<float, 32>(decayLog, U32x32(((t0 + lane) * 32 + head) * 4));
            V32 lp;
            float l = 0;
#pragma unroll
            for (U32 i = 0; i < 32; ++i) {
                l += float(dl[i]);
                lp[i] = l;
            }
            es::slm_block_store<float, 32>(LP, lp);
            V32 e = es::exp(lp);
            es::block_store<U32, 32>(packet + p + 7168, U32x32(e.template bit_cast_view<U32>()));
        }
#pragma unroll
        for (U32 row = w; row < 32; row += 8) {
            const U32 off = ((t0 + row) * 16 + head / 2) * 128;
            V32 q[4], k[4];
#pragma unroll
            for (U32 i = 0; i < 4; ++i) {
                q[i] = es::block_load<float, 32>(queries + off + i * 32);
                k[i] = es::block_load<float, 32>(keys + off + i * 32);
            }
            const V32 qq = q[0] * q[0] + (q[1] * q[1] + (q[2] * q[2] + q[3] * q[3]));
            const V32 kk = k[0] * k[0] + (k[1] * k[1] + (k[2] * k[2] + k[3] * k[3]));
            const V32 qn = es::rsqrt(V32(wave_sum32(qq) + g.epsilon));
            const V32 kn = es::rsqrt(V32(wave_sum32(kk) + g.epsilon));
#pragma unroll
            for (U32 i = 0; i < 4; ++i) {
                es::slm_block_store<float, 32>(QM + (row * 128 + i * 32) * 4, V32(q[i] * qn));
                es::slm_block_store<float, 32>(KM + (row * 128 + i * 32) * 4, V32(k[i] * kn));
            }
        }
        es::fence<es::memory_kind::local>();
        es::barrier();
        if (w == 0) {
            const V32 lp = es::slm_block_load<float, 32>(LP);
            V32 e = es::exp(V32(float(lp[31]) - lp));
            es::block_store<U32, 32>(packet + p + 7200, U32x32(e.template bit_cast_view<U32>()));
        }
        {
            // words i = w * 256 .. + 256: q / k pairs (a = 2 i) and the transposed k pairs (u = (a % 32) * 128 + a / 32, u + 128)
            const U32 i0 = w * 256;
#pragma unroll
            for (U32 c = 0; c < 4; ++c) {
                const U32 i = i0 + c * 64;
                es::simd<float, 128> qv = es::slm_block_load<float, 128>(QM + 2 * i * 4);
                es::simd<float, 128> kv = es::slm_block_load<float, 128>(KM + 2 * i * 4);
                es::simd<U32, 128> qb = f16_bits<128>(qv), kb = f16_bits<128>(kv);
                es::simd<U32, 64> qw = qb.template select<64, 2>(0) | (qb.template select<64, 2>(1) << 16);
                es::simd<U32, 64> kw = kb.template select<64, 2>(0) | (kb.template select<64, 2>(1) << 16);
                es::block_store<U32, 64>(packet + p + i, qw);
                es::block_store<U32, 64>(packet + p + 2048 + i, kw);
                const es::simd<U32, 64> ii = es::simd<U32, 64>(i, 1);
                const es::simd<U32, 64> u = ((2 * ii) % 32) * 128 + (2 * ii) / 32;
                es::simd<float, 64> lo = es::slm_gather<float, 64>(KM + u * 4), hi = es::slm_gather<float, 64>(KM + (u + 128) * 4);
                es::block_store<U32, 64>(packet + p + 4096 + i, f16_bits<64>(lo) | (f16_bits<64>(hi) << 16));
            }
        }
        // kk = K K^T and qk = Q K^T for rows R0 .. R0 + 7 and columns C0 .. C0 + 15
        const U32 R0 = (w / 2) * 8, C0 = (w % 2) * 16;
        es::simd<float, 128> kk(0.0f), qk(0.0f);
#pragma unroll
        for (U32 j = 0; j < 8; ++j) {
            es::simd<float, 128> qa, ka;
#pragma unroll
            for (U32 r = 0; r < 8; ++r) {
                qa.template select<16, 1>(r * 16) = es::slm_block_load<float, 16>(QM + ((R0 + r) * 128 + j * 16) * 4);
                ka.template select<16, 1>(r * 16) = es::slm_block_load<float, 16>(KM + ((R0 + r) * 128 + j * 16) * 4);
            }
            es::simd<float, 256> bt;
#pragma unroll
            for (U32 n = 0; n < 16; ++n) bt.template select<16, 1>(n * 16) = es::slm_block_load<float, 16>(KM + ((C0 + n) * 128 + j * 16) * 4);
            es::simd<half, 128> qh, kh;
#pragma unroll
            for (U32 r = 0; r < 8; ++r) {
                qh.template select<16, 1>(r * 16) = to_half(VF(qa.template select<16, 1>(r * 16)));
                kh.template select<16, 1>(r * 16) = to_half(VF(ka.template select<16, 1>(r * 16)));
            }
            const es::simd<half, 256> b = vnni_b(bt);
            kk = xmx::dpas<8, 8, float>(kk, b, kh);
            qk = xmx::dpas<8, 8, float>(qk, b, qh);
        }
        {
            V32 lpv = es::slm_block_load<float, 32>(LP);
            const VF lpc = lpv.template select<16, 1>(C0);
            const VU col = VU(C0) + VU(0, 1);
#pragma unroll
            for (U32 r = 0; r < 8; ++r) {
                const U32 row = R0 + r;
                VF diff = float(lpv[row]) - lpc;
                diff.merge(VF(0.0f), diff > 0.0f);
                const VF decay = es::exp(diff);
                const float b = beta[(t0 + row) * 32 + head];
                const VF lower = (b * VF(kk.template select<16, 1>(r * 16))) * decay;
                es::slm_block_store<float, 16>(LOWER + (row * 32 + C0) * 4, lower);
                VF masked = VF(qk.template select<16, 1>(r * 16)) * decay;
                masked.merge(VF(0.0f), col > row);
                VU bits = f16_bits<16>(masked);
                const es::simd<U32, 8> pair = bits.template select<8, 2>(0) | (bits.template select<8, 2>(1) << 16);
                es::scatter<U32, 8>(packet + p + 6656 + row * 16 + C0 / 2, es::simd<U32, 8>(0, 4), pair);
            }
        }
        es::fence<es::memory_kind::local>();
        es::barrier();
        if (w == 0) {
            // Solve (I + L) T = diag(beta), one column per lane, rows in order
            const V32 betas = es::gather<float, 32>(beta, U32x32(((t0 + lane) * 32 + head) * 4));
            es::simd<float, 1024> solved;
#pragma unroll
            for (U32 row = 0; row < 32; ++row) {
                V32 x(0.0f);
                x.merge(V32(float(betas[row])), lane == row);
                const V32 lrow = es::slm_block_load<float, 32>(LOWER + row * 32 * 4);
#pragma unroll
                for (U32 j = 0; j < row; ++j) x = x - float(lrow[j]) * V32(solved.template select<32, 1>(j * 32));
                solved.template select<32, 1>(row * 32) = x;
                U32x32 bits = f16_bits<32>(x);
                es::block_store<U32, 16>(packet + p + 6144 + row * 16,
                                         es::simd<U32, 16>(bits.template select<16, 2>(0) | (bits.template select<16, 2>(1) << 16)));
            }
        }
    });
}

// ---- walkDelta32: grid (8 value-channel groups, 32 heads), 4 waves = 4 slices of 32 keys -----------------------------------------
SHIFTER_SYCL_KERNEL(walkDelta32) {
    const auto g = d.constants<Geometry>();
    const float* values = d.binding<const float>(2);
    float* state = d.binding<float>(5);
    float* result = d.binding<float>(6);
    const U32* packet = d.binding<const U32>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, 4), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        constexpr U32 PART = 0, TILE = 4096 * 4;
        es::slm_init<(4096 + 512) * 4>();
        const U32 side = U32(it.get_local_id(2)), h = U32(it.get_group(1));
        const U32 v0 = h * 128 + U32(it.get_group(2)) * 16;   // first of the 16 value channels
        // state slice as two VNNI B fragments (float): B_j[k][n] = state[(v0 + n) * 128 + side * 32 + j * 16 + k]
        es::simd<float, 256> s[2];
#pragma unroll
        for (U32 j = 0; j < 2; ++j) {
            es::simd<float, 256> tmp;
#pragma unroll
            for (U32 n = 0; n < 16; ++n) tmp.template select<16, 1>(n * 16) = es::block_load<float, 16>(state + (v0 + n) * 128 + side * 32 + j * 16);
#pragma unroll
            for (U32 kp = 0; kp < 8; ++kp) {
                s[j].template select<16, 2>(kp * 32 + 0) = tmp.template select<16, 16>(2 * kp);
                s[j].template select<16, 2>(kp * 32 + 1) = tmp.template select<16, 16>(2 * kp + 1);
            }
        }
        for (U32 t = 0; t < g.tokens; t += 32) {
            const U32 p = (t + h) * STRIDE;
            constexpr U32 AHEAD = 32;   // two chunks ahead measured the same
            if (t + AHEAD < g.tokens) {
                // The walk is latency-bound on the packet (28.9 KB per chunk and head, streamed once per value group): request the
                // next chunk's packet (this work-item's quarter, 113 lines of 64 bytes) and value rows while this chunk computes.
                constexpr auto hints = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
                const U32 next = (p + AHEAD * STRIDE) * 4;
                const es::simd<U32, 16> lane16(0, 1);
#pragma unroll
                for (U32 i = 0; i < 8; ++i) {
                    const es::simd<U32, 16> line = lane16 + side * 16 + i * 64;   // lines side*16.., 64 apart: all 452 lines over 4 items
                    es::prefetch<U32, 16>(reinterpret_cast<const U32*>(packet), es::simd<U32, 16>(next + line * 64), es::simd_mask<16>(line < 452), hints);
                }
                const es::simd<U32, 8> rows(0, 1);
                es::prefetch<float, 8>(values, es::simd<U32, 8>(((t + AHEAD + side * 8 + rows) * 4096 + v0) * 4), hints);
            }
            // B = the state slice in fp16 (both 16-key halves), then one 8-token row block at a time: its four packet tiles, two DPAS
            // chains, and straight to SLM (keeping all eight accumulators live spilled)
            es::simd<half, 256> bh[2];
#pragma unroll
            for (U32 j = 0; j < 2; ++j)
#pragma unroll
                for (U32 c = 0; c < 16; ++c) bh[j].template select<16, 1>(c * 16) = to_half(VF(s[j].template select<16, 1>(c * 16)));
            // part[side * 1024 + row * 16 + n] (row = token 0 .. 31), + 512 for Q.S
#pragma unroll
            for (U32 r = 0; r < 4; ++r) {
                es::simd<half, 128> k0, k1, q0, q1;
                load_a_pair<64>(packet, p + 2048 + r * 512 + side * 16, k0, k1);
                load_a_pair<64>(packet, p + r * 512 + side * 16, q0, q1);
                es::simd<float, 128> pred = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bh[0], k0);
                es::simd<float, 128> y = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bh[0], q0);
                pred = xmx::dpas<8, 8, float>(pred, bh[1], k1);
                y = xmx::dpas<8, 8, float>(y, bh[1], q1);
                es::slm_block_store<float, 128>(PART + (side * 1024 + r * 128) * 4, pred);
                es::slm_block_store<float, 128>(PART + (side * 1024 + 512 + r * 128) * 4, y);
            }
            es::fence<es::memory_kind::local>();
            es::barrier();
            const es::simd<float, 8> alpha = es::block_load<float, 8>(reinterpret_cast<const float*>(packet + p + 7168 + side * 8));
            VF vals[8];
#pragma unroll
            for (U32 r = 0; r < 8; ++r) vals[r] = es::block_load<float, 16>(values + (t + side * 8 + r) * 4096 + v0);
            es::simd<float, 128> response;
            // (one 512-byte SLM block per partial instead of these 64-byte rows, or the global loads below moved above the barrier,
            // measured 20 us slower at 1,024 tokens)
#pragma unroll
            for (U32 r = 0; r < 8; ++r) {
                const U32 row = side * 8 + r;
                VF x(0.0f), z(0.0f);
#pragma unroll
                for (U32 w = 0; w < 4; ++w) {
                    x += es::slm_block_load<float, 16>(PART + (w * 1024 + row * 16) * 4);
                    z += es::slm_block_load<float, 16>(PART + (w * 1024 + 512 + row * 16) * 4);
                }
                const float a = alpha[r];
                es::slm_block_store<float, 16>(TILE + row * 16 * 4, VF(vals[r] - a * x));
                response.template select<16, 1>(r * 16) = z * a;
            }
            es::simd<half, 128> ia[2], ra[2];
            load_a_pair<16>(packet, p + 6144 + side * 128, ia[0], ia[1]);
            load_a_pair<16>(packet, p + 6656 + side * 128, ra[0], ra[1]);
            const es::simd<float, 16> scales[2] = {es::block_load<float, 16>(reinterpret_cast<const float*>(packet + p + 7200)),
                                                   es::block_load<float, 16>(reinterpret_cast<const float*>(packet + p + 7216))};
            const float decay = sycl::bit_cast<float>(packet[p + 7199]);
            es::fence<es::memory_kind::local>();
            es::barrier();
            es::simd<float, 128> innovation(0.0f);
#pragma unroll
            for (U32 j = 0; j < 2; ++j) {
                // B[k][n] = half(tile[(j * 16 + k) * 16 + n])
                es::simd<float, 256> rows;
                rows.template select<128, 1>(0) = es::slm_block_load<float, 128>(TILE + j * 256 * 4);
                rows.template select<128, 1>(128) = es::slm_block_load<float, 128>(TILE + (j * 256 + 128) * 4);
                es::simd<half, 256> b;
#pragma unroll
                for (U32 kp = 0; kp < 8; ++kp) {
                    b.template select<16, 2>(kp * 32 + 0) = to_half(VF(rows.template select<16, 1>((2 * kp) * 16)));
                    b.template select<16, 2>(kp * 32 + 1) = to_half(VF(rows.template select<16, 1>((2 * kp + 1) * 16)));
                }
                innovation = xmx::dpas<8, 8, float>(innovation, b, ia[j]);
            }
            es::barrier();
            es::slm_block_store<float, 128>(TILE + side * 128 * 4, innovation);
            es::fence<es::memory_kind::local>();
            es::barrier();
            es::simd<half, 256> dj[2];
#pragma unroll
            for (U32 j = 0; j < 2; ++j) {
                es::simd<float, 256> rows;
                rows.template select<128, 1>(0) = es::slm_block_load<float, 128>(TILE + j * 256 * 4);
                rows.template select<128, 1>(128) = es::slm_block_load<float, 128>(TILE + (j * 256 + 128) * 4);
                const es::simd<float, 16> scale = scales[j];
                es::simd<half, 256> b;
#pragma unroll
                for (U32 kk = 0; kk < 16; ++kk) {
                    const VF delta = rows.template select<16, 1>(kk * 16);
                    b.template select<16, 2>((kk / 2) * 32 + (kk % 2)) = to_half(delta);
                    dj[j].template select<16, 2>((kk / 2) * 32 + (kk % 2)) = to_half(VF(delta * float(scale[kk])));
                }
                response = xmx::dpas<8, 8, float>(response, b, ra[j]);
            }
#pragma unroll
            for (U32 r = 0; r < 8; ++r) {
                const U32 row = side * 8 + r;
                es::block_store<float, 16>(result + (t + row) * 4096 + v0,
                                           round_bf16_v(VF(VF(response.template select<16, 1>(r * 16)) * g.queryScale)));
            }
#pragma unroll
            for (U32 r = 0; r < 4; ++r) {
                es::simd<half, 128> u0, u1;
                load_a_pair<16>(packet, p + 4096 + side * 512 + r * 128, u0, u1);
                es::simd<float, 128> upd = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), dj[0], u0);
                upd = xmx::dpas<8, 8, float>(upd, dj[1], u1);
                // rows of upd = keys (r % 2) * 8 + i of fragment r / 2
#pragma unroll
                for (U32 i = 0; i < 8; ++i) {
                    const U32 k = (r % 2) * 8 + i;
                    auto slot = s[r / 2].template select<16, 2>((k / 2) * 32 + (k % 2));
                    slot = VF(slot) * decay + VF(upd.template select<16, 1>(i * 16));
                }
            }
            es::barrier();
        }
#pragma unroll
        for (U32 j = 0; j < 2; ++j) {
            es::simd<float, 256> tmp;
#pragma unroll
            for (U32 kp = 0; kp < 8; ++kp) {
                tmp.template select<16, 16>(2 * kp) = s[j].template select<16, 2>(kp * 32 + 0);
                tmp.template select<16, 16>(2 * kp + 1) = s[j].template select<16, 2>(kp * 32 + 1);
            }
#pragma unroll
            for (U32 n = 0; n < 16; ++n) es::block_store<float, 16>(state + (v0 + n) * 128 + side * 32 + j * 16, VF(tmp.template select<16, 1>(n * 16)));
        }
    });
}
