// protected_attention_m8 / protected_attention_pair (intel_sparse; -DPAIR_KEYS) in ESIMD: the B70's prefill
// attention. A work-group handles two consecutive rows (`part`) of one KV head; its 16 subgroups (`part`, `side`) each own one query
// head (qid = part * 8 + side) for the quantization and 16 keys of every 128-key block for the scores, and 32 channels of the
// output. One ESIMD work-item takes the place of one 16-lane subgroup; the cooperative matrices become DPAS on the logical tiles:
//   QK: int8 A = 8 query heads x 32 dims (packed codes), int8 B = 32 dims x 16 keys (the cache words, already in VNNI-4 order)
//   PV: fp16 A = 8 heads x 16 keys (probability * 1024 * V scale), fp16 B = 16 keys x 16 channels (int8 V codes)
// The previous joint_matrix port (attn_sparse.cpp) produced wrong values on this IGC. This one gives the reference results except for
// about 3e-4 of the output words, one bf16 step apart (D57: not the quantization form, the exp form, the score / denominator
// contractions or the division; left open).
#include "esimd_common.h"
#include "../kernel.h"

using namespace esx;

namespace {

struct AttentionGeometry {
    U32 heads, kvHeads, tokens, frontier, shortlistStride, shortlistCapacity;
};

using VF256 = es::simd<float, 256>;
using L256 = es::simd<std::uint16_t, 256>;

// rotate16 of intel_sparse on value lane + 16 i at element 16 i + lane: butterflies over the lane bits (1, 2, 4, 8), then over the
// item bits (1, 2, 4, 8), each `bit set ? peer - value : value + peer`, then * 1/16.
SYCL_ESIMD_FUNCTION inline VF256 rotate256(VF256 v) {
    const L256 idx(0, 1);
#pragma unroll
    for (U32 bit = 1; bit < 256; bit <<= 1) {
        const VF256 peer = v.iselect(L256(idx ^ bit));
        VF256 low = v + peer;
        low.merge(VF256(peer - v), (idx & bit) != 0);
        v = low;
    }
    return v * 0.0625f;
}

SYCL_ESIMD_FUNCTION inline VF256 bf256(VF256 x) {
    es::simd<U32, 256> b = x.template bit_cast_view<U32>();
    es::simd<U32, 256> r = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    return r.template bit_cast_view<float>();
}

SYCL_ESIMD_FUNCTION inline VF f16_to_f32(VU bits) {
    es::simd<std::uint16_t, 16> h = bits & 0xffffu;
    VH hv = h.template bit_cast_view<half>();
    return VF(hv);
}

// SLM layout (bytes)
constexpr U32 S_PACKQ = 0, S_QS = 4096, S_CORR = S_QS + 64, S_PEAKIX = S_CORR + 64, S_OUT = S_PEAKIX + 64, S_SCORE = S_OUT + 16384,
              S_MAX = S_SCORE + 8192, S_CORRECTION = S_MAX + 512, S_PAGEX = S_CORRECTION + 512, S_PAGESC = S_PAGEX + 1024,
              S_TOTAL = S_PAGESC + 1024;

template<bool PAIR>
void attention_m8(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<AttentionGeometry>();
    const float* queries = d.binding<const float>(0);
    const U32* cache = d.binding<const U32>(3);
    const U32* pages = d.binding<const U32>(4);
    const U32* shortlist = d.binding<const U32>(5);
    const float* gates = d.binding<const float>(6);
    float* output = d.binding<float>(7);
    const U32* pairedKV = d.binding<const U32>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 16), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        es::slm_init<S_TOTAL>();
        const U32 sub = U32(it.get_local_id(2)), part = sub / 8, side = sub % 8;
        const U32 gy = U32(it.get_group(1)), head = U32(it.get_group(2));
        const U32 row = args.tokens - 1 < gy * 2 + part ? args.tokens - 1 : gy * 2 + part;
        const U32 pos = args.frontier + row;
        const U32 base = (row * args.heads + head * 8) * 256;
        const U32 qid = part * 8 + side;
        const VU lane(0, 1);
        const L256 idx(0, 1);
        const U32* keys = PAIR ? pairedKV : cache;
        // ---- query quantization (one head per subgroup) ----
        {
            VF256 x;
#pragma unroll
            for (U32 c = 0; c < 4; ++c) x.template select<64, 1>(c * 64) = es::block_load<float, 64>(queries + base + side * 256 + c * 64);
            x = rotate256(bf256(x));
            const VF256 ax = es::abs(x);
            const float peak = es::hmax<float>(ax);
            // ord of element 16 i + lane = (lane + 16 (i & 1)) * 8 + i / 2
            const es::simd<U32, 256> i = es::simd<U32, 256>(idx) / 16, l = es::simd<U32, 256>(idx) % 16;
            es::simd<U32, 256> ord = (l + 16 * (i & 1u)) * 8 + i / 2;
            ord.merge(es::simd<U32, 256>(256u), ax != peak);
            const U32 o = es::hmin<U32>(ord);
            const U32 ix = o / 8 + (o % 8) * 32;
            VF256 rest = ax;
            rest.merge(VF256(0.0f), es::simd<U32, 256>(idx) == ix);
            const float scale = es::hmax<float>(rest) * (1.0f / 127.0f);
            const VF256 qx = x * (scale > 0 ? float(es::inv(es::simd<float, 1>(scale))[0]) : 0.0f);
            VF256 rq = es::rnde<float>(qx);
            rq = es::max<float>(es::min<float>(rq, VF256(127.0f)), VF256(-127.0f));
            es::simd<int, 256> code = rq;
            if (!(scale > 0)) code = 0;
            es::simd<std::int8_t, 256> bytes = code;
            es::simd<U32, 64> words = bytes.template bit_cast_view<U32>();
            es::slm_block_store<U32, 64>(S_PACKQ + qid * 256, words);
            const float xi = x[ix];
            const float corr = xi - float(code[ix]) * scale;
            es::slm_scalar_store<float>(S_QS + qid * 4, scale);
            es::slm_scalar_store<float>(S_CORR + qid * 4, corr);
            es::slm_scalar_store<U32>(S_PEAKIX + qid * 4, ix);
        }
        es::simd<float, 128> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        float peakH[8];
        VF den[8];
#pragma unroll
        for (U32 h = 0; h < 8; ++h) {
            peakH[h] = -1e30f;
            den[h] = 0.0f;
        }
        U32 span = args.frontier + (gy * 2 + 2 < args.tokens ? gy * 2 + 2 : args.tokens);
        U32 count = pos + 1;
        if (args.shortlistStride != 0) {
            if constexpr (PAIR) {
                count = count < args.shortlistCapacity ? count : args.shortlistCapacity;
                span = span < args.shortlistCapacity ? span : args.shortlistCapacity;
            } else {
                count = span = args.shortlistCapacity;
            }
        }
        const U32 plane = ((args.tokens + 1) & ~1u) * args.kvHeads * 64;
        for (U32 start = 0; start < span; start += 128) {
            es::fence<es::memory_kind::local>();
            es::barrier();
            const VU j = VU(start + side * 16) + lane;
            VU token = j;
            if (args.shortlistStride != 0) {
                VU at = j;
                at.merge(VU(count - 1), j > count - 1);
                token = es::gather<U32, 16>(shortlist, VU((row * args.shortlistStride + at) * 4));
            }
            const es::simd_mask<16> valid = (j < count) & (token <= pos);
            VU logical = token;
            logical.merge(VU(pos), !valid);
            VU keyAt, sc, pageX;
            if constexpr (PAIR) {
                const VU index = logical * args.kvHeads + head;
                keyAt = ((logical / 2) * args.kvHeads + head) * 128 + (logical & 1u) * 8;
                sc = es::gather<U32, 16>(pairedKV, VU((2 * plane + index) * 4));
                pageX = plane + index * 64;
            } else {
                const VU page = es::gather<U32, 16>(pages, VU((logical / 64) * 4));
                keyAt = ((page * 64 + logical % 64) * args.kvHeads + head) * 129;
                sc = es::gather<U32, 16>(cache, VU((keyAt + 128) * 4));
                pageX = keyAt + 64;
            }
            VU scValid = sc;
            scValid.merge(VU(0u), !valid);
            const U32 slotBase = part * 128 + side * 16;
            es::slm_block_store<U32, 16>(S_PAGEX + slotBase * 4, pageX);
            es::slm_block_store<U32, 16>(S_PAGESC + slotBase * 4, scValid);
            // QK: dot[h][key] over 256 dims in 8 steps of 32
            es::simd<int, 128> dot(0);
            for (U32 k = 0; k < 8; ++k) {
                es::simd<U32, 64> aw;
#pragma unroll
                for (U32 r = 0; r < 8; ++r) aw.template select<8, 1>(r * 8) = es::slm_block_load<U32, 8>(S_PACKQ + ((part * 8 + r) * 64 + k * 8) * 4);
                es::simd<U32, 128> bw = es::gather<U32, 128, 8>(keys, VU((keyAt + (PAIR ? k * 16 : k * 8)) * 4));
                es::simd<std::int8_t, 256> a = aw.template bit_cast_view<std::int8_t>();
                es::simd<std::int8_t, 512> b = bw.template bit_cast_view<std::int8_t>();
                dot = xmx::dpas<8, 8, int, int, std::int8_t, std::int8_t>(dot, b, a);
            }
            const VF kScale = f16_to_f32(sc);
#pragma unroll
            for (U32 h = 0; h < 8; ++h) {
                const U32 q = part * 8 + h;
                const float qsq = es::slm_scalar_load<float>(S_QS + q * 4);
                const float corr = es::slm_scalar_load<float>(S_CORR + q * 4);
                const U32 pix = es::slm_scalar_load<U32>(S_PEAKIX + q * 4);
                VU cw;
                if constexpr (PAIR) cw = es::gather<U32, 16>(pairedKV, VU((keyAt + 16 * (pix / 32) + (pix % 32) / 4) * 4));
                else cw = es::gather<U32, 16>(cache, VU((keyAt + pix / 4) * 4));
                es::simd<std::int8_t, 64> cb = cw.template bit_cast_view<std::int8_t>();
                const es::simd<int, 16> code = cb.template select<16, 4>(pix & 3u);
                const VF dh = VF(dot.template select<16, 1>(h * 16));
                VF s = (qsq * dh + corr * VF(code)) * kScale * 0.0625f;
                s.merge(VF(-1e30f), !valid);
                es::slm_block_store<float, 16>(S_SCORE + (slotBase + 256 * h) * 4, s);
                es::slm_scalar_store<float>(S_MAX + (qid * 8 + h) * 4, es::hmax<float>(s));
            }
            es::fence<es::memory_kind::local>();
            es::barrier();
#pragma unroll
            for (U32 h = 0; h < 8; ++h) {
                float prev = peakH[h];
#pragma unroll
                for (U32 t = 0; t < 8; ++t) {
                    const float high = es::slm_scalar_load<float>(S_MAX + ((part * 8 + t) * 8 + h) * 4);
                    if (t < side) prev = prev > high ? prev : high;
                    peakH[h] = peakH[h] > high ? peakH[h] : high;
                }
                const float own = es::slm_scalar_load<float>(S_MAX + (qid * 8 + h) * 4);
                const float next = prev > own ? prev : own;
                const VF s = es::slm_block_load<float, 16>(S_SCORE + (slotBase + 256 * h) * 4);
                VF p = es::exp(VF(s - next));
                p.merge(VF(0.0f), s == -1e30f);
                es::slm_block_store<float, 16>(S_SCORE + (slotBase + 256 * h) * 4, p);
                es::slm_scalar_store<float>(S_CORRECTION + (qid * 8 + h) * 4, float(es::exp(es::simd<float, 1>(prev - next))[0]));
            }
            es::fence<es::memory_kind::local>();
            es::barrier();
            for (U32 tile = 0; tile < 8 && start + tile * 16 < count; ++tile) {
                const U32 slot = part * 128 + tile * 16;
#pragma unroll
                for (U32 h = 0; h < 8; ++h) {
                    const float mul = es::slm_scalar_load<float>(S_CORRECTION + ((part * 8 + tile) * 8 + h) * 4);
                    den[h] = den[h] * mul + es::slm_block_load<float, 16>(S_SCORE + (slot + 256 * h) * 4);
#pragma unroll
                    for (U32 dd = 0; dd < 2; ++dd) acc[dd].template select<16, 1>(h * 16) = VF(acc[dd].template select<16, 1>(h * 16)) * mul;
                }
                const VU vx = es::slm_block_load<U32, 16>(S_PAGEX + slot * 4);
                const VU vsc = es::slm_block_load<U32, 16>(S_PAGESC + slot * 4);
                const VF pscale = 1024.0f * f16_to_f32(vsc >> 16);
                es::simd<half, 128> a;
#pragma unroll
                for (U32 r = 0; r < 8; ++r)
                    a.template select<16, 1>(r * 16) = to_half(VF(es::slm_block_load<float, 16>(S_SCORE + (slot + 256 * r) * 4) * pscale));
                // raw[w * 16 + z] = word side * 8 + w of key z's V codes
                es::simd<U32, 128> raw = es::gather<U32, 128, 8>(keys, VU((vx + side * 8) * 4));
                es::simd<std::int8_t, 512> rb = raw.template bit_cast_view<std::int8_t>();
#pragma unroll
                for (U32 dd = 0; dd < 2; ++dd) {
                    es::simd<half, 256> b;
#pragma unroll
                    for (U32 n = 0; n < 16; ++n) {
                        // column n: byte (n & 1) + 2 dd of word n / 2, keys z = 0 .. 15
                        es::simd<std::int8_t, 16> v8 = rb.template select<16, 4>((n / 2) * 64 + (n & 1) + 2 * dd);
                        VH v = v8;
                        b.template select<8, 32>(2 * n) = v.template select<8, 2>(0);
                        b.template select<8, 32>(2 * n + 1) = v.template select<8, 2>(1);
                    }
                    acc[dd] = xmx::dpas<8, 8, float>(acc[dd], b, a);
                }
            }
        }
        // ---- normalize: lane sums of den (xor 8, 4, 2, 1), out = acc / (sum * 1024) ----
        const es::simd<std::uint16_t, 16> l16(0, 1);
#pragma unroll
        for (U32 h = 0; h < 8; ++h) {
            VF sum = den[h];
            sum += sum.iselect(es::simd<std::uint16_t, 16>(l16 ^ 8));
            sum += sum.iselect(es::simd<std::uint16_t, 16>(l16 ^ 4));
            sum += sum.iselect(es::simd<std::uint16_t, 16>(l16 ^ 2));
            sum += sum.iselect(es::simd<std::uint16_t, 16>(l16 ^ 1));
            const VF r = es::inv(VF(sum * 1024.0f));
#pragma unroll
            for (U32 dd = 0; dd < 2; ++dd) {
                const VU ch = VU(side * 32) + (lane / 2) * 4 + (lane & 1u) + 2 * dd;
                VF o = VF(acc[dd].template select<16, 1>(h * 16)) * r;
                o.merge(VF(0.0f), !(sum > 0.0f));
                es::slm_scatter<float, 16>(VU(S_OUT + ((part * 8 + h) * 256 + ch) * 4), o);
            }
        }
        es::fence<es::memory_kind::local>();
        es::barrier();
        VF256 result;
        result.template select<128, 1>(0) = es::slm_block_load<float, 128>(S_OUT + qid * 1024);
        result.template select<128, 1>(128) = es::slm_block_load<float, 128>(S_OUT + qid * 1024 + 512);
        result = rotate256(result);
        if (gy * 2 + part < args.tokens) {
#pragma unroll
            for (U32 c = 0; c < 4; ++c) {
                const U32 at = base + side * 256 + c * 64;
                es::simd<float, 64> g = es::block_load<float, 64>(gates + at);
                es::simd<U32, 64> gb = g.template bit_cast_view<U32>();
                gb = (gb + 0x7fffu + ((gb >> 16) & 1u)) & 0xffff0000u;
                es::simd<float, 64> gbf = gb.template bit_cast_view<float>();
                es::simd<float, 64> gate = es::inv(es::simd<float, 64>(1.0f + es::exp(es::simd<float, 64>(-gbf))));
                es::simd<U32, 64> gt = gate.template bit_cast_view<U32>();
                gt = (gt + 0x7fffu + ((gt >> 16) & 1u)) & 0xffff0000u;
                es::simd<float, 64> rv = result.template select<64, 1>(c * 64);
                es::simd<U32, 64> rbits = rv.template bit_cast_view<U32>();
                rbits = (rbits + 0x7fffu + ((rbits >> 16) & 1u)) & 0xffff0000u;
                es::simd<float, 64> prod = es::simd<float, 64>(rbits.template bit_cast_view<float>()) * es::simd<float, 64>(gt.template bit_cast_view<float>());
                es::simd<U32, 64> pb = prod.template bit_cast_view<U32>();
                pb = (pb + 0x7fffu + ((pb >> 16) & 1u)) & 0xffff0000u;
                es::block_store<U32, 64>(reinterpret_cast<U32*>(output + at), pb);
            }
        }
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(protected_attention_m8) { attention_m8<false>(queue, d); }
SHIFTER_SYCL_KERNEL(protected_attention_pair) { attention_m8<true>(queue, d); }

