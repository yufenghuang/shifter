// d2_point (DFlash2 pointwise kernels), wave32 like the original build (requires_wave32 on Intel).
#include "dflash_common.h"

using namespace d2;

namespace {

// rowScale of the original: rsqrt(mean(x^2) + eps) of one 2048-row held by 256 threads (8 waves).
inline float rowScale(const sycl::nd_item<3>& it, float* gsum, float ss, u32 tid) {
    const float s = wsum(it.get_sub_group(), ss);
    if ((tid & 31u) == 0) gsum[tid >> 5] = s;
    sycl::group_barrier(it.get_group());
    float tot = 0;
#pragma unroll
    for (u32 i = 0; i < 8; ++i) tot += gsum[i];
    sycl::group_barrier(it.get_group());
    return vrsqrt(tot / 2048.0f + EPS);
}

// out[c..c+7] = pack2hc(x * sc * w) of the norm kernels
inline void storeNormed(std::byte* ws, u32 at, const float* a, float sc, sycl::uint4 w) {
    st4(ws, at, pack2hc(a[0] * sc * bfLo(w[0]), a[1] * sc * bfHi(w[0])), pack2hc(a[2] * sc * bfLo(w[1]), a[3] * sc * bfHi(w[1])),
        pack2hc(a[4] * sc * bfLo(w[2]), a[5] * sc * bfHi(w[2])), pack2hc(a[6] * sc * bfLo(w[3]), a[7] * sc * bfHi(w[3])));
}

inline float sumSquares(const float* a) {
    return dot4(a[0], a[1], a[2], a[3], a[0], a[1], a[2], a[3]) + dot4(a[4], a[5], a[6], a[7], a[4], a[5], a[6], a[7]);
}

// RoPE + head norm of one (row, head): one wave, lane j owns elements 2j, 2j+1 and 64+2j, 64+2j+1.
inline void ropeHead(const sycl::sub_group& sg, const std::byte* W, float x0, float x1, float x2, float x3, u32 j, int position,
                     u32 wOff, float& y0, float& y1, float& y2, float& y3) {
    const float sq = wsum(sg, dot4(x0, x1, x2, x3, x0, x1, x2, x3));
    const float sc = vrsqrt(sq / 128.0f + EPS);
    const u32 wl0 = ld(W, wOff + j * 4u), wl1 = ld(W, wOff + 64u * 2u + j * 4u);
    const float n0 = rb(x0 * sc) * bfLo(wl0), n1 = rb(x1 * sc) * bfHi(wl0);
    const float n2 = rb(x2 * sc) * bfLo(wl1), n3 = rb(x3 * sc) * bfHi(wl1);
    const float l2t = sycl::log2(THETA);
    const float a0 = float(position) * vexp2(-(float(2 * j) / 64.0f) * l2t);
    const float a1 = float(position) * vexp2(-(float(2 * j + 1) / 64.0f) * l2t);
    const float s0 = vsin(a0), c0 = vcos(a0), s1 = vsin(a1), c1 = vcos(a1);
    y0 = n0 * c0 - n2 * s0; y1 = n1 * c1 - n3 * s1;
    y2 = n2 * c0 + n0 * s0; y3 = n3 * c1 + n1 * s1;
}

}  // namespace

// ---- gather_taps: grid (5, 8, 1) x 256.
const auto d2_gather_taps_step = [](sycl::handler&) {
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        const u32 tap = id.gx, j = id.gy, c = id.tx * 8;
        const int hist = int(ld(b.ctl, CTL_HIST + pc.u[15])), first = int(ld(b.ctl, CTL_FIRST + pc.u[15]));
        const int position = hist - 8 + int(j);
        u32 v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        if (position >= first && position >= 0) {
            const sycl::uint4 r = ld4(b.tap, ((tap * TAPRING + (u32(position) & (TAPRING - 1))) * H + c) * 2u);
            v0 = pack2hc(bfLo(r[0]), bfHi(r[0])); v1 = pack2hc(bfLo(r[1]), bfHi(r[1]));
            v2 = pack2hc(bfLo(r[2]), bfHi(r[2])); v3 = pack2hc(bfLo(r[3]), bfHi(r[3]));
        }
        st4(b.ws, pc.u[0] + (j * TAPW + tap * H + c) * 2u, v0, v1, v2, v3);
    };
};
D2_STEP(d2_gather_taps, 256)

// ---- rmsnorm_rows: grid (8) x 256.
const auto d2_rmsnorm_step = [](sycl::handler& h) {
    sycl::local_accessor<float, 1> gsum(8, h);
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        const u32 t = id.gx, c = id.tx * 8;
        const sycl::uint4 r0 = ld4(b.ws, pc.u[0] + (t * H + c) * 4u), r1 = ld4(b.ws, pc.u[0] + (t * H + c) * 4u + 16u);
        const float a[8] = {asf(r0[0]), asf(r0[1]), asf(r0[2]), asf(r0[3]), asf(r1[0]), asf(r1[1]), asf(r1[2]), asf(r1[3])};
        const float sc = rowScale(it, &gsum[0], sumSquares(a), id.tx);
        storeNormed(b.ws, pc.u[2] + (t * H + c) * 2u, a, sc, ld4(b.w, pc.u[1] + c * 2u));
    };
};
D2_STEP(d2_rmsnorm, 256)

// ---- anchor_decode: grid 1 x 256.
const auto d2_anchor_decode_step = [](sycl::handler&) {
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        auto ctlByte = [&](u32 at) { return (ld(b.ctl, at & ~3u) >> ((at & 3u) * 8u)) & 255u; };
        auto bf16Round = [](float v) { const u32 x = asu(v); return (x + 0x7fffu + ((x >> 16u) & 1u)) >> 16u; };
        const u32 c = id.tx * 8u, header = ld(b.ctl, CTL_PACKED), bases = header >> 16u;         // bits of a base
        const bool grouped = bases < 8u;        // SQ8 and SQ9 have plain signed codes
        const u32 at = CTL_PACKED + 4u + c / 32u * (4u * bases + (grouped ? 2u : 0u)), group = (c % 32u) / 4u;
        const float gain = asf((header & 0xffffu) << 16u);
        const u32 stateWord = grouped ? ctlByte(at + 4u * bases) | (ctlByte(at + 4u * bases + 1u) << 8u) : 0u;
        u32 bits[8];
#pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            const u32 bit = (c % 32u + i) * bases, low = at + bit / 8u;
            const u32 base = ((ctlByte(low) | (ctlByte(low + 1u) << 8u)) >> (bit % 8u)) & ((1u << bases) - 1u), sign = 1u << (bases - 1u);
            const u32 state = (stateWord >> ((group + i / 4u) * 2u)) & 3u;
            const int plain = int(base ^ sign) - int(sign);
            const int code = grouped ? (plain * 2 + int(state & 1u)) * (1 << (state >> 1u)) : plain;
            bits[i] = bf16Round(float(code) * gain);
        }
        st4(b.ws, pc.u[0] + c * 2u, bits[0] | (bits[1] << 16u), bits[2] | (bits[3] << 16u), bits[4] | (bits[5] << 16u),
            bits[6] | (bits[7] << 16u));
    };
};
D2_STEP(d2_anchor_decode, 256)

// ---- init_norm: grid (8) x 256.
const auto d2_init_norm_step = [](sycl::handler& h) {
    sycl::local_accessor<float, 1> gsum(8, h);
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        const u32 t = id.gx, c = id.tx * 8;
        const sycl::uint4 e = t == 0 ? ld4(b.ws, pc.u[4] + c * 2u) : ld4(b.ws, pc.u[1] + c * 2u);
        const float a[8] = {bfLo(e[0]), bfHi(e[0]), bfLo(e[1]), bfHi(e[1]), bfLo(e[2]), bfHi(e[2]), bfLo(e[3]), bfHi(e[3])};
        st4(b.ws, pc.u[0] + (t * H + c) * 4u, asu(a[0]), asu(a[1]), asu(a[2]), asu(a[3]));
        st4(b.ws, pc.u[0] + (t * H + c) * 4u + 16u, asu(a[4]), asu(a[5]), asu(a[6]), asu(a[7]));
        const float sc = rowScale(it, &gsum[0], sumSquares(a), id.tx);
        storeNormed(b.ws, pc.u[3] + (t * H + c) * 2u, a, sc, ld4(b.w, pc.u[2] + c * 2u));
    };
};
D2_STEP(d2_init_norm, 256)

// ---- conv_pre: grid (8) x 256.
const auto d2_conv_pre_step = [](sycl::handler&) {
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        const u32 t = id.gx, c = id.tx * 8, g = c / GS;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (u32 off = 0; off < 2; ++off) {
            if (t >= off) {
                const float dy = asf(ld(b.ws, pc.u[1] + (t * 512u + off * GROUPS + g) * 4u));
                const sycl::uint4 bs = ld4(b.w, pc.u[2] + (off * H + c) * 2u);
                const sycl::uint4 x = ld4(b.ws, pc.u[0] + ((t - off) * H + c) * 2u);
#pragma unroll
                for (u32 q = 0; q < 4; ++q) {
                    acc[2 * q] = sycl::fma(bfLo(bs[q]) + dy, hLo(x[q]), acc[2 * q]);
                    acc[2 * q + 1] = sycl::fma(bfHi(bs[q]) + dy, hHi(x[q]), acc[2 * q + 1]);
                }
            }
        }
        st4(b.ws, pc.u[3] + (t * H + c) * 2u, pack2hc(acc[0], acc[1]), pack2hc(acc[2], acc[3]), pack2hc(acc[4], acc[5]),
            pack2hc(acc[6], acc[7]));
    };
};
D2_STEP(d2_conv_pre, 256)

// ---- post_norm: grid (8) x 256.
const auto d2_post_norm_step = [](sycl::handler& h) {
    sycl::local_accessor<float, 1> gsum(8, h);
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        const u32 t = id.gx, c = id.tx * 8, g = c / GS;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (u32 off = 0; off < 2; ++off) {
            if (t >= off) {
                const float dy = asf(ld(b.ws, pc.u[1] + (t * 512u + 256u + off * GROUPS + g) * 4u));
                const sycl::uint4 bs = ld4(b.w, pc.u[2] + (off * H + c) * 2u);
                const sycl::uint4 s0 = ld4(b.ws, pc.u[0] + ((t - off) * H + c) * 4u),
                                  s1 = ld4(b.ws, pc.u[0] + ((t - off) * H + c) * 4u + 16u);
                const float sv[8] = {asf(s0[0]), asf(s0[1]), asf(s0[2]), asf(s0[3]), asf(s1[0]), asf(s1[1]), asf(s1[2]), asf(s1[3])};
#pragma unroll
                for (u32 q = 0; q < 4; ++q) {
                    acc[2 * q] = sycl::fma(bfLo(bs[q]) + dy, sv[2 * q], acc[2 * q]);
                    acc[2 * q + 1] = sycl::fma(bfHi(bs[q]) + dy, sv[2 * q + 1], acc[2 * q + 1]);
                }
            }
        }
        const sycl::uint4 r0 = ld4(b.ws, pc.u[3] + (t * H + c) * 4u), r1 = ld4(b.ws, pc.u[3] + (t * H + c) * 4u + 16u);
        float a[8];
#pragma unroll
        for (u32 i = 0; i < 4; ++i) { a[i] = asf(r0[i]) + acc[i]; a[4 + i] = asf(r1[i]) + acc[4 + i]; }
        st4(b.ws, pc.u[3] + (t * H + c) * 4u, asu(a[0]), asu(a[1]), asu(a[2]), asu(a[3]));
        st4(b.ws, pc.u[3] + (t * H + c) * 4u + 16u, asu(a[4]), asu(a[5]), asu(a[6]), asu(a[7]));
        const float sc = rowScale(it, &gsum[0], sumSquares(a), id.tx);
        storeNormed(b.ws, pc.u[5] + (t * H + c) * 2u, a, sc, ld4(b.w, pc.u[4] + c * 2u));
    };
};
D2_STEP(d2_post_norm, 256)

// ---- qk_prep: grid (8, 20) x 32.
const auto d2_qk_prep_step = [](sycl::handler&) {
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        const u32 t = id.gx, hh = id.gy, j = id.tx;
        const int position = int(ld(b.ctl, CTL_HIST)) + int(t);
        const u32 at = pc.u[0] + (t * QKV + hh * 128u) * 4u;
        const sycl::uint2 ra = ld2(b.ws, at + j * 8u), rb2 = ld2(b.ws, at + 256u + j * 8u);
        const float ax = asf(ra[0]), ay = asf(ra[1]), bx = asf(rb2[0]), by = asf(rb2[1]);
        const u32 slot = u32(position) & (KVRING - 1);
        if (hh >= 18) {
            const u32 o = (slot * 256u + (hh - 18u) * 128u) * 2u + j * 4u;
            st(b.kv, pc.u[5] + o, pack2hc(ax, ay));
            st(b.kv, pc.u[5] + o + 128u, pack2hc(bx, by));
            return;
        }
        float y0, y1, y2, y3;
        ropeHead(it.get_sub_group(), b.w, ax, ay, bx, by, j, position, hh < 16 ? pc.u[2] : pc.u[3], y0, y1, y2, y3);
        if (hh < 16) {
            const u32 o = pc.u[1] + ((t * 16u + hh) * 128u) * 2u + j * 4u;
            st(b.ws, o, pack2hc(y0, y1));
            st(b.ws, o + 128u, pack2hc(y2, y3));
        } else {
            const u32 o = pc.u[4] + (slot * 256u + (hh - 16u) * 128u) * 2u + j * 4u;
            st(b.kv, o, pack2hc(y0, y1));
            st(b.kv, o + 128u, pack2hc(y2, y3));
        }
    };
};
D2_STEP(d2_qk_prep, 32)

// ---- ctx_kv_store: grid (8 rows, 2 kv heads, 5 layers) x 32.
SHIFTER_SYCL_KERNEL(d2_ctx_kv_store) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const u32 jr = id.gx, h = id.gy, layer = id.gz, j = id.tx;
        const int hist = int(ld(b.ctl, CTL_HIST + pc.u[15])), first = int(ld(b.ctl, CTL_FIRST + pc.u[15]));
        const int position = hist - 8 + int(jr);
        if (position < first || position < 0) return;
        const u32 slot = u32(position) & (KVRING - 1);
        const u32 rawK = pc.u[0] + (layer * 2u * 8u * 256u + jr * 256u + h * 128u) * 4u;
        const u32 rawV = rawK + 8u * 256u * 4u;
        const sycl::uint2 a = ld2(b.ws, rawK + j * 8u), bb = ld2(b.ws, rawK + 256u + j * 8u);
        float y0, y1, y2, y3;
        ropeHead(it.get_sub_group(), b.w, asf(a[0]), asf(a[1]), asf(bb[0]), asf(bb[1]), j, position, pc.u[1 + layer], y0, y1, y2, y3);
        const u32 ko = layer * pc.u[6] + (slot * 256u + h * 128u) * 2u + j * 4u, vo = ko + pc.u[6] / 2u;
        st(b.kv, ko, pack2hc(y0, y1));
        st(b.kv, ko + 128u, pack2hc(y2, y3));
        const sycl::uint2 va = ld2(b.ws, rawV + j * 8u), vb = ld2(b.ws, rawV + 256u + j * 8u);
        st(b.kv, vo, pack2hc(asf(va[0]), asf(va[1])));
        st(b.kv, vo + 128u, pack2hc(asf(vb[0]), asf(vb[1])));
    });
}

// ---- hidden_f32: grid (7) x 256.
const auto d2_hidden_f32_step = [](sycl::handler&) {
    return [=](const sycl::nd_item<3>& it, const shifter_sycl::Ids& id, const Bind& b, const P16& pc) {
        const u32 t = id.gx, c = id.tx * 8;
        const sycl::uint4 h = ld4(b.ws, pc.u[0] + ((t + 1u) * H + c) * 2u);
        st4(b.ws, pc.u[1] + (t * H + c) * 4u, asu(hLo(h[0])), asu(hHi(h[0])), asu(hLo(h[1])), asu(hHi(h[1])));
        st4(b.ws, pc.u[1] + (t * H + c) * 4u + 16u, asu(hLo(h[2])), asu(hHi(h[2])), asu(hLo(h[3])), asu(hHi(h[3])));
    };
};
D2_STEP(d2_hidden_f32, 256)
