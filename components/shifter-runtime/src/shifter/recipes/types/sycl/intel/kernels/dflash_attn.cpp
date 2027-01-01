// DFlash2 sliding-window attention: d2_attn D2_PORTABLE=1 (portable_d2_attn_chunks, wave32) and
// d2_attn_combine (wave32). The XMX variant (xe2_d2_attn_chunks, subgroup 16) is in dflash_xmx.cpp.
#include "dflash_common.h"

using namespace d2;

namespace {

constexpr u32 CHUNK = 32, NCHUNK = 65, NQ = 64;
constexpr float NEG = -3.0e38f;
constexpr float SCALE = 0.08838834764831845f;

}  // namespace

// ---- portable_d2_attn_chunks (D2_PORTABLE=1): grid (65, 2) x 128 threads (4 waves of 32), one wave per query in turn.
SHIFTER_SYCL_KERNEL(portable_d2_attn_chunks) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const u32 chunk = id.gx, kvh = id.gy, thread = id.index, lane = thread % 32u;
        const int hist = int(ld(b.ctl, CTL_HIST)), first = int(ld(b.ctl, CTL_FIRST));
        const int begin = sycl::max(sycl::max(hist - int(WINDOW - 1), 0), first) + int(chunk * CHUNK);
        const int end = sycl::min(begin + int(CHUNK), hist + 8);
        if (begin >= end) return;
        const u32 sbase = pc.u[1] + (kvh * NCHUNK + chunk) * NQ * 8u;
        const u32 abase = pc.u[1] + 2u * NCHUNK * NQ * 8u + (kvh * NCHUNK + chunk) * NQ * 128u * 4u;
        for (u32 qi = thread / 32u; qi < NQ; qi += 4u) {
            const u32 row = qi / 8u, head = kvh * 8u + qi % 8u;
            const int start = sycl::max(begin, sycl::max(sycl::max(hist + int(row) - int(WINDOW - 1), 0), first));
            const int stop = pc.u[4] ? sycl::min(end, hist + int(row) + 1) : end;   // causal: the block up to this position
            const sycl::uint2 packedQ = ld2(b.ws, pc.u[0] + ((row * 16u + head) * 128u + lane * 4u) * 2u);
            const float q0 = hLo(packedQ[0]), q1 = hHi(packedQ[0]), q2 = hLo(packedQ[1]), q3 = hHi(packedQ[1]);
            float peak = NEG;
            float scores[CHUNK];
            for (int p = start; p < stop; ++p) {
                const u32 at = ((u32(p) & (KVRING - 1)) * 256u + kvh * 128u + lane * 4u) * 2u;
                const sycl::uint2 k = ld2(b.kv, pc.u[2] + at);
                const float score = wsum(sg, dot4(q0, q1, q2, q3, hLo(k[0]), hHi(k[0]), hLo(k[1]), hHi(k[1]))) * SCALE;
                scores[p - start] = score;
                peak = sycl::max(peak, score);
            }
            float den = 0.0f;
            float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            for (int p = start; p < stop; ++p) {
                const float prob = vexp(scores[p - start] - peak);
                den += prob;
                const float productProb = f16tof32(f32tof16(rb(prob)));
                const u32 at = ((u32(p) & (KVRING - 1)) * 256u + kvh * 128u + lane * 4u) * 2u;
                const sycl::uint2 v = ld2(b.kv, pc.u[3] + at);
                o0 = sycl::fma(hLo(v[0]), productProb, o0);
                o1 = sycl::fma(hHi(v[0]), productProb, o1);
                o2 = sycl::fma(hLo(v[1]), productProb, o2);
                o3 = sycl::fma(hHi(v[1]), productProb, o3);
            }
            if (lane == 0) st2(b.ws, sbase + qi * 8u, asu(peak), asu(den));
            st4(b.ws, abase + (qi * 128u + lane * 4u) * 4u, asu(o0), asu(o1), asu(o2), asu(o3));
        }
    });
}

// ---- d2_attn_combine: grid (64, 2) x 256.
SHIFTER_SYCL_KERNEL(d2_attn_combine) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wS(128, h), partS(4, h), redS(4 * 64 * 2, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 qi = id.gx, kvh = id.gy, dd = id.tx;
            const int hist = int(ld(b.ctl, CTL_HIST)), first = int(ld(b.ctl, CTL_FIRST));
            const int loMin = sycl::max(sycl::max(hist - int(WINDOW - 1), 0), first);
            const u32 chunks = u32((hist + 7 - loMin) / int(CHUNK)) + 1u;
            const u32 sbase = pc.u[0] + kvh * NCHUNK * NQ * 2u * 4u;
            const u32 abase = pc.u[0] + 2u * NCHUNK * NQ * 2u * 4u + kvh * NCHUNK * NQ * 128u * 4u;
            float m = NEG, l = 0;
            if (dd < 128 && dd < chunks) {
                const sycl::uint2 ml = ld2(b.ws, sbase + (dd * NQ + qi) * 8u);
                m = asf(ml[0]);
                l = asf(ml[1]);
            }
            float big = wmax(sg, m);
            if ((dd & 31u) == 0 && dd < 128) partS[dd >> 5] = big;
            sycl::group_barrier(it.get_group());
            big = sycl::max(sycl::max(partS[0], partS[1]), sycl::max(partS[2], partS[3]));
            const float w = m <= -1.0e38f ? 0.0f : vexp(m - big);
            if (dd < 128) wS[dd] = w;
            const float den = wsum(sg, w * l);
            sycl::group_barrier(it.get_group());
            if ((dd & 31u) == 0 && dd < 128) partS[dd >> 5] = den;
            const u32 g = dd >> 6, j = dd & 63;
            float n0 = 0, n1 = 0;
            float ax[17], ay[17];
#pragma unroll
            for (u32 i = 0; i < 17; ++i) {
                const u32 c = g + 4 * i;
                if (c < chunks) {
                    const sycl::uint2 v = ld2(b.ws, abase + ((c * NQ + qi) * 128u + 2u * j) * 4u);
                    ax[i] = asf(v[0]);
                    ay[i] = asf(v[1]);
                } else {
                    ax[i] = 0;
                    ay[i] = 0;
                }
            }
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (u32 i = 0; i < 17; ++i) {
                const u32 c = g + 4 * i;
                const float wc = c < 128 ? wS[c] : 0.0f;
                n0 = sycl::fma(wc, ax[i], n0);
                n1 = sycl::fma(wc, ay[i], n1);
            }
            redS[(g * 64 + j) * 2] = n0;
            redS[(g * 64 + j) * 2 + 1] = n1;
            sycl::group_barrier(it.get_group());
            if (dd < 64) {
                const float dn = partS[0] + partS[1] + partS[2] + partS[3];
                const float s0 = redS[(0 * 64 + dd) * 2] + redS[(1 * 64 + dd) * 2] + redS[(2 * 64 + dd) * 2] + redS[(3 * 64 + dd) * 2];
                const float s1 = redS[(0 * 64 + dd) * 2 + 1] + redS[(1 * 64 + dd) * 2 + 1] + redS[(2 * 64 + dd) * 2 + 1] +
                                 redS[(3 * 64 + dd) * 2 + 1];
                const u32 row = qi >> 3, head = kvh * 8 + (qi & 7);
                st(b.ws, pc.u[1] + (row * 2048u + head * 128u + 2u * dd) * 2u, pack2h(vdiv(s0, dn), vdiv(s1, dn)));
            }
        });
    });
}
