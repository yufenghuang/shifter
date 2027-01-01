// Candidate selection of the DFlash2 drafter (wave32). Compiled variants:
// d2_add_counts, d2_topk_partial (TK_CH=64 LOGITS_F32=1), d2_topk_merge (TK_CH=64),
// d2_selector_walk (TK_CH=64) and d2_selector_walk_q8 (SEL_Q8=1).
#include "dflash_common.h"

using namespace d2;

namespace {

constexpr u32 TK_CH = 64;
constexpr u32 TK_LOC = ((((262144 / TK_CH) + 7) / 8 + 31) / 32);   // 16 elements per lane
constexpr u32 TK_CPL = TK_CH / 16;                                   // 4 merge candidates per lane
constexpr float NEG = -3.0e38f;
constexpr float NEGB = -3.4e38f;
constexpr u32 BIGI = 0x7fffffffu;

struct Pen { float presence, frequency; u32 newCount; };
inline Pen readPen(const std::byte* ctl) { return {asf(ld(ctl, CTL_PEN)), asf(ld(ctl, CTL_PEN + 4)), ld(ctl, CTL_PEN + 8)}; }

// waveFinal of the original: wave 0 takes the 128 per-wave candidates, 16 rounds of (max value, then lowest key).
inline void waveFinal(const sycl::sub_group& sg, const float* cvS, const u32* ciS, u32 lane, float* ov, u32* oi) {
    float v[4];
    u32 k[4];
#pragma unroll
    for (u32 i = 0; i < 4; ++i) { v[i] = cvS[lane + 32 * i]; k[i] = ciS[lane + 32 * i]; }
#pragma unroll
    for (u32 r = 0; r < 16; ++r) {
        float best = NEGB;
        u32 bk = BIGI, bs = 0;
#pragma unroll
        for (u32 i = 0; i < 4; ++i)
            if (v[i] > best || (v[i] == best && k[i] < bk)) { best = v[i]; bk = k[i]; bs = i; }
        const float wm = wmax(sg, best);
        const u32 wk = wminu(sg, best == wm ? bk : BIGI);
        ov[r] = wm;
        oi[r] = wk;
        if (best == wm && bk == wk) {
#pragma unroll
            for (u32 i = 0; i < 4; ++i)
                if (i == bs) v[i] = NEGB;
        }
    }
}

}  // namespace

// ---- add_counts: grid 1 x 16.
SHIFTER_SYCL_KERNEL(d2_add_counts) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.parallel_for(shifter_sycl::range(d.groups, 16), [=](sycl::nd_item<3> it) {
        const shifter_sycl::Ids id(it);
        const Pen p = readPen(b.ctl);
        if (id.tx < p.newCount) {
            const u32 tok = ld(b.ctl, CTL_PEN + 12 + id.tx * 4);
            sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>
                counter(*reinterpret_cast<u32*>(b.sel + pc.u[0] + tok * 4u));
            counter.fetch_add(1u);
        }
    });
}

// ---- topk_partial (LOGITS_F32): grid (steps, 64) x 256.
SHIFTER_SYCL_KERNEL(d2_topk_partial) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cvS(128, h);
        sycl::local_accessor<u32, 1> ciS(128, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 vocab = pc.u[0], row = id.gx, chunk = id.gy, wave = id.tx >> 5, lane = id.tx & 31;
            const bool hasIds = pc.u[2] != 0xffffffffu, hasCounts = pc.u[3] != 0xffffffffu;
            const Pen pen = readPen(b.ctl);
            const float presence = hasCounts ? pen.presence : 0.0f, frequency = hasCounts ? pen.frequency : 0.0f;
            const bool penalized = presence != 0.0f || frequency != 0.0f;
            const u32 anchor = ld(b.ctl, CTL_ANCHOR);
            const u32 per = (vocab + TK_CH - 1u) / TK_CH, begin = chunk * per, end = sycl::min(vocab, begin + per);
            const u32 per8 = (per + 7u) / 8u, wbegin = begin + wave * per8, wend = sycl::min(end, wbegin + per8);
            float local[TK_LOC];
            u32 wd[TK_LOC], idv[TK_LOC];
#pragma unroll
            for (u32 i = 0; i < TK_LOC; ++i) {
                const u32 at = sycl::min(wbegin + i * 32u + lane, vocab - 1u);
                wd[i] = ld(b.sel, pc.u[1] + (row * vocab + at) * 4u);
            }
            if (hasIds) {
#pragma unroll
                for (u32 i = 0; i < TK_LOC; ++i) idv[i] = ld(b.sel, pc.u[2] + sycl::min(wbegin + i * 32u + lane, vocab - 1u) * 4u);
            } else {
#pragma unroll
                for (u32 i = 0; i < TK_LOC; ++i) idv[i] = wbegin + i * 32u + lane;
            }
            u32 cnt[TK_LOC];
            if (penalized) {
#pragma unroll
                for (u32 i = 0; i < TK_LOC; ++i) cnt[i] = ld(b.sel, pc.u[3] + u32(sycl::max(int(idv[i]), 0)) * 4u);
            } else {
#pragma unroll
                for (u32 i = 0; i < TK_LOC; ++i) cnt[i] = 0;
            }
#pragma unroll
            for (u32 i = 0; i < TK_LOC; ++i) {
                const u32 at = wbegin + i * 32u + lane;
                float x = roundBF16(asf(wd[i]));
                if (penalized) {
                    const int c = int(cnt[i]) + (idv[i] == anchor ? 1 : 0);
                    x -= presence * (c > 0 ? 1.0f : 0.0f) + frequency * float(c);
                }
                const bool ok = at < wend && (!hasIds || int(idv[i]) >= 0);
                local[i] = ok ? x : NEG;
            }
#pragma unroll
            for (u32 r = 0; r < 16; ++r) {
                float best = NEGB;
                u32 bat = 0;
#pragma unroll
                for (u32 i = 0; i < TK_LOC; ++i)
                    if (local[i] > best) { best = local[i]; bat = i; }
                const u32 bi = best > NEGB ? wbegin + bat * 32u + lane : BIGI;
                const float wm = wmax(sg, best);
                const u32 wi = wminu(sg, best == wm ? bi : BIGI);
                if (lane == 0) { cvS[wave * 16 + r] = wm; ciS[wave * 16 + r] = wi; }
                if (best == wm && bi == wi) {
#pragma unroll
                    for (u32 i = 0; i < TK_LOC; ++i)
                        if (i == bat) local[i] = NEGB;
                }
            }
            sycl::group_barrier(it.get_group());
            if (wave == 0) {
                float ov[16];
                u32 oi[16];
                waveFinal(sg, &cvS[0], &ciS[0], lane, ov, oi);
                if (lane < 16) {
                    float v = ov[0];
                    u32 k = oi[0];
#pragma unroll
                    for (u32 r = 1; r < 16; ++r)
                        if (lane == r) { v = ov[r]; k = oi[r]; }
                    const u32 o = pc.u[4] + ((row * TK_CH + chunk) * 16u + lane) * 4u;
                    st(b.ws, o, asu(v));
                    u32 tok = k;
                    if (hasIds && k < end) tok = ld(b.sel, pc.u[2] + k * 4u);
                    st(b.ws, o + 8u * TK_CH * 16u * 4u, tok);
                }
            }
        });
    });
}

// ---- topk_merge: grid (steps) x 256.
SHIFTER_SYCL_KERNEL(d2_topk_merge) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cvS(128, h);
        sycl::local_accessor<u32, 1> ciS(128, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 row = id.gx, wave = id.tx >> 5, lane = id.tx & 31;
            float v[TK_CPL];
            u32 k[TK_CPL];
#pragma unroll
            for (u32 i = 0; i < TK_CPL; ++i) {
                const u32 c = wave * (TK_CPL * 32u) + lane + 32u * i;
                v[i] = asf(ld(b.ws, pc.u[0] + (row * (TK_CH * 16u) + c) * 4u));
                k[i] = ld(b.ws, pc.u[0] + 8u * TK_CH * 16u * 4u + (row * (TK_CH * 16u) + c) * 4u);
            }
#pragma unroll
            for (u32 r = 0; r < 16; ++r) {
                float best = NEGB;
                u32 bk = BIGI, bs = 0;
#pragma unroll
                for (u32 i = 0; i < TK_CPL; ++i)
                    if (v[i] > best || (v[i] == best && k[i] < bk)) { best = v[i]; bk = k[i]; bs = i; }
                const float wm = wmax(sg, best);
                const u32 wk = wminu(sg, best == wm ? bk : BIGI);
                if (lane == 0) { cvS[wave * 16 + r] = wm; ciS[wave * 16 + r] = wk; }
                if (best == wm && bk == wk) {
#pragma unroll
                    for (u32 i = 0; i < TK_CPL; ++i)
                        if (i == bs) v[i] = NEGB;
                }
            }
            sycl::group_barrier(it.get_group());
            if (wave == 0) {
                float ov[16];
                u32 oi[16];
                waveFinal(sg, &cvS[0], &ciS[0], lane, ov, oi);
                if (lane < 16) {
                    float vv = ov[0];
                    u32 kk = oi[0];
#pragma unroll
                    for (u32 r = 1; r < 16; ++r)
                        if (lane == r) { vv = ov[r]; kk = oi[r]; }
                    st(b.ws, pc.u[1] + (row * 16u + lane) * 4u, asu(vv));
                    st(b.ws, pc.u[1] + 8u * 16u * 4u + (row * 16u + lane) * 4u, kk);
                }
            }
        });
    });
}

// ---- selector_walk: grid 1 x 512 (16 waves, wave c = candidate c of every row). The codebooks are BF16 rows, or (Q8) INT8 codes
// [vocab][256] with an fp32 scale a row, u6 bytes behind the codes.
namespace {

template<bool Q8> struct Packed;      // eight elements of a codebook row
template<> struct Packed<false> {
    sycl::uint4 words{0, 0, 0, 0};
    static Packed load(const std::byte* cb, u32 book, u32, u32 token, u32 column) {
        return {ld4(cb, book + (token * RANK + column) * 2u)};
    }
    float operator[](u32 i) const { return (i & 1u) != 0 ? bfHi(words[i >> 1u]) : bfLo(words[i >> 1u]); }
    u32 bits() const { return words[0] ^ words[1] ^ words[2] ^ words[3]; }
};
template<> struct Packed<true> {
    sycl::uint2 codes{0, 0};
    float scale = 0.0f;
    static Packed load(const std::byte* cb, u32 book, u32 scales, u32 token, u32 column) {
        return {ld2(cb, book + token * RANK + column), asf(ld(cb, book + scales + token * 4u))};
    }
    float operator[](u32 i) const { return float(int(codes[i >> 2u] << (24u - (i & 3u) * 8u)) >> 24) * scale; }
    u32 bits() const { return codes[0] ^ codes[1] ^ asu(scale); }
};

template<bool Q8> void selector_walk(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const Bind b(d);
    const auto pc = d.constants<P16>();
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> gW(256, h), gateS(8 * 256, h), scoreS(16, h);
        sycl::local_accessor<u32, 1> pathS(8, h), tokLds(7 * 16, h);
        h.parallel_for(shifter_sycl::range(d.groups, 512), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 tid = id.tx, warp = tid >> 5, lane = tid & 31, steps = pc.u[3];
            const bool hasCounts = pc.u[4] != 0xffffffffu;
            const Pen pen = readPen(b.ctl);
            const float presence = hasCounts ? pen.presence : 0.0f, frequency = hasCounts ? pen.frequency : 0.0f;
            const bool penalized = presence != 0.0f || frequency != 0.0f;
            const u32 anchor = ld(b.ctl, CTL_ANCHOR);
            Packed<Q8> succ[7], predRow[7];
            u32 tokS[7];
            float candV[7];
#pragma unroll
            for (u32 t = 0; t < 7; ++t) {
                tokS[t] = 0;
                candV[t] = 0;
                if (t < steps) {
                    tokS[t] = ld(b.ws, pc.u[0] + 8u * 16u * 4u + (t * 16u + warp) * 4u);
                    candV[t] = asf(ld(b.ws, pc.u[0] + (t * 16u + warp) * 4u));
                    succ[t] = Packed<Q8>::load(b.cb, pc.u[5], pc.u[6], tokS[t], lane * 8u);
                    predRow[t] = Packed<Q8>::load(b.cb, 0u, pc.u[6], tokS[t], lane * 8u);
                }
            }
            if (lane == 0) {
#pragma unroll
                for (u32 t = 0; t < 7; ++t) tokLds[t * 16 + warp] = tokS[t];
            }
            for (u32 i = tid; i < 7 * 256; i += 512) gateS[i] = asf(ld(b.ws, pc.u[1] + (256u + i) * 4u));
            if (tid < 256) gW[tid] = Packed<Q8>::load(b.cb, 0u, pc.u[6], anchor, tid & ~7u)[tid & 7u];
            sycl::group_barrier(it.get_group());
            if (tid < 256) gW[tid] *= gateS[tid];
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (u32 t = 0; t < 7; ++t) {
                if (t < steps) {
                    const auto s = succ[t];
                    float dotv = s[0] * gW[lane * 8 + 0] + s[1] * gW[lane * 8 + 1] + s[2] * gW[lane * 8 + 2] + s[3] * gW[lane * 8 + 3] +
                                 s[4] * gW[lane * 8 + 4] + s[5] * gW[lane * 8 + 5] + s[6] * gW[lane * 8 + 6] + s[7] * gW[lane * 8 + 7];
                    dotv = wsum(sg, dotv);
                    if (lane == 0) {
                        float extra = 0.0f;
                        if (penalized) {
                            int again = 0;
                            for (u32 k = 0; k < t; ++k) again += (pathS[k] == tokS[t]) ? 1 : 0;
                            if (again != 0) {
                                const int base = int(ld(b.sel, pc.u[4] + tokS[t] * 4u)) + (tokS[t] == anchor ? 1 : 0);
                                extra = presence * ((base + again > 0) ? 1.0f : 0.0f) - presence * (base > 0 ? 1.0f : 0.0f) +
                                        frequency * float(again);
                            }
                        }
                        scoreS[warp] = candV[t] + dotv - extra;
                    }
                    sycl::group_barrier(it.get_group());
                    const float sc = lane < 16 ? scoreS[lane] : NEGB;
                    const float mx = wmax(sg, sc);
                    const u32 best = wminu(sg, (lane < 16 && sc == mx) ? lane : 16u);
                    const float sum = wsum(sg, lane < 16 ? vexp(sc - mx) : 0.0f);
                    const float second = wmax(sg, (lane < 16 && lane != best) ? sc : NEGB);
                    const u32 next = wminu(sg, (lane < 16 && lane != best && sc == second) ? lane : 16u);
                    if (tid == 0) {
                        const float share = vdiv(1.0f, sum);
                        st(b.ws, pc.u[2] + (8u + t) * 4u, asu(share));
                        st(b.ws, pc.u[2] + (16u + t) * 4u, asu(mx - second));
                        pathS[t] = tokLds[t * 16 + best];
                        st(b.ws, pc.u[2] + t * 4u, pathS[t]);
                        st(b.ctl, CTL_RESULT + (8u + t) * 4u, asu(share));
                        st(b.ctl, CTL_RESULT + (16u + t) * 4u, asu(mx - second));
                        st(b.ctl, CTL_RESULT + t * 4u, pathS[t]);
                        st(b.ctl, CTL_RESULT + (24u + t) * 4u, tokLds[t * 16 + sycl::min(next, 15u)]);     // the second choice; its share: share * exp(-lead)
                    }
                    if (t + 1 < steps && warp == best) {
                        const auto p = predRow[t];
#pragma unroll
                        for (u32 q = 0; q < 8; ++q) gW[lane * 8 + q] = p[q] * gateS[(t + 1) * 256 + lane * 8 + q];
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            // A row of the book that no step took was still asked for: used here, so that no thread ends with a load on its way (rule 7).
            u32 taken = 0;
#pragma unroll
            for (u32 t = 0; t < 7; ++t) taken ^= predRow[t].bits() ^ succ[t].bits();
            if (bool((taken == 0x5eed5eedu) & (steps > 7u))) st(b.ws, pc.u[2], taken);          // never: a walk has at most seven steps
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(d2_selector_walk) { selector_walk<false>(queue, d); }
SHIFTER_SYCL_KERNEL(d2_selector_walk_q8) { selector_walk<true>(queue, d); }
