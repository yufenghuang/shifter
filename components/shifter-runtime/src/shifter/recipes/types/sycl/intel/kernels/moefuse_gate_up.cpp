// moe_gate_up of moefuse (the scalar, lane-per-column routed gate/up/swiglu kernel):
//   moefuse_gate_up_b14_t1_direct  DIRECT_BOOK=1 DECODE_T1=1 U1=2
//   moefuse_gate_up_b17_t1_direct  DIRECT_BOOK=1 DECODE_T1=1 U1=2 FMT17=1
//   moefuse_gate_up_b17_routes     DECODE_PER_ROUTE=1 U1=4 FMT17=1
// 128 threads = 4 waves of 32 (required subgroup size 32), RWM = 1 (one row pair per wave), grid (128, 8 * tokens + 1 [+1]) for
// width one and (128, 9 * tokens) per route.
#include "moefuse_common.h"

namespace {

using namespace moefuse;

struct u2 { u32 x, y; };

// LDS decode tables of the non-direct variants (bkA14 / bkB14 or bkA17a / bkA17b / bkB17a / bkB17b of the original)
struct Books {
    u2* a14; u2* b14;
    u32* a17a; u32* a17b; u32* b17a; u32* b17b;
};

inline u32 funnel(u32 wx, u32 wy, u32 sh, u32 hs) { return (wx >> sh) | (wy << hs); }

template<int B, bool UP> inline f4 direct_book(const u32* aux, u32 wx, u32 wy, u32 sh, u32 hs, u32 book_u1) {
    const u32 f = funnel(wx, wy, sh, hs);
    const u32 table = UP ? book_u1 : AUX_BOOK_G;
    if constexpr (B == 17) {
        const u32 a = f & 255, b = (f >> 8) & 511;
        const u32 lo = ld(aux, table + (a >> 1) * 4) >> ((a & 1) * 16);
        const u32 hi = ld(aux, table + 512 + (b >> 1) * 4) >> ((b & 1) * 16);
        return {float(i32(lo << 24) >> 24), float(i32(lo << 16) >> 24), float(i32(hi << 24) >> 24), float(i32(hi << 16) >> 24)};
    } else {
        const u32 v = ld(aux, table + (f & 1023) * 4);
        const i32 m0 = i32(v & 255), m1 = i32((v >> 8) & 255), m2 = i32((v >> 16) & 255), m3 = i32((v >> 24) & 255);
        const i32 s0 = 1 - 2 * i32((f >> 10) & 1), s1 = 1 - 2 * i32((f >> 11) & 1), s2 = 1 - 2 * i32((f >> 12) & 1),
                  s3 = 1 - 2 * i32((f >> 13) & 1);
        return {float(m0 * s0), float(m1 * s1), float(m2 * s2), float(m3 * s3)};
    }
}

template<int B, bool UP> inline u2 decode_h(const Books& bk, u32 wx, u32 wy, u32 sh, u32 hs) {
    const u32 f = funnel(wx, wy, sh, hs);
    if constexpr (B == 17) {
        const u32 a = f & 255u, b = (f >> 8) & 511u;
        return UP ? u2{bk.b17a[a], bk.b17b[b]} : u2{bk.a17a[a], bk.a17b[b]};
    } else {
        const u2 m = UP ? bk.b14[f & 1023u] : bk.a14[f & 1023u];
        const u32 sx = ((f & 0xC00u) * 0x100020u) & 0x80008000u;
        const u32 sy = ((f & 0x3000u) * 0x40008u) & 0x80008000u;
        return {m.x | sx, m.y | sy};
    }
}
inline f4 fma_h(f4 x, u2 p, f4 acc) {
    return {sycl::fma(x.x, f16_to_f32(p.x), acc.x), sycl::fma(x.y, f16_to_f32(p.x >> 16), acc.y),
            sycl::fma(x.z, f16_to_f32(p.y), acc.z), sycl::fma(x.w, f16_to_f32(p.y >> 16), acc.w)};
}
inline f4 decode_i8(u32 w) {
    return {float(i32(w << 24) >> 24), float(i32(w << 16) >> 24), float(i32(w << 8) >> 24), float(i32(w) >> 24)};
}

template<int B> inline void fill_book(const Books& bk, u32 tid, const u32 (&w)[8], bool up) {
    if constexpr (B == 17) {
        const u32 v0 = w[0];
        const u32 e0 = f16pair_of_bytes(v0 & 255u, (v0 >> 8) & 255u), e1 = f16pair_of_bytes((v0 >> 16) & 255u, v0 >> 24);
        u32* a = up ? bk.b17a : bk.a17a;
        u32* b = up ? bk.b17b : bk.a17b;
        a[2 * tid] = e0; a[2 * tid + 1] = e1;
#pragma unroll
        for (u32 k = 1; k < 3; ++k) {
            const u32 v = w[k];
            const u32 f0 = f16pair_of_bytes(v & 255u, (v >> 8) & 255u), f1 = f16pair_of_bytes((v >> 16) & 255u, v >> 24);
            const u32 ei = 2 * (tid + 128 * (k - 1));
            b[ei] = f0; b[ei + 1] = f1;
        }
    } else {
        u2* t = up ? bk.b14 : bk.a14;
#pragma unroll
        for (u32 i = 0; i < 8; ++i) {
            const u32 v = w[i];
            t[tid + 128 * i] = u2{f16pair_of_mags(v & 255u, (v >> 8) & 255u), f16pair_of_mags((v >> 16) & 255u, v >> 24)};
        }
    }
}

// gateUpWave<GB, UB, NT = 1, U, SAMEX> of the original (RW = 1)
template<int GB, int UB, int U, bool SAMEX, bool DIRECT, int DBG = 0>
inline void gate_up_wave(const sycl::nd_item<3>& it, const u32* gbuf, const u32* ubuf, const u32* aux, const float* scr,
                         u32* scratch, u32 g_row0, u32 u_row0, u32 x_gate, u32 x_up, u32 tk, u32 rt, u32 out_row0,
                         u32 sc_gate, u32 sc_up, u32 scale_row0, u32 lane, u32 tid, bool do_books, const u32 (&bka)[8],
                         const u32 (&bkb)[8], const Books& bk, u32 book_u1) {
    const auto sg = it.get_sub_group();
    f4 accG{0, 0, 0, 0}, accU{0, 0, 0, 0};
    const u32 w0G = (GB * lane) >> 5, shG = (GB * lane) & 31;
    const u32 w0U = (UB * lane) >> 5, shU = (UB * lane) & 31;
    const u32 hsG = shG == 0 ? 31u : 32u - shG, hsU = shU == 0 ? 31u : 32u - shU;
    const u32 xbG = SCR_XR + x_gate * 16384 + tk * D + 4 * lane;
    const u32 xbU = SCR_XR + x_up * 16384 + tk * D + 4 * lane;
#pragma unroll
    for (u32 base = 0; base < 16; base += U) {
        u32 wg[U][2], wu[U][2];
        f4 xg[U], xu[U];
#pragma unroll
        for (u32 u = 0; u < U; ++u) {
            const u32 n = base + u;
            if constexpr (GB == 8) {
                wg[u][0] = ld(gbuf, g_row0 + 128 * n + 4 * lane); wg[u][1] = 0;
            } else {
                const u32 ag = (g_row0 >> 2) + GB * n + w0G;
                wg[u][0] = gbuf[ag]; wg[u][1] = gbuf[ag + 1];
            }
            if constexpr (UB == 8) {
                wu[u][0] = ld(ubuf, u_row0 + 128 * n + 4 * lane); wu[u][1] = 0;
            } else {
                const u32 au = (u_row0 >> 2) + UB * n + w0U;
                wu[u][0] = ubuf[au]; wu[u][1] = ubuf[au + 1];
            }
        }
#pragma unroll
        for (u32 u = 0; u < U; ++u) {
            xg[u] = load4(scr + xbG + 128 * (base + u));
            if constexpr (!SAMEX) xu[u] = load4(scr + xbU + 128 * (base + u));
        }
        if constexpr (!DIRECT) {
            if (base == 0 && do_books) {
                fill_book<GB>(bk, tid, bka, false);
                fill_book<UB>(bk, tid, bkb, true);
                sycl::group_barrier(it.get_group());
            }
        }
#pragma unroll
        for (u32 u = 0; u < U; ++u) {
            const f4 x_u = SAMEX ? xg[u] : xu[u];
            if constexpr (GB == 8) {
                accG = fma4(xg[u], decode_i8(wg[u][0]), accG);
            } else if constexpr (DIRECT) {
                accG = fma4(xg[u], direct_book<GB, false>(aux, wg[u][0], wg[u][1], shG, hsG, book_u1), accG);
            } else {
                accG = fma_h(xg[u], decode_h<GB, false>(bk, wg[u][0], wg[u][1], shG, hsG), accG);
            }
            if constexpr (UB == 8) {
                accU = fma4(x_u, decode_i8(wu[u][0]), accU);
            } else if constexpr (DIRECT) {
                accU = fma4(x_u, direct_book<UB, true>(aux, wu[u][0], wu[u][1], shU, hsU, book_u1), accU);
            } else {
                accU = fma_h(x_u, decode_h<UB, true>(bk, wu[u][0], wu[u][1], shU, hsU), accU);
            }
        }
    }
    const float sgs = scale_at(aux, sc_gate, scale_row0);
    const float sus = scale_at(aux, sc_up, scale_row0);
    const float vg = wave_sum(sg, (accG.x + accG.z) + (accG.y + accG.w));
    const float vu = wave_sum(sg, (accU.x + accU.z) + (accU.y + accU.w));
#ifdef MOEFUSE_DEBUG
    float a;
    {
        const float g = round_bf16(vg * sgs), uu = round_bf16(vu * sus);
        float s;
        if constexpr (DBG == 0) s = vdiv(g, 1.0f + vexp(-g));
        else if constexpr (DBG == 1) s = g / (1.0f + vexp(-g));
        else if constexpr (DBG == 2) s = g * sycl::native::recip(1.0f + vexp(-g));
        else if constexpr (DBG == 3) s = g / (1.0f + sycl::exp(-g));
        else s = sycl::native::divide(g, 1.0f + sycl::exp(-g));
        a = round_bf16(round_bf16(s) * uu);
        if (lane == 0 && DBG == 9) {
            scratch[SCR_ACTR + 2 * ((tk * 9 + rt) * FF + out_row0)] = asu(g);
            scratch[SCR_ACTR + 2 * ((tk * 9 + rt) * FF + out_row0) + 1] = asu(uu);
        }
    }
#else
    const float a = swiglu_of(vg, vu, sgs, sus);
#endif
    if (lane == 0) scratch[SCR_ACT + (tk * 9 + rt) * FF + out_row0] = asu(a);
}

template<int GB, int U1, bool DIRECT, bool PER_ROUTE, int DBG = 0>
void gate_up(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr int UB = GB;
    constexpr u32 GSTRIDE = GB == 17 ? 1088 : 896, USTRIDE = GSTRIDE;
    constexpr u32 BOOK_U1 = aux_book_u1<GB>();
    const auto args = d.constants<Args>();
    const u32* gate_bank = d.binding<const u32>(0);
    const u32* up_bank = d.binding<const u32>(1);
    const u32* down_bank = d.binding<const u32>(2);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    queue.submit([&](sycl::handler& h) {
        constexpr bool LDS = !DIRECT;
        constexpr std::size_t n14 = (LDS && GB == 14) ? 1024 : 1, n17a = (LDS && GB == 17) ? 256 : 1, n17b = (LDS && GB == 17) ? 512 : 1;
        sycl::local_accessor<u2, 1> la14(n14, h), lb14(n14, h);
        sycl::local_accessor<u32, 1> la17a(n17a, h), la17b(n17b, h), lb17a(n17a, h), lb17b(n17b, h);
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const u32 tid = id.index, wave = tid / 32, lane = tid & 31;
            const u32 T = args.tokens, rec = args.routeBase;
            const float* scr = reinterpret_cast<const float*>(scratch);
            Books bk{&la14[0], &lb14[0], &la17a[0], &la17b[0], &lb17a[0], &lb17b[0]};
            u32 gy = id.gy;
            bool shared;
            u32 e, routes = 0, tk = 0, rt;
            if constexpr (PER_ROUTE) {
                const u32 token = gy / 9, route = gy % 9;
                shared = route == 8;
                e = shared ? 0u : scratch[rec + REC_SEL + token * 8 + route];
                tk = token;
                rt = route;
            } else {
                if (args.reserved != 0) {
                    if (id.gy == 0) {
                        const u32 carriers = args.reserved;
                        if (id.gx >= carriers) return;
                        const u32 nd = scratch[rec + REC_NDIST];
                        const u32 total = nd * DOWN_EXPERT_CHUNKS;
                        u32 acc = 0;
                        for (u32 c = id.gx; c < total; c += carriers * 8) {
                            sycl::uint4 v[8];
#pragma unroll
                            for (u32 k = 0; k < 8; ++k) {
                                const u32 cc = c + k * carriers;
                                const u32 dd = cc / DOWN_EXPERT_CHUNKS;
                                const u32 within = cc - dd * DOWN_EXPERT_CHUNKS;
                                v[k] = cc < total ? *reinterpret_cast<const sycl::uint4*>(
                                           down_bank + ((scratch[rec + REC_DIST + dd] * DOWN_EXPERT_BYTES + within * 2048 + tid * 16) >> 2))
                                                  : sycl::uint4(0);
                            }
#pragma unroll
                            for (u32 k = 0; k < 8; ++k) acc ^= v[k].x() ^ v[k].y() ^ v[k].z() ^ v[k].w();
                        }
                        if (acc == CARRY_MAGIC) scratch[rec + CARRY_SINK] = acc;
                        return;
                    }
                    gy = id.gy - 1;
                }
                shared = gy == 0;
                const u32 slot = shared ? T * 8 : gy - 1;
                const u32 nd = scratch[rec + REC_NDIST];
                e = scratch[rec + REC_DIST + slot];
                routes = scratch[rec + REC_ROUTES + slot];
                if (!shared && e == 0xffffffffu) return;
                if (shared) { e = 0; routes = 0; } else if (slot >= nd) return;
                rt = shared ? 8u : routes & 15u;
            }
            u32 bka[8], bkb[8];
#pragma unroll
            for (u32 i = 0; i < 8; ++i) { bka[i] = 0; bkb[i] = 0; }
            if constexpr (!DIRECT) {
                if (!shared) {
                    constexpr u32 nb = GB == 17 ? 3 : 8;
#pragma unroll
                    for (u32 i = 0; i < nb; ++i) bka[i] = ld(aux, AUX_BOOK_G + 4 * (tid + 128 * i));
#pragma unroll
                    for (u32 i = 0; i < nb; ++i) bkb[i] = ld(aux, BOOK_U1 + 4 * (tid + 128 * i));
                }
            }
            const u32 j0 = id.gx * 4 + wave;
            if (shared) {
                gate_up_wave<8, 8, U1, false, DIRECT, DBG>(it, shared_w, shared_w, aux, scr, scratch, SH_GATE + j0 * 2048,
                                                      SH_UP + j0 * 2048, 1, 2, tk, rt, j0, AUX_SC_SG, AUX_SC_SU, j0, lane, tid,
                                                      false, bka, bkb, bk, BOOK_U1);
            } else {
                const u32 row = e * FF + j0;
                gate_up_wave<GB, UB, U1, true, DIRECT, DBG>(it, gate_bank, up_bank, aux, scr, scratch, row * GSTRIDE, row * USTRIDE,
                                                       0, 0, tk, rt, j0, AUX_SC_GATE, AUX_SC_UP, row, lane, tid, true, bka, bkb,
                                                       bk, BOOK_U1);
            }
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_t1_direct) { gate_up<14, 2, true, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_t1_direct) { gate_up<17, 2, true, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_routes) { gate_up<17, 4, false, true>(queue, d); }

#ifdef MOEFUSE_DEBUG
SHIFTER_SYCL_KERNEL(dbg_t1_m1) { gate_up<14, 2, true, false, 1>(queue, d); }
SHIFTER_SYCL_KERNEL(dbg_t1_m2) { gate_up<14, 2, true, false, 2>(queue, d); }
SHIFTER_SYCL_KERNEL(dbg_t1_m3) { gate_up<14, 2, true, false, 3>(queue, d); }
SHIFTER_SYCL_KERNEL(dbg_t1_m4) { gate_up<14, 2, true, false, 4>(queue, d); }
SHIFTER_SYCL_KERNEL(dbg_t1_m9) { gate_up<14, 2, true, false, 9>(queue, d); }
#endif
