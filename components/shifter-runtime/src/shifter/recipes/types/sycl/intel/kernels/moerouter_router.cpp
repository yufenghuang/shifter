// moe_router_fused (entry moe_router), the fused decode router:
//   moefuse_router_wide   ROUTER_BF16 SINGLE_ROUTE ROUTER_WIDE_T1 RAWW             (256 threads, width one)
//   moefuse_router_slots  ROUTER_BF16 SINGLE_ROUTE ROUTER_WIDE_T1 SLOT_ROUTE RAWW  (256 threads, width one, capped residency)
//   moefuse_router_tt{2,4,8}[_packed]  ROUTER_BF16 ROUTER512 RAWW FIXED_TT [ROUTER_PACK_GATE_INPUT]  (512 threads, widths 2..8)
// Bindings: 3 sharedW, 4 aux, 5 router bf16 [257][2048], 6 hidden fp32 [T][2048], 7 scratch (coherent), 9 xpf region, 10 directory.
// Push: {tokens, flags, routeBase, copyRouter, reserved (carrier workgroups), xpfChunks}. Subgroup size 32 (required by the host).
#include "moerouter_common.h"

using namespace mr;

namespace {

struct Args { u32 tokens, flags, routeBase, copyRouter, reserved, xpfChunks; };

constexpr u32 D = 2048, EXPERTS = 256;
constexpr u32 COLD = 1u << 31;          // beside an expert's number at REC_ROUTES + 64: its weights are not resident
constexpr u32 REC_SEL = 0, REC_COEF = 64, REC_COUNT = 136, REC_NDIST = 137, REC_DIST = 140, REC_MASK = 204, REC_ROUTES = 268;
constexpr u32 SCR_LOGITS = 512, SCR_XR = 4096, CARRY_SINK = 511, CARRY_MAGIC = 0x6d2b79f5u, SH_BYTES = 3145728;
constexpr u32 ROUTER_COPY_ROWS = 257, LOGIT_WGS = 33;
constexpr u32 BANK = 256;
constexpr u32 AUX_SC_DOWN = 2 * BANK * 1024, AUX_SC_SG = AUX_SC_DOWN + BANK * 4096, AUX_SC_SU = AUX_SC_SG + 1024,
              AUX_SC_SD = AUX_SC_SU + 1024, AUX_SIGN_R = AUX_SC_SD + 4096, AUX_SIGN_RU = AUX_SIGN_R + 2048,
              AUX_SIGN_SG = AUX_SIGN_RU + 2048, AUX_SIGN_SU = AUX_SIGN_SG + 2048;
constexpr float H512 = 0.04419417382415922f;

using Group = sycl::group<3>;
using LdsU = sycl::local_accessor<u32, 1>;
using LdsF = sycl::local_accessor<float, 1>;

struct Bufs {
    const std::byte* sharedW;
    const std::byte* aux;
    const sycl::uint2* router4;
    const sycl::float4* hidden4;
    u32* scratch;
    const std::byte* xpf;
    u32* directory;
};

inline u32 load_u32(const std::byte* base, u32 byte) { return *reinterpret_cast<const u32*>(base + byte); }
inline sycl::uint4 load_u4(const std::byte* base, std::uint64_t byte) { return *reinterpret_cast<const sycl::uint4*>(base + byte); }

inline u32 coherent_load(u32* p) {
    return sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).load();
}

inline float quad_x(const sg_t& sg, float v) { return lane_xor(sg, v, 1u); }
inline float quad_y(const sg_t& sg, float v) { return lane_xor(sg, v, 2u); }

inline void apply_signs(float* x, u32 packed) {
    if ((packed & 255u) == 255u) x[0] = -x[0];
    if (((packed >> 8) & 255u) == 255u) x[1] = -x[1];
    if (((packed >> 16) & 255u) == 255u) x[2] = -x[2];
    if ((packed >> 24) == 255u) x[3] = -x[3];
}

inline void butterfly_inner_first(float (&v)[16]) {
#pragma unroll
    for (u32 n = 0; n < 4; ++n) {
        const float a0 = v[4 * n], a1 = v[4 * n + 1], a2 = v[4 * n + 2], a3 = v[4 * n + 3];
        const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        v[4 * n] = b0 + b2; v[4 * n + 2] = b0 - b2; v[4 * n + 1] = b1 + b3; v[4 * n + 3] = b1 - b3;
    }
}
inline void butterfly_outer_last(float (&v)[16]) {
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        const float a = v[j], b = v[4 + j], c = v[8 + j], dd = v[12 + j];
        v[j] = a + b; v[4 + j] = a - b; v[8 + j] = c + dd; v[12 + j] = c - dd;
    }
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        const float a = v[j], b = v[4 + j], c = v[8 + j], dd = v[12 + j];
        v[j] = a + c; v[8 + j] = a - c; v[4 + j] = b + dd; v[12 + j] = b - dd;
    }
}

// fwht512 of the original: every cross-lane level is a lane shuffle.
inline void fwht512(const sg_t& sg, float (&v)[16], u32 lane) {
    butterfly_inner_first(v);
#pragma unroll
    for (u32 s = 0; s < 5; ++s) {
        const u32 m = 1u << s;
        const float sgn = (lane & m) != 0 ? -1.0f : 1.0f;
#pragma unroll
        for (u32 k = 0; k < 16; ++k) {
            const float o = s == 0 ? quad_x(sg, v[k]) : s == 1 ? quad_y(sg, v[k]) : lane_xor(sg, v[k], m);
            v[k] = sycl::fma(v[k], sgn, o);
        }
    }
    butterfly_outer_last(v);
}

inline u32 sign_base(u32 kind) {
    return kind == 0 ? AUX_SIGN_R : kind == 1 ? AUX_SIGN_SG : kind == 2 ? AUX_SIGN_SU : AUX_SIGN_RU;
}

inline void load_rotation_input(const Bufs& b, u32 tk, u32 kind, u32 block, u32 lane, float (&v)[16]) {
    const u32 base = sign_base(kind);
#pragma unroll
    for (u32 n = 0; n < 4; ++n) {
        const u32 col = 512 * block + 128 * n + 4 * lane;
        const sycl::float4 x4 = b.hidden4[(tk * D + col) / 4];
        float x[4] = {x4.x(), x4.y(), x4.z(), x4.w()};
        apply_signs(x, load_u32(b.aux, base + col));
        v[4 * n] = x[0]; v[4 * n + 1] = x[1]; v[4 * n + 2] = x[2]; v[4 * n + 3] = x[3];
    }
}

// The input of a BF16 shared expert (moefuse_common.h, PLAIN_SIGN) is not rotated: write it rounded.
constexpr u32 PLAIN_SIGN = 0x02020202u;
inline bool unrotated_task(const Bufs& b, u32 tk, u32 kind, u32 block, u32 lane) {
    if (kind == 0 || load_u32(b.aux, sign_base(kind)) != PLAIN_SIGN) return false;
#pragma unroll
    for (u32 n = 0; n < 4; ++n) {
        const u32 at = tk * D + 512 * block + 128 * n + 4 * lane;
        const sycl::float4 x = b.hidden4[at / 4];
        reinterpret_cast<sycl::float4*>(b.scratch)[(SCR_XR + kind * 16384 + at) / 4] =
            sycl::float4(round_bf16(x.x()), round_bf16(x.y()), round_bf16(x.z()), round_bf16(x.w()));
    }
    return true;
}

// width-one rotation task (one wave)
inline void rotation_task(const sg_t& sg, const Bufs& b, u32 tk, u32 kind, u32 block, u32 lane) {
    float v[16];
    load_rotation_input(b, tk, kind, block, lane, v);
    fwht512(sg, v, lane);
    sycl::float4* scratch4 = reinterpret_cast<sycl::float4*>(b.scratch);
#pragma unroll
    for (u32 n = 0; n < 4; ++n) {
        const u32 col = 512 * block + 128 * n + 4 * lane;
        scratch4[(SCR_XR + kind * 16384 + tk * D + col) / 4] =
            sycl::float4(round_bf16(v[4 * n] * H512), round_bf16(v[4 * n + 1] * H512), round_bf16(v[4 * n + 2] * H512),
                         round_bf16(v[4 * n + 3] * H512));
    }
}

template<u32 NT, u32 CarLoads>
inline void carrier_wg(const Bufs& b, const Args& args, u32 c0, u32 tid) {
    constexpr u32 CB = NT * 16;
    const u32 carriers = args.reserved;
    u32 acc = 0;
    const u32 xpfBytes = args.xpfChunks * 2048;
    const u32 nX = (xpfBytes + CB - 1) / CB;
    for (u32 c = c0; c < nX; c += carriers * CarLoads) {
        sycl::uint4 v[CarLoads];
#pragma unroll
        for (u32 k = 0; k < CarLoads; ++k) {
            const u32 cc = sycl::min(c + k * carriers, nX - 1);
            v[k] = load_u4(b.xpf, sycl::min(cc * CB + tid * 16, xpfBytes - 16));
        }
#pragma unroll
        for (u32 k = 0; k < CarLoads; ++k) acc ^= v[k].x() ^ v[k].y() ^ v[k].z() ^ v[k].w();
    }
    for (u32 c = c0; c < SH_BYTES / CB; c += carriers * CarLoads) {
        sycl::uint4 v[CarLoads];
#pragma unroll
        for (u32 k = 0; k < CarLoads; ++k) {
            const u32 cc = sycl::min(c + k * carriers, SH_BYTES / CB - 1);
            v[k] = load_u4(b.sharedW, std::uint64_t(cc) * CB + tid * 16);
        }
#pragma unroll
        for (u32 k = 0; k < CarLoads; ++k) acc ^= v[k].x() ^ v[k].y() ^ v[k].z() ^ v[k].w();
    }
    if (acc == CARRY_MAGIC) b.scratch[args.routeBase + CARRY_SINK] = acc;
}

inline sycl::float4 unpack_bf16x4(sycl::uint2 p) {
    return sycl::float4(asf(p.x() << 16), asf(p.x() & 0xffff0000u), asf(p.y() << 16), asf(p.y() & 0xffff0000u));
}

inline void stage_x(u32* xstage, u32 i, sycl::float4 v) {
    xstage[2 * i] = (asu(round_bf16(v.x())) >> 16) | (asu(round_bf16(v.y())) & 0xffff0000u);
    xstage[2 * i + 1] = (asu(round_bf16(v.z())) >> 16) | (asu(round_bf16(v.w())) & 0xffff0000u);
}

// One token's 8 keys / the top-8 extraction of selectBody (wave-wide, converged).
struct Top8 { u32 id[8]; float score[8]; };
template<u32 NK>
inline Top8 top8(const sg_t& sg, u32 (&key)[NK]) {
    Top8 r;
#pragma unroll
    for (u32 q = 0; q < 8; ++q) {
        u32 m = key[0];
#pragma unroll
        for (u32 c = 1; c < NK; ++c) m = sycl::max(m, key[c]);
        m = sycl::reduce_over_group(sg, m, sycl::maximum<u32>());
        const u32 id = 255u - (m & 255u);
#pragma unroll
        for (u32 c = 0; c < NK; ++c) if (key[c] == m) key[c] = 0;
        r.id[q] = id;
        const u32 o16 = m >> 8;
        const u32 u16 = (o16 & 0x8000u) != 0 ? (o16 ^ 0x8000u) : (~o16 & 0xffffu);
        r.score[q] = asf(u16 << 16);
    }
    return r;
}

inline u32 logit_key(u32 bits, u32 expert) {
    u32 u = bits;
    if (u == 0x80000000u) u = 0;
    const u32 ord = (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
    return ((ord >> 16) << 8) | (255u - expert);
}

// ======================================================================================================================
// width one (256 threads): moefuse_router_wide / moefuse_router_slots
// ======================================================================================================================
template<int K, int M>
inline void halve(const sg_t& sg, float (&v)[32], u32 lane) {
    const bool hi = (lane & (1u << K)) != 0;
#pragma unroll
    for (u32 j = 0; j < M / 2; ++j) {
        const float a = v[j], bb = v[j + M / 2];
        const float send = hi ? a : bb;
        const float keep = hi ? bb : a;
        v[j] = keep + lane_xor(sg, send, 1u << K);
    }
}
// The adds of a shuffle-add chain are pinned with a runtime zero: IGC otherwise pattern-matches the chain into its own
// reduction and adds the lanes in another order (README: "IGC reorders shuffle-add chains").
inline float pinned(float x, u32 zero) { return sycl::bit_cast<float>(sycl::bit_cast<u32>(x) | zero); }
template<int K>
inline void fold(const sg_t& sg, float (&v)[32], u32 lane, u32 zero) { v[0] = pinned(v[0] + lane_xor(sg, v[0], 1u << K), zero); }

// logitsRow<1> (TT = 1) of the width-one router
inline void logits_row_t1(const sg_t& sg, const sycl::uint2 (&w)[16], const u32* xstage, u32* scratch, u32 lane, u32 e, bool active,
                          u32 zero) {
    sycl::float4 s(0.0f);
#pragma unroll
    for (u32 k = 0; k < 16; ++k) {
        const sycl::uint2 p(xstage[64 * k + 2 * lane], xstage[64 * k + 2 * lane + 1]);
        const sycl::float4 x = unpack_bf16x4(p);
        const sycl::float4 wk = unpack_bf16x4(w[k]);
        s = sycl::fma(x, wk, s);
    }
    float v[32];
    v[0] = s.x(); v[1] = s.y(); v[2] = s.z(); v[3] = s.w();
#pragma unroll
    for (u32 j = 4; j < 32; ++j) v[j] = 0;
    halve<4, 4>(sg, v, lane); halve<3, 2>(sg, v, lane); fold<2>(sg, v, lane, zero); fold<1>(sg, v, lane, zero); fold<0>(sg, v, lane, zero);
    constexpr u32 sb = 3;
    const float u = pinned(v[0] + lane_xor(sg, v[0], 2u << sb), zero);
    const float wsum = pinned(u + lane_xor(sg, u, 1u << sb), zero);
    if (((lane >> sb) & 3) == 0 && (lane & ((1u << sb) - 1)) == 0 && 0 < 1 && active)
        scratch[SCR_LOGITS + e] = asu(round_bf16(wsum));
}

template<bool SlotRoute>
void router_t1(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Args>();
    const Bufs b{d.binding<const std::byte>(3), d.binding<const std::byte>(4), d.binding<const sycl::uint2>(5),
                 d.binding<const sycl::float4>(6), d.binding<u32>(7), d.binding<const std::byte>(9), d.binding<u32>(10)};
    queue.submit([&](sycl::handler& h) {
        LdsU xstage_l(8 * 1024, h), isLast_l(1, h), selLds_l(64, h), maskLds_l(256, h), nibLds_l(256, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) MR_SG(32) {
            const auto sg = it.get_sub_group();
            const u32 gx = u32(it.get_group(2)), tid = u32(it.get_local_linear_id());
            const u32 wave = tid / 32, lane = u32(sg.get_local_linear_id());
            const u32 rot = (args.flags & 16u) != 0 ? 3u : 1u;
            const u32 rec = args.routeBase;
            if (args.reserved != 0 && gx >= LOGIT_WGS + rot) {
                carrier_wg<256, 4>(b, args, gx - (LOGIT_WGS + rot), tid);
                return;
            }
            if (gx >= LOGIT_WGS) {
                if ((args.flags & 16u) != 0) {
                    if (wave < 4 && !unrotated_task(b, 0, gx - LOGIT_WGS, wave, lane)) rotation_task(sg, b, 0, gx - LOGIT_WGS, wave, lane);
                } else {
                    for (u32 task = wave; task < 3 * 4; task += 256 / 32)
                        if (!unrotated_task(b, gx - LOGIT_WGS, task >> 2, task & 3, lane)) rotation_task(sg, b, gx - LOGIT_WGS, task >> 2, task & 3, lane);
                }
                return;
            }
            // ---- logit workgroup (logitWG<1, 256>) ----
            u32* xstage = &xstage_l[0];
            {
                const u32 e = gx * 8 + wave;
                const bool active = e < EXPERTS + 1;
                sycl::float4 hv[2];
#pragma unroll
                for (u32 u = 0; u < 2; ++u) hv[u] = b.hidden4[sycl::min(256 * u + tid, 1u * 512 - 1)];
                sycl::uint2 w[16];
                const u32 wbase = (args.copyRouter * ROUTER_COPY_ROWS + sycl::min(e, EXPERTS)) * (D / 4) + lane;
#pragma unroll
                for (u32 k = 0; k < 16; ++k) w[k] = b.router4[wbase + 32 * k];
#pragma unroll
                for (u32 u = 0; u < 2; ++u) stage_x(xstage, 256 * u + tid, hv[u]);
                sycl::group_barrier(it.get_group());
                logits_row_t1(sg, w, xstage, b.scratch, lane, e, active, args.tokens >> 16);   // zero (tokens <= 8)
            }
            // ---- last workgroup finishes ----
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                sycl::atomic_ref<u32, sycl::memory_order::acq_rel, sycl::memory_scope::device> count(b.scratch[rec + REC_COUNT]);
                const u32 old = count.fetch_add(1u);
                isLast_l[0] = old == LOGIT_WGS - 1 ? 1u : 0u;
            }
            sycl::group_barrier(it.get_group());
            if (isLast_l[0] == 0) return;
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
            // ---- selectBody, SINGLE_ROUTE ----
            if (wave != 0) return;
            u32 key[8];
            // D80: plain loads behind the acquire fence (the device-scope atomic loads cost 0.5 us here; hash-identical in routerbench)
            const float sl = asf(b.scratch[SCR_LOGITS + 256]);
#pragma unroll
            for (u32 c = 0; c < 8; ++c) key[c] = logit_key(b.scratch[SCR_LOGITS + 8 * lane + c], 8 * lane + c);
            const Top8 top = top8(sg, key);
            float num[8];
            float total = 0;
#pragma unroll
            for (u32 r = 0; r < 8; ++r) { num[r] = vexp(top.score[r] - top.score[0]); total += num[r]; }
            u32 myId = 0, myRank = 0;
            float myNum = 0;
#pragma unroll
            for (u32 r = 0; r < 8; ++r) if (lane == r) { myId = top.id[r]; myNum = num[r]; }
#pragma unroll
            for (u32 q = 0; q < 8; ++q) myRank += top.id[q] < myId ? 1u : 0u;
            if constexpr (SlotRoute) {
                u32 physical = 0;
                if (lane < 8) {
                    b.directory[256 + myRank] = myId;
                    b.scratch[rec + REC_ROUTES + 64 + myRank] = myId;
                    physical = b.directory[myId];
                }
                const bool cold = lane < 8 && physical == 0xffffffffu;
                if (cold) b.scratch[rec + REC_ROUTES + 64 + myRank] = myId | COLD;
                u32 cpuRank = 8u;
                if ((args.flags & 32u) != 0u) {
                    const u32 misses = sycl::reduce_over_group(sg, cold ? 1u : 0u, sycl::plus<u32>());
                    if ((b.directory[266] & (1u << misses)) != 0u)
                        cpuRank = sycl::reduce_over_group(sg, cold ? myRank : 8u, sycl::minimum<u32>());
                }
                if (lane == 0) b.directory[265] = cpuRank;
                if (lane < 8) myId = myRank == cpuRank ? 0xffffffffu : (physical == 0xffffffffu ? b.directory[268 + myRank] : physical);
            }
            if (lane < 8) {
                b.scratch[rec + REC_DIST + myRank] = myId;
                b.scratch[rec + REC_MASK + myRank] = 1;
                b.scratch[rec + REC_ROUTES + myRank] = myRank;
                b.scratch[rec + REC_SEL + myRank] = myId;
                b.scratch[rec + REC_COEF + myRank] = asu(vdiv(myNum, total));
            }
            if (lane == 8) b.scratch[rec + REC_COEF + 8] = asu(vdiv(1.0f, 1.0f + vexp(-sl)));
            if (lane == 0) {
                b.scratch[rec + REC_NDIST] = 8;
                b.scratch[rec + REC_COUNT] = 0;
            }
        });
    });
}

// ======================================================================================================================
// widths 2..8 (ROUTER512, 512 threads): moefuse_router_tt{2,4,8}[_packed]
// ======================================================================================================================
template<u32 TT>
inline void logits_row512(const sg_t& sg, const sycl::uint2 (&w)[16], const u32* xstage, float* xchg, float* finLds, u32* scratch,
                          u32 lane, u32 wave, u32 e, bool active, u32 T, u32 tb) {
    sycl::float4 s[TT];
#pragma unroll
    for (u32 t = 0; t < TT; ++t) s[t] = sycl::float4(0.0f);
#pragma unroll
    for (u32 k = 0; k < 16; ++k) {
#pragma unroll
        for (u32 t = 0; t < TT; ++t) {
            const sycl::uint2 p(xstage[(tb + t) * 1024 + 64 * k + 2 * lane], xstage[(tb + t) * 1024 + 64 * k + 2 * lane + 1]);
            s[t] = sycl::fma(unpack_bf16x4(p), unpack_bf16x4(w[k]), s[t]);
        }
    }
    const u32 base = wave * 576;
#pragma unroll
    for (u32 t = 0; t < TT; ++t) {
        xchg[base + (4 * t) * 36 + lane] = s[t].x();
        xchg[base + (4 * t + 1) * 36 + lane] = s[t].y();
        xchg[base + (4 * t + 2) * 36 + lane] = s[t].z();
        xchg[base + (4 * t + 3) * 36 + lane] = s[t].w();
    }
    sycl::group_barrier(sg);
    const u32 row = sycl::min(lane, 4 * TT - 1);
    sycl::float4 q[8];
#pragma unroll
    for (u32 i = 0; i < 8; ++i)
        q[i] = sycl::float4(xchg[base + row * 36 + 4 * i], xchg[base + row * 36 + 4 * i + 1], xchg[base + row * 36 + 4 * i + 2],
                            xchg[base + row * 36 + 4 * i + 3]);
    const sycl::float4 a0 = q[0] + q[4], a1 = q[1] + q[5], a2 = q[2] + q[6], a3 = q[3] + q[7];
    const sycl::float4 b0 = a0 + a2, b1 = a1 + a3;
    const sycl::float4 c = b0 + b1;
    const float r = (c.x() + c.z()) + (c.y() + c.w());
    if (lane < 4 * TT) finLds[wave * 16 + lane] = r;
    sycl::group_barrier(sg);
    if (lane < TT) {
        const float fx = finLds[wave * 16 + 4 * lane], fy = finLds[wave * 16 + 4 * lane + 1], fz = finLds[wave * 16 + 4 * lane + 2],
                    fw = finLds[wave * 16 + 4 * lane + 3];
        const float wsum = (fx + fz) + (fy + fw);
        const u32 t = tb + lane;
        if (t < T && active) scratch[SCR_LOGITS + t * 257 + e] = asu(round_bf16(wsum));
    }
}

template<bool Pack>
inline void rotation_task512(const sg_t& sg, const Bufs& b, float* xchg, u32 tk, u32 kind, u32 block, u32 lane, u32 wave) {
    float v[16];
    load_rotation_input(b, tk, kind, block, lane, v);
    // fwht512Lds
    butterfly_inner_first(v);
    const u32 base = wave * 512;
#pragma unroll
    for (u32 s = 0; s < 5; ++s) {
        const u32 m = 1u << s;
        const float sgn = (lane & m) != 0 ? -1.0f : 1.0f;
        if (s < 2) {
#pragma unroll
            for (u32 k = 0; k < 16; ++k) {
                const float o = s == 0 ? quad_x(sg, v[k]) : quad_y(sg, v[k]);
                v[k] = sycl::fma(v[k], sgn, o);
            }
        } else {
#pragma unroll
            for (u32 k = 0; k < 16; ++k) xchg[base + 32 * (k & ~3u) + 4 * lane + (k & 3u)] = v[k];
            sycl::group_barrier(sg);
#pragma unroll
            for (u32 k = 0; k < 16; ++k) {
                const float o = xchg[base + 32 * (k & ~3u) + 4 * (lane ^ m) + (k & 3u)];
                v[k] = sycl::fma(v[k], sgn, o);
            }
            sycl::group_barrier(sg);
        }
    }
    butterfly_outer_last(v);
    sycl::float4* scratch4 = reinterpret_cast<sycl::float4*>(b.scratch);
#pragma unroll
    for (u32 n = 0; n < 4; ++n) {
        const u32 col = 512 * block + 128 * n + 4 * lane;
        const sycl::float4 x(round_bf16(v[4 * n] * H512), round_bf16(v[4 * n + 1] * H512), round_bf16(v[4 * n + 2] * H512),
                             round_bf16(v[4 * n + 3] * H512));
        scratch4[(SCR_XR + kind * 16384 + tk * D + col) / 4] = x;
        if constexpr (Pack) {
            if (kind == 0) {
                const u32 packed = SCR_XR + 3 * 16384 + (tk * D + col) / 2;
                b.scratch[packed] = f32tof16(x.x()) | (f32tof16(x.y()) << 16);
                b.scratch[packed + 1] = f32tof16(x.z()) | (f32tof16(x.w()) << 16);
            }
        }
    }
}

template<u32 TT, bool Pack>
void router512(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Args>();
    const Bufs b{d.binding<const std::byte>(3), d.binding<const std::byte>(4), d.binding<const sycl::uint2>(5),
                 d.binding<const sycl::float4>(6), d.binding<u32>(7), d.binding<const std::byte>(9), d.binding<u32>(10)};
    queue.submit([&](sycl::handler& h) {
        LdsU xstage_l(8 * 1024, h), isLast_l(1, h), selLds_l(64, h), maskLds_l(256, h), nibLds_l(256, h);
        LdsF xchg_l(6144, h), fin_l(8 * 16, h);
        h.parallel_for(shifter_sycl::range(d.groups, 512), [=](sycl::nd_item<3> it) MR_SG(32) {
            const auto sg = it.get_sub_group();
            const u32 gx = u32(it.get_group(2)), tid = u32(it.get_local_linear_id());
            const u32 wave = tid / 32, lane = u32(sg.get_local_linear_id());
            const u32 T = args.tokens;
            const u32 rec = args.routeBase;
            float* xchg = &xchg_l[0];
            if (args.reserved != 0 && gx >= LOGIT_WGS + T) {
                if (T <= 2) carrier_wg<512, 4>(b, args, gx - (LOGIT_WGS + T), tid);
                else if (T <= 4) carrier_wg<512, 3>(b, args, gx - (LOGIT_WGS + T), tid);
                else carrier_wg<512, 2>(b, args, gx - (LOGIT_WGS + T), tid);
                return;
            }
            if (gx >= LOGIT_WGS) {
                if (wave < 12 && !unrotated_task(b, gx - LOGIT_WGS, wave >> 2, wave & 3, lane)) rotation_task512<Pack>(sg, b, xchg, gx - LOGIT_WGS, wave >> 2, wave & 3, lane, wave);
                return;
            }
            // ---- logitWG512<TT> ----
            {
                u32* xstage = &xstage_l[0];
                const u32 e = gx * 8 + (wave & 7);
                const bool active = e < EXPERTS + 1;
                sycl::uint2 w[16];
                const u32 wbase = (args.copyRouter * ROUTER_COPY_ROWS + sycl::min(e, EXPERTS)) * (D / 4) + lane;
#pragma unroll
                for (u32 k = 0; k < 16; ++k) w[k] = b.router4[wbase + 32 * k];
                constexpr u32 LOADS = TT;
                constexpr u32 RND = LOADS < 4 ? LOADS : 4;
#pragma nounroll
                for (u32 r = 0; r < LOADS / RND; ++r) {
                    sycl::float4 hv[RND];
#pragma unroll
                    for (u32 u = 0; u < RND; ++u) hv[u] = b.hidden4[sycl::min(512 * (r * RND + u) + tid, T * 512 - 1)];
#pragma unroll
                    for (u32 u = 0; u < RND; ++u) stage_x(xstage, 512 * (r * RND + u) + tid, hv[u]);
                }
                sycl::group_barrier(it.get_group());
                if (wave < 8) {
                    if constexpr (TT == 8) {
#pragma nounroll
                        for (u32 pass = 0; pass < 2; ++pass)
                            logits_row512<4>(sg, w, xstage, xchg, &fin_l[0], b.scratch, lane, wave, e, active, T, 4 * pass);
                    } else {
                        logits_row512<TT>(sg, w, xstage, xchg, &fin_l[0], b.scratch, lane, wave, e, active, T, 0);
                    }
                }
            }
            // ---- last logit workgroup finishes ----
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                sycl::atomic_ref<u32, sycl::memory_order::acq_rel, sycl::memory_scope::device> count(b.scratch[rec + REC_COUNT]);
                const u32 old = count.fetch_add(1u);
                isLast_l[0] = old == LOGIT_WGS - 1 ? 1u : 0u;
            }
            sycl::group_barrier(it.get_group());
            if (isLast_l[0] == 0) return;
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
            // ---- selectBody (multi-token) ----
            u32* selLds = &selLds_l[0];
            u32* maskLds = &maskLds_l[0];
            u32* nibLds = &nibLds_l[0];
            if (tid < 256) { maskLds[tid] = 0; nibLds[tid] = 0; }
            if (tid < 64) selLds[tid] = 0xFFFFu;
            const u32 t = sycl::min(wave, T - 1);
            u32 key[8];
            const float sl = asf(coherent_load(&b.scratch[SCR_LOGITS + t * 257 + 256]));
#pragma unroll
            for (u32 c = 0; c < 8; ++c) key[c] = logit_key(coherent_load(&b.scratch[SCR_LOGITS + t * 257 + 8 * lane + c]), 8 * lane + c);
            sycl::group_barrier(it.get_group());
            if (wave < T) {
                const Top8 top = top8(sg, key);
                float num[8];
                float total = 0;
#pragma unroll
                for (u32 r = 0; r < 8; ++r) { num[r] = vexp(top.score[r] - top.score[0]); total += num[r]; }
                u32 myId = 0, myRank = 0;
                float myNum = 0;
#pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    u32 rank = 0;
#pragma unroll
                    for (u32 q = 0; q < 8; ++q) rank += top.id[q] < top.id[r] ? 1u : 0u;
                    if (lane == r) { myId = top.id[r]; myRank = rank; myNum = num[r]; }
                }
                if (lane < 8) {
                    selLds[t * 8 + myRank] = myId;
                    sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
                        maskLds[myId]).fetch_or(1u << t);
                    sycl::atomic_ref<u32, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
                        nibLds[myId]).fetch_or(myRank << (4 * t));
                    b.scratch[rec + REC_SEL + t * 8 + myRank] = myId;
                    b.scratch[rec + REC_COEF + t * 9 + myRank] = asu(vdiv(myNum, total));
                }
                if (lane == 8) b.scratch[rec + REC_COEF + t * 9 + 8] = asu(vdiv(1.0f, 1.0f + vexp(-sl)));
            }
            sycl::group_barrier(it.get_group());
            if (wave == 0) {
                const u32 n = T * 8;
                const u32 e0 = lane < n ? selLds[lane] : 0xFFFFu;
                const u32 e1 = lane + 32 < n ? selLds[lane + 32] : 0xFFFFu;
                const u32 m0 = e0 < 256 ? maskLds[e0] : 0, m1 = e1 < 256 ? maskLds[e1] : 0;
                const u32 n0 = e0 < 256 ? nibLds[e0] : 0, n1 = e1 < 256 ? nibLds[e1] : 0;
                const bool f0 = lane < n && (m0 & ((1u << (lane >> 3)) - 1u)) == 0;
                const bool f1 = lane + 32 < n && (m1 & ((1u << ((lane + 32) >> 3)) - 1u)) == 0;
                u32 b0 = 0, b1 = 0;
                sycl::ext::oneapi::group_ballot(sg, f0).extract_bits(b0);
                sycl::ext::oneapi::group_ballot(sg, f1).extract_bits(b1);
                const u32 below = (1u << lane) - 1u;
                const u32 pos0 = sycl::popcount(b0 & below);
                const u32 pos1 = sycl::popcount(b0) + sycl::popcount(b1 & below);
                if (f0) { b.scratch[rec + REC_DIST + pos0] = e0; b.scratch[rec + REC_MASK + pos0] = m0; b.scratch[rec + REC_ROUTES + pos0] = n0; }
                if (f1) { b.scratch[rec + REC_DIST + pos1] = e1; b.scratch[rec + REC_MASK + pos1] = m1; b.scratch[rec + REC_ROUTES + pos1] = n1; }
                if (lane == 0) {
                    b.scratch[rec + REC_NDIST] = sycl::popcount(b0) + sycl::popcount(b1);
                    b.scratch[rec + REC_COUNT] = 0;
                }
            }
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moefuse_router_wide) { router_t1<false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_router_slots) { router_t1<true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_router_tt2) { router512<2, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_router_tt4) { router512<4, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_router_tt8) { router512<8, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_router_tt2_packed) { router512<2, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_router_tt4_packed) { router512<4, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_router_tt8_packed) { router512<8, true>(queue, d); }
