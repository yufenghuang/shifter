// moe_down_join of moefuse (routed b4 down + shared b8 down + bf16 join), 256 threads = 8 waves
// of 32 (required subgroup size 32), RC = 16 output rows per workgroup, CPD1 = 1, DECODE_ALU = 1:
//   moefuse_down_join_t1               ROUTER_BF16=0 DECODE_T1=1 CPD1=1 DECODE_ALU=1                 grid (128, 1)
//   moefuse_down_join_t1_cpu           + SLOT_CPU=1 (binding 11 = the CPU expert's contribution)     grid (128, 1)
//   moefuse_down_join_per_token_bf16   DECODE_DOWN_TOKEN=1 CPD1=1 DECODE_ALU=1 MOE_PACK_DOWN_INPUT=1 grid (128, tokens)
#include "moefuse_common.h"
#include "moefuse_access.h"
#include "../native/pass/linked.h"

namespace {

using namespace moefuse;

constexpr u32 RC = 16;

// Tuning of the two variants (graph-timed on the B70, decisions D55):
//   RPI   output rows whose weights are loaded together; the row-group loop is not unrolled (IGC hoists the loads of an unrolled body until
//         it spills; Mesa interleaves them with the decode)
//   GRF   registers per thread. The per-token kernel is bandwidth- and latency-bound: at 128 GRFs an EU hosts 8 threads (4 at 256), which
//         is what Mesa's 128-GRF code gets. It fits only with the shared down weights loaded after the routed rows (16 registers fewer
//         live through the loop). The t1 kernel does better at 256 GRFs.
template<bool PER_TOKEN> struct Tune {
    static constexpr u32 RPI = 2;
    static constexpr u32 GRF = PER_TOKEN ? 128 : 256;
    static constexpr bool SHARED_LATE = PER_TOKEN;
};

// loadRotated: the 16 rotated activations of a pair held by a lane (element 128n + 4*lane + j <-> 4n + j)
template<bool PACKED> inline void load_rotated(const u32* scratch, u32 pair, u32 lane, float (&xd)[16]) {
#pragma unroll
    for (u32 n = 0; n < 4; ++n) {
        if constexpr (PACKED) {
            const u32 at = SCR_ACTR + 2 * (pair * 128 + 32 * n + lane);
            const u32 px = scratch[at], py = scratch[at + 1];
            xd[4 * n] = asf(px << 16); xd[4 * n + 1] = asf(px & 0xffff0000u);
            xd[4 * n + 2] = asf(py << 16); xd[4 * n + 3] = asf(py & 0xffff0000u);
        } else {
            const u32 at = SCR_ACTR + pair * FF + 128 * n + 4 * lane;
#pragma unroll
            for (u32 j = 0; j < 4; ++j) xd[4 * n + j] = asf(scratch[at + j]);
        }
    }
}

inline i32 sbfe(u32 value, u32 offset) { return shifter_sycl::sbfe(i32(value), offset, 4); }   // bitfieldExtract(int, offset, 4)

// downRoutedChunk<1> with PD = CPD1 = 1 and the ALU decode (bitfieldExtract -> bfe, as Mesa compiles it)
template<bool PACKED, u32 RPI>
inline void down_routed(const sycl::sub_group& sg, const u32* down, const u32* aux, const u32* scratch, float* pbuf, u32 e,
                        u32 pair, u32 out_pair, u32 row0, u32 lane) {
    const u32 g = lane & 7, bl = lane >> 3;
    const u32 lb = (e * D + row0) * 288;
    const u32 sraw = ld(aux, AUX_SC_DOWN + (e * D + row0) * 2 + 4 * (lane & 7));
    const u32 nAddr = lb + 18 * bl + 2 * g;
    const u32 sAddr = lb + 18 * bl + 16 + (g >> 2);
    const u32 nAl = nAddr >> 2, sAl = sAddr >> 2;
    const u32 nsh = (nAddr & 3u) * 8, ssh = (sAddr & 3u) * 8 + 2 * (g & 3);
    float xd[16];
    load_rotated<PACKED>(scratch, pair, lane, xd);
#pragma nounroll
    for (u32 rg = 0; rg < 16 / RPI; ++rg) {
        u32 wn[RPI][4], ws[RPI][4];
#pragma unroll
        for (u32 r = 0; r < RPI; ++r)
#pragma unroll
            for (u32 n = 0; n < 4; ++n) {
                wn[r][n] = down[nAl + 72 * (RPI * rg + r) + 18 * n];
                ws[r][n] = down[sAl + 72 * (RPI * rg + r) + 18 * n];
            }
#pragma unroll
        for (u32 r = 0; r < RPI; ++r) {
            f4 acc{0, 0, 0, 0};
#pragma unroll
            for (u32 n = 0; n < 4; ++n) {
                const u32 nw = wn[r][n];
                const float q0 = float(sbfe(nw, nsh)), q1 = float(sbfe(nw, nsh + 4)), q2 = float(sbfe(nw, nsh + 8)),
                            q3 = float(sbfe(nw, nsh + 12));
                const i32 hh = i32(shifter_sycl::ubfe(ws[r][n], ssh + 1, 1));
                const i32 bb = i32(shifter_sycl::ubfe(ws[r][n], ssh, 1));
                const float m = float(2 << hh), a = float(bb << hh);
                const f4 w{sycl::fma(q0, m, a), sycl::fma(q1, m, a), sycl::fma(q2, m, a), sycl::fma(q3, m, a)};
                acc = fma4(f4{xd[4 * n], xd[4 * n + 1], xd[4 * n + 2], xd[4 * n + 3]}, w, acc);
            }
            const u32 rr = RPI * rg + r;
            const u32 sw = sycl::select_from_group(sg, sraw, rr >> 1);
            const float sc = bf16w((sw >> ((rr & 1) * 16)) & 65535u);
            const float total = wave_sum(sg, (acc.x + acc.z) + (acc.y + acc.w));
            if (lane == 0) pbuf[out_pair * RC + rr] = total * sc;
        }
    }
}

// downSharedChunk<1>: rows row0 + r0 .. + 1 of the b8 shared down
template<bool PACKED>
inline void down_shared(const sycl::sub_group& sg, const u32* aux, const u32* scratch, float* pbuf, u32 pair, u32 out_pair,
                        u32 row0, u32 r0, u32 lane, const u32 (&wv)[2][4]) {
    float xd[16];
    load_rotated<PACKED>(scratch, pair, lane, xd);
#pragma unroll
    for (u32 r = 0; r < 2; ++r) {
        f4 acc{0, 0, 0, 0};
#pragma unroll
        for (u32 n = 0; n < 4; ++n) {
            const u32 p = wv[r][n];
            const f4 w{float(i32(p << 24) >> 24), float(i32(p << 16) >> 24), float(i32(p << 8) >> 24), float(i32(p) >> 24)};
            acc = fma4(f4{xd[4 * n], xd[4 * n + 1], xd[4 * n + 2], xd[4 * n + 3]}, w, acc);
        }
        const float sc = scale_at(aux, AUX_SC_SD, row0 + r0 + r);
        const float total = wave_sum(sg, (acc.x + acc.z) + (acc.y + acc.w));
        if (lane == 0) pbuf[out_pair * RC + r0 + r] = total * sc;
    }
}

// PER_TOKEN: DECODE_DOWN_TOKEN (DownTokens = 1, token = group y); else DECODE_T1 (DownTokens = 8, one token)
template<bool PER_TOKEN, bool PACKED, bool SLOT_CPU, bool STAMPED = false>
void down_join(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 DOWN_TOKENS = PER_TOKEN ? 1 : 8;
    const auto args = d.constants<Args>();
    const u32* down = d.binding<const u32>(2);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    float* out_rows = d.binding<float>(8);
    const float* cpu = d.binding<const float>(11);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> pbuf_acc(DOWN_TOKENS * 9 * RC, h);
        // 256 GRFs per thread: the b4 down loop keeps two blocks of weights in flight (128 words per lane), far above the 64 a
        // SIMD32 thread holds in the default 128-GRF mode (the spills made this kernel 3x slower than the original)
        h.parallel_for(shifter_sycl::range(d.groups, 256), sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<Tune<PER_TOKEN>::GRF>},
                       shifter_sycl::chain::timed<STAMPED>(d.link, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 tid = id.index, wave = tid / 32, lane = tid & 31;
            const u32 rec = args.routeBase;
            const u32 token = id.gy;
            const u32 row0 = id.gx * RC;
            float* pbuf = &pbuf_acc[0];
            u32 nd = 0, eN = 0, rN = 0;
            if constexpr (!PER_TOKEN) {
                nd = scratch[rec + REC_NDIST];
                eN = scratch[rec + REC_DIST + wave];
                rN = scratch[rec + REC_ROUTES + wave];
            }
            u32 wv[2][4];
            auto load_shared = [&] {
#pragma unroll
                for (u32 r = 0; r < 2; ++r)
#pragma unroll
                    for (u32 n = 0; n < 4; ++n) wv[r][n] = ld(shared_w, SH_DOWN + (row0 + 2 * wave + r) * 512 + 128 * n + 4 * lane);
            };
            if constexpr (!Tune<PER_TOKEN>::SHARED_LATE) load_shared();
            if constexpr (PER_TOKEN) {
                const u32 expert = scratch[rec + REC_SEL + token * 8 + wave];
                down_routed<PACKED, Tune<PER_TOKEN>::RPI>(sg, down, aux, scratch, pbuf, expert, token * 9 + wave, wave, row0, lane);
                if constexpr (Tune<PER_TOKEN>::SHARED_LATE) load_shared();
                down_shared<PACKED>(sg, aux, scratch, pbuf, token * 9 + 8, 8, row0, 2 * wave, lane, wv);
            } else {
                bool cpu_slot = false;
                if constexpr (SLOT_CPU) {
                    if (eN == 0xffffffffu) {
                        cpu_slot = true;
                        if (lane < RC) pbuf[(rN & 15u) * RC + lane] = cpu[row0 + lane];
                    }
                }
                if (!cpu_slot && wave < nd) down_routed<PACKED, Tune<PER_TOKEN>::RPI>(sg, down, aux, scratch, pbuf, eN, rN & 15u, rN & 15u, row0, lane);
                down_shared<PACKED>(sg, aux, scratch, pbuf, 8, 8, row0, 2 * wave, lane, wv);
            }
            sycl::group_barrier(it.get_group());
            if (tid < RC) {
                const u32 t = PER_TOKEN ? token : 0;
                const u32 rr = tid;
                const u32 base = PER_TOKEN ? 0 : t * 9;
                float sum = 0;
#pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    const float routed = round_bf16(pbuf[(base + r) * RC + rr]);
                    const float term = round_bf16(routed * round_bf16(asf(scratch[rec + REC_COEF + t * 9 + r])));
                    sum = round_bf16(sum + term);
                }
                const float sh = round_bf16(round_bf16(pbuf[(base + 8) * RC + rr]) * round_bf16(asf(scratch[rec + REC_COEF + t * 9 + 8])));
                out_rows[t * D + row0 + rr] = round_bf16(sum + sh);
            }
        }));
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moefuse_down_join_t1) { down_join<false, false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_down_join_t1_cpu) { down_join<false, false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_down_join_per_token_bf16) { d.link && d.link->stamps ? down_join<true, true, false, true>(queue, d) : down_join<true, true, false>(queue, d); }
static const shifter_sycl::RegisterAccess down_join_per_token_access{
    "moefuse_down_join_per_token_bf16", [](const shifter_sycl::Dispatch& d, shifter_sycl::KernelAccess& out) {
        return moefuse::access::down_join(d, false, out);              // Tune<true>::GRF: 128 registers, as it says
    }};
