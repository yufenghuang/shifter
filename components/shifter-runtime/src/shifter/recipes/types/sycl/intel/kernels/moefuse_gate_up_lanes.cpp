// The scalar routed gate/up/swiglu kernels of moefuse_gate_up.cpp reading the LANE layout of the expert banks (D67):
//   moefuse_gate_up_b14_t1_direct_lanes = moefuse_gate_up_b14_t1_direct
//   moefuse_gate_up_b17_t1_direct_lanes = moefuse_gate_up_b17_t1_direct
//   moefuse_gate_up_b17_routes_lanes    = moefuse_gate_up_b17_routes
//   moefuse_gate_up_b<bits>_t1_lanes    = the same for the other formats of moefuse_lane_formats.h, any shared expert format
// Same bindings, constants and outputs; the host dispatches the same (128, rows) grid, the kernel launches half of it
// (x = 64) because a work-group is 16 rows of a block (routed experts: x < 32) or 8 rows of the shared expert (x < 64).
//
// The original's lane is a field group (32 lanes x 4 columns of a 128-column iteration, one row pair per wave); here a lane is
// a ROW of the 16-row block of the lane layout, so a dword load of a sub-group is one 64-byte line, and a sub-group handles
// four of the 32 fields (a quarter k = 2 * step + half of the iteration). Every (field, component) chain is the original's: a
// fused multiply-add chain over the 16 iterations; the field's partial is (x + z) + (y + w); the 32-lane butterfly sum is the
// balanced tree over the fields 0..31, which is evaluated here as h_k = (p0 + p1) + (p2 + p3) per quarter, T_s = h_2s + h_2s+1
// per step and (T_0 + T_1) + (T_2 + T_3) in the work-group's last stage. The weights are the original's float values (the magnitude
// of the book entry with the sign applied; the lane repack clears the sign of a zero magnitude, so the value is +0 as in the original).
// The shared expert (int8 rows of its own buffer) keeps the original's lane = column layout: a 32-lane wave is two virtual
// lanes (l, l + 16) per work-item of a 16-wide sub-group.
#include "moefuse_lane_formats.h"

namespace {

using namespace moefuse;

// GB: the routed format; SF: the shared expert's (0: Args::sharedBits)
template<int GB, int SF, int U, bool PER_ROUTE>
void gate_up_lanes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    using F = LaneFormat<GB>;
    constexpr u32 DW = F::DW;                               // dwords of a 128-column iteration
    constexpr u32 BOOK_U1 = aux_book_u1<GB>();
    const auto args = d.constants<Args>();
    const u32* gate_bank = d.binding<const u32>(0);
    const u32* up_bank = d.binding<const u32>(1);
    const u32* down_bank = d.binding<const u32>(2);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    shifter_sycl::Groups groups = d.groups;
    if (args.reserved == 0) groups.x = groups.x / 2;         // prefetch carriers (reserved != 0) keep the original's 128 groups
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(2 * 8 * 16, h);
        h.parallel_for(shifter_sycl::range(groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 tid = id.index, sgi = tid >> 4, lane = tid & 15;
            const u32 T = args.tokens, rec = args.routeBase;
            const float* scr = reinterpret_cast<const float*>(scratch);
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
                    if (id.gy == 0) {                       // prefetch carriers: the selected experts' down weights (same bytes in every layout)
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

            if (shared) {
                // shared expert: one row pair per sub-group (8 rows per work-group), the 32-lane wave as two virtual lanes
                const u32 j0 = id.gx * 8 + sgi;
                if (j0 >= FF) return;
                f4 accG[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}}, accU[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                with_shared<SF>(args.sharedBits, [&]<int S>() {
#pragma unroll
                    for (u32 n = 0; n < 16; ++n) {
#pragma unroll
                        for (u32 hh = 0; hh < 2; ++hh) {
                            const u32 l = lane + 16 * hh;
                            const f4 wg = shared_field<S>(shared_w, SH_GATE + j0 * shared_row(S, D), n, l);
                            const f4 wu = shared_field<S>(shared_w, shared_up(S) + j0 * shared_row(S, D), n, l);
                            const f4 xg = load4(scr + SCR_XR + 1 * 16384 + tk * D + 4 * l + 128 * n);
                            const f4 xu = load4(scr + SCR_XR + 2 * 16384 + tk * D + 4 * l + 128 * n);
                            accG[hh] = fma4(xg, wg, accG[hh]);
                            accU[hh] = fma4(xu, wu, accU[hh]);
                        }
                    }
                });
                float pg[2], pu[2];
#pragma unroll
                for (u32 hh = 0; hh < 2; ++hh) {
                    pg[hh] = (accG[hh].x + accG[hh].z) + (accG[hh].y + accG[hh].w);
                    pu[hh] = (accU[hh].x + accU[hh].z) + (accU[hh].y + accU[hh].w);
                }
#pragma unroll
                for (u32 m = 1; m < 16; m <<= 1) {
                    pg[0] = pg[0] + sycl::permute_group_by_xor(sg, pg[0], m);
                    pg[1] = pg[1] + sycl::permute_group_by_xor(sg, pg[1], m);
                    pu[0] = pu[0] + sycl::permute_group_by_xor(sg, pu[0], m);
                    pu[1] = pu[1] + sycl::permute_group_by_xor(sg, pu[1], m);
                }
                const float a = swiglu_of(pg[0] + pg[1], pu[0] + pu[1], scale_at(aux, AUX_SC_SG, j0), scale_at(aux, AUX_SC_SU, j0));
                if (lane == 0) scratch[SCR_ACT + (tk * 9 + rt) * FF + j0] = asu(a);
                return;
            }

            // routed expert: 16 rows (one block of the lane layout) per work-group, a quarter of the fields per sub-group
            if (id.gx >= 32) return;
            const u32 blk = id.gx, k = sgi, step = k >> 1, half = k & 1;
            const std::size_t at = (std::size_t(e) * 32 + blk) * 16 * (DW * 16) + lane;
            u32 o[F::QUARTER];
#pragma unroll
            for (u32 i = 0; i < F::QUARTER; ++i) o[i] = F::at(step, F::quarter(half, i)) * 16;
            const float* xb = scr + SCR_XR + tk * D + 16 * k;
            f4 accG[4], accU[4];
#pragma unroll
            for (u32 j = 0; j < 4; ++j) { accG[j] = {0, 0, 0, 0}; accU[j] = {0, 0, 0, 0}; }
#pragma unroll 1
            for (u32 base = 0; base < 16; base += U) {
                u32 qg[U][F::QUARTER], qu[U][F::QUARTER];
                f4 x[U][4];
#pragma unroll
                for (u32 u = 0; u < U; ++u) {
                    const std::size_t p = at + std::size_t(base + u) * (DW * 16);
#pragma unroll
                    for (u32 i = 0; i < F::QUARTER; ++i) { qg[u][i] = gate_bank[p + o[i]]; qu[u][i] = up_bank[p + o[i]]; }
#pragma unroll
                    for (u32 j = 0; j < 4; ++j) x[u][j] = load4(xb + 128 * (base + u) + 4 * j);
                }
#pragma unroll
                for (u32 u = 0; u < U; ++u) {
#pragma unroll
                    for (u32 j = 0; j < 4; ++j) {
                        accG[j] = fma4(x[u][j], lane_weights<GB>(aux, AUX_BOOK_G, qg[u], step, half, j), accG[j]);
                        accU[j] = fma4(x[u][j], lane_weights<GB>(aux, BOOK_U1, qu[u], step, half, j), accU[j]);
                    }
                }
            }
            float hg, hu;
            {
                float p[4], q[4];
#pragma unroll
                for (u32 j = 0; j < 4; ++j) {
                    p[j] = (accG[j].x + accG[j].z) + (accG[j].y + accG[j].w);
                    q[j] = (accU[j].x + accU[j].z) + (accU[j].y + accU[j].w);
                }
                hg = (p[0] + p[1]) + (p[2] + p[3]);
                hu = (q[0] + q[1]) + (q[2] + q[3]);
            }
            red[k * 16 + lane] = hg;
            red[(8 + k) * 16 + lane] = hu;
            sycl::group_barrier(it.get_group());
            if (k == 0) {
                const float* rg = &red[lane];
                const float* ru = &red[8 * 16 + lane];
                const float vg = (((rg[0] + rg[16]) + (rg[32] + rg[48])) + ((rg[64] + rg[80]) + (rg[96] + rg[112])));
                const float vu = (((ru[0] + ru[16]) + (ru[32] + ru[48])) + ((ru[64] + ru[80]) + (ru[96] + ru[112])));
                const u32 row = blk * 16 + lane;
                const float a = swiglu_of(vg, vu, scale_at(aux, AUX_SC_GATE, e * FF + row), scale_at(aux, AUX_SC_UP, e * FF + row));
                scratch[SCR_ACT + (tk * 9 + rt) * FF + row] = asu(a);
            }
        });
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moefuse_gate_up_b14_t1_direct_lanes) { gate_up_lanes<14, 8, 4, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_t1_direct_lanes) { gate_up_lanes<17, 8, 4, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b17_routes_lanes) { gate_up_lanes<17, 8, 4, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b4_t1_lanes) { gate_up_lanes<4, 0, 4, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b5_t1_lanes) { gate_up_lanes<5, 0, 2, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b6_t1_lanes) { gate_up_lanes<6, 0, 2, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b8_t1_lanes) { gate_up_lanes<8, 0, 4, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_gate_up_b12_t1_lanes) { gate_up_lanes<12, 0, 4, false>(queue, d); }
