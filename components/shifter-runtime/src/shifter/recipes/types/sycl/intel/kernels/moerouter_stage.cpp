// moe_stage (entry moe_stage) with expert_place and moe_mailbox:
//   moe_stage, moe_stage_placed (PLACED), moe_stage_gate_mailbox (SLOT_MAILBOX), moe_stage_gate_placed_mailbox (SLOT_MAILBOX PLACED).
// Push Params {base, gateStride, downStride, mode, blockStride, perChunk}; grid (32 or 2, 8): tid.y = route rank, 128 threads.
// Bindings: 0-2 sources (8-10 second chunk, 11 place table with PLACED), 3/4/5 staged gate/up/down, 6 packed scales, 7 route record;
// SLOT_MAILBOX: 5 activation, 6 mailbox (coherent host memory: words 2048.. activation, 4096 request, 4097 key).
#include "moerouter_common.h"
#include "mailbox_io.h"

using namespace mr;

namespace {

constexpr u32 COLD = 1u << 31;          // set by the router beside the key of an expert that is not resident
struct Params { u32 base, gateStride, downStride, mode, blockStride, perChunk; };

template<bool Placed, bool Mailbox>
void stage_impl(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto pc = d.constants<Params>();
    const sycl::uint4* srcG = d.binding<const sycl::uint4>(0);
    const sycl::uint4* srcU = d.binding<const sycl::uint4>(1);
    const sycl::uint4* srcD = d.binding<const sycl::uint4>(2);
    const sycl::uint4* srcG1 = d.binding<const sycl::uint4>(8);
    const sycl::uint4* srcU1 = d.binding<const sycl::uint4>(9);
    const sycl::uint4* srcD1 = d.binding<const sycl::uint4>(10);
    const u32* placeTable = d.binding<const u32>(11);
    sycl::uint4* dstG = d.binding<sycl::uint4>(3);
    sycl::uint4* dstU = d.binding<sycl::uint4>(4);
    sycl::uint4* dstD = d.binding<sycl::uint4>(5);
    sycl::uint4* packedScales = d.binding<sycl::uint4>(6);
    const u32* activation = d.binding<const u32>(5);
    u32* box = d.binding<u32>(6);
    const u32* record = d.binding<const u32>(7);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) {
        const u32 tx = u32(it.get_global_id(2)), ty = u32(it.get_global_id(1));
        struct Source { bool skip, second; u32 block; };
        const auto place_source = [&](u32 key, bool cold) {
            Source s{false, false, 0};
            if constexpr (Placed) {
                if (cold) {
                    const u32 place = placeTable[key];
                    s.skip = place == 0xffffffffu;
                    s.second = place >= pc.perChunk;
                    s.block = (s.second ? place - pc.perChunk : place) * pc.blockStride;
                }
            }
            return s;
        };
        const auto gather = [&](const sycl::uint4* first, const sycl::uint4* second, const Source& s, u32 key, u32 stride, u32 i) {
            if constexpr (Placed) return s.second ? second[s.block + i] : first[s.block + i];
            else return first[key * stride + i];
        };
        const u32 slot = record[140 + ty];
        if constexpr (Mailbox) {
            const u32 key = record[332 + ty] & ~COLD;
            if (slot == 0xffffffffu) {
                if (tx < 128) {
                    for (u32 i = tx; i < 2048; i += 128) shifter_mailbox::store(box, 2048 + i, activation[i]);
                    if (tx == 0) shifter_mailbox::store(box, 4097, key);
                    // System scope: the CPU worker polls this host memory while the GPU still runs (a device-scope store can stay in
                    // the GPU's L3 until the command list ends, and the next kernel spins waiting for the reply).
                    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
                    sycl::group_barrier(it.get_group());
                    if (tx == 0) {
                        shifter_mailbox::store(box, 4096, pc.mode);
                    }
                }
                return;
            }
            if (!(record[332 + ty] & COLD)) return;
            const Source src = place_source(key, true);
            if (src.skip) return;
            for (u32 i = tx; i < pc.gateStride; i += 4096) {
                const u32 at = slot * pc.gateStride + i;
                dstG[at] = gather(srcG, srcG1, src, key, pc.gateStride, i);
                dstU[at] = gather(srcU, srcU1, src, key, pc.gateStride, i);
            }
        } else {
            if (slot == 0xffffffffu) return;
            const bool cold = record[332 + ty] & COLD;
            if (!cold && pc.mode != 1) return;
            const u32 key = record[332 + ty] & ~COLD;
            const Source src = place_source(key, cold);
            if (src.skip) return;
            const u32 g = pc.gateStride, dn = pc.downStride;
            for (u32 i = tx; i < sycl::max(g, dn); i += 4096) {
                if (pc.mode != 2 && i < g) {
                    const u32 at = slot * g + i;
                    if (cold) {
                        dstG[at] = gather(srcG, srcG1, src, key, g, i);
                        dstU[at] = gather(srcU, srcU1, src, key, g, i);
                    }
                    if (pc.mode != 0) {
                        packedScales[at] = dstG[at];
                        packedScales[256 * g + at] = dstU[at];
                    }
                }
                if (pc.mode != 0 && i < dn) {
                    const u32 at = slot * dn + i;
                    if (cold) dstD[at] = gather(srcD, srcD1, src, key, dn, i);
                    if (pc.mode == 1) packedScales[512 * g + at] = dstD[at];
                }
            }
        }
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moe_stage) { stage_impl<false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_stage_placed) { stage_impl<true, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_stage_gate_mailbox) { stage_impl<false, true>(queue, d); }
SHIFTER_SYCL_KERNEL(moe_stage_gate_placed_mailbox) { stage_impl<true, true>(queue, d); }
