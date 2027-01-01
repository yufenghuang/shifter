// D72: capped slot banks hold the lane layout (moefuse_lanes_body.h), so a cold expert staged into a transient slot is re-encoded on its
// way in: the gather of moerouter_stage.cpp (moe_stage / moe_stage_placed / the mailbox variants) reads each 16-row block of the
// row-major source (the RAM chunk or the host slab) into local memory, and the block's lane encoding goes straight into the slot. One
// pass, no second dispatch, no extra traffic. Only the code planes (the scale phase keeps the row-major gather).
//   moe_stage[_placed|_gate_mailbox|_gate_placed_mailbox]_lanes<bits>x2048   phase 0: gate + up codes of the cold routes
//   moe_stage[_placed]_lanes<bits>x512                                       phase 2: down codes
// Same bindings and constants as moe_stage: 0-2 sources (8-10 second chunk, 11 place table with PLACED), 3/4/5 staged gate/up/down,
// 7 route record; SLOT_MAILBOX: 5 activation, 6 mailbox. An SIQ300 or SIQ350 bank's book is at the binding of a
// source the phase does not read: 2 for gate + up, 0 for down. Grid: (work-groups along the expert's 16-row blocks, 8 route ranks, 2 gate/up): an expert has 32
// blocks per gate / up plane and 128 of down, and each work-group converts blocks / groups.x of them one after the other. Most routes
// are resident, so most work-groups only read the record and leave: the grid is kept small (8 x 8 x 2 and 32 x 8 on the host side), a
// launch of work-groups that allocate local memory costs about 20 ns each, 40 layers x 2 phases per token.
#include "mailbox_io.h"
#include "moefuse_lanes_body.h"

using namespace moefuse;

namespace {

constexpr u32 COLD = 1u << 31;          // set by the router beside the key of an expert that is not resident
struct Params { u32 base, gateStride, downStride, mode, blockStride, perChunk; };

struct Words {
    const u32* p;
    const u32& operator[](std::size_t i) const { return p[i]; }
};

template<int FMT, int COLUMNS, bool Placed, bool Mailbox>
void stage_lanes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    using G = LaneGeometry<FMT, COLUMNS>;
    constexpr bool Down = COLUMNS == 512;
    constexpr u32 BLK4 = G::BLOCK / 4;                       // uint4 of a 16-row block
    const auto pc = d.constants<Params>();
    const sycl::uint4* srcG = d.binding<const sycl::uint4>(0);
    const sycl::uint4* srcU = d.binding<const sycl::uint4>(1);
    const sycl::uint4* srcD = d.binding<const sycl::uint4>(2);
    const sycl::uint4* srcG1 = d.binding<const sycl::uint4>(8);
    const sycl::uint4* srcU1 = d.binding<const sycl::uint4>(9);
    const sycl::uint4* srcD1 = d.binding<const sycl::uint4>(10);
    const u32* placeTable = d.binding<const u32>(11);
    u32* dstG = d.binding<u32>(3);
    u32* dstU = d.binding<u32>(4);
    u32* dstD = d.binding<u32>(5);
    const u32* book = d.binding<const u32>(Down ? 0 : 2);
    const u32* activation = d.binding<const u32>(5);
    u32* box = d.binding<u32>(6);
    const u32* record = d.binding<const u32>(7);
    constexpr u32 BLOCKS = Down ? 128u : 32u;              // 16-row blocks of an expert's plane
    const u32 per_group = BLOCKS / d.groups.x;              // blocks one work-group converts, one after the other
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> staged(BLK4, h);
        h.parallel_for(shifter_sycl::range(d.groups, G::THREADS), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const u32 ty = id.gy;
            const u32 which = Down ? 0u : id.gz;                       // gate / up
            const u32 slot = record[140 + ty];
            if constexpr (Mailbox) {
                if (slot == 0xffffffffu) {
                    // A CPU-served route: its first group publishes the activation, the key and then the request (as moe_stage does).
                    if (id.gx == 0 && id.gz == 0) {
                        const u32 key = record[332 + ty] & ~COLD;
                        for (u32 i = id.index; i < 2048; i += G::THREADS) shifter_mailbox::store(box, 2048 + i, activation[i]);
                        if (id.index == 0) shifter_mailbox::store(box, 4097, key);
                        sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
                        sycl::group_barrier(it.get_group());
                        if (id.index == 0) shifter_mailbox::store(box, 4096, pc.mode);
                    }
                    return;
                }
            } else {
                if (slot == 0xffffffffu) return;
            }
            if (!(record[332 + ty] & COLD)) return;                                // a resident slot: nothing to stage
            const u32 key = record[332 + ty] & ~COLD;
            u32 place_block = 0;
            bool second = false;
            if constexpr (Placed) {
                const u32 place = placeTable[key];
                if (place == 0xffffffffu) return;
                second = place >= pc.perChunk;
                place_block = (second ? place - pc.perChunk : place) * pc.blockStride;
            }
            const sycl::uint4* plane;
            if constexpr (Placed) plane = Down ? (second ? srcD1 : srcD) : which ? (second ? srcU1 : srcU) : (second ? srcG1 : srcG);
            else plane = Down ? srcD : which ? srcU : srcG;
            u32* bank = Down ? dstD : which ? dstU : dstG;
            for (u32 b = 0; b < per_group; ++b) {
                const u32 block = id.gx * per_group + b;
                const sycl::uint4* source = Placed ? plane + place_block + std::size_t(block) * BLK4
                                                   : plane + std::size_t(key) * (Down ? pc.downStride : pc.gateStride) + std::size_t(block) * BLK4;
                u32* dst = bank + (std::size_t(slot) * (Down ? pc.downStride : pc.gateStride) + std::size_t(block) * BLK4) * 4;
                // All loads of the work-item first (the source is PCIe-resident RAM: the latency is hidden by requests in flight), then the stores
                constexpr u32 PER = (BLK4 + G::THREADS - 1) / G::THREADS;
                sycl::uint4 loaded[PER];
#pragma unroll
                for (u32 k = 0; k < PER; ++k)
                    if (id.index + k * G::THREADS < BLK4) loaded[k] = source[id.index + k * G::THREADS];
#pragma unroll
                for (u32 k = 0; k < PER; ++k)
                    if (id.index + k * G::THREADS < BLK4) staged[id.index + k * G::THREADS] = loaded[k];
                sycl::group_barrier(it.get_group());
                lane_encode<FMT, COLUMNS>(id.index, Words{reinterpret_cast<const u32*>(&staged[0])}, book, dst);
                sycl::group_barrier(it.get_group());             // the next block overwrites the staging
            }
        });
    });
}

}  // namespace

#define STAGE_FORMAT(FMT)                                                                                                       \
    SHIFTER_SYCL_KERNEL(moe_stage_lanes##FMT##x2048) { stage_lanes<FMT, 2048, false, false>(queue, d); }                         \
    SHIFTER_SYCL_KERNEL(moe_stage_placed_lanes##FMT##x2048) { stage_lanes<FMT, 2048, true, false>(queue, d); }                   \
    SHIFTER_SYCL_KERNEL(moe_stage_gate_mailbox_lanes##FMT##x2048) { stage_lanes<FMT, 2048, false, true>(queue, d); }             \
    SHIFTER_SYCL_KERNEL(moe_stage_gate_placed_mailbox_lanes##FMT##x2048) { stage_lanes<FMT, 2048, true, true>(queue, d); }       \
    SHIFTER_SYCL_KERNEL(moe_stage_lanes##FMT##x512) { stage_lanes<FMT, 512, false, false>(queue, d); }                           \
    SHIFTER_SYCL_KERNEL(moe_stage_placed_lanes##FMT##x512) { stage_lanes<FMT, 512, true, false>(queue, d); }
STAGE_FORMAT(4)
STAGE_FORMAT(5)
STAGE_FORMAT(6)
STAGE_FORMAT(8)
STAGE_FORMAT(12)
STAGE_FORMAT(14)
STAGE_FORMAT(17)
