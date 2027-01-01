// D67: the expert banks keep ONE copy, in the lane layout of the native prefill GEMM (kernels/sycl/linear/pquant/moe_prefill_esimd.cpp):
// [block of 16 rows][iteration of 128 columns][dword][row in block]. These kernels convert a row-major bank (the checkpoint's
// bit-packed rows, the layout the original pipelines read) into it IN PLACE, one 16-row block per work-group: the block's bytes are
// staged in local memory, then each work-item re-encodes one (row, iteration) and writes its dwords back, so a block never needs
// more than its own bytes and the conversion needs no second buffer. The encoding is the bridge's repack (repack_words): the
// SIQ350 / SIQ425 / SQ4 fields are split into the index bytes, the sign bits (zero magnitudes carry none) and the high index bits.
//   moefuse_{bank,copy,read}_lanes<bits>x<columns>, for the formats and widths of expert_lanes.h
// (binding 1 of the bank kernels: the book of an SIQ300 or SIQ350 bank, whose signs of zero magnitudes are cleared)
// Dispatch: tokens (constant) = number of blocks, routeBase = the first block (D72: a run of slots of a capped bank), grid (4096, ceil(blocks / 4096)).
// xpfChunks = blocks of one expert and reserved = dwords between experts when the bank keeps an expert's planes together (the prefill's
// block ring); 0 = the experts are contiguous.
// The block encoder is in moefuse_lanes_body.h (the fused stage kernels of moerouter_stage_lanes.cpp share it).
#include "moefuse_lanes_body.h"

namespace {

using namespace moefuse;

template<int FMT, int COLUMNS>
void bank_lanes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    using G = LaneGeometry<FMT, COLUMNS>;
    const auto args = d.constants<Args>();
    u32* bank = d.binding<u32>(0);
    const u32* book = d.binding<const u32>(1);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<u32, 1> blk(G::BLOCK, h);
        h.parallel_for(shifter_sycl::range(d.groups, G::THREADS), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const u32 local = id.gy * 4096u + id.gx;
            if (local >= args.tokens) return;
            const u32 block = args.routeBase + local, per = args.xpfChunks;
            u32* base = bank + (per ? std::size_t(block / per) * args.reserved + std::size_t(block % per) * G::BLOCK : std::size_t(block) * G::BLOCK);
            for (u32 i = id.index; i < G::BLOCK; i += G::THREADS) blk[i] = base[i];
            sycl::group_barrier(it.get_group());
            lane_encode<FMT, COLUMNS>(id.index, blk, book, base);
        });
    });
}

// D72: a capped slot bank converts as it is written. The copies of row-major bytes (expert planes from the RAM store, the file staging
// buffer or the resident slab) into a bank registered as a lane slot bank (Gpu::lane_slots) are executed by the native layer as
// this kernel instead of memcpys, ALL the copies of a run of copy commands in one launch (a staged layer: its cold experts' planes of one
// format): each work-group reads one 16-row block of a region of the source (host or device memory), keeps it in local memory and writes
// its lane encoding to the same offset of the region's bank. The copy is the conversion: nothing is launched after it and nothing
// waits for it; a launch per plane copy cost more in launch gaps than the copy engine's memcpy took. The regions are in the push
// constants (at most kCopyRegions per launch, in the order of the blocks); grid (4096, ceil(blocks / 4096)).
constexpr u32 kCopyRegions = 24;
struct CopyRegion {
    u32* bank;                       // the destination of the region's first block
    const sycl::uint4* source;       // the region's row-major bytes
    const u32* book;                 // book of an SIQ300 or SIQ350 bank, unused by the other formats
    u32 first, end;                  // the blocks [first, end) of the launch that belong to the region
};
struct CopyArgs {
    u32 regions, total;
    CopyRegion region[kCopyRegions];
};

struct Words {
    const u32* p;
    const u32& operator[](std::size_t i) const { return p[i]; }
};

template<int FMT, int COLUMNS>
void copy_lanes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    using G = LaneGeometry<FMT, COLUMNS>;
    constexpr u32 BLK4 = G::BLOCK / 4;                                 // uint4 of a 16-row block
    constexpr u32 PER = (BLK4 + G::THREADS - 1) / G::THREADS;
    const auto args = d.constants<CopyArgs>();
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> staged(BLK4, h);
        h.parallel_for(shifter_sycl::range(d.groups, G::THREADS), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const u32 block = id.gy * 4096u + id.gx;
            if (block >= args.total) return;
            u32 k = 0;
            while (block >= args.region[k].end) ++k;
            const CopyRegion& r = args.region[k];
            const u32 local = block - r.first;
            const sycl::uint4* from = r.source + std::size_t(local) * BLK4;
            sycl::uint4 loaded[PER];                                   // every load of the work-item before the first store
#pragma unroll
            for (u32 j = 0; j < PER; ++j)
                if (id.index + j * G::THREADS < BLK4) loaded[j] = from[id.index + j * G::THREADS];
#pragma unroll
            for (u32 j = 0; j < PER; ++j)
                if (id.index + j * G::THREADS < BLK4) staged[id.index + j * G::THREADS] = loaded[j];
            sycl::group_barrier(it.get_group());
            lane_encode<FMT, COLUMNS>(id.index, Words{reinterpret_cast<const u32*>(&staged[0])}, r.book, r.bank + std::size_t(local) * G::BLOCK);
        });
    });
}

// The way back: an expert that lives only in a lane slot returns to a RAM block, which is row-major. Same region table, with `bank` the
// row-major destination (host memory) and `source` the lane slot.
template<int FMT, int COLUMNS>
void read_lanes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    using G = LaneGeometry<FMT, COLUMNS>;
    const auto args = d.constants<CopyArgs>();
    queue.submit([&](sycl::handler& h) {
        h.parallel_for(shifter_sycl::range(d.groups, G::THREADS), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const u32 block = id.gy * 4096u + id.gx;
            if (block >= args.total) return;
            u32 k = 0;
            while (block >= args.region[k].end) ++k;
            const CopyRegion& r = args.region[k];
            const std::size_t at = std::size_t(block - r.first) * G::BLOCK;
            lane_decode<FMT, COLUMNS>(id.index, reinterpret_cast<const u32*>(r.source) + at, r.bank + at);
        });
    });
}

}  // namespace

#define LANE_CONVERSIONS(FMT, COLUMNS)                                                                            \
    SHIFTER_SYCL_KERNEL(moefuse_bank_lanes##FMT##x##COLUMNS) { bank_lanes<FMT, COLUMNS>(queue, d); }               \
    SHIFTER_SYCL_KERNEL(moefuse_copy_lanes##FMT##x##COLUMNS) { copy_lanes<FMT, COLUMNS>(queue, d); }               \
    SHIFTER_SYCL_KERNEL(moefuse_read_lanes##FMT##x##COLUMNS) { read_lanes<FMT, COLUMNS>(queue, d); }
#define LANE_FORMAT(FMT) LANE_CONVERSIONS(FMT, 512) LANE_CONVERSIONS(FMT, 2048)
LANE_FORMAT(4)
LANE_FORMAT(5)
LANE_FORMAT(6)
LANE_FORMAT(8)
LANE_FORMAT(12)
LANE_FORMAT(14)
LANE_FORMAT(17)
