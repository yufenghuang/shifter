// layout kernels of moefuse (256 threads, required subgroup size 32):
//   moefuse_bank_planes     row-major b14 gate / up bank -> plane layout (PL_WORDS 7, PL_BLOCKS 32, 224 dwords a row)
//   moefuse_bank_planes17   PLANE17=1: b17 (17, 16, 272)
//   moefuse_router_pack     ROUTER_BF16=1: fp32 router rows (binding 0) + shared-gate row (binding 1) -> bf16 rows (binding 8)
#include "moefuse_common.h"

namespace {

using namespace moefuse;

template<u32 PL_WORDS, u32 PL_BLOCKS, u32 PL_ROW_DWORDS>
void bank_planes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Args>();
    const u32* bank = d.binding<const u32>(0);
    u32* out = d.binding<u32>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const u32 o = (id.gy * 4096u + id.gx) * 256u + id.index;
        if (o >= args.tokens) return;
        const u32 lane = o & 15u;
        u32 q = o >> 4;
        const u32 word = q % PL_WORDS;
        q /= PL_WORDS;
        const u32 blk = q % PL_BLOCKS;
        q /= PL_BLOCKS;
        const u32 row = q * 16u + lane;
        out[o] = bank[row * PL_ROW_DWORDS + blk * PL_WORDS + word];
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(moefuse_bank_planes) { bank_planes<7, 32, 224>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_bank_planes17) { bank_planes<17, 16, 272>(queue, d); }

SHIFTER_SYCL_KERNEL(moefuse_router_pack) {
    const auto args = d.constants<Args>();
    const u32* rows_in = d.binding<const u32>(0);
    const u32* gate_row = d.binding<const u32>(1);
    u32* out = d.binding<u32>(8);
    queue.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const shifter_sycl::Ids id(it);
        const u32 word = id.gx * 256 + id.index;
        const u32 rows = args.tokens;
        if (word >= (rows + 1) * 1024) return;
        const u32 row = word >> 10, col = (word & 1023) * 2;
        const u32* src = row < rows ? rows_in + row * 2048 + col : gate_row + col;
        const u32 vx = src[0], vy = src[1];
        const u32 a = (vx + 0x7fffu + ((vx >> 16) & 1u)) >> 16;
        const u32 b = (vy + 0x7fffu + ((vy >> 16) & 1u)) >> 16;
        out[word] = a | (b << 16);
    });
}
