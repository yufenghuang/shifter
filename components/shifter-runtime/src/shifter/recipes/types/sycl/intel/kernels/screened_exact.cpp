// The exact scores of the rows that the screened head lists (screened_head.cpp).
#include "access_common.h"
#include "dense_xmx.h"

using namespace shifter_sycl::dense;

namespace {

constexpr u32 LIST_HEAD = 16;         // words in front of the rows

// ---- grid (groups) x 16: dense_xmx_b6 or _b8 over the listed rows, 16 a group; group g takes the 16 rows from 16 g on, then those `groups` further on. Bindings of a
// dense projection (dense_xmx.h), with 6 the list; a row's score goes to its own place.
template<int BITS>
void screened_exact(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto push = d.constants<Projection>();
    const auto* weights = d.binding<const std::byte>(0);
    const auto* scales = d.binding<const std::byte>(1);
    const auto* sourcePairs = d.binding<const float>(3);
    const float* actPairs = sourcePairs;
    auto* result = d.binding<float>(5);
    const auto* list = d.binding<const u32>(6);
    const u32 stride = d.groups.x;
    queue.parallel_for(shifter_sycl::range(d.groups, D_SPLITS), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        constexpr u32 TILES = 1;
        constexpr bool PACKED = false;
        es::slm_init<D_SPLITS * 512>();
        const half* const packed = nullptr;
        const u32* rowMap = list + LIST_HEAD;
        const u32 split = u32(it.get_local_id(2)), gz = 0;
        es::simd<u32, 1> listed = es::block_load<u32, 1>(list);
        sycl::ext::intel::experimental::esimd::wait(listed);
        Projection args = push;
        args.rows = listed[0] < push.outputStride ? u32(listed[0]) : push.outputStride;
#pragma unroll 1
        for (u32 gx = u32(it.get_group(2)); gx * 16 < args.rows; gx += stride) {
            [&]() SYCL_ESIMD_FUNCTION {
#define DENSE_OUTPUT_ROW physical
#include "dense_xmx_body.inc"
#undef DENSE_OUTPUT_ROW
            }();
            es::barrier();          // the next rows go to the same shared memory
        }
    });
}

}  // namespace

SHIFTER_SYCL_KERNEL(screened_exact_b6) { screened_exact<6>(queue, d); }
SHIFTER_SYCL_KERNEL(screened_exact_b8) { screened_exact<8>(queue, d); }

namespace {

using namespace shifter_sycl::access;

bool exact_access(const shifter_sycl::Dispatch& d, shifter_sycl::KernelAccess& out) {
    const auto p = d.constants<Projection>();
    out.shape = {d.groups.x, D_SPLITS, D_SPLITS * 512, 128, true};
    out.ranges = {weight(d, 0), weight(d, 1), reads(d, 3, 0, std::uint64_t(p.tokens) * p.columns * 4), updates(d, 5, 0, std::uint64_t(p.tokens) * p.outputStride * 4), reads(d, 6, 0, (LIST_HEAD + std::uint64_t(p.outputStride)) * 4)};
    return true;
}
const shifter_sycl::RegisterAccess exact_b6{"screened_exact_b6", &exact_access, shifter_sycl::Checked::no};
const shifter_sycl::RegisterAccess exact_b8{"screened_exact_b8", &exact_access, shifter_sycl::Checked::no};

}  // namespace
