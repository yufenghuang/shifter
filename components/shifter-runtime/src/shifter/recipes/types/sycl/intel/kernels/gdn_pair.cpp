// gdn_pair: a 32-row GDN control projection (set 1) recorded with a large SQ8 projection
// (set 0) in one dispatch; one 32-lane subgroup per output row, 128 threads per workgroup.
#include "gdn_common.h"

namespace {

using namespace shifter_sycl::gdn;

struct PairArgs { uint32_t offset0, offset1, mapped0, mapped1; };

inline float dot_row(const uint32_t* weights, const uint32_t* scales, const sycl::float4* x, uint32_t row, uint32_t lane,
                     const sycl::sub_group& sg) {
    sycl::float4 sum(0.0f);
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t v = weights[row * 512 + i * 32 + lane];
        const sycl::float4 q(float(std::int32_t(v << 24) >> 24), float(std::int32_t(v << 16) >> 24),
                             float(std::int32_t(v << 8) >> 24), float(std::int32_t(v) >> 24));
        sum = sycl::fma(x[i * 32 + lane], q, sum);
    }
    const uint32_t pair = scales[row >> 1];
    const float scale = sycl::bit_cast<float>((row & 1) ? pair & 0xffff0000u : pair << 16);
    return wave_sum32(sg, (sum.x() + sum.z()) + (sum.y() + sum.w())) * scale;
}

}  // namespace

namespace {

// One gdn_pair dispatch: the pointers of its two sets and its arguments (a plain struct, so a launch of several dispatches can select the
// fields of the dispatch a work-group belongs to).
struct PairBody {
    PairArgs args;
    const uint32_t *weights0, *scales0, *map0, *weights1, *scales1, *map1;
    const sycl::float4 *x0, *x1;
    float *out0, *out1;
};

inline PairBody pair_of(const shifter_sycl::Dispatch& d) {
    return {d.constants<PairArgs>(), d.binding<const uint32_t>(0), d.binding<const uint32_t>(1), d.binding<const uint32_t>(4),
            d.binding<const uint32_t>(5), d.binding<const uint32_t>(6), d.binding<const uint32_t>(9), d.binding<const sycl::float4>(2),
            d.binding<const sycl::float4>(7), d.binding<float>(3), d.binding<float>(8)};
}

// The work-group `group` (x index) of a dispatch with these parameters.
inline void pair_group(const PairBody& b, const sycl::nd_item<3>& it, uint32_t group) {
    const auto sg = it.get_sub_group();
    const uint32_t lane = uint32_t(it.get_local_linear_id()) % 32;
    uint32_t r = group * 4 + uint32_t(it.get_local_linear_id()) / 32;
    if (r < 32) {
        const uint32_t row = b.args.mapped1 != 0 ? b.map1[r] : b.args.offset1 + r;
        const float y = dot_row(b.weights1, b.scales1, b.x1, row, lane, sg);
        if (lane == 0) b.out1[r] = y;
    } else {
        r -= 32;
        const uint32_t row = b.args.mapped0 != 0 ? b.map0[r] : b.args.offset0 + r;
        const float y = dot_row(b.weights0, b.scales0, b.x0, row, lane, sg);
        if (lane == 0) b.out0[r] = y;
    }
}

template<class T> inline T pick4(uint32_t i, const T& a, const T& b, const T& c, const T& d) { return i == 0 ? a : i == 1 ? b : i == 2 ? c : d; }

// Field-wise selection (indexing a captured array with the work-group's index copies the whole array to scratch in every work-item).
inline PairBody pick_pair(uint32_t i, const PairBody& a, const PairBody& b, const PairBody& c, const PairBody& d) {
    PairBody r;
#define SHIFTER_PICK(field) r.field = pick4(i, a.field, b.field, c.field, d.field)
    SHIFTER_PICK(args.offset0); SHIFTER_PICK(args.offset1); SHIFTER_PICK(args.mapped0); SHIFTER_PICK(args.mapped1);
    SHIFTER_PICK(weights0); SHIFTER_PICK(scales0); SHIFTER_PICK(map0); SHIFTER_PICK(weights1); SHIFTER_PICK(scales1); SHIFTER_PICK(map1);
    SHIFTER_PICK(x0); SHIFTER_PICK(x1); SHIFTER_PICK(out0); SHIFTER_PICK(out1);
#undef SHIFTER_PICK
    return r;
}

}  // namespace

SHIFTER_SYCL_KERNEL(gdn_pair) {
    const PairBody b = pair_of(d);
    queue.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        pair_group(b, it, uint32_t(it.get_group(2)));
    });
}

// D80: the two projections of a GDN layer (qkv and z, each recorded with a 32-row control projection) have no barrier between them: one launch
// over the concatenated work-groups, so the tail of the first overlaps the ramp of the second instead of waiting at a kernel boundary.
SHIFTER_SYCL_MULTI(gdn_pair) {
    for (std::size_t i = 0; i < count; ++i)
        if (ds[i].groups.y != 1 || ds[i].groups.z != 1) {
            for (std::size_t j = 0; j < count; ++j) shifter_sycl_kernel_gdn_pair(queue, ds[j]);
            return;
        }
    PairBody p[4];
    uint32_t start[5] = {0, 0, 0, 0, 0};
    const uint32_t n = uint32_t(count);
    for (uint32_t i = 0; i < 4; ++i) {
        p[i] = pair_of(ds[i < n ? i : n - 1]);
        start[i + 1] = i < n ? start[i] + ds[i].groups.x : start[i];
    }
    const PairBody p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    const uint32_t s1 = start[1], s2 = start[2], s3 = start[3], total = start[4];
    queue.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, std::size_t(total) * 128), sycl::range<3>(1, 1, 128)),
                       [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const uint32_t wg = uint32_t(it.get_group(2));
        const uint32_t i = (wg >= s1 ? 1u : 0u) + (wg >= s2 ? 1u : 0u) + (wg >= s3 ? 1u : 0u);
        pair_group(pick_pair(i, p0, p1, p2, p3), it, wg - pick4(i, 0u, s1, s2, s3));
    });
}
