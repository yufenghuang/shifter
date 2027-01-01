#pragma once

#include <sycl/sycl.hpp>

namespace shifter_native::ops::sycl_backend {

// Follow the CUDA/HIP tree: reduce 32-lane groups, then reduce their sums.
// The logical lane order is independent of the subgroup width the device picks.
template<int Lanes>
float ordered_sum(sycl::nd_item<1> item, const sycl::local_accessor<float>& partials, float value) {
    static_assert(Lanes >= 32 && Lanes <= 1024 && (Lanes & (Lanes - 1)) == 0);
    const int lane = item.get_local_linear_id();
    const auto subgroup = item.get_sub_group();
    const int native_lanes = int(subgroup.get_local_linear_range());
    for (int stride = 16; stride > 0; stride /= 2) {
        if ((native_lanes & (native_lanes - 1)) == 0 && stride < native_lanes) {
            value += sycl::permute_group_by_xor(subgroup, value, stride);
        } else {
            partials[lane] = value;
            sycl::group_barrier(item.get_group());
            value += partials[lane ^ stride];
            sycl::group_barrier(item.get_group());
        }
    }
    if constexpr (Lanes == 32) return value;
    if (lane % 32 == 0) partials[lane] = value;
    sycl::group_barrier(item.get_group());

    for (int stride = Lanes / 64; stride > 0; stride /= 2) {
        if (lane % 32 == 0 && lane / 32 < stride) partials[lane] += partials[lane + 32 * stride];
        sycl::group_barrier(item.get_group());
    }
    const float result = partials[0];
    sycl::group_barrier(item.get_group());
    return result;
}

}  // namespace shifter_native::ops::sycl_backend
