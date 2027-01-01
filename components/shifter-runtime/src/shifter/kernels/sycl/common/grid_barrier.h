#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

// Software grid barrier for persistent kernels. Every work-group of the launch must be resident at the same time
// (small grids on an otherwise idle device), and all work-items of every group must reach each barrier. `counters`
// holds `barriers + 1` zero-initialized words; the kernel leaves them zero again (the last group to finish resets them).
namespace shifter_native::ops::sycl_backend {

inline void grid_barrier(sycl::nd_item<1> item, std::uint32_t* counters, int index, std::uint32_t groups) {
    sycl::group_barrier(item.get_group());
    if (item.get_local_linear_id() == 0) {
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> counter(counters[index]);
        counter.fetch_add(1u);
        while (counter.load() < groups) {}
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    }
    sycl::group_barrier(item.get_group());
}

// Call once at the very end of the kernel from every group (after its last barrier).
inline void grid_finish(sycl::nd_item<1> item, std::uint32_t* counters, int barriers, std::uint32_t groups) {
    sycl::group_barrier(item.get_group());
    if (item.get_local_linear_id() == 0) {
        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> done(counters[barriers]);
        if (done.fetch_add(1u) + 1 == groups) {
            for (int i = 0; i <= barriers; ++i) counters[i] = 0;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        }
    }
}

}  // namespace shifter_native::ops::sycl_backend
