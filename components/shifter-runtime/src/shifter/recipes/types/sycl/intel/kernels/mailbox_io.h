#pragma once
// The CPU expert mailbox (moe_mailbox) in host memory, from SYCL kernels. ANV maps coherent host memory uncached for the
// GPU; a USM host allocation is cached in the GPU's L1 and L3. There the spin on the CPU's reply read a stale line, and a later
// write-back of that line (the timeout word shares it) erased the reply. Every mailbox access bypasses both caches.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>

#include <cstdint>

namespace shifter_mailbox {

namespace syclexp = sycl::ext::oneapi::experimental;
namespace intelexp = sycl::ext::intel::experimental;

using Uncached = intelexp::cache_control<intelexp::cache_mode::uncached, syclexp::cache_level::L1, syclexp::cache_level::L3>;
using ReadProps = decltype(syclexp::properties{intelexp::read_hint<Uncached>});
using WriteProps = decltype(syclexp::properties{intelexp::write_hint<Uncached>});

inline std::uint32_t load(std::uint32_t* box, std::uint32_t word) {
    syclexp::annotated_ptr<std::uint32_t, ReadProps> p(box);
    return p[word];
}
inline void store(std::uint32_t* box, std::uint32_t word, std::uint32_t value) {
    syclexp::annotated_ptr<std::uint32_t, WriteProps> p(box);
    p[word] = value;
}

}  // namespace shifter_mailbox
