#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

// IGC's hardware four-way int8 dot product (c + dot(a, b), signed x signed). It is resolved when the
// kernel is compiled for the device; the portable arithmetic forms (sycl::ext::oneapi::dot_acc) compile
// to several times more instructions.
extern "C" SYCL_EXTERNAL int __builtin_IB_dp4a_ss(int, int, int);

namespace shifter_native::ops::sycl_backend {

inline std::int32_t dp4a(std::int32_t a, std::int32_t b, std::int32_t c) {
    return __builtin_IB_dp4a_ss(c, a, b);
}

}  // namespace shifter_native::ops::sycl_backend
