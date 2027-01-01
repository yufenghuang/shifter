// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/recipes/types/hip/native/core/platform.h"
#include <stdexcept>
#include <string>
#include <string_view>

namespace shifter_binding {
inline hipDeviceProp_t device_properties(int ordinal) {
    int count = 0;
    CUDA_CHECK(hipGetDeviceCount(&count));
    if (ordinal < 0 || ordinal >= count)
        throw std::invalid_argument("invalid HIP device ordinal");
    hipDeviceProp_t properties{};
    CUDA_CHECK(hipGetDeviceProperties(&properties, ordinal));
    return properties;
}
inline bool compatible(const hipDeviceProp_t &p) {
    return std::string_view(p.gcnArchName).starts_with(SHIFTER_NATIVE_COMPILED_ARCHITECTURE);
}
inline int checked_device(int ordinal) {
    auto p = device_properties(ordinal);
    if (!compatible(p))
        throw std::runtime_error(std::string("this native recipe build requires ") +
                                 SHIFTER_NATIVE_COMPILED_ARCHITECTURE + "; detected " + p.gcnArchName);
    return ordinal;
}
} // namespace shifter_binding
