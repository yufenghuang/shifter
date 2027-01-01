#pragma once
// What the host code and the kernels say to each other: an operand and the size of a launch.
#include <cstddef>
#include <cstdint>

namespace shifter_sycl {

struct View {
    std::byte* base = nullptr;
    std::uint64_t offset = 0, range = 0;
    template<class T> T* as() const { return reinterpret_cast<T*>(base + offset); }
};

struct Groups { std::uint32_t x = 1, y = 1, z = 1; };

}  // namespace shifter_sycl
