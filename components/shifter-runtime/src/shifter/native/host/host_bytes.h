#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <new>
#include <span>

namespace shifter_native {

// Host memory that is written whole right after it is made: unlike a vector it is not cleared first. It does not ask for large pages: where the memory of
// a machine is in pieces, the kernel first moves others together, and 65 MB took 0.3 to 2.9 s instead of 11 ms.
class HostBytes {
public:
    HostBytes() = default;
    explicit HostBytes(std::size_t size) : data_(size ? static_cast<std::byte*>(::operator new(size)) : nullptr), size_(size) {}
    std::byte* data() { return data_.get(); }
    const std::byte* data() const { return data_.get(); }
    std::size_t size() const { return size_; }
    bool empty() const { return !size_; }
    std::span<const std::byte> span() const { return {data_.get(), size_}; }
    friend bool operator==(const HostBytes& a, const HostBytes& b) { return std::ranges::equal(a.span(), b.span()); }

private:
    struct Free { void operator()(std::byte* data) const { ::operator delete(data); } };
    std::unique_ptr<std::byte[], Free> data_;
    std::size_t size_ = 0;
};

}  // namespace shifter_native
