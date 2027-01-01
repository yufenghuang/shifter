#pragma once
// One flag per expert of a layer, sized by the layer. std::vector<bool> has no span, and a fixed array would put a
// ceiling on the expert count of every model.
#include <cstddef>
#include <memory>
#include <span>

namespace shifter_native::slots {

class ExpertFlags {
public:
    explicit ExpertFlags(std::size_t experts) : size_(experts), data_(std::make_unique<bool[]>(experts)) {}
    [[nodiscard]] bool& operator[](std::size_t expert) { return data_[expert]; }
    [[nodiscard]] bool operator[](std::size_t expert) const { return data_[expert]; }
    [[nodiscard]] std::size_t size() const { return size_; }
    operator std::span<bool>() { return {data_.get(), size_}; }
    operator std::span<const bool>() const { return {data_.get(), size_}; }

private:
    std::size_t size_;
    std::unique_ptr<bool[]> data_;
};

}  // namespace shifter_native::slots
