#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace shifter_native::models::qwen4_moe::sycl_backend {

// One layer's eager BF16 index. It stores completed compressed keys and
// the raw keys in the current incomplete block. The model owns its lifetime.
class QsaIndex {
public:
    QsaIndex(int width, int heads, int ratio, int budget, int rotary, float theta, float epsilon);

    // projected holds the query heads followed by one raw key. Key and query
    // gains are centered BF16 weights. Valid positions are emitted in the
    // upstream score order, then the current incomplete block in time order.
    // A dense row returns an empty shortlist.
    std::vector<int> advance(std::span<const std::uint16_t> projected,
                             std::span<const std::uint16_t> key_gain,
                             std::span<const std::uint16_t> query_gain);

    // State exchange with the device index: `pending` is the raw-key ring, `pooled` holds `blocks * width` values.
    int position() const { return position_; }
    int completed_blocks() const { return int(pooled_.size() / std::size_t(width_)); }
    std::span<const std::uint16_t> pooled() const { return pooled_; }
    std::span<const std::uint16_t> pending() const { return pending_; }
    // Adopts the state after the device consumed rows up to `position`; `new_blocks` extend the pooled keys.
    void absorb(int position, std::span<const std::uint16_t> pending, std::span<const std::uint16_t> new_blocks);

private:
    void normalize_rotate(std::span<std::uint16_t> row, std::span<const std::uint16_t> gain, int position) const;

    int width_, heads_, ratio_, budget_, rotary_;
    float theta_, epsilon_;
    int position_ = 0;
    std::vector<std::uint16_t> pending_;
    std::vector<std::uint16_t> pooled_;
};

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
