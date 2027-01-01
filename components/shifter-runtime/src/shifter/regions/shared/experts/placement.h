#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <queue>
#include <span>
#include <tuple>
#include <vector>

// How many experts of each layer stay on a device, and when the staging area may hold some more. No backend and no model:
// every backend asks these functions and maps the memory itself.
namespace shifter_native::experts::placement {

// What an expert of a layer occupies: one contiguous array per operand, each mapped in whole pages (1: no rounding).
struct Operand { std::size_t bytes = 0, page = 1; };
// `spares`: free slots kept beside the residents of a layer that has any, for exchanges in flight.
struct Layer {
    std::vector<Operand> operands;      // none: the device has no experts of this layer
    int spares = 0;
};

inline std::size_t bytes_for(const Layer& layer, int slots) {
    std::size_t total = 0;
    for (const auto& operand : layer.operands)
        if (slots) total += (std::size_t(slots + layer.spares) * operand.bytes + operand.page - 1) / operand.page * operand.page;
    return total;
}

inline std::size_t bytes_for(std::span<const Layer> layers, std::span<const int> slots) {
    std::size_t total = 0;
    for (std::size_t l = 0; l < layers.size(); ++l) total += bytes_for(layers[l], slots[l]);
    return total;
}

// `slots`, enlarged one by one for the hottest expert that has none, while the layers together grow by at most `grant` bytes.
// Heat alone decides, whatever the experts' sizes: a miss copies as many bytes as the slot that avoids it takes. The heat
// `[layer * experts + expert]` must have one unit for all layers (`shares`). Equal or no heat goes to the layer with fewer
// slots, then to the lower layer. `limits`: the most slots of each layer; empty: every expert.
inline std::vector<int> grow(std::span<const Layer> layers, int experts, std::vector<int> slots, std::size_t grant,
                             std::span<const double> heat, std::span<const int> limits = {}) {
    const auto count = layers.size(), row = std::size_t(experts);
    std::vector<double> worth(count * row, 0);
    if (heat.size() == worth.size()) {
        std::copy(heat.begin(), heat.end(), worth.begin());
        for (std::size_t l = 0; l < count; ++l)
            std::sort(worth.begin() + std::ptrdiff_t(l * row), worth.begin() + std::ptrdiff_t((l + 1) * row), std::greater<>());
    }
    using Next = std::tuple<double, int, std::size_t>;      // smallest first: -worth, slots, layer
    std::priority_queue<Next, std::vector<Next>, std::greater<>> order;
    const auto offer = [&](std::size_t l) {
        if (!layers[l].operands.empty() && slots[l] < (limits.empty() ? experts : std::min(experts, limits[l])))
            order.push({-worth[l * row + std::size_t(slots[l])], slots[l], l});
    };
    for (std::size_t l = 0; l < count; ++l) offer(l);
    while (!order.empty()) {
        const auto l = std::get<2>(order.top());
        order.pop();
        const auto cost = bytes_for(layers[l], slots[l] + 1) - bytes_for(layers[l], slots[l]);
        if (cost > grant) continue;
        grant -= cost;
        ++slots[l];
        offer(l);
    }
    return slots;
}

// Each expert's share of its layer's routes, for layers that were observed for unequal numbers of tokens.
inline std::vector<double> shares(std::span<const double> heat, int experts) {
    std::vector<double> out(heat.begin(), heat.end());
    for (std::size_t first = 0; first + std::size_t(experts) <= out.size(); first += std::size_t(experts)) {
        double total = 0;
        for (int e = 0; e < experts; ++e) total += out[first + std::size_t(e)];
        if (total > 0) for (int e = 0; e < experts; ++e) out[first + std::size_t(e)] /= total;
    }
    return out;
}

// Slots per layer in `grant` bytes, at least `floor` in each layer (which the grant must hold).
inline std::vector<int> spread(std::span<const Layer> layers, int experts, std::size_t grant, int floor, std::span<const double> heat) {
    std::vector<int> slots(layers.size(), 0);
    for (std::size_t l = 0; l < layers.size(); ++l) if (!layers[l].operands.empty()) slots[l] = std::min(floor, experts);
    const auto least = bytes_for(layers, slots);
    return grant > least ? grow(layers, experts, std::move(slots), grant - least, heat) : slots;
}

// The bytes a token's routes read past the slots, when each layer keeps its hottest experts.
inline double missed_bytes(std::span<const Layer> layers, int experts, std::span<const int> slots, int routes, std::span<const double> heat) {
    double missed = 0;
    for (std::size_t l = 0; l < layers.size(); ++l) {
        std::vector<double> row(heat.begin() + std::ptrdiff_t(l) * experts, heat.begin() + std::ptrdiff_t(l + 1) * experts);
        std::sort(row.begin(), row.end());
        double total = 0, cold = 0, stride = 0;
        for (int e = 0; e < experts; ++e) { total += row[e]; if (e < experts - slots[l]) cold += row[e]; }
        for (const auto& operand : layers[l].operands) stride += double(operand.bytes);
        if (total > 0) missed += cold / total * routes * stride;
    }
    return missed;
}

// The staging area of prompt chunks as extra slots between them. Its memory counts once, for the staging. An extra slot may
// hold only an expert that the host holds too, because a prompt chunk empties the slot without a copy back. While the area
// is lent no step can stage, so every missed expert must take a slot: `least_slots`, the fewest slots of a layer without the
// extra ones, must cover the distinct experts a step may route to.
struct StagingLoan {
    // Prompt chunks between decode steps would empty the extra slots before they pay: wait for a few steps in a row.
    static constexpr int steps_before_lending = 4;
    enum class Action { none, lend, take_back };
    bool lent = false;
    int steps = 0;      // in a row that needed no staging

    // Before every step, with the most expert routes of a layer in it.
    Action before_step(int routes, int experts, int least_slots) {
        const bool fits = std::min(routes, experts) <= least_slots;
        steps = fits ? std::min(steps + 1, steps_before_lending) : 0;
        if (lent == fits || (fits && steps < steps_before_lending)) return Action::none;
        lent = fits;
        return fits ? Action::lend : Action::take_back;
    }
};

} // namespace shifter_native::experts::placement
