#pragma once
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace shifter_native::slots {
// Track observations once per decode round. Never promote a cold miss after
// the CPU has computed it. A second use within the horizon can earn a slot.
// One entry per expert of the layer: the size comes from the layer's directory, never from a model.
struct ExpertAdmission {
    std::vector<std::uint64_t> seen;
    void classify(std::span<const std::uint32_t> routes, std::span<const int> forward,
                  std::uint64_t epoch, std::span<bool> resident, unsigned window = 16) {
        if (seen.empty()) seen.assign(forward.size(), 0);
        if (seen.size() != forward.size() || resident.size() < forward.size())
            throw std::invalid_argument("expert admission does not match its directory");
        for (auto id : routes)
            if (id >= seen.size()) throw std::invalid_argument("invalid expert route");
        for (auto id : routes) {
            const auto last = seen[id];
            if (last == epoch) continue;
            resident[id] = forward[id] >= 0 || (last && epoch - last <= window);
            seen[id] = epoch;
        }
    }
};
}
