#pragma once

#include <cstddef>

namespace shifter_native::experts {

// Backing for a result plane imported by both endpoints. The allocating
// endpoint retains the registration and charges the host bytes once.
struct HostExpertRows {
    void* data{};
    std::size_t bytes{};
};

}  // namespace shifter_native::experts
