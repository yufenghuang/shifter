#pragma once
// The experts' half layer of a verification pass as typed launches: router, gate/up with the shared expert, rotation of the gate
// outputs, routed and shared down projections with the join. One call appends them in order; each depends on the one in front
// (After::issued). The kernels are the present ones, unchanged, reached through an adapter: none of them can wait or signal yet, so
// the chain holds them with edges, and joins around down/join while that asks for 256 registers.
#include "../core/launch.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shifter_sycl::native::pass {

inline constexpr int kExperts = 256, kRouterColumns = 2048, kExpertRows = 512;

// One layer's weights, borrowed from their owner. A bank holds its 256 experts one after another (lane layout): expert e of the gate
// bank begins at gate + e * gate_expert_bytes. The kernels index that way, so a base and a stride stand for the table of 256
// pointers; a table would need the kernels changed and serves only experts that lie apart.
struct ExpertWeights {
    const std::byte *gate = nullptr, *up = nullptr, *down = nullptr;
    std::uint32_t gate_bits = 0, down_bits = 0, shared_bits = 0;     // 14 or 17; 4; 0: the shared expert in the present format
    std::uint64_t gate_expert_bytes = 0, down_expert_bytes = 0;
    const std::byte* shared = nullptr;                               // gate, up, down of the shared expert (kSharedBytes)
    const std::byte* aux = nullptr;                                  // row scales, sign vectors, books
    std::uint64_t aux_bytes = 0;
    const std::byte* router_plane = nullptr;                         // BF16 [272][2048] in 16-row tiles
    bool resident = false;                                           // every expert of the three banks is in device memory
};

struct ExpertStep {
    const float* hidden = nullptr;          // [rows][2048], the residual the router and the experts read
    float* result = nullptr;                // [rows][2048], the weighted experts
    std::uint32_t* scratch = nullptr;       // kExpertScratchWords
    int rows = 0;
    int layer = -1;                         // for logs and stamps
};

inline constexpr std::size_t kExpertScratchWords = 143360;

// Whether this layer can run here: 2 to 8 rows, lane banks b14 or b17 with the SQ4 down bank, every expert resident. The verify loop
// asks for every layer before it issues the first launch; one "no" sends the whole pass down the present path.
bool experts_supported(const ExpertWeights& weights, int rows);

// Appends the launches of one half layer to `out`. Call only after experts_supported.
void experts(const ExpertWeights& weights, const ExpertStep& step, std::vector<Launch>& out);

}  // namespace shifter_sycl::native::pass
