#pragma once
// The HyperConnection region of a verification pass (attention side and MLP side alike) as typed launches: ONE call appends them in order, each
// depends on the one in front (After::issued). The kernels are the present ones, reached through an adapter; what each can do in a link is what its
// own registry says (link_use), so the chain may hold them as it likes.
//
//   launch                 groups x threads (rows T)   signals   waits (early bytes)   what it takes from the launch in front of it
//   1 hcf_prologue_wide    4T x 16                     yes       no                    pending (the sublayer's output), its gates
//   2 hcf_project_xmx_pf   17 x 64, 2.2 MB             yes       yes (all, 2.2 MB)     the two rotations of (1)
//   3 hcf_up_mix_xmx_v     128 x 4, 2.1 MB             yes       yes (all)             rank rows of (2), the normalized residual of (1)
//
// (2) asks for the up-mix's weights into the L2 as it goes (they are a range of it), unless (3) waits and asks for them itself. The region ends with the up-mix and no join: the next region takes
// `hidden` as it takes any launch in front of it. Border in front: the prologue has no weights to ask early and cannot wait, so it is held by an edge
// (or lane order) behind the sublayer's last launch. Border behind: whatever reads `hidden` (attention's or the GDN's input projections, the router)
// is held by an edge, or waits in its kernel if it can.
#include "../core/launch.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shifter_sycl::native::pass {

inline constexpr std::uint32_t kMixerWidth = 2048, kMixerStreams = 4, kMixerColumns = kMixerWidth * kMixerStreams, kMixerRank = 256, kMixerRows = 8;

// SQ8 rows of a bank, borrowed from their owner: row r of this projection is codes + (first + r) * columns, its BF16 scale at scales + (first + r) * 2.
struct MixerProjection {
    const std::byte* codes = nullptr;
    const std::byte* scales = nullptr;
    const std::byte* signs = nullptr;               // [columns], 255: minus; the up projection has none
    std::uint32_t first = 0;
};
struct MixerWeights {
    MixerProjection down, inject, up;               // [256] x 8192, [4] x 8192, [8192] x 256
    const float* gain = nullptr;                    // [8192]
    float epsilon = 0;
    std::uint32_t bits = 0;                         // 8; other formats go down the present path
    bool resident = false;                          // all of it is in device memory
};

struct MixerStep {
    float* residual = nullptr;                      // [rows][4][2048], updated in place
    const float* pending = nullptr;                 // [rows][2048], the sublayer's output to take into the residual; null: no update
    const float* pending_gates = nullptr;           // [rows][4], with it
    float* hidden = nullptr;                        // [rows][2048] out
    float* gates = nullptr;                         // [rows][4] out, for the next update
    std::byte* scratch = nullptr;                   // mixer_scratch_bytes(rows), 64-byte aligned
    int rows = 0;                                   // 1 to 8, one sequence, the consistent decode
    int layer = -1;                                 // for logs and stamps
};

std::size_t mixer_scratch_bytes(int rows);

// Whether this layer's weights and this step can run here; one "no" sends the whole pass down the present path.
bool mixer_supported(const MixerWeights& weights, const MixerStep& step);

// Appends the region to `out`. Call only after mixer_supported. The scratch belongs to it until its last launch has ended.
void mixer(const MixerWeights& weights, const MixerStep& step, std::vector<Launch>& out);

}  // namespace shifter_sycl::native::pass
