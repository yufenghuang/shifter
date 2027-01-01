#pragma once

#include "shifter/regions/shared/experts/policy.h"

#include <array>
#include <cstdint>
#include "shifter/recipes/shared/native/common/assignment_cost.h"
#include <cuda_runtime_api.h>

namespace shifter_native::cuda_slots {

// Expert staging under RAM offloading. Each tiered plane of a layer has a device view (what the
// kernels read: resident chunks, and staging memory for the rest) and a host view (the authoritative
// copy). Before a MoE call the host-resident bytes of the routed experts are copied into the view.
inline constexpr int kMaxStagePlanes = 4;
struct StagePlane {
    const unsigned char* host = nullptr;      // host view, device-addressable
    unsigned char* view = nullptr;            // device view
    const unsigned char* resident = nullptr;  // [chunks]: 1 when the chunk is device-resident
    long long per_expert = 0;                 // bytes of one expert, a multiple of 16
    int chunks = 0;
    long long cache_offset = 0;
    // The RAM-limited store: `host_of[expert]` is the pinned address of that expert's bytes in this plane (a pool
    // block), null when the expert has none. Null `host_of`: `host` holds every expert contiguously.
    const unsigned char* const* host_of = nullptr;
};
struct StageLayer {
    StagePlane plane[kMaxStagePlanes];
    int planes = 0;
    int host_chunks = 0;   // host-resident chunks of the layer; 0 skips every copy
    unsigned char* cache = nullptr;
    int* cache_keys = nullptr;
    long long cache_stride = 0;
    int cache_slots = 0;
    const int* cache_quota = nullptr;
    int* cache_seen = nullptr;
    unsigned long long* cache_stats = nullptr;
    long long cache_rank_stride = 0;
};
// layers: device array. Copies the routed experts' host chunks (n entries of ids; duplicates are
// copied once).
// counts (optional) gets one count per routed entry; `copies` false skips staging (a resident layer).
cudaError_t stage_experts(const StageLayer* layers, int layer, const std::int32_t* ids, int n,
                          cudaStream_t stream, std::int32_t* counts = nullptr, int experts = 0, bool copies = true, bool persistent = false);

inline constexpr int kExpertSlotPlanes = 6;
// The most experts of a layer that the slot kernels plan: one thread per expert, and a CUDA block has at most 1,024.
inline constexpr int kMaxSlotExperts = 1024;
inline constexpr int kWidthOneRouteReport = 32; // eight IDs, outside the width-one copy and promotion jobs
// Adaptive replacement values. The recipe chooses them; the slot component applies them.
struct SlotPolicy {
    float heat_decay;            // reuse weight kept per invocation
    unsigned replacement_limit;  // promotions per layer per clock window
    bool shared = false;         // the shared default (regions/shared/experts/policy.h) with `rule`; else rotation with the two fields above
    shifter_native::experts::policy::Rule rule;
};
struct ExpertSlotPlane {
    const unsigned char* source;
    unsigned char* slots;
    long long stride;
    int stage_plane;  // -1 for a small plane that already lives on the device
    const unsigned char* const* host_of = nullptr;   // as StagePlane::host_of; `source` is then unused
    unsigned char* transient = nullptr;   // shared across layers in width-one replay
};
struct ExpertSlotLayer {
    ExpertSlotPlane planes[kExpertSlotPlanes];
    int plane_count;
    int* slot_of_expert;
    int* expert_of_slot;
    unsigned* stamp;
    unsigned* clock;
    float* heat;       // under the shared rule: whole units of policy::kHeatOne, which a float holds exactly
    unsigned* heat_epoch;
    float promotion_cost; // incremental device copy as a fraction of a full miss
    SlotPolicy policy;
    const int* quota;
    int* jobs;  // count followed by (expert, slot) pairs; negative slot selects staging
    unsigned long long* stats; // hits, fills, fallbacks, repeated evictions
    int* transient_of_expert = nullptr;
    const int* staging_lent = nullptr;   // nonzero: no staging memory, so every missed expert takes a slot
};
// The width-one path to the CPU has a fixed layout: kNoticeRoutes routes of a kNoticeWidth-wide activation. A recipe with
// another shape stages its misses, or brings its own request (docs: model-integration.md).
inline constexpr int kNoticeRoutes = 8, kNoticeWidth = 2048;
// Width-one expert work exported once to the CPU. The GPU reads the mask
// directly and starts the local partition without waiting for the readback.
struct ExpertMissRequest {
    int routes[kNoticeRoutes];
    unsigned mask;
    std::uint16_t activation[kNoticeWidth];
    unsigned all_misses;  // before assigning the host and owner subsets
};
// With `split`, `layer` (the planner's directory) names the routes the CPU takes; without it the lowest missed ID.
cudaError_t export_expert_misses(ExpertMissRequest* request, const int* ids, const int* slots,
                                 const void* activation, cudaStream_t stream, ExpertMissRequest* host = nullptr, bool split = false,
                                 const ExpertSlotLayer* layer = nullptr);
cudaError_t stage_other_misses(const ExpertSlotLayer*, const StageLayer*, int layer, cudaStream_t);
cudaError_t promote_after_join(const ExpertSlotLayer* cache, int layer, unsigned budget, cudaStream_t stream, const StageLayer* stages = nullptr);

cudaError_t resolve_expert_slots(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                                const int* ids, int routes, int experts, int* counts,
                                bool adaptive, cudaStream_t stream, bool stage_fallbacks = true, int policy = 0, unsigned window = 16, unsigned* last = nullptr, bool split = false,
                                const shifter_native::assignment::Calibration& cost = {}, bool warp_slots = false);
using ExpertSelection = std::array<unsigned, kMaxSlotExperts / 32>;   // one bit per expert
// `selected`: (experts + 31) / 32 device words.
cudaError_t stage_prefill_prediction(const ExpertSlotLayer*, const StageLayer*, int layer, int experts,
                                    const ExpertSelection&, cudaStream_t);
cudaError_t stage_selected_slots(const ExpertSlotLayer*, const StageLayer*, int layer,
                                 int experts, const int* ids, int routes, unsigned* selected, cudaStream_t stream,
                                 const ExpertSelection& staged = {});
cudaError_t stage_slot_layer(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                            int experts, cudaStream_t stream);
cudaError_t retain_prefill_experts(const ExpertSlotLayer* cache, const StageLayer* stage,
                                  int layer, const int* ids, int routes, int experts, cudaStream_t stream);
// The slots whose memory the prompt staging area also uses. `live` holds three arrays of `layers` quotas: the one in force,
// which the layers' tables point at, the layers' own and the larger one with these slots; then the flag `staging_lent`.
// Taking them back keeps the hottest experts of each layer: they move to its own slots. `most`: the most a layer was lent.
cudaError_t lend_slots(int* live, const int* shared, int layers, cudaStream_t stream);
cudaError_t take_back_slots(const ExpertSlotLayer* cache, int* live, const int* own, const int* shared, int layers, int experts,
                            int most, cudaStream_t stream);
cudaError_t seed_slot_layers(const ExpertSlotLayer* cache, const StageLayer* stage,
                             int layers, int quota, cudaStream_t stream);

cudaError_t count_routes(const std::int32_t* ids, int n, int experts, std::int32_t* counts, cudaStream_t stream);

} // namespace shifter_native::cuda_slots
