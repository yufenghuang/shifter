#pragma once

#include <cstdint>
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
// copied once), or every host chunk of the layer when `all` is set.
// counts (optional) gets one count per routed entry; `copies` false skips staging (a resident layer).
cudaError_t stage_experts(const StageLayer* layers, int layer, const std::int32_t* ids, int n, bool all,
                          cudaStream_t stream, std::int32_t* counts = nullptr, int experts = 0, bool copies = true, bool persistent = false);

inline constexpr int kExpertSlotPlanes = 6;
// Adaptive replacement values. The recipe chooses them; the slot component applies them.
struct SlotPolicy {
    float heat_decay;            // reuse weight kept per invocation
    unsigned replacement_limit;  // promotions per layer per clock window
};
struct ExpertSlotPlane {
    const unsigned char* source;
    unsigned char* slots;
    long long stride;
    int stage_plane;  // -1 for a small plane that already lives on the device
};
struct ExpertSlotLayer {
    ExpertSlotPlane planes[kExpertSlotPlanes];
    int plane_count;
    int* slot_of_expert;
    int* expert_of_slot;
    unsigned* stamp;
    unsigned* clock;
    float* heat;
    unsigned* heat_epoch;
    float promotion_cost; // incremental device copy as a fraction of a full miss
    SlotPolicy policy;
    const int* quota;
    int* jobs;  // count followed by (expert, slot) pairs; negative slot selects staging
    unsigned long long* stats; // hits, fills, fallbacks, repeated evictions
};
cudaError_t resolve_expert_slots(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                                const int* ids, int routes, int experts, int* counts,
                                bool adaptive, cudaStream_t stream);
cudaError_t stage_slot_layer(const ExpertSlotLayer* cache, const StageLayer* stage, int layer,
                            int experts, cudaStream_t stream);
cudaError_t seed_slot_layers(const ExpertSlotLayer* cache, const StageLayer* stage,
                             int layers, int quota, cudaStream_t stream);

cudaError_t count_routes(const std::int32_t* ids, int n, int experts, std::int32_t* counts, cudaStream_t stream);

} // namespace shifter_native::cuda_slots
