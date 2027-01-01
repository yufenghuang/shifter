#pragma once
#include "shifter/regions/shared/hip/expert_slots.h"

namespace shifter_native::cuda_slots {
// One stream, one in-flight miss. The next publication is ordered after
// the previous join. Hits never write the shared request.
struct alignas(64) Notice {
    unsigned ready;
    alignas(64) unsigned done;
    alignas(64) unsigned long long job;
    ExpertMissRequest request;
};
hipError_t notify_miss(ExpertMissRequest*, const int*, const int*, const void*,
                        hipStream_t, Notice*, unsigned, unsigned long long, bool, const ExpertSlotLayer* = nullptr);
hipError_t await_miss(const unsigned*, Notice*, unsigned, hipStream_t);
}
