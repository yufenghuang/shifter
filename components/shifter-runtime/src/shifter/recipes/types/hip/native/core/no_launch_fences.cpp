// launch_fences.cpp where the platform has no HSA runtime (Windows) or the build leaves it out: a launch cannot carry a chain record, so
// nothing is chained and every launch waits for the one in front, as HIP orders it.
#include "shifter/recipes/types/hip/native/core/chain.h"

namespace shifter_native::pdl::chain {
void acquires_itself(bool) {}
void next_record(const void*) {}
bool fences_installed() { return false; }
bool records_supported() { return false; }
} // namespace shifter_native::pdl::chain
