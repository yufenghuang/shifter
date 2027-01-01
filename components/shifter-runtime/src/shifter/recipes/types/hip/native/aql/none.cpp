// aql.h where the platform has no HSA queues (Windows) or the build leaves them out: HIP submits everything.
#include "aql.h"

namespace shifter_native::aql {
const char* submission() { return "hip"; }
const char* select(bool) { return "hip"; }
bool active() { return false; }
bool owns(const void*) { return false; }
int device_of(const void*) { return -1; }
void* weave(void*) { return nullptr; }
void unweave(void*) {}
void* woven_into(const void*) { return nullptr; }
void* queue_behind(void* stream) { return stream; }
unsigned long long held(const void*) { return 0; }
int let_out(void*, unsigned long long) { return 0; }
unsigned long long packets(const void*) { return 0; }
int drain_device(int) { return 0; }
void forget_places() {}
void next_overlaps() {}
bool next_link(void*, unsigned long long[3], void**) { return false; }
hipError_t launch_through_hip(const void*, dim3, dim3, void**, std::size_t, hipStream_t, const char*) { return hipErrorNotSupported; }
} // namespace shifter_native::aql
