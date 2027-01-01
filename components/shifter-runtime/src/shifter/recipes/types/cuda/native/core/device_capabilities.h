#pragma once

namespace shifter_native {

// Device properties used by kernel and region eligibility checks.
struct DeviceCapabilities {
    int capability = 0; // CUDA major * 10 + minor
    int multiprocessors = 0;
    int l2_bytes = 0;
};

// SMs of a device for code that has no context at hand, after the ceiling the last context on it asked for.
int usable_multiprocessors(int device_id);

} // namespace shifter_native
