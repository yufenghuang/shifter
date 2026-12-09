#pragma once

namespace shifter_native {

// Device properties used by kernel and region eligibility checks.
struct DeviceCapabilities {
    int capability = 0; // CUDA major * 10 + minor
    int multiprocessors = 0;
    int l2_bytes = 0;
};

} // namespace shifter_native
