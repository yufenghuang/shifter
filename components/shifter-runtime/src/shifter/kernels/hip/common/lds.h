#pragma once

// gfx12 work-groups address at most 64 KiB of LDS; the SM86 code path was tuned for 99 KiB
// blocks. Schedules mirrored from CUDA keep their tile shapes and trim pipeline stages to fit.
// cp.async is a synchronous copy on HIP, so the trimmed stages carry no lost overlap.
namespace shifter_native::ops::common {

inline constexpr int kMaxWorkgroupSharedBytes = 64 * 1024;

// The largest stage count in [minimum, stages] whose staging fits beside fixed_bytes.
constexpr int fit_stages(int stages, int stage_bytes, int minimum, int fixed_bytes = 0) {
    while (stages > minimum && fixed_bytes + stages * stage_bytes > kMaxWorkgroupSharedBytes) --stages;
    return stages;
}

} // namespace shifter_native::ops::common
