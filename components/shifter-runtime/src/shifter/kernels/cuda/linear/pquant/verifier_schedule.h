// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shifter/recipes/types/cuda/native/core/device_capabilities.h"

namespace shifter_native::ops::detail {

inline constexpr auto sq_verifier_role = "sq_verifier";
inline constexpr auto sq_register_schedule = "shifter/kernels/cuda/sq-a8-register-v1";
inline constexpr auto sq_wide_tiled_schedule = "shifter/kernels/cuda/sq-a8-register-tiled-v1";
inline constexpr auto signed_product_verifier_role = "signed_product_verifier";
inline constexpr auto signed_product_register_schedule = "shifter/kernels/cuda/signed-product-a8-register-v1";
inline constexpr auto qkv_verifier_role = "qkv_verifier";
inline constexpr auto qkv_joint_schedule = "shifter/kernels/cuda/sq-qkv-joint-v1";
inline bool supports_joint_qkv_verifier(const DeviceCapabilities& device) {
    return device.capability >= 80;
}
inline constexpr auto moe_verifier_gate_role = "moe_verifier_gate";
inline constexpr auto moe_sparse_gate_schedule = "shifter/kernels/cuda/moe-sparse-gate-v1";

inline constexpr auto vocabulary_projection_role = "vocabulary_projection";
inline constexpr auto vocabulary_transposed_blas = "shifter/kernels/cuda/vocabulary-transposed-blas-v1";

inline constexpr auto gdn_record_role = "gdn_record";
inline constexpr auto gdn_record_shared_qk = "shifter/kernels/cuda/gdn-record-shared-qk-v1";

struct VerifierSchedule {
    bool register_unpack = false;
    bool sparse_expert_gate = false;
    bool wide_tiled = false;
    bool signed_product_register_unpack = false;
    bool joint_qkv = false;
    bool gdn_shared_qk = false;
};

class VerifierScheduleScope {
  public:
    explicit VerifierScheduleScope(VerifierSchedule);
    ~VerifierScheduleScope();
    VerifierScheduleScope(const VerifierScheduleScope&) = delete;
    VerifierScheduleScope& operator=(const VerifierScheduleScope&) = delete;

  private:
    VerifierSchedule previous_;
};
VerifierSchedule verifier_schedule();

} // namespace shifter_native::ops::detail
