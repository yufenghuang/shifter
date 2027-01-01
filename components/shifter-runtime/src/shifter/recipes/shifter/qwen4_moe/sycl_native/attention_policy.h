#pragma once

namespace shifter_native::models::qwen4_moe::sycl_backend {

// Mirrors the HIP fresh-QSA eligibility that is observable in this eager runner:
// an initial dense shared-small window, outside MTP or verifier execution.
constexpr bool protected_fresh_prefill(bool protected_kv, bool allow_fresh, bool verifying,
                                       int frontier, int tokens, bool sparse, bool shared_small) {
    return protected_kv && allow_fresh && !verifying && frontier == 0 &&
           tokens >= 5 && tokens <= 32 && !sparse && shared_small;
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
