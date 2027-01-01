#pragma once

#include <atomic>
#include <cstdint>

namespace shifter_native::models::qwen4_moe {

// A bit is set at the native branch that launches the binding. The record
// describes paths submitted by this instance, including graph capture.
enum class FusedPath : unsigned {
    HcSerial,
    HcPipeline,
    HcPackedStages,
    HcLargeI8,
    HcLargeBf16,
    HcTokenA16,
    HcTokenA8,
    HcStaged,
    HcSeparate,
    HcInjection,
    GdnWideNative,
    GdnWideJoined,
    GdnPacked,
    GdnFused,
    GdnJoined,
    GdnSplit,
    GdnRotatedSplit,
    GdnReplay,
    GdnWindowChain,
    GdnBatch,
    GdnOutputNative,
    GdnOutputPacked,
    GdnOutputRotated,
    QkvNarrow,
    QkvDirect,
    QkvPrepared,
    QkvJoined,
    QkvSeparate,
    AttentionOutNative,
    IndexBf16Decode,
    IndexProtected,
    IndexInt8Blas,
    IndexBf16Blas,
    MoeNarrowA8,
    MoeNarrowA16,
    MoeToken,
    MoeSerial,
    MoeDirect,
    MoeGrouped,
    MoeBf16,
    MoeSharedNative,
    MoeSharedJoined,
    EngramFour,
    EngramBatch,
    EngramSeparate,
    QsaPaged,
    QsaFresh,
    QsaCachedVerify,
    QsaProtectedTiled,
    QsaCausal,
    QsaSelectedInt8,
    QsaSelectedTiled,
    QsaSelected,
    QsaProtectedWaves,
    QsaBf16Waves,
    RouterMma,
    RouterVectors,
    RouterBlas,
    MoeOverlap,
    MtpCatchUp,
    MoeCpuMiss,
    Count
};
static_assert(unsigned(FusedPath::Count) <= 64);

inline constexpr const char* kFusedPathNames[] = {
    "hyperconnection/serial-verifier",
    "hyperconnection/packed-pipeline",
    "hyperconnection/packed-stages",
    "hyperconnection/large-int8-up",
    "hyperconnection/large-bf16-up",
    "hyperconnection/token-a16-up",
    "hyperconnection/token-a8-up",
    "hyperconnection/staged-up",
    "hyperconnection/separate-up",
    "hyperconnection/overlapped-injection",
    "gdn/native-prefill-input",
    "gdn/joined-prefill-input",
    "gdn/fused-packed-decode-input",
    "gdn/fused-channel-decode-input",
    "gdn/joined-decode-input",
    "gdn/separate-input",
    "gdn/separate-shared-rotation",
    "gdn/batched-replay-record",
    "gdn/persistent-window-chain",
    "gdn/batched-recurrence",
    "gdn/native-prefill-output",
    "gdn/fused-decode-output",
    "gdn/rotated-output",
    "attention/qkv-a16-split",
    "attention/qkv-direct-prefill",
    "attention/qkv-prepared-slices",
    "attention/qkv-joined",
    "attention/qkv-separate",
    "attention/native-prefill-output",
    "index/bf16-decode",
    "index/protected-scores",
    "index/int8-blas",
    "index/bf16-blas",
    "moe/fused-narrow-a8",
    "moe/fused-narrow-a16",
    "moe/packed-token",
    "moe/serial-verifier",
    "moe/direct-packed-a8",
    "moe/grouped-packed-a8",
    "moe/routed-bf16",
    "moe/native-shared-gate-up",
    "moe/joined-shared-gate-up",
    "engram/fused-four-position",
    "engram/batched-projections",
    "engram/separate-projections",
    "qsa/shape-flexible-paged",
    "qsa/fresh-bf16",
    "qsa/protected-int8-cached-verify",
    "qsa/protected-int8-tiled",
    "qsa/causal-softmax",
    "qsa/selected-int8",
    "qsa/selected-tiled",
    "qsa/selected-partitioned",
    "qsa/protected-int8-waves",
    "qsa/bf16-waves",
    "moe/router-mma",
    "moe/router-batched-vectors",
    "moe/router-blas",
    "moe/overlapped-route-and-projection",
    "mtp/overlapped-catch-up",
    "moe/cpu-slot-miss",
};
static_assert(sizeof(kFusedPathNames) / sizeof(*kFusedPathNames) == unsigned(FusedPath::Count));

class BindingObservations {
public:
    void record(FusedPath path) noexcept {
        const auto bit = std::uint64_t(1) << unsigned(path);
        if (!(paths_.load(std::memory_order_relaxed) & bit))
            paths_.fetch_or(bit, std::memory_order_relaxed);
    }

    std::uint64_t snapshot() const noexcept { return paths_.load(std::memory_order_relaxed); }

private:
    std::atomic<std::uint64_t> paths_{0};
};

} // namespace shifter_native::models::qwen4_moe
