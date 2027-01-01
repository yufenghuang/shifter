#pragma once

#include <rocprofiler-sdk-roctx/roctx.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace shifter_native::nvtx {

enum class Category : std::uint32_t {
    Runtime = 1,
    Prefill,
    Decode,
    Mtp,
    DFlash,
    Attention,
    Gdn,
    PostMixer,
    Moe,
    Control,
    Graph,
    Vision,
    Scoring,
};

enum class Name : std::size_t {
    Generate,
    Prefill,
    Decode,
    EngineBoundary,
    ProgramSubmit,
    DeviceWait,
    ProgramPost,
    EngineCommitOutput,
    EngineMaintenance,
    StatsPublication,
    DecodeMtpRound,
    DecodeOrdinaryRound,
    DecodeMtpSubmit,
    DecodeMtpWait,
    DecodeDFlashRound,
    DecodeDFlashSubmit,
    DecodeDFlashWait,
    DecodeOrdinarySubmit,
    DecodeOrdinaryWait,
    PrefillMtpChunk,
    PrefillLayerFull,
    VerifyLayerFull,
    PrefillAttention,
    VerifyAttention,
    PrefillPostMixer,
    VerifyPostMixer,
    PrefillLayerGdn,
    VerifyLayerGdn,
    PrefillGdn,
    VerifyGdn,
    PrefillChunk,
    TopkSoftmaxSwiGLUMoe,
    RoutedSwiGLU,
    TopkSoftmaxRoute,
    MoeInputWait,
    MoeCpu,
    MoeCpuCompute,
    TextLayer,
    PlePrepare,
    PleWait,
    EngineLoad,
    FrontendPrepare,
    Score,
    ControlBatch,
    CudaGraphPrepare,
    CudaGraphCapture,
    CudaGraphInstantiate,
    CudaGraphUpdate,
    CudaGraphUpload,
    CudaGraphLaunch,
    DecodeEager,
    VisionEncode,
    VisionPatchEmbedding,
    VisionLayer,
    VisionAttention,
    VisionMlp,
    VisionMerge,
    MtpForward,
    MtpProposal,
    DecodeMtpTarget,
    DecodeMtpDraft,
    DFlashContextAppend,
    DFlashProposal,
    DFlashLayer,
    DFlashAttention,
    DFlashMlp,
    DecodeDFlashTarget,
    Count,
};

[[nodiscard]] inline std::uint32_t color(Category category) noexcept {
    switch (category) {
    case Category::Runtime:
        return 0xff4c78a8u;
    case Category::Prefill:
        return 0xff59a14fu;
    case Category::Decode:
        return 0xfff28e2bu;
    case Category::Mtp:
        return 0xffb279a2u;
    case Category::DFlash:
        return 0xffaf7aa1u;
    case Category::Attention:
        return 0xff76b7b2u;
    case Category::Gdn:
        return 0xffe15759u;
    case Category::PostMixer:
        return 0xffedc948u;
    case Category::Moe:
        return 0xffb07aa1u;
    case Category::Control:
        return 0xff9c9c9cu;
    case Category::Graph:
        return 0xff79706eu;
    case Category::Vision:
        return 0xff86bcb6u;
    case Category::Scoring:
        return 0xffff9da7u;
    }
    return 0xff9c9c9cu;
}

[[nodiscard]] inline const char* registered_message(Name name) noexcept {
    static constexpr auto names = std::to_array<const char*>({
        "generate",
        "prefill",
        "decode",
        "engine.boundary",
        "program.submit",
        "device.wait",
        "program.post",
        "engine.commit_output",
        "engine.maintenance",
        "engine.stats_publication",
        "decode.mtp_round",
        "decode.ordinary_round",
        "decode.mtp.submit",
        "decode.mtp.wait",
        "decode.dflash_round",
        "decode.dflash.submit",
        "decode.dflash.wait",
        "decode.ordinary.submit",
        "decode.ordinary.wait",
        "prefill.mtp_chunk",
        "prefill.layer.full",
        "verify.layer.full",
        "prefill.attention",
        "verify.attention",
        "prefill.post_mixer",
        "verify.post_mixer",
        "prefill.layer.gdn",
        "verify.layer.gdn",
        "prefill.gdn",
        "verify.gdn",
        "prefill.chunk",
        "moe.topk_softmax_swiglu_moe",
        "moe.routed_swiglu",
        "moe.topk_softmax_route",
        "moe.input_wait",
        "moe.cpu",
        "moe.cpu.compute",
        "text.layer",
        "ple.prepare",
        "ple.wait",
        "engine.load",
        "frontend.prepare",
        "score",
        "engine.control_batch",
        "cuda_graph.prepare",
        "cuda_graph.capture",
        "cuda_graph.instantiate",
        "cuda_graph.update",
        "cuda_graph.upload",
        "cuda_graph.launch",
        "decode.eager",
        "vision.encode",
        "vision.patch_embedding",
        "vision.layer",
        "vision.attention",
        "vision.mlp",
        "vision.merge",
        "mtp.forward",
        "mtp.proposal",
        "decode.mtp.target",
        "decode.mtp.draft",
        "dflash.context_append",
        "dflash.proposal",
        "dflash.layer",
        "dflash.attention",
        "dflash.mlp",
        "decode.dflash.target",
    });
    static_assert(names.size() == static_cast<std::size_t>(Name::Count));
    return names[static_cast<std::size_t>(name)];
}

// roctx ranges carry only a message; category and payload are kept in the API for parity
// with the CUDA build's NVTX ranges.
class ScopedRange {
public:
    explicit ScopedRange(Name name, Category, std::uint64_t = 0) noexcept {
        roctxRangePushA(registered_message(name));
    }

    ScopedRange(const ScopedRange&)            = delete;
    ScopedRange& operator=(const ScopedRange&) = delete;
    ScopedRange(ScopedRange&&)                 = delete;
    ScopedRange& operator=(ScopedRange&&)      = delete;

    ~ScopedRange() noexcept { roctxRangePop(); }
};

// Process ranges can begin and end on different threads. Use this only for ownership lifetimes;
// nested execution phases belong on ScopedRange so their stack hierarchy remains explicit.
class ScopedAsyncRange {
public:
    explicit ScopedAsyncRange(Name name, Category, std::uint64_t = 0) noexcept
        : id_(roctxRangeStartA(registered_message(name))) {}

    ScopedAsyncRange(const ScopedAsyncRange&)            = delete;
    ScopedAsyncRange& operator=(const ScopedAsyncRange&) = delete;
    ScopedAsyncRange(ScopedAsyncRange&&)                 = delete;
    ScopedAsyncRange& operator=(ScopedAsyncRange&&)      = delete;

    ~ScopedAsyncRange() noexcept { roctxRangeStop(id_); }

private:
    roctx_range_id_t id_{};
};

} // namespace shifter_native::nvtx
