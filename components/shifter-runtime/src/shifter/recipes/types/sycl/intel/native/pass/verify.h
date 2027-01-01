#pragma once
// The launch list of one verification pass, from plain borrowed pointers. Building it asks the engine nothing, submits nothing and
// changes nothing: whoever fills VerifyState does that through the state's accessors (GdnState::native_state, gdn_step), and after
// the list has been submitted advances the frontiers once, also when the list is submitted again.
//
// Regions: the token entry, the Engram layer's rows, the taps and the head (head.h), the HyperConnections (mixer.h), the GDN and
// full-attention half layers (gdn.h, attention.h) and the experts' half layer (experts.h). A list is a whole pass only when
// missing_regions is empty; any other may be compared with a captured one region by region and must not be run as a pass.
#include "attention.h"
#include "experts.h"
#include "gdn.h"
#include "head.h"
#include "mixer.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace shifter_sycl::native::pass {

enum class TokenMixer : std::uint8_t { gdn, attention };

struct GdnHalf {
    GdnWeights weights;
    GdnWindow window;           // of gdn_step, with input, output, scales, epsilons, sigmoid and layer filled
};
struct AttentionHalf {
    AttentionWeights weights;
    AttentionWindow window;     // its table already filled (attention_table), before anything of the pass is launched
};
struct ExpertHalf {
    ExpertWeights weights;
    ExpertStep step;
};
struct MixerHalf {
    MixerWeights weights;
    MixerStep step;             // with its scratch; the steps of a pass may share one
};
struct TokenEntry {
    PackedRows embedding;       // [rows] rows of 2048
    float* residual = nullptr;
    PackedRows engram;          // [rows x heads] rows of `width`
    std::uint32_t heads = 0, width = 0;
    float* ngrams = nullptr;
};
struct EngramHalf {
    EngramWeights weights;
    EngramStep step;
};
struct TapStep {
    const float* hidden = nullptr;
    std::byte* ring = nullptr;
    std::uint32_t index = 0, frontier = 0;
};
struct HeadHalf {
    HeadWeights weights;
    HeadStep step;
};
struct VerifyLayer {
    TokenMixer mixer = TokenMixer::gdn;
    std::optional<EngramHalf> engram;       // of the layer that reads the Engram rows, in front of its first HyperConnection
    std::optional<MixerHalf> into_mixer;    // the HyperConnection in front of the token mixer
    std::optional<TapStep> tap;             // of a layer whose input the drafter reads
    std::optional<GdnHalf> gdn;             // of a gdn layer
    std::optional<AttentionHalf> attention; // of a full-attention layer
    std::optional<MixerHalf> into_experts;
    std::optional<ExpertHalf> experts;
};

struct VerifyState {
    int rows = 0;                           // 2 to 8, one sequence
    int engram_layer = -1;                  // the first layer that reads the Engram rows of the window
    std::optional<TokenEntry> entry;
    std::vector<VerifyLayer> layers;        // by target layer
    std::optional<HeadHalf> head;
    bool engram_rows_first = false;         // decode the Engram rows right behind the embeddings, as the present engine does
    float* gdn_scratch = nullptr;           // gdn_scratch_floats(rows), used again by every GDN layer
    float* attention_scratch = nullptr;     // the largest attention_scratch_floats of the layers, used again by each
    float* engram_scratch = nullptr;        // engram_scratch_floats(rows)
    float* head_scratch = nullptr;          // head_scratch_floats(rows)
    GdnForm gdn_form = GdnForm::split;
};

// Where the parts of the list begin. The launches in front of `engram` read no Engram row, so they can be submitted while the host
// still fills the rows.
struct VerifyMarks {
    std::size_t engram = 0;                 // index into `out` of the first launch that needs them: their decoding, in front of the Engram layer
                                            // (behind the embeddings with engram_rows_first)
};

// Empty: every region of this pass has its launches. Else what has none, one line a kind.
std::vector<std::string> missing_regions(const VerifyState& state);

// Appends the launches of the regions that exist, in the order of the present engine. Asks every layer first and throws
// std::invalid_argument, with nothing appended, when one of them cannot run here.
VerifyMarks build_verify_pass(const VerifyState& state, std::vector<Launch>& out);

}  // namespace shifter_sycl::native::pass
