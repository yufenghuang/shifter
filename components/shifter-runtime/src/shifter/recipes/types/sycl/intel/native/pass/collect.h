#pragma once
// SHIFTER_NATIVE_VERIFY=1: the engine's host code (plain C++, no SYCL) notes, beside a pass of the present path, what each region
// of it works on; report() then builds the native launch list (verify.h) from those pointers. Nothing is submitted. One object a
// pass, owned by the card's store.
#include "gdn_types.h"

#include <memory>
#include <string>
#include <vector>

namespace shifter_sycl::native::pass {

struct CollectedProjection {
    const std::byte *codes = nullptr, *scales = nullptr, *signs = nullptr;     // the bank from its first row; signs null: none
    std::uint32_t first = 0;
};
struct CollectedMixer {             // MixerWeights and MixerStep of mixer.h
    CollectedProjection down, inject, up;
    const float* gain = nullptr;
    float epsilon = 0;
    std::uint32_t bits = 0;
    float* residual = nullptr;
    const float *pending = nullptr, *pending_gates = nullptr;
    float *hidden = nullptr, *gates = nullptr;
    std::byte* scratch = nullptr;   // mixer_scratch_size(rows)
};
struct CollectedExperts {           // ExpertWeights and ExpertStep of experts.h; all of it on the card
    const std::byte *gate = nullptr, *up = nullptr, *down = nullptr, *shared = nullptr, *aux = nullptr, *router_plane = nullptr;
    std::uint32_t gate_bits = 0, down_bits = 0, shared_bits = 0;
    std::uint64_t gate_expert_bytes = 0, down_expert_bytes = 0, aux_bytes = 0;
    const float* hidden = nullptr;
    float* result = nullptr;
    std::uint32_t* scratch = nullptr;       // expert_scratch_size()
};
struct CollectedRows { const std::byte* rows = nullptr; const std::uint32_t* gains = nullptr; std::uint32_t stride = 0; };        // PackedRows of head.h
struct CollectedEntry {             // TokenEntry of verify.h
    CollectedRows embedding, engram;
    std::uint32_t streams = 0, columns = 0, heads = 0, width = 0;
    float *residual = nullptr, *ngrams = nullptr;
};
struct CollectedSlice { const std::byte* rows = nullptr; std::uint32_t first = 0, count = 0; };     // rows of a BF16 bank, in order
struct CollectedAttention {         // AttentionWeights and AttentionWindow of attention.h; all weights on the card
    CollectedProjection qg, k, v, output;       // signs of qg (the same for k and v) and of the output
    std::uint32_t bits = 0;
    const float *q_gain = nullptr, *k_gain = nullptr, *index_q_gain = nullptr;
    const std::byte* index_k_gain = nullptr;
    std::vector<CollectedSlice> index;
    const float* input = nullptr;
    float* output_rows = nullptr;
    std::uint32_t* cache = nullptr;
    const std::uint32_t* pages = nullptr;
    std::byte *ring = nullptr, *keys = nullptr;
    std::uint32_t* key_scales = nullptr;
    std::uint32_t capacity = 0, ring_rows = 0, frontier = 0, rotary = 0, index_rotary = 0, ratio = 0, budget = 0, split_chunk = 0, tree = 0;
    float theta = 0, epsilon = 0, index_theta = 0, index_epsilon = 0;
    std::uint32_t* table = nullptr;             // [rows][4], host memory that the card reads: filled by Collected::attention
};
struct CollectedEngram {            // EngramWeights and EngramStep of head.h; all weights on the card
    std::uint32_t columns = 0, taps = 0, dilation = 0;
    std::vector<CollectedSlice> key, value;
    const float *key_gain = nullptr, *query_gain = nullptr, *conv_gain = nullptr, *filter = nullptr;
    float* residual = nullptr;
    const float *pending = nullptr, *pending_gates = nullptr, *ngrams = nullptr, *history = nullptr;
    float *history_after = nullptr, *snapshots = nullptr;
    float epsilon = 0;
    std::uint32_t tree = 0;
};
struct CollectedHeadMix {           // the last HyperConnection
    CollectedProjection down, up;
    const float* gain = nullptr;
    float epsilon = 0;
    std::uint32_t bits = 0;
    float* residual = nullptr;
    const float *pending = nullptr, *pending_gates = nullptr;
};
struct CollectedOutput {            // the output head behind it
    CollectedProjection rows;
    std::uint32_t vocab = 0, bits = 0;
    float* logits = nullptr;
};

std::size_t attention_scratch_size(const CollectedAttention& attention, int rows);     // bytes; 0: a geometry that has none
std::size_t engram_scratch_size(int rows);      // bytes
std::size_t head_scratch_size(int rows);        // bytes
std::size_t mixer_scratch_size(int rows);       // bytes
std::size_t gdn_scratch_size(int rows);         // bytes
std::size_t expert_scratch_size();              // bytes

class Collected {
public:
    Collected(int rows, int layers, int engram_layer);
    ~Collected();
    int rows() const;
    void layer(int layer);                      // what follows belongs to it; outside 0 .. layers: nothing is noted
    bool in_layer() const;
    void hole(const std::string& what);
    void gdn(const GdnWeights& weights, const GdnWindow& window, float* scratch);      // window.layer is set here
    void mixer(const CollectedMixer& mixer);    // the layer's first is the one into the token mixer, its second into the experts
    void experts(const CollectedExperts& experts);
    // The regions around the layers. entry, head_mix, output and argmax belong to no layer.
    void entry(const CollectedEntry& entry);
    void attention(const CollectedAttention& attention, float* scratch);
    void engram(const CollectedEngram& engram, float* scratch);
    void tap(const float* hidden, std::byte* ring, std::uint32_t index, std::uint32_t frontier);
    void head_mix(const CollectedHeadMix& mix);
    void output(const CollectedOutput& output, float* scratch);
    void argmax(std::uint32_t* chosen);         // host memory that the card writes
    std::string report() const;                 // builds the list: holes, missing regions, launches by name

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace shifter_sycl::native::pass
