#include "verify.h"

#include <stdexcept>

namespace shifter_sycl::native::pass {
namespace {

void require(bool holds, std::size_t layer, const char* what) {
    if (!holds) throw std::invalid_argument("native verify: layer " + std::to_string(layer) + ": " + what);
}

}  // namespace

std::vector<std::string> missing_regions(const VerifyState& s) {
    std::size_t attention = 0, gdn = 0, experts = 0, mixers = 0;
    std::vector<std::string> missing;
    if (!s.entry) missing.push_back("token entry");
    if (s.engram_layer >= 0 && (std::size_t(s.engram_layer) >= s.layers.size() || !s.layers[std::size_t(s.engram_layer)].engram)) missing.push_back("Engram layer");
    if (!s.head) missing.push_back("head");
    for (const auto& layer : s.layers) {
        attention += layer.mixer == TokenMixer::attention && !layer.attention;
        gdn += layer.mixer == TokenMixer::gdn && !layer.gdn;
        experts += !layer.experts;
        mixers += !layer.into_mixer + !layer.into_experts;
    }
    if (mixers) missing.push_back("HyperConnections: " + std::to_string(mixers) + " sides");
    if (attention) missing.push_back("attention: " + std::to_string(attention) + " layers");
    if (gdn) missing.push_back("GDN weights or state: " + std::to_string(gdn) + " layers");
    if (experts) missing.push_back("experts: " + std::to_string(experts) + " layers");
    return missing;
}

VerifyMarks build_verify_pass(const VerifyState& s, std::vector<Launch>& out) {
    if (s.rows < 2 || s.rows > int(kGdnRows)) throw std::invalid_argument("native verify: window width");
    for (std::size_t i = 0; i < s.layers.size(); ++i) {
        const auto& layer = s.layers[i];
        for (const auto* side : {&layer.into_mixer, &layer.into_experts})
            if (*side) require((*side)->step.rows == s.rows && mixer_supported((*side)->weights, (*side)->step), i, "HyperConnection not supported");
        if (layer.engram)
            require(int(i) == s.engram_layer && s.engram_scratch && layer.engram->step.rows == s.rows && engram_supported(layer.engram->weights, layer.engram->step), i,
                    "Engram layer not supported");
        if (layer.tap) require(layer.tap->hidden && layer.tap->ring && layer.tap->index < kTapLayers, i, "tap not supported");
        if (layer.gdn) {
            require(layer.mixer == TokenMixer::gdn && s.gdn_scratch, i, "a GDN half layer without its place");
            require(layer.gdn->window.rows == s.rows && gdn_supported(layer.gdn->weights, layer.gdn->window), i, "GDN not supported");
        }
        if (layer.attention) {
            require(layer.mixer == TokenMixer::attention && s.attention_scratch, i, "an attention half layer without its place");
            require(layer.attention->window.rows == s.rows && attention_supported(layer.attention->weights, layer.attention->window), i,
                    "attention not supported");
        }
        if (layer.experts)
            require(layer.experts->step.rows == s.rows && experts_supported(layer.experts->weights, s.rows), i, "experts not supported");
    }
    if (s.entry && (!s.entry->residual || !s.entry->ngrams || !s.entry->heads || !packed_rows_supported(s.entry->embedding, kStreamWidth) ||
                    !packed_rows_supported(s.entry->engram, s.entry->width)))
        throw std::invalid_argument("native verify: token entry not supported");
    if (s.head && (!s.head_scratch || s.head->step.rows != s.rows || !head_supported(s.head->weights, s.head->step)))
        throw std::invalid_argument("native verify: head not supported");
    VerifyMarks marks;
    const auto decode_engram = [&] {
        marks.engram = out.size();
        if (s.entry) engram_rows(s.entry->engram, s.entry->heads, s.entry->width, s.entry->ngrams, s.rows, s.engram_layer, out);
    };
    if (s.entry) token_embedding(s.entry->embedding, s.entry->residual, s.rows, out);
    if (s.engram_rows_first) decode_engram();
    for (std::size_t i = 0; i < s.layers.size(); ++i) {
        const auto& layer = s.layers[i];
        if (int(i) == s.engram_layer && !s.engram_rows_first) decode_engram();
        if (layer.engram) engram(layer.engram->weights, layer.engram->step, s.engram_scratch, out);
        if (layer.into_mixer) mixer(layer.into_mixer->weights, layer.into_mixer->step, out);
        if (layer.tap) tap(layer.tap->hidden, layer.tap->ring, layer.tap->index, layer.tap->frontier, s.rows, int(i), out);
        if (layer.gdn) gdn(layer.gdn->weights, layer.gdn->window, s.gdn_scratch, out, s.gdn_form);
        if (layer.attention) attention(layer.attention->weights, layer.attention->window, s.attention_scratch, out);
        if (layer.into_experts) mixer(layer.into_experts->weights, layer.into_experts->step, out);
        if (layer.experts) experts(layer.experts->weights, layer.experts->step, out);
    }
    if (s.head) head(s.head->weights, s.head->step, s.head_scratch, out);
    return marks;
}

}  // namespace shifter_sycl::native::pass
