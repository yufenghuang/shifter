#pragma once
// Whether a verification pass may run natively. One question, asked before the pass starts: is everything it reads on the card
// already? The native pass has no miss path: whatever needs one (a staged or host expert, a paged cache, an image prompt, a split
// model) sends the WHOLE pass to the present path, so neither path meets a case it was not built for.
#include <cstdint>

namespace shifter::qwen4_moe::sycl_native {

struct PassFacts {
    std::uint32_t rows = 0;                  // of the window
    std::uint32_t expert_banks_off_card = 0; // routed or shared expert operands in host memory, staged or cached in slots
    bool expert_residency_moving = false;    // a promotion or eviction is still to be published: the placement may change
    std::uint32_t caches_off_card = 0;       // attention KV layers or index states paged or in host memory
    bool gdn_state_off_card = false;
    bool image_prompt = false;               // positions or rows that are not the text's
    bool split_model = false;                // a layer stage, or layers of this model on another device
    bool sampled = false;                    // the head keeps candidates for a sampler (not only the best token)
    bool repeatable = false;                 // the pass overwrites nothing that it reads (a pass that misses is run again)
    std::uint32_t sequences = 1;
};

constexpr std::uint32_t verify_rows_min = 2, verify_rows_max = 8;

// Null: run natively. Else why the present path takes the pass.
constexpr const char* present_path_reason(const PassFacts& f) {
    if (f.rows < verify_rows_min || f.rows > verify_rows_max) return "window width";
    if (f.sequences != 1) return "several sequences";
    if (f.split_model) return "split model";
    if (f.image_prompt) return "image prompt";
    if (f.sampled) return "sampled window";
    if (!f.repeatable) return "pass not repeatable";
    if (f.expert_banks_off_card) return "experts off the card";
    if (f.expert_residency_moving) return "expert placement still changing";
    if (f.caches_off_card) return "attention cache off the card";
    if (f.gdn_state_off_card) return "GDN state off the card";
    return nullptr;
}

}  // namespace shifter::qwen4_moe::sycl_native
