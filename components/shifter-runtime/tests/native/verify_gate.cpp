#include "shifter/recipes/shifter/qwen4_moe/sycl_native/execution/verify_gate.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

using namespace shifter::qwen4_moe::sycl_native;

namespace {
int failures = 0;
void expect(PassFacts f, const char* reason, int line) {
    const char* got = present_path_reason(f);
    if ((got == nullptr) != (reason == nullptr) || (got && std::strcmp(got, reason))) {
        std::printf("line %d: got %s, expected %s\n", line, got ? got : "native", reason ? reason : "native");
        ++failures;
    }
}
}  // namespace

int main() {
    const PassFacts ready{.rows = 4, .repeatable = true};
    expect(ready, nullptr, __LINE__);
    for (const std::uint32_t rows : {2u, 8u}) { auto f = ready; f.rows = rows; expect(f, nullptr, __LINE__); }
    for (const std::uint32_t rows : {0u, 1u, 9u}) { auto f = ready; f.rows = rows; expect(f, "window width", __LINE__); }
    { auto f = ready; f.sequences = 2; expect(f, "several sequences", __LINE__); }
    { auto f = ready; f.split_model = true; expect(f, "split model", __LINE__); }
    { auto f = ready; f.image_prompt = true; expect(f, "image prompt", __LINE__); }
    { auto f = ready; f.sampled = true; expect(f, "sampled window", __LINE__); }
    { auto f = ready; f.repeatable = false; expect(f, "pass not repeatable", __LINE__); }
    { auto f = ready; f.expert_banks_off_card = 1; expect(f, "experts off the card", __LINE__); }
    { auto f = ready; f.expert_residency_moving = true; expect(f, "expert placement still changing", __LINE__); }
    { auto f = ready; f.caches_off_card = 1; expect(f, "attention cache off the card", __LINE__); }
    { auto f = ready; f.gdn_state_off_card = true; expect(f, "GDN state off the card", __LINE__); }
    static_assert(present_path_reason(PassFacts{.rows = 4, .repeatable = true}) == nullptr);
    return failures != 0;
}
