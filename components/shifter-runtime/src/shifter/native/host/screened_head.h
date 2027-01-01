#pragma once
// The screened output head of greedy verification, as recipes/target_head.py defines it for every backend: its plan, and when the copy is made.
#include <cstddef>

namespace shifter_native {
struct ScreenedHeadPlan {
    static constexpr int kColumns = 8;          // hidden rows of one pass (TargetHead.rows)
    static constexpr float kMargin = 10.0f;     // logits below the best approximate score (TargetHead.margin)
};

// What target_head.refusal asks. The copy is made where all of it holds; the report gives the reason otherwise.
struct ScreenedHeadState {
    int setting = 0, bits = 0;                  // of the packed head
    bool verifies = false, whole = false, on_card = false, experts_on_card = false, kernel = false;
    std::size_t needed = 0, room = 0, bytes = 0;    // bytes: what the copy and its scratch hold; 0 without a copy
    [[nodiscard]] bool eligible() const { return setting && verifies && whole && on_card && experts_on_card && kernel; }
    [[nodiscard]] bool fits() const { return eligible() && needed <= room; }
};
}
