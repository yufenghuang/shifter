#include "shifter/recipes/shared/native/common/slot_directory.h"
#include "shifter/recipes/shared/native/common/expert_admission.h"

#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace shifter_native::slots;

void expect(bool value) {
    if (!value) throw std::runtime_error("unexpected slot directory result");
}

int main() {
    {
        ExpertAdmission admission;
        const int placement[]{1, -1, -1};
        const uint32_t selected[]{0, 1, 1, 2};
        bool keep[3]{};
        admission.classify(selected, placement, 1, keep);
        expect(keep[0] && !keep[1] && !keep[2]); // duplicate within a round stays cold
        admission.classify(selected, placement, 2, keep);
        expect(keep[1] && keep[2]);
        admission.classify(selected, placement, 19, keep);
        expect(keep[0] && !keep[1] && !keep[2]);
    }
    // Four keys, two slots: key 1 is cached in slot 0.
    SlotDirectory directory{{1, -1}, {5, 0}};
    std::array<int, 4> forward{-1, 0, -1, -1};
    auto next = forward;
    std::array<int, 2> owners{1, -1};
    std::array<bool, 4> needed{}, misses{};
    const std::array<int, 5> routes{1, 3, 2, 3, 1};  // duplicates count once
    mark_needed(routes, needed);
    auto result = assign_slots(directory, forward, next, owners, needed, misses, 2, 6);
    // Key 1 hits; key 2 takes the free slot; key 3 finds no slot that this step does not need.
    expect(result.hits == 1 && result.misses == 2);
    expect(next[1] == 0 && next[2] == 1 && next[3] == -1 && misses[2] && misses[3] && !misses[1]);
    expect(owners[0] == 1 && owners[1] == 2 && directory.last_used[0] == 6);
    // The current map is untouched until the caller publishes `next`.
    expect(forward[2] == -1);

    // Next step needs only key 3: the least recently used slot not needed now is evicted.
    directory.last_used = {6, 7};
    forward = next;
    std::array<bool, 4> only3{false, false, false, true}, misses3{};
    result = assign_slots(directory, forward, next, owners, only3, misses3, 2, 8);
    expect(result.misses == 1 && next[3] == 0 && next[1] == -1 && owners[0] == 3);

    bool bad = false;
    try { mark_needed(std::array<int, 1>{4}, needed); } catch (const std::runtime_error&) { bad = true; }
    expect(bad);

    std::vector<std::pair<int, int>> runs;
    const std::array<bool, 7> mask{true, true, false, true, true, true, false};
    for_each_run(7, [&](int k) { return mask[k]; }, [&](int first, int k) { return k - first < 2; },
                 [&](int first, int last) { runs.emplace_back(first, last); });
    expect(runs == std::vector<std::pair<int, int>>{{0, 2}, {3, 5}, {5, 6}});

    std::array<std::byte, 8> buffer{};
    StagingCursor staging(buffer.data(), buffer.size());
    expect(staging.take(5) == buffer.data() && staging.next() == buffer.data() + 5);
    bool exhausted = false;
    try { staging.take(4); } catch (const std::logic_error&) { exhausted = true; }
    expect(exhausted && staging.used() == 5);
}
