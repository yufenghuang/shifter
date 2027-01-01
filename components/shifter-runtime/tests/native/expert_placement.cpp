#include "shifter/regions/shared/experts/placement.h"

#include <cstdio>
#include <stdexcept>

using namespace shifter_native::experts::placement;

static void expect(bool value, const char* what) { if (!value) throw std::runtime_error(what); }

int main() try {
    using Slots = std::vector<int>;
    // Three layers of six experts and one the device does not own.
    const std::vector<Layer> layers{{{{10, 1}}}, {{{10, 1}}}, {}, {{{20, 1}}}};
    const std::vector<double> heat{1, 1, 1, 1, 1, 1,    9, 1, 0, 0, 0, 0,    5, 5, 5, 5, 5, 5,    4, 4, 4, 4, 4, 4};
    const auto share = shares(heat, 6);
    // Flat routes earn slots, concentrated ones do not. Larger experts cost more to miss, so their size does not count.
    expect(spread(layers, 6, 120, 1, share) == Slots({5, 1, 0, 3}), "slots by heat");
    expect(spread(layers, 6, 120, 1, heat) == Slots({1, 1, 0, 5}), "raw counts in one unit");
    expect(spread(layers, 6, 0, 1, heat) == Slots({1, 1, 0, 1}), "the floor");
    expect(spread(layers, 6, 100000, 1, heat) == Slots({6, 6, 0, 6}), "no layer has more slots than experts");
    auto scaled = heat;
    for (int e = 0; e < 6; ++e) scaled[e] *= 1024;
    expect(shares(scaled, 6) == share, "a layer observed for more tokens");
    // Spare slots come with a layer's first resident, and a limit holds.
    const std::vector<Layer> spares{{{{10, 1}}, 1}, {{{10, 1}}, 1}};
    expect(grow(spares, 6, {0, 0}, 50, {}) == Slots({2, 1}) && grow(spares, 6, {0, 0}, 19, {}) == Slots({0, 0}), "spare slots");
    expect(grow(spares, 6, {0, 0}, 1000, {}, Slots{2, 9}) == Slots({2, 6}), "limits");
    // Ties: fewer slots first, then the lower layer; without heat the same everywhere.
    const std::vector<Layer> equal{{{{10, 1}}}, {{{10, 1}}}, {{{10, 1}}}};
    expect(spread(equal, 6, 80, 0, {}) == Slots({3, 3, 2}), "ties");
    expect(grow(equal, 6, {4, 0, 0}, 50, {}) == Slots({4, 3, 2}), "growth from an uneven layout");
    // Pages: a slot that fits a mapped page is free, and the pages of all layers stay within the grant.
    const std::vector<Layer> paged{{{{10, 32}, {1, 32}}}, {{{10, 32}, {1, 32}}}};
    expect(bytes_for(paged[0], 3) == 64 && bytes_for(paged[0], 4) == 96, "whole pages");
    const auto slots = spread(paged, 6, 160, 0, {});
    expect(slots == Slots({6, 3}) && bytes_for(paged, slots) == 160, "a grant of pages");
    expect(missed_bytes(layers, 6, Slots{6, 1, 0, 3}, 2, heat) == 0.1 * 2 * 10 + 0.5 * 2 * 20, "missed bytes");

    // The loan: lent after steps that fit, taken back before the first that may stage.
    using Action = StagingLoan::Action;
    StagingLoan loan;
    for (int i = 1; i < StagingLoan::steps_before_lending; ++i) expect(loan.before_step(8, 64, 16) == Action::none, "lent too early");
    expect(loan.before_step(16, 64, 16) == Action::lend && loan.lent, "not lent");
    expect(loan.before_step(8, 64, 16) == Action::none, "lent twice");
    expect(loan.before_step(17, 64, 16) == Action::take_back && !loan.lent, "a step that may stage without its area");
    expect(loan.before_step(4000, 64, 16) == Action::none && loan.before_step(8, 64, 16) == Action::none, "lent between prompt chunks");
    StagingLoan full;       // a layer that holds every expert never stages
    for (int i = 0; i < StagingLoan::steps_before_lending; ++i) full.before_step(4000, 64, 64);
    expect(full.lent, "a step has no more distinct experts than the layer");
    return 0;
} catch (const std::exception& error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
