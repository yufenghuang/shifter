#include "shifter/recipes/shared/native/common/draft_policy.h"
#include "shifter/recipes/shifter/qwen4_moe/draft_costs.h"

#include <cmath>
#include <string>


using shifter_native::DraftCosts;
using shifter_native::DraftPolicy;
using shifter_native::models::qwen4_moe::draft_costs;

void expect(bool value) {
    if (!value) throw std::runtime_error("unexpected draft policy result");
}

// How many of `depth` drafts of one confidence a round keeps, and what it then teaches the policy about a device.
int round(DraftPolicy& p, int depth, double confidence, double base, double slope) {
    double survival = 1, expected = 1;
    int kept = 0;
    for (; kept < depth; ++kept) {
        const double next = survival * p.acceptance(DraftPolicy::bin(float(confidence)));
        const double with = p.draft_ms * (kept + 1) + p.round_ms.at(kept + 2), without = p.draft_ms * (kept + 1) + p.round_ms.at(kept + 1);
        if ((expected + next) / with < expected / without) break;
        survival = next; expected += next;
    }
    p.add_round(kept + 1, base + slope * kept);
    return kept;
}

template<class Call> void refused(Call call, const std::string& what) {
    try { call(); } catch (const std::invalid_argument& error) {
        expect(std::string(error.what()).find(what) != std::string::npos);
        return;
    }
    expect(false);
}

// Decisions of the policy that was fixed to the four widths of Qwen4, recorded before the table became the recipe's.
void qwen4_decisions() {
    DraftPolicy p(draft_costs());
    p.configure(true, {}, 3);
    std::string kept;
    for (int i = 0; i < 96; ++i) kept += char('0' + round(p, 3, 0.35 + 0.1 * (i % 7), i < 48 ? 5 : 9, i < 48 ? 2.5 : 0.4));
    expect(kept == "122323300112330111233011123301112330111233011123301122331112333111233311223331122333112333312233");
}

// Another model: up to six drafts, dear draft steps, other round costs. No part of the policy knows its geometry.
void other_geometry() {
    const DraftCosts deep{2.0, {30, 31, 32, 33, 34, 35, 36}};
    DraftPolicy cheap(deep);
    cheap.configure(true, {}, 6);
    expect(cheap.widths() == 7 && std::abs(cheap.round_ms[7] - 36) < 1e-6);
    for (int i = 0; i < 200; ++i) round(cheap, 6, 0.95, 30, 1);
    expect(round(cheap, 6, 0.95, 30, 1) == 6);
    DraftPolicy dear(deep);
    dear.configure(true, {}, 6);
    for (int i = 0; i < 200; ++i) dear.add_round(1 + i % 7, 30 + 60 * (i % 7));
    expect(round(dear, 6, 0.95, 30, 60) == 0);
    expect(round(cheap, 6, 0.95, 30, 1) == 6);              // what one target measured says nothing about another
    // Two widths are the smallest table; a deeper round than the table starts on its slope.
    DraftPolicy small(DraftCosts{1, {10, 12}});
    small.configure(true, {}, 5);
    expect(small.widths() == 6 && std::abs(small.round_ms[6] - 20) < 1e-6);
    // Pinned costs list the widths of the recipe's table, and measurements do not replace them.
    DraftPolicy pinned(DraftCosts{1, {10, 12}});
    pinned.configure(true, {2, 8, 9}, 1);
    expect(!pinned.measured && pinned.draft_ms == 2 && std::abs(pinned.round_ms[2] - 9) < 1e-6);
    refused([&] { pinned.configure(true, {0.4, 4, 5, 5.5, 6}, 1); }, "rounds of 1 to 2 rows");
    refused([] { DraftPolicy(DraftCosts{1, {10}}); }, "at least two widths");
    refused([] { DraftPolicy(DraftCosts{0, {10, 12}}); }, "positive draft step");
    refused([&] { pinned.configure(true, {1, 5, -1}, 1); }, "positive rounds");
}

int main() {
    qwen4_decisions();
    other_geometry();
    DraftPolicy policy(draft_costs());
    // Slow rounds, as with a cold expert cache, make every further token look too dear to verify.
    for (int i = 0; i < 40; ++i) policy.add_round(1 + i % 4, 10 + 15 * (i % 4));
    const double confident = policy.acceptance(DraftPolicy::kBins - 1);
    expect((1 + confident) / (policy.draft_ms + policy.round_ms[2]) < 1 / (policy.draft_ms + policy.round_ms[1]));
    // Rounds that keep no draft still measure one now and then, so a warm cache is noticed.
    int kept = 0;
    for (int i = 0; i < 60 * DraftPolicy::kRefreshRounds; ++i) {
        const bool measure = policy.refresh(false);
        kept += measure;
        policy.add_round(measure ? 2 : 1, measure ? 11 : 10);
    }
    expect(kept == 60);
    expect((1 + confident) / (policy.draft_ms + policy.round_ms[2]) > 1 / (policy.draft_ms + policy.round_ms[1]));
    // A round that keeps its drafts starts the count again.
    for (int i = 0; i < 100; ++i) expect(!policy.refresh(i % 4 == 0));
    // Rounds of one width measure a wider one now and then.
    DraftPolicy steady(draft_costs());
    int wider = 0;
    for (int i = 0; i < 10 * (DraftPolicy::kRefreshRounds + 2); ++i) {
        steady.begin_round();
        const bool more = steady.widen();
        wider += more;
        steady.last_width = 2 + more;
    }
    expect(wider >= 8 && wider <= 10);
    // Draft steps that were slow at the start hold a program at one draft a round, and only a second draft measures a step.
    // Without `widen` that never happens again; with it the policy goes back to four rows.
    const auto settle = [](bool explore) {
        DraftPolicy p(draft_costs());
        p.step_weight = 4; p.step_sum = 4 * (p.draft_ms = 4);
        int width = 0;
        for (int round = 0; round < 600; ++round) {
            p.steady_rounds = width == p.steady_width ? p.steady_rounds + 1 : 0;
            p.steady_width = width;
            double survival = 0.95, expected = 1.95;
            for (width = 2; width < 4; ++width) {
                const double with = p.draft_ms * width + p.round_ms[width + 1], without = p.draft_ms * (width - 1) + p.round_ms[width];
                const bool worth = (expected + survival * 0.95) / with > expected / without;
                if (!worth) { width += explore && p.widen(); break; }
                survival *= 0.95; expected += survival;
            }
            for (int step = 1; step < width - 1; ++step) {
                p.step_weight = p.step_weight * 0.98 + 1; p.step_sum = p.step_sum * 0.98 + 0.36;
                p.draft_ms = p.step_sum / p.step_weight;
            }
            p.add_round(width, 4.2 + 0.6 * (width - 1) + (0.36 - p.draft_ms) * (width - 1));
        }
        return width;
    };
    expect(settle(false) == 2);
    expect(settle(true) == 4);
    // A device's known cost of a token bounds the fit.
    policy.slope_max = 0.5;
    policy.add_round(4, 100);
    expect(policy.round_ms[2] - policy.round_ms[1] <= 0.5 + 1e-9);
}
