#pragma once
#include <algorithm>
#include <chrono>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace shifter_native {
// Where a recipe's depth policy starts: milliseconds of a draft step, and of the rest of a round of 1, 2, .. rows.
struct DraftCosts {
    double draft_ms;
    std::vector<double> rounds;
};

// Adaptive draft length: keep a draft position only while it raises expected tokens per
// millisecond. Draft-head top-1 confidence maps to acceptance through decayed per-bin counts.
// Stopping depends only on the draft head, so speculative sampling stays exact.
struct DraftPolicy {
    static constexpr int kBins = 10;
    bool enabled = true;
    double draft_ms = 0;
    std::vector<double> round_ms;          // by width; entry 0 is unused
    double hits[kBins]{}, tries[kBins]{}, mean = 0.5;
    std::vector<int> bins;
    // Costs are measured unless speculative.depth_costs_ms pins them. A draft step costs the time
    // between consecutive readbacks of one round. The rest of a round, from one draft() call
    // to the next minus its steps, is fitted as base + slope * (width - 1) by decayed least
    // squares, held toward the starting table by a small ridge so one width cannot drift it.
    bool measured = true;
    using Clock = std::chrono::steady_clock;
    Clock::time_point round_start{}, readback{};
    int last_steps = 0, last_width = 0;
    double step_weight = 1, step_sum = 0, sums[5]{};  // weight, Σx, Σx², Σr, Σxr
    double prior_base = 0, prior_slope = 0, mean_x = 0, mean_xx = 0;  // of x = width - 1 over the table's widths
    // The estimates only learn from kept drafts: after this many rounds in a row that kept none, `refresh` keeps one.
    static constexpr int kRefreshRounds = 12;
    int empty_rounds = 0;
    // Rounds of one width say nothing about what a wider one costs, and rounds of one draft nothing about a draft step: after as
    // many of them in a row, `widen` keeps one more.
    int steady_rounds = 0, steady_width = 0;
    // Milliseconds a further token of the window may cost; a device with a known cost narrows it against skewed timings.
    double slope_min = 0, slope_max = std::numeric_limits<double>::infinity();
    explicit DraftPolicy(DraftCosts start) { adopt(start.draft_ms, start.rounds); }
    int widths() const { return int(round_ms.size()) - 1; }
    // speculative.adaptive_depth, speculative.depth_costs_ms (a draft step, then a round of each width of the recipe's table;
    // empty: measured) and the most drafts a round may keep. A longer round than the table lists starts on the table's slope.
    void configure(bool adaptive, const std::vector<double>& costs, int depth) {
        enabled = adaptive;
        if (!costs.empty()) {
            if (costs.size() != round_ms.size())
                throw std::invalid_argument("pinned draft costs need a draft step and rounds of 1 to " + std::to_string(widths()) + " rows");
            adopt(costs[0], {costs.begin() + 1, costs.end()});
            measured = false;
        }
        if (depth + 1 > widths()) {
            std::vector<double> rounds(round_ms.begin() + 1, round_ms.end());
            for (const double slope = prior_slope; int(rounds.size()) < depth + 1;) rounds.push_back(rounds.back() + slope);
            adopt(draft_ms, rounds);
        }
    }
    void adopt(double step, const std::vector<double>& rounds) {
        if (rounds.size() < 2 || !(step > 0) || std::any_of(rounds.begin(), rounds.end(), [](double ms) { return !(ms > 0); }))
            throw std::invalid_argument("draft costs need a positive draft step and positive rounds of at least two widths");
        draft_ms = step;
        round_ms.assign(1, 0.0);
        round_ms.insert(round_ms.end(), rounds.begin(), rounds.end());
        mean_x = mean_xx = 0;
        for (int x = 0; x < widths(); ++x) { mean_x += x; mean_xx += double(x) * x; }
        mean_x /= widths(); mean_xx /= widths();
        seed();
    }
    void seed() {
        step_weight = 1; step_sum = draft_ms;
        std::fill(std::begin(sums), std::end(sums), 0.0);
        for (int b = 0; b < kBins; ++b) { tries[b] = 4; hits[b] = 4 * (b + 0.5) / kBins; }
        prior_slope = (round_ms.back() - round_ms[1]) / (widths() - 1); prior_base = round_ms[1];
        for (int w = 1; w <= widths(); ++w) add_round(w, round_ms[w]);
    }
    static double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
    void add_round(int width, double rest) {
        constexpr double decay = 0.98;
        const double x = width - 1, values[5] = {1, x, x * x, rest, x * rest};
        for (int k = 0; k < 5; ++k) sums[k] = sums[k] * decay + values[k];
        constexpr double ridge = 0.5;
        const double s0 = sums[0] + ridge, s1 = sums[1] + ridge * mean_x, s2 = sums[2] + ridge * mean_xx;
        const double t0 = sums[3] + ridge * (prior_base + mean_x * prior_slope);
        const double t1 = sums[4] + ridge * (mean_x * prior_base + mean_xx * prior_slope);
        const double slope = std::clamp((s0 * t1 - s1 * t0) / (s0 * s2 - s1 * s1), slope_min, slope_max);
        const double base = (t0 - slope * s1) / s0;
        for (int w = 1; w <= widths(); ++w) round_ms[w] = base + slope * (w - 1);
    }
    // At each draft() call: the previous round's wall time, if it ran back to back.
    void begin_round() {
        if (!measured) return;
        const auto now = Clock::now();
        if (last_width > 0) {
            const double wall = ms(now - round_start), steps = draft_ms * last_steps;
            if (wall < 2.5 * (steps + round_ms[last_width])) add_round(last_width, wall - steps);
        }
        steady_rounds = last_width == steady_width ? steady_rounds + 1 : 0;
        steady_width = last_width;
        round_start = now; last_width = 0; last_steps = 0;
    }
    // `settled`: false while the step's kernels are still loaded or recorded, which later steps do not pay for.
    void step_done(int step, bool settled = true) {
        if (!measured) return;
        const auto now = Clock::now();
        if (step > 0 && settled) {
            const double cost = ms(now - readback);
            if (cost < 3 * draft_ms) {
                step_weight = step_weight * 0.98 + 1; step_sum = step_sum * 0.98 + cost;
                draft_ms = step_sum / step_weight;
            }
        }
        readback = now; last_steps = step + 1;
    }
    // Called once a round with whether it kept a draft. True: keep the first draft anyway, to measure again.
    bool refresh(bool kept) {
        if (kept || ++empty_rounds >= kRefreshRounds) {
            empty_rounds = 0;
            return !kept;
        }
        return false;
    }
    // Asked where a round would stop because a further draft looks too dear. True: keep one more, to measure its cost.
    bool widen() {
        if (steady_rounds < kRefreshRounds) return false;
        steady_rounds = 0;
        return true;
    }
    // The decision of one round, asked after each draft with the draft head's confidence in it. `keep`: verify this draft. `more`:
    // make the next one, if the round has room for it.
    struct Choice { bool keep, more; };
    double survival = 1, expected = 1;
    bool widened = false;
    void open() {
        bins.clear();
        survival = expected = 1;
        widened = false;
        begin_round();
    }
    // `one_always`: this engine's windows have two rows at least.
    Choice decide(int step, int count, float confidence, bool one_always = false) {
        const int b = bin(confidence);
        bins.push_back(b);
        if (!enabled) return {true, step + 1 < count};
        const double next = survival * acceptance(b), spent = draft_ms * (step + 1);
        const double with = spent + round_ms[step + 2], without = spent + round_ms[step + 1];
        const bool keep = widened || (expected + next) / with >= expected / without;
        if (!keep) {        // the first draft decides whether the round keeps any
            if (step == 0 && (one_always || refresh(false))) return {true, false};
            bins.pop_back();
            return {false, false};
        }
        if (step == 0) refresh(true);
        if (widened) return {true, false};
        survival = next; expected += next;
        if (step + 1 >= count) return {true, false};
        const double more = draft_ms * (step + 2) + round_ms[step + 3];
        return {true, (expected + survival * mean) / more > expected / with || (widened = widen())};
    }
    // The target took the first `accepted` drafts of the round.
    void settle(int accepted) {
        const int drafted = int(bins.size());
        for (int j = 0; j < std::min(accepted, drafted); ++j) observe(bins[j], true);
        if (accepted < drafted) observe(bins[accepted], false);
        bins.clear();
    }
    static int bin(float q) { return std::clamp(int(q * kBins), 0, kBins - 1); }
    double acceptance(int b) const { return hits[b] / tries[b]; }
    void observe(int b, bool hit) {
        constexpr double decay = 0.995;
        tries[b] = tries[b] * decay + 1; hits[b] = hits[b] * decay + hit;
        mean = mean * 0.99 + 0.01 * hit;
    }
};
}  // namespace shifter_native
