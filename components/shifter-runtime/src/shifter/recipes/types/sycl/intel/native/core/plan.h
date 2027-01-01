#pragma once
// The run plan of a pass: what each launch depends on, how it should be held, and which readers run ahead. No SYCL. check() is the gate in front of
// a run: a plan that the launches' ranges do not allow never reaches the card.
#include "ledger.h"
#include "writers.h"

#include <string>

namespace shifter_sycl::native {

struct Step { After after = After::issued; std::optional<Hold> hold; };

// Empty: allowed. Else what is wrong. `steps` may be shorter than `works` (the rest: After::issued, held as the ledger chooses).
// readers: {launch it goes behind, its work}.
inline std::string check(const std::vector<const Work*>& works, const std::vector<Step>& steps, const std::vector<std::pair<std::uint32_t, const Work*>>& readers) {
    const auto name = [&](std::size_t n) { return std::to_string(n) + " (" + works[n]->name + ")"; };
    if (steps.size() > works.size()) return "more steps than launches";
    std::int64_t behind = -1;                                                    // of the launch in front; a join: the launch itself
    for (std::size_t n = 0; n < works.size(); ++n) {
        const Step s = n < steps.size() ? steps[n] : Step{};
        const bool join = s.hold == Hold::join || (n && works[n]->shape.registers != works[n - 1]->shape.registers);
        if (s.hold == Hold::wait && !works[n]->waits) return "launch " + name(n) + " cannot wait";
        if (s.after == After::issued || join) behind = std::int64_t(n) - 1;
        for (std::int64_t m = behind + 1; m < std::int64_t(n); ++m)
            if (!independent(*works[n], *works[std::size_t(m)])) return "launch " + name(n) + " may not run beside launch " + name(std::size_t(m));
        if (join) behind = std::int64_t(n);
    }
    // Nothing waits for a reader and it waits for nothing: what it reads must not be written by any launch of the pass, and what it writes (a log of
    // its times) must not be touched by any.
    std::uint32_t last = 0;
    for (const auto& [at, w] : readers) {
        if (at >= works.size() || at < last) return "readers out of order";
        last = at;
        if (w->ranges.empty()) return "a reader without ranges";
        for (const auto& r : w->ranges) {
            const bool log = r.access == Access::write && r.kind == Kind::state;
            if (!log && (r.access != Access::read || r.kind != Kind::weight || !r.resident)) return "a reader may only read resident weights";
            for (std::size_t n = 0; n < works.size(); ++n)
                for (const auto& x : works[n]->ranges)
                    if ((log || x.access != Access::read) && overlap(x, r)) return "the reader behind launch " + name(at) + " touches what launch " + name(n) + (log ? " uses" : " writes");
        }
    }
    return {};
}

// The end of a pass in another order: every byte must have been written last by the launch that wrote it last in the recorded order (cache, recurrent
// state, index and outputs are read by nothing again in the pass, so no read says so). order is a permutation. Empty: so it is.
inline std::string check_last_writers(const std::vector<const Work*>& works, const std::vector<std::uint32_t>& order) {
    Writers recorded, moved;
    const auto write = [](Writers& to, const Work& w, std::uint32_t n) {
        for (const Range& r : w.ranges)
            if (r.access != Access::read && r.bytes) {
                const auto begin = reinterpret_cast<std::uintptr_t>(r.at);
                to.write(begin, begin + r.bytes, int(n));
            }
    };
    for (std::uint32_t n = 0; n < works.size(); ++n) write(recorded, *works[n], n);
    for (const auto n : order) write(moved, *works[n], n);
    std::string wrong;
    recorded.all([&](std::uintptr_t begin, std::uintptr_t end, int writer) {
        moved.each(begin, end, [&](std::uintptr_t, std::uintptr_t, int other) {
            if (wrong.empty() && other != writer)
                wrong = "launch " + std::to_string(writer) + " (" + works[std::size_t(writer)]->name + ") no longer writes last what it did" +
                        (other < 0 ? "" : ": launch " + std::to_string(other) + " (" + works[std::size_t(other)]->name + ") does");
        });
    });
    return wrong;
}

// Another order of the same launches: order[k] is the launch (its place in `works`) that goes at place k. Empty: allowed. A launch may pass another only if
// neither writes what the other touches; so every read finds what it found before, and the last writer of every byte stays the last.
inline std::string check_order(const std::vector<const Work*>& works, const std::vector<std::uint32_t>& order) {
    if (order.size() != works.size()) return "an order of " + std::to_string(order.size()) + " launches for " + std::to_string(works.size());
    std::vector<bool> seen(works.size(), false);
    for (const auto n : order) {
        if (n >= works.size() || seen[n]) return "an order that is no permutation";
        seen[n] = true;
    }
    if (const auto wrong = check_last_writers(works, order); !wrong.empty()) return wrong;
    for (std::size_t k = 0; k < order.size(); ++k)
        for (std::size_t j = k + 1; j < order.size(); ++j)
            if (order[j] < order[k] && !independent(*works[order[j]], *works[order[k]]))
                return "launch " + std::to_string(order[k]) + " (" + works[order[k]]->name + ") may not pass launch " + std::to_string(order[j]) + " (" + works[order[j]]->name + ")";
    return {};
}

}  // namespace shifter_sycl::native
