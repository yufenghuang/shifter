#pragma once
// Can weight readers keep a chained pass from going on? The argument, and a card that does its worst to refute it. No device.
//
// 1. Progress. Every submission (main launch or reader) has a place in one ring. A main launch depends on earlier places only: lane order, an event, the
//    count of launches 0 .. behind, or the ring's stall, which waits for what runs already. A reader depends on the reader in front of it at most, reads no
//    word that a launch writes, and each of its loops ends (chunks, and `limit` clocks).
//      A1  room is handed out in ring order: nothing of a main launch is on the card before all groups of the main launches in front of it were.
//    Take the oldest main launch that has not ended. All it depends on is earlier, so it has ended, and it waits for nothing. By A1 no later main launch
//    holds room; readers may, but their threads end by themselves. So it gets its room and ends. By induction the pass ends, for ANY readers, also ones
//    that outlive the ledger's span. A reader can cost time, not progress.
// 2. A1 is measured, not promised. Suppose the card passes over a launch that finds no room and hands out the next lane's (A2: ring order, but blocked launches
//    are skipped). Then a reader CAN do lasting harm: it keeps a producer off the card, the launch that waits for it slips in, the reader ends, and the
//    waiting groups sit where the producer has to go. Nobody goes on until the wait reaches its bound (at most kMaxWaitTicks): the pass counts as missed and
//    is run again. No hang, but a pass lost.
// 3. It cannot happen while the producers of a wait fit the card beside any reader that is there when the WAITING launch is handed out: fits(producer, reader).
//    The ledger asks that for waits up to launch behind + kReaderSpan. Hence the condition on times: a reader must be gone before launch
//    behind + kReaderSpan + 1 is handed out. If that one waits, it is handed out while the launch in front of it still runs, not when that has ended.
//    This condition rests on lengths of launches, not on counting. pace() (planner.cpp) sets the readers' limits by it.
#include "native/core/plan.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace progress {
using namespace shifter_sycl::native;

struct Reads { std::uint32_t behind; Shape shape; };

// The launches that may still run when launch n waits: the other lane's that lane order does not give it.
inline std::vector<std::vector<std::uint32_t>> producers(const std::vector<Placed>& placed) {
    std::vector<std::vector<std::uint32_t>> out(placed.size());
    std::int64_t given[2] = {-1, -1};
    for (std::size_t n = 0; n < placed.size(); ++n) {
        const Placed& p = placed[n];
        if (p.hold == Hold::wait)
            for (std::size_t m = n; m-- > 0 && std::int64_t(m) > given[p.lane];)
                if (placed[m].lane != p.lane) out[n].push_back(std::uint32_t(m));
        given[p.lane] = p.behind;
    }
    return out;
}

struct Seen {
    bool stuck = false;              // nothing on the card can end and nothing more fits
    std::size_t reader_there = 0;    // states of that kind with a reader's group on the card (must be 0)
    std::size_t squeezed = 0;        // a producer of a wait within a reader's span could not go on the card as a whole beside that reader
    std::size_t outlived = 0;        // a wait began beyond the span with the reader still there
};

// Runs the launches with the readers on a card that places every group on any core with room, lets readers start late and keeps them as long as anything else
// can go on. in_order: A1, else A2. gone: a reader has ended before launch behind + gone is handed out (0: it may stay as long as it likes).
inline Seen run(const Card& card, const std::vector<Placed>& placed, const std::vector<Work>& works, const std::vector<Reads>& readers, bool in_order, std::uint32_t gone, std::mt19937& rng) {
    Seen seen;
    const std::size_t n = placed.size(), all = n + readers.size();
    struct Core { std::uint32_t threads = 0, slm = 0, slots = 0; };
    struct State { std::uint32_t left = 0; std::vector<std::uint32_t> on; bool ended = false; };
    std::vector<Core> cores(card.cores);
    std::vector<State> state(all);
    std::vector<int> before(n, -1);
    const auto shape = [&](std::size_t i) -> const Shape& { return i < n ? works[i].shape : readers[i - n].shape; };
    const auto threads = [&](std::size_t i) { return std::max(1u, shape(i).threads) * (shape(i).registers == 256 ? 2 : 1); };
    for (std::size_t i = 0; i < all; ++i) state[i].left = std::max(1u, shape(i).groups);
    for (std::size_t i = 0, last[2] = {n, n}; i < n; ++i) {
        if (last[placed[i].lane] != n) before[i] = int(last[placed[i].lane]);
        last[placed[i].lane] = i;
    }
    const auto needs = producers(placed);
    std::vector<std::vector<std::uint32_t>> waited(n);                                  // by which launches
    for (std::size_t w = 0; w < n; ++w) for (const auto m : needs[w]) waited[m].push_back(std::uint32_t(w));
    std::uint32_t arrived = 0;
    std::size_t reader = 0;                                                             // the reader that is or will be on the card: they run one by one
    const auto within = [&](std::size_t r, std::size_t launch) { return launch > readers[r].behind && launch <= readers[r].behind + Ledger::kReaderSpan; };
    const auto fit = [&](const Core& c, std::size_t i) { return c.threads + threads(i) <= card.threads && c.slm + slm_taken(shape(i).slm) <= card.slm && (!shape(i).barrier || c.slots < card.group_slots); };
    const auto put = [&](std::size_t i, std::uint32_t most) {                          // hands out groups of i; false: no room for one
        std::vector<std::uint32_t> free;
        for (std::uint32_t c = 0; c < card.cores; ++c) if (fit(cores[c], i)) free.push_back(c);
        if (free.empty()) return false;
        if (rng() % 2) free.resize(1 + rng() % free.size());                            // sometimes crowded on a few cores
        for (; most && state[i].left; --most) {
            const std::uint32_t c = free[rng() % free.size()];
            if (!fit(cores[c], i)) break;
            cores[c].threads += threads(i), cores[c].slm += slm_taken(shape(i).slm), cores[c].slots += shape(i).barrier;
            state[i].on.push_back(c), --state[i].left;
        }
        return true;
    };
    const auto leave = [&](std::size_t i, std::uint32_t most) {
        State& s = state[i];
        for (; most && !s.on.empty(); --most) {
            Core& c = cores[s.on.back()];
            c.threads -= threads(i), c.slm -= slm_taken(shape(i).slm), c.slots -= shape(i).barrier;
            s.on.pop_back();
        }
        if (s.on.empty() && !s.left) {
            s.ended = true;
            if (i < n) arrived += works[i].signals;
            else ++reader;
        }
    };
    for (std::size_t left = n; left;) {
        std::vector<std::size_t> next;                                                  // launches whose groups may be handed out now
        for (std::size_t i = 0, lane[2] = {0, 0}; i < n; ++i) {
            if (!state[i].left || lane[placed[i].lane]++) continue;
            if ((before[i] < 0 || state[std::size_t(before[i])].ended) && (placed[i].edge < 0 || state[std::size_t(placed[i].edge)].ended)) next.push_back(i);
            if (in_order) break;
        }
        for (const auto i : next)
            while (gone && reader < readers.size() && i >= readers[reader].behind + gone) state[n + reader].left = 0, leave(n + reader, ~0u);
        // The reader goes on the card at any time behind its launch.
        if (reader < readers.size() && state[n + reader].left) {
            const std::uint32_t b = readers[reader].behind;
            if ((!state[b].left || state[b].ended) && rng() % 4) put(n + reader, 1u << 20);
        }
        std::vector<std::size_t> done, partly;                                          // that a group can leave; partly: launches still being handed out
        for (std::size_t i = 0; i < n; ++i) {
            if (state[i].on.empty()) continue;
            const bool waiting = placed[i].hold == Hold::wait && std::int32_t(arrived - placed[i].target) < 0;
            if (!waiting) (state[i].left ? partly : done).push_back(i);
            else if (reader < readers.size() && !state[n + reader].on.empty() && i > readers[reader].behind + Ledger::kReaderSpan) ++seen.outlived;
        }
        if (!next.empty() && (done.empty() || rng() % 8)) {
            bool went = false;
            for (const auto i : next) if (put(i, 1 + rng() % 32)) { went = true; break; }
            if (went) continue;
        }
        std::size_t out = all;
        if (!done.empty()) out = done[rng() % done.size()];
        else {
            const bool there = reader < readers.size() && !state[n + reader].on.empty();
            if (there && in_order)                                                      // only the reader, or groups of the launch itself, could make room for it
                for (const auto i : next)
                    for (const auto w : waited[i]) if (within(reader, w)) { ++seen.squeezed; break; }
            if (there) out = n + reader;
            else if (!partly.empty()) out = partly[rng() % partly.size()];
        }
        if (out == all) {
            seen.stuck = true;
            for (std::size_t r = n; r < all; ++r) seen.reader_there += !state[r].on.empty();
            return seen;
        }
        leave(out, out < n ? 1 + rng() % 32 : 1 + rng() % 256);
        if (out < n && state[out].ended) --left;
    }
    return seen;
}
}  // namespace progress
