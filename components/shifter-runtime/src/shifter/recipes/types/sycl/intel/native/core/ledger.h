#pragma once
// The bookkeeping of a continuous chain on two in-order lanes: which lane, what a launch is held behind, and how. No SYCL.
//
// A launch goes to the lane that the launch in front of it did not take, and depends on a PREFIX of the launches: all of 0 .. behind have
// ended. After::issued: behind = n - 1. After::frontier: behind = that of launch n - 1. So `behind` never falls from one launch to the
// next, and three things follow:
//   - Lane order gives a launch the end of its lane's last launch and of all that one was behind. What is missing of 0 .. behind is on the
//     other lane, and that lane is in order too: one event, of the newest launch there within the prefix, is always enough, and often none
//     is needed.
//   - One counter is enough for waits. The target is the sum of the signals of 0 .. behind. A later launch cannot reach it early: it
//     signals only after what it is behind itself, and that is at least 0 .. behind.
//   - A launch that does not signal is not in the count. It is covered if a launch that does signal was behind it; so a wait is allowed
//     only if all launches of the prefix's last group (those not behind each other) signal.
// A waiting launch occupies the card while it waits. What it waits for must not need that room: launches are handed out to the card in the order they
// were submitted (measured on lanes of one context, no guarantee), so those in front of it take their places first. It is allowed only if every launch
// that may still run then (the other lane's, not implied by lane order) has room for all its groups at once: these launches together, at 128 registers,
// with their local memory and barriers, and any reader (lanes.h) beside them. The waiting launch itself may be larger than what is left; one that is
// larger than the card holds up nobody, but it is no launch to wait for either. Nothing on the card says when a reader has ended. It has a limit on its
// time, set by the plan, so it counts as running beside the next kReaderSpan launches. Both are assumptions, not proofs: if one is wrong, a wait ends at
// its bound, the run counts as missed and is repeated.
#include "work.h"

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <tuple>

namespace shifter_sycl::native {

struct Card {                                        // as the fit rule counts it (Xe2)
    std::uint32_t cores = 0;                         // Xe cores
    std::uint32_t threads = 64;                      // hardware threads a core at 128 registers
    std::uint32_t slm = 0;                           // shared local memory a core, bytes
    std::uint32_t group_slots = 32;                  // work-groups with a barrier a core
};

// What an allocation of `bytes` of local memory takes of a core.
inline std::uint32_t slm_taken(std::uint32_t bytes) {
    if (!bytes) return 0;
    for (const std::uint32_t kb : {1u, 2u, 4u, 8u, 16u, 24u, 32u, 48u, 64u, 96u, 128u})
        if (bytes <= kb * 1024u) return kb * 1024u;
    return ~0u;
}

// Groups of `running` that a core still takes beside w groups of `waiting` and r of `reader`; 0 if those alone are too much.
inline std::uint32_t room(const Card& card, const Shape& running, const Shape& waiting, std::uint32_t w, const Shape& reader = {}, std::uint32_t r = 0) {
    const auto left = [](std::uint32_t have, std::uint64_t taken) { return taken < have ? std::uint32_t(have - taken) : 0u; };
    std::uint32_t n = left(card.threads, std::uint64_t(w) * waiting.threads + std::uint64_t(r) * reader.threads) / running.threads;
    if (running.barrier) n = std::min(n, left(card.group_slots, (waiting.barrier ? w : 0u) + (reader.barrier ? r : 0u)));
    if (const auto rs = slm_taken(running.slm)) n = std::min(n, left(card.slm, std::uint64_t(w) * slm_taken(waiting.slm) + std::uint64_t(r) * slm_taken(reader.slm)) / rs);
    return n;
}
inline std::uint32_t most(const Card& card, const Shape& s) {        // groups of one launch that a core takes
    std::uint32_t n = std::min(s.groups, card.threads / s.threads);
    if (s.barrier) n = std::min(n, card.group_slots);
    if (const auto slm = slm_taken(s.slm)) n = std::min(n, card.slm / slm);
    return n;
}

// Do all groups of `running` and all of `waiting` fit the card together, wherever each is placed? Nothing places the running launch
// first, so the waiting groups are spread over the cores in the way that leaves it the least room.
inline bool fits(const Card& card, const Shape& running, const Shape& waiting) {
    if (running.registers != 128 || waiting.registers != 128 || !running.threads || !waiting.threads || !running.groups || !waiting.groups || !card.cores) return false;
    const std::uint32_t rs = slm_taken(running.slm), ws = slm_taken(waiting.slm);
    if (running.threads > card.threads || waiting.threads > card.threads || rs > card.slm || ws > card.slm) return false;
    if (std::uint64_t(waiting.groups) * waiting.threads > std::uint64_t(card.cores) * card.threads) return false;
    const auto room = [&](std::uint32_t w) { return shifter_sycl::native::room(card, running, waiting, w); };
    const std::uint32_t most = shifter_sycl::native::most(card, waiting);
    constexpr std::uint32_t kNone = ~0u;             // least[n]: the least room over all ways of placing n waiting groups on the cores so far
    std::vector<std::uint32_t> least(waiting.groups + 1, kNone);
    least[0] = 0;
    for (std::uint32_t core = 0; core < card.cores; ++core) {
        std::vector<std::uint32_t> next(waiting.groups + 1, kNone);
        for (std::uint32_t n = 0; n <= waiting.groups; ++n)
            if (least[n] != kNone)
                for (std::uint32_t k = 0; k <= most && n + k <= waiting.groups; ++k) next[n + k] = std::min(next[n + k], least[n] + room(k));
        least = std::move(next);
    }
    return least[waiting.groups] != kNone && least[waiting.groups] >= running.groups;
}

// The same with a reader on the card. The placement that leaves the running launch the least room is bounded from below, for any prices a, b >= 0 of a
// waiting group and of a reader's group: cores x min over (w, r) of (room(w, r) + a w + b r) - a x waiting groups - b x reader groups. So "true" is
// certain, whatever the prices; good prices are what a group displaces. "false" may be too careful by a few groups.
inline bool fits(const Card& card, const Shape& running, const Shape& waiting, const Shape& reader) {
    if (!fits(card, running, waiting)) return false;
    if (!reader.groups || !reader.threads || reader.threads > card.threads || reader.registers != 128 || slm_taken(reader.slm) > card.slm) return false;
    const std::uint32_t ws = most(card, waiting), rs = most(card, reader);
    const auto prices = [&](const Shape& s, std::uint32_t n) {
        std::vector<double> p{0.0, double(s.threads) / running.threads, double(room(card, running, waiting, 0)) / n};
        if (s.barrier && running.barrier) p.push_back(1.0);
        if (slm_taken(s.slm) && slm_taken(running.slm)) p.push_back(double(slm_taken(s.slm)) / slm_taken(running.slm));
        return p;
    };
    for (const double a : prices(waiting, ws))
        for (const double b : prices(reader, rs)) {
            double least = 1e30;
            for (std::uint32_t w = 0; w <= ws; ++w)
                for (std::uint32_t r = 0; r <= rs; ++r) least = std::min(least, room(card, running, waiting, w, reader, r) + a * w + b * r);
            if (card.cores * least - a * waiting.groups - b * reader.groups >= running.groups + 1e-6) return true;
        }
    return false;
}

// How many groups of `later` a card takes at once while all groups of `running` are on it, those spread over the cores as evenly as they go (seen in every
// timeline). Not a bound: what a plan may expect, to leave out waits that would start only when `running` ends.
// Local memory: a group enters a core only if it fits into the room that its OWN launch prefers there (its groups a core, rounded up as the driver writes it), behind
// what the core holds. A rule read off measurements (b70-shared/notes-chain-hw.md, section 3): 28 of 29 shapes; the exception started early.
inline std::uint32_t beside(const Card& card, const Shape& running, const Shape& later) {
    if (!card.cores || running.registers != later.registers || !running.threads || !running.groups || !later.threads || !later.groups) return 0;
    const auto spread = [&](std::uint32_t groups) { return (groups + card.cores - 1) / card.cores; };
    const std::uint32_t own = slm_taken(later.slm), its = slm_taken(running.slm);
    std::uint32_t pool = ~0u;
    for (const std::uint32_t kb : {0u, 16u, 32u, 64u, 96u, 128u, 160u})
        if (std::uint64_t(own) * spread(later.groups) <= kb * 1024u) { pool = std::min(kb * 1024u, card.slm); break; }
    const auto takes = [&](std::uint32_t held) {     // groups of `later` in a core that holds `held` groups of `running`
        const std::uint64_t threads = std::uint64_t(held) * running.threads;
        if (threads >= card.threads) return 0u;
        std::uint32_t n = std::uint32_t(card.threads - threads) / later.threads;
        if (later.barrier) n = std::min(n, card.group_slots > held ? card.group_slots - held : 0u);
        if (own) {
            const std::uint64_t behind = (std::uint64_t(held) * its + own - 1) / own * own;
            n = std::min(n, behind < pool ? std::uint32_t((pool - behind) / own) : 0u);
        }
        return n;
    };
    const std::uint32_t low = running.groups / card.cores, fuller = running.groups % card.cores;
    const std::uint64_t all = std::uint64_t(fuller) * takes(low + 1) + std::uint64_t(card.cores - fuller) * takes(low);
    return std::uint32_t(std::min<std::uint64_t>(all, later.groups));
}

// Does one launch fit an empty card, wherever its groups are placed?
inline bool fits(const Card& card, const Shape& s) {
    return s.registers == 128 && s.groups && s.threads && s.threads <= card.threads && slm_taken(s.slm) <= card.slm && s.groups <= std::uint64_t(card.cores) * most(card, s);
}

// How a drained run ended. missed: a kernel's wait ended without its input. miscounted: the signals on the card are not the ones issued.
// lost: a queue reported an error. All but good: what was computed since the last good end is dropped and computed again unchained.
enum class Outcome : std::uint8_t { good, missed, miscounted, lost };

class Ledger {
public:
    static constexpr std::uint32_t kKept = 8;        // launches remembered; a wait beside more than that becomes an edge
    static constexpr std::uint32_t kReaderSpan = 4;  // launches behind a reader that count it as running

    // stay: a launch behind everything keeps the lane of the launch in front of it, whose order holds it without an event, as in a pass that is not
    // chained; only one that runs beside another, or that waits in its kernel, changes lanes. Not beside a reader (lanes.h: why lanes alternate).
    explicit Ledger(Card card = {}, bool stay = false) : card_(card), stay_(stay) {}

    // What a wait asks of the launches it waits for. Always enough: all of their groups fit the card together (they were handed out first). progress: enough
    // too that one group of each fits beside the waiting launch as a whole (and any reader); their other groups are placed as their own groups end, so
    // they still end, whatever order the card hands places out in: nothing about that order is assumed. A wait then slows what it crowds; it cannot hang,
    // every wait being bounded. alone: the second rule only (the host test, which hands out in any order).
    void progress(bool on, bool alone = false) { progress_ = on, alone_ = alone; }

    // lane: only for what must be on one (the end of a run on lane 0); else the lanes take turns.
    Placed place(const Work& w, After after = After::issued, std::optional<Hold> wish = {}, std::optional<std::uint32_t> lane = {}) {
        const bool turn = next_ && w.shape.registers != registers_;                         // a change of registers
        const bool join = turn || wish == Hold::join;
        const bool alone = after == After::issued || join;
        const Prefix before = alone ? issued_ : frontier_;
        Placed p;
        p.number = next_;
        const bool stays = stay_ && alone && !w.waits && wish != Hold::wait && std::all_of(readers_.begin(), readers_.end(), [&](const Reading& r) { return over(r); });
        p.lane = lane ? *lane : !next_ ? 0 : stays ? lane_ : 1 - lane_;
        p.behind = before.last;
        p.target = before.signals;
        p.hold = join ? Hold::join : Hold::edge;
        if (turn) p.why = Why::registers;
        const std::int64_t given = given_[p.lane];                                          // the prefix that lane order gives, besides the lane itself
        const std::int64_t other = before.newest[1 - p.lane];
        if (other > given) {                                                                // else lane order is enough
            if (!join)
                p.why = !w.waits ? Why::form : wish == Hold::edge || !(w.early_bytes || wish == Hold::wait) ? Why::asked : !before.covered ? Why::silent :
                        w.shape.registers != 128 ? Why::registers : !resident(1 - p.lane, given, w.shape) ? Why::room : Why::waits;
            if (p.why == Why::waits) p.hold = Hold::wait;
            else p.edge = other;
        }
        // book it
        if (alone) frontier_ = issued_;
        issued_.covered = w.signals && (alone || issued_.covered);
        issued_.signals += w.signals;
        issued_.last = issued_.newest[p.lane] = next_;
        if (join) frontier_ = issued_;
        given_[p.lane] = p.behind;
        kept_[next_ % kKept] = {p.lane, w.shape};
        lane_ = p.lane;
        registers_ = w.shape.registers;
        ++next_;
        return p;
    }

    // Lane 0 gets behind everything issued, and everything issued later behind that: the end of a run. The same call takes up work that others have
    // submitted to lane 0 since the end of a run.
    Placed join() {
        Work w;
        w.shape.registers = registers_;
        return place(w, After::issued, Hold::join, 0);
    }

    // A reader was submitted behind the last launch. drained(): the reader's queue has been waited for.
    void reader(const Shape& s) {
        std::erase_if(readers_, [&](const Reading& r) { return over(r); });
        readers_.push_back({s, next_});
    }
    void drained() { readers_.clear(); }

    std::uint32_t next() const { return next_; }
    std::int64_t newest(std::uint32_t lane) const { return issued_.newest[lane]; }      // the last launch made on a lane; -1: none
    std::uint32_t signals() const { return issued_.signals; }         // what the counter reads when every launch has ended (wraps)
    const Card& card() const { return card_; }

    // After a drain: the counter and the sticky word as read back.
    Outcome judge(bool drained, std::uint32_t arrived, std::uint32_t failed) const {
        if (!drained) return Outcome::lost;
        if (failed) return Outcome::missed;
        return arrived == issued_.signals ? Outcome::good : Outcome::miscounted;
    }
    // With both lanes empty and the card's words zeroed: nothing is outstanding, numbers start again.
    void reset() {
        next_ = lane_ = 0;
        registers_ = 128;
        issued_ = frontier_ = {};
        given_ = {-1, -1};
        drained();
    }

private:
    // The launches 0 .. last: the newest on each lane, the sum of their signals, and whether that sum says that all of them have ended.
    struct Prefix {
        std::int64_t last = -1;
        std::array<std::int64_t, 2> newest{-1, -1};
        std::uint32_t signals = 0;
        bool covered = true;
    };
    struct Kept { std::uint32_t lane = 0; Shape shape; };
    struct Reading { Shape shape; std::uint32_t from = 0; };          // from: the first launch behind it
    bool over(const Reading& r) const { return next_ - r.from >= kReaderSpan; }

    using Key = std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, bool>;
    static Key key(const Shape& s) { return {s.groups, s.threads, s.slm, s.registers, s.barrier}; }
    // `later` finds room for all its groups with those of `first`, and of `reader`, on the card, wherever they are. No `first`: the empty card.
    bool room_for(const Shape& later, const Shape* first, const Shape* reader) {
        const auto k = std::make_tuple(key(later), first ? key(*first) : Key{}, reader ? key(*reader) : Key{});
        const auto found = fits_.find(k);
        if (found != fits_.end()) return found->second;
        return fits_[k] = first && reader ? fits(card_, later, *first, *reader) : first || reader ? fits(card_, later, first ? *first : *reader) : fits(card_, later);
    }

    // Every launch of `lane` that is not among 0 .. given is on the card as a whole once it was handed out, all of them together and beside any reader.
    // More than two: not looked into, no. progress: instead, one group of each of them has room beside all of `waiting` (and any reader).
    bool resident(std::uint32_t lane, std::int64_t given, const Shape& waiting) {
        std::array<const Shape*, 2> running{};                                              // the newest first
        std::size_t count = 0;
        for (std::int64_t m = std::int64_t(next_) - 1; m > given; --m) {
            if (std::int64_t(next_) - m > std::int64_t(kKept)) return false;
            const auto& [on, shape] = kept_[std::size_t(m) % kKept];
            if (on != lane) continue;
            if (count == running.size()) return false;
            running[count++] = &shape;
        }
        const auto one_each = [&](const Shape* reader) {
            for (std::size_t i = 0; i < count; ++i) {
                Shape group = *running[i];
                group.groups = 1;
                if (!room_for(group, &waiting, reader)) return false;
            }
            return true;
        };
        const auto whole = [&](const Shape* reader) {
            if (count == 2 && !(room_for(*running[1], nullptr, reader) && room_for(*running[0], running[1], reader))) return false;
            return count != 1 || room_for(*running[0], nullptr, reader);
        };
        const auto all = [&](const Shape* reader) { return (!alone_ && whole(reader)) || (progress_ && one_each(reader)); };
        if (!all(nullptr)) return false;
        for (const Reading& reader : readers_)
            if (!over(reader) && !(reader.shape.groups && all(&reader.shape))) return false;
        return true;
    }

    Card card_;
    bool stay_ = false, progress_ = false, alone_ = false;
    std::uint32_t next_ = 0, lane_ = 0, registers_ = 128;
    Prefix issued_, frontier_;
    std::array<std::int64_t, 2> given_{-1, -1};      // `behind` of each lane's last launch
    std::array<Kept, kKept> kept_{};
    std::vector<Reading> readers_;                   // that may be running
    std::map<std::tuple<Key, Key, Key>, bool> fits_;
};

}  // namespace shifter_sycl::native
