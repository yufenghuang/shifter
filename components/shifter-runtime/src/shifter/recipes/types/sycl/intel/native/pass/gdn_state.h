#pragma once
// From the engine's recurrent state (GdnState, weights.cpp) to the window of the native half layer (gdn.h), and back. Host arithmetic only, no SYCL.
//
// The engine keeps five numbers a sequence (LazyWindow); GdnFrontier is the same five with the same meaning, so either path can take the next pass:
//   window    rows of the last window (0: none yet, kGdnFlushed: applied to the state)
//   pending   how many of them are accepted and not yet in the state: the next window folds them
//   bank      which of the two banks holds their records
//   half      where the state without them lies (state[half])
//   tail      the history place that holds the history behind the last window as long as it is not in `history` (0: `history` is current)
//
//   pass    if (f.tail) run gdn_settle(places, f);            // once, before the pass, not again when it is repeated
//           const GdnStep s = gdn_step(places, f, rows);      // changes nothing
//           ... gdn(weights, s.window, ...) ...
//           f = s.after;                                      // as the present path, at submission (its mark takes a missed pass back), or once it holds
//   commit  gdn_keep(places, f, n) after n of the rows were accepted: a copy, nothing else. Needs the pass to have ended before it on the card.
//
// A step reads state[half], `history` and the records of `bank`. It writes the other half, the other bank and the places 0 .. rows of the snapshots.
#include "gdn_types.h"

#include <stdexcept>

namespace shifter_sycl::native::pass {

inline constexpr std::uint32_t kGdnFlushed = UINT32_MAX;
struct GdnFrontier { std::uint32_t window = 0, pending = 0, bank = 0, half = 0, tail = 0, path = 0; };      // path: GdnWindow::path

// One sequence's memory, borrowed from the engine's state.
struct GdnPlaces {
    float* state[2] = {};                           // state_ and the slot's checkpoint
    float* history = nullptr;                       // [3][8192]
    float* snapshots = nullptr;                     // [rows_max + 1][3][8192]: behind the first n rows of the last window
    float* records[2] = {};                         // the slot's two banks, each laid out for rows_max rows
    std::uint32_t rows_max = 0;                     // the engine's snapshot_slots_
};
struct GdnCopy { const float* from = nullptr; float* to = nullptr; std::uint64_t floats = 0; };     // floats 0: nothing to copy

// The engine's order within a bank: q, k, v, decay, beta, norms, each of rows_max rows.
inline GdnRecords gdn_records(float* bank, std::uint32_t rows_max) {
    const std::size_t n = rows_max, qk = n * kGdnKeyHeads * kGdnHeadWidth, v = n * kGdnInner, c = n * kGdnHeads;
    return {bank, bank + qk, bank + 2 * qk, bank + 2 * qk + v, bank + 2 * qk + v + c, bank + 2 * qk + v + 2 * c};
}

struct GdnStep { GdnWindow window; GdnFrontier after; };

// The next window of `rows` rows: its state, history and records. The caller adds input, output, the scales and epsilons, sigmoid and layer.
inline GdnStep gdn_step(const GdnPlaces& p, const GdnFrontier& f, std::uint32_t rows) {
    if (!rows || rows > p.rows_max || rows > kGdnRows) throw std::invalid_argument("native gdn: window width");
    if (f.tail) throw std::logic_error("native gdn: the history of the last window is not settled");
    if (f.bank > 1 || f.half > 1) throw std::logic_error("native gdn: state of the sequence");
    const std::uint32_t pending = f.window && f.window != kGdnFlushed ? f.pending : 0;
    if (pending > p.rows_max || (pending && pending > f.window)) throw std::logic_error("native gdn: more accepted rows than the last window had");
    GdnStep s;
    auto& w = s.window;
    w.state = p.state[f.half];
    w.state_after = p.state[f.half ^ 1];
    w.history = p.history;
    w.snapshots = p.snapshots;
    w.history_after = p.snapshots + rows * kGdnHistory;
    w.records = gdn_records(p.records[f.bank ^ 1], p.rows_max);
    w.before = gdn_records(p.records[f.bank], p.rows_max);
    w.pending = pending;
    w.path = pending ? f.path : 0;
    w.rows = int(rows);
    s.after = {rows, rows, f.bank ^ 1, pending ? f.half ^ 1 : f.half, rows};
    return s;
}

// The history behind a window that was kept whole, to `history`.
inline GdnCopy gdn_settle(const GdnPlaces& p, GdnFrontier& f) {
    if (!f.tail) return {};
    const GdnCopy c{p.snapshots + f.tail * kGdnHistory, p.history, kGdnHistory};
    f.tail = 0;
    return c;
}

// The first n rows of the last window stay, 0 to all: their history to `history`, the state folds them in the next window.
inline GdnCopy gdn_keep(const GdnPlaces& p, GdnFrontier& f, std::uint32_t n) {
    if (!f.window || f.window == kGdnFlushed || n > f.window) throw std::logic_error("native gdn: no window to keep rows of");
    const GdnCopy c{p.snapshots + n * kGdnHistory, p.history, n == f.window && !f.tail ? 0 : kGdnHistory};       // whole and settled: it is there
    f.pending = n;
    f.tail = 0;
    return c;
}

}  // namespace shifter_sycl::native::pass
