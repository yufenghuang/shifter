#pragma once
// Which writer of a pass wrote each byte last. A byte that no entry holds was last written before the pass (-1).
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <utility>

namespace shifter_sycl::native {

class Writers {
    std::map<std::uintptr_t, std::pair<std::uintptr_t, int>> pieces_;       // begin -> end, writer
    void cut(std::uintptr_t at) {
        auto it = pieces_.upper_bound(at);
        if (it == pieces_.begin()) return;
        --it;
        if (it->first == at || it->second.first <= at) return;
        const auto rest = it->second;
        it->second.first = at;
        pieces_[at] = rest;
    }
public:
    void write(std::uintptr_t begin, std::uintptr_t end, int writer) {
        cut(begin);
        cut(end);
        pieces_.erase(pieces_.lower_bound(begin), pieces_.lower_bound(end));
        pieces_[begin] = {end, writer};
    }
    // [begin, end) in parts of one writer each: f(part begin, part end, writer)
    template <class F> void each(std::uintptr_t begin, std::uintptr_t end, const F& f) const {
        auto it = pieces_.upper_bound(begin);
        if (it != pieces_.begin() && std::prev(it)->second.first > begin) --it;
        std::uintptr_t now = begin;
        for (; it != pieces_.end() && it->first < end; ++it) {
            const auto from = std::max(now, it->first), to = std::min(end, it->second.first);
            if (from > now) f(now, from, -1);
            if (to > from) f(from, to, it->second.second);
            now = std::max(now, to);
        }
        if (now < end) f(now, end, -1);
    }
    // every written part: f(part begin, part end, writer)
    template <class F> void all(const F& f) const {
        for (const auto& [begin, piece] : pieces_)
            if (piece.first > begin) f(begin, piece.first, piece.second);
    }
};

}  // namespace shifter_sycl::native
