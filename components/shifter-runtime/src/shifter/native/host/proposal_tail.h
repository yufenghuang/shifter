#pragma once
#include <algorithm>
#include <cstdint>
#include <list>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shifter_native::host {

// A sequence's context rows of the shared draft head: the newest distinct tokens of its text that the base vocabulary lacks.
// The same rules as ProposalTail in recipes/draft_head.py, which is the reference.
class ProposalTail {
public:
    ProposalTail(int rows, int reach = 32768) : table_(rows, -1), reach_(reach) {
        if (rows < 1 || reach < 1) throw std::invalid_argument("a proposal tail needs rows and a reach");
    }
    void reset() {
        std::ranges::fill(table_, -1);
        places_.clear();
        order_.clear();
        taken_.clear();
        seen_ = 0;
        refreshed_ = false;
        dirty_ = true;
    }
    // Take in the tokens since the last call and the pending one. `base[token]`: the base vocabulary has it. True when the table changed.
    // At an unchanged text the pending token of the refresh before was given up (an aborted draft): that refresh is taken back first.
    bool refresh(std::span<const int> history, int pending, const std::vector<bool>& base) {
        const int known = int(history.size());
        if (refreshed_ && seen_ == known) undo();
        if (seen_ > known) reset();              // another text, or one that was cut
        newest_.clear();
        const auto take = [&](int token) {
            if (token >= 0 && token < int(base.size()) && !base[token] && std::ranges::find(newest_, token) == newest_.end()) newest_.push_back(token);
            return newest_.size() < table_.size();
        };
        bool room = take(pending);
        for (int i = known - 1; room && i >= std::max(seen_, known - reach_); --i) room = take(history[i]);
        taken_.clear();
        before_ = std::exchange(seen_, known);
        refreshed_ = true;
        for (auto token = newest_.rbegin(); token != newest_.rend(); ++token) {
            if (const auto held = places_.find(*token); held != places_.end()) {
                const auto next = std::next(held->second.at);
                taken_.push_back({*token, next == order_.end() ? -1 : *next, false});
                order_.splice(order_.end(), order_, held->second.at);      // seen again: the newest
                continue;
            }
            int place = int(places_.size()), left = -1;
            if (place == int(table_.size())) {
                const auto oldest = places_.find(order_.front());
                place = oldest->second.place;
                left = oldest->first;
                places_.erase(oldest);
                order_.pop_front();
            }
            taken_.push_back({*token, left, true});
            order_.push_back(*token);
            places_[*token] = {place, std::prev(order_.end())};
            table_[place] = *token;
            dirty_ = true;
        }
        return std::exchange(dirty_, false);
    }
    [[nodiscard]] const std::vector<std::int32_t>& table() const { return table_; }     // -1: no token

private:
    struct Held { int place; std::list<int>::iterator at; };
    // What a refresh did with one token. `other`: of a new one the token whose place it got, of one seen again the token behind it. -1: none.
    struct Taken { int token, other; bool fresh; };
    void undo() {
        for (auto step = taken_.rbegin(); step != taken_.rend(); ++step) {
            const auto held = places_.find(step->token);
            if (!step->fresh) {
                order_.splice(step->other < 0 ? order_.end() : places_.at(step->other).at, order_, held->second.at);
                continue;
            }
            const int place = held->second.place;
            order_.pop_back();
            places_.erase(held);
            if (step->other >= 0) {
                order_.push_front(step->other);
                places_[step->other] = {place, order_.begin()};
            }
            table_[place] = step->other;
            dirty_ = true;
        }
        taken_.clear();
        seen_ = before_;
        refreshed_ = false;
    }
    std::vector<std::int32_t> table_;
    std::unordered_map<int, Held> places_;
    std::list<int> order_;                       // the token seen longest ago first
    std::vector<int> newest_;
    std::vector<Taken> taken_;                   // by the last refresh
    int reach_, seen_ = 0, before_ = 0;          // tokens of the text taken in, and in front of the last refresh
    bool dirty_ = true, refreshed_ = false;
};

} // namespace shifter_native::host
