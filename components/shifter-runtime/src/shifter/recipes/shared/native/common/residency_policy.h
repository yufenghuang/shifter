#pragma once
// The host side of the shared expert placement policy. regions/shared/experts/policy.h holds its decision functions, which
// device planners call as well. The independent reference of both is recipes/types/memory/residency.py: given the same
// routes, grants and parameters all must produce the same transitions.
//
// Capacity is decided globally (`fill` ranks every expert of every layer by heat). Replacement is decided per layer,
// because the slot kernels of every primary address a layer's slots relative to that layer's own buffer.
//
// Admission. A miss whose weights still lie in one of the layer's staging slots needs no further copy: the slot becomes
// its resident slot and the victim's slot becomes a staging slot. That holds from the next step on.
//
// Swap. Any other promotion needs a copy: the miss was computed elsewhere, or every colder resident is the only copy of
// its expert and must move to RAM first. The backend starts the copy as soon as the swap is issued and applies it at the
// start of the step it is published for, `lag` steps after the one that decided it.
#include "shifter/regions/shared/experts/placement.h"
#include "shifter/regions/shared/experts/policy.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace shifter_native::residency {

inline constexpr std::int64_t kHeatOne = experts::policy::kHeatOne;
inline constexpr std::int32_t kNotResident = -1;

struct Geometry {
    int layers = 0, experts = 0;
    std::vector<std::uint64_t> layer_bytes;       // bytes of one expert in each layer
};

struct Grants {
    std::uint64_t device_bytes = 0;               // resident experts, spare slots included
    int max_slots = 0;                            // most resident experts of a layer
    int spares = 1;                               // spare slots per layer: swaps in flight
    std::vector<int> layer_limits;                // per-layer maxima once planes exist (empty: max_slots)
};

struct Parameters {
    experts::policy::Rule rule;
    std::uint64_t budget_bytes = 8u << 20;        // most bytes promoted at one boundary
    std::int64_t hysteresis = 2 * kHeatOne;       // heat a swap must gain; an admission needs only `rule.margin`
    int lag = 2;                                  // steps between a decision and its publication
    int seed_tokens = 512;
    bool ram_victims = false;                     // only evict an expert that has a RAM place (decision D1)
    bool exchange = false;                        // with ram_victims: a VRAM-only victim may move into the incoming
                                                  // expert's RAM block (see Publication)
};

// `staged`: the staging slot that holds the expert's weights after the step, or -1.
struct Route { int layer, expert, count, staged = -1; };

// The expert keeps the staging slot it was served from; the victim's slot takes its place among the staging slots.
struct Admission { int layer, expert, slot, victim, victim_slot; };

struct Swap {
    std::int64_t step, due;
    int layer, expert, slot, victim, victim_slot;
};

// Replace: the incoming expert is visible and the victim is gone. An exchange takes two boundaries, because its victim
// has no RAM copy. Promote: the incoming expert is visible and gives up its RAM block, and the backend starts copying
// the victim into that block; the victim stays resident. Demote, `lag` steps later: that copy is complete and the
// victim leaves its slot. Each expert has a valid copy throughout.
enum class Move { Replace, Promote, Demote };

struct Publication {
    std::int64_t step;                            // -1 for the initial fill
    int layer, expert, slot, victim, victim_slot;
    Move move = Move::Replace;
};

// Install a due replacement in the backend's per-layer directory.
inline void publish_swap(const Publication& p, int* forward, int* owners) {
    if (p.move != Move::Promote) {
        forward[p.victim] = kNotResident;
        owners[p.victim_slot] = kNotResident;
    }
    if (p.move == Move::Demote) return;
    owners[p.slot] = p.expert;
    forward[p.expert] = p.slot;
}

inline void admit(const Admission& a, int* forward, int* owners) {
    forward[a.victim] = kNotResident;
    forward[a.expert] = a.slot;
    owners[a.victim_slot] = kNotResident;
    owners[a.slot] = a.expert;
}

// One expert of a layer whose capacity changed: where it was (-1: only in RAM) and its slot in the new planes.
struct Relocation { int layer, expert, from, slot; };

struct StepResult {
    std::int64_t step = 0, hits = 0, misses = 0, vram_only_hits = 0;
    std::int64_t returns = 0;                     // distinct misses on experts that had a slot before
    std::vector<Publication> published;
    std::vector<Admission> admitted;
    std::vector<Swap> issued;
};

class Residency {
public:
    Residency(Geometry geometry, Grants grants, Parameters parameters = {})
        : g_(std::move(geometry)), grants_(grants), p_(parameters) {
        if (g_.layers <= 0 || g_.experts <= 0 || g_.layer_bytes.size() != std::size_t(g_.layers) || grants_.spares <= 0 ||
            (!grants_.layer_limits.empty() && grants_.layer_limits.size() != std::size_t(g_.layers)))
            throw std::invalid_argument("invalid expert residency geometry");
        const std::size_t n = std::size_t(g_.layers) * g_.experts;
        heat_.assign(n, 0);
        last_.assign(n, 0);
        visits_.assign(g_.layers, 0);
        slot_.assign(n, kNotResident);
        pending_flag_.assign(n, 0);
        ram_.assign(n, 1);
        left_.assign(n, 0);
        capacity_.assign(g_.layers, 0);
        spare_.resize(g_.layers);
    }

    [[nodiscard]] int slot_of(int layer, int expert) const { return slot_[index(layer, expert)]; }
    [[nodiscard]] int capacity(int layer) const { return capacity_[layer]; }
    [[nodiscard]] bool has_ram(int layer, int expert) const { return ram_[index(layer, expert)]; }

    // After fill: the experts each layer keeps in RAM, ascending by expert id. Everything the VRAM set lacks comes
    // first, hottest first; spare RAM then duplicates the coldest VRAM entries, so their demotion is free. RAM is a pool
    // of equal blocks when `block_bytes` is given (every expert then costs one block), else of the layer's own bytes.
    std::vector<std::vector<int>> plan_ram(std::uint64_t ram_bytes, std::uint64_t block_bytes = 0) {
        const auto order = ranking();
        std::vector<std::vector<int>> kept(g_.layers);
        std::uint64_t used = 0;
        const auto take = [&](int i) {
            const int layer = i / g_.experts;
            const auto size = block_bytes ? block_bytes : g_.layer_bytes[layer];
            if (used + size > ram_bytes) return;
            kept[layer].push_back(i % g_.experts);
            used += size;
        };
        for (int i : order) if (slot_[i] == kNotResident) take(i);
        for (auto it = order.rbegin(); it != order.rend(); ++it) if (slot_[*it] != kNotResident) take(*it);
        std::fill(ram_.begin(), ram_.end(), 0);
        for (int l = 0; l < g_.layers; ++l) {
            std::sort(kept[l].begin(), kept[l].end());
            for (int e : kept[l]) ram_[index(l, e)] = 1;
        }
        return kept;
    }
    [[nodiscard]] const Parameters& parameters() const { return p_; }
    [[nodiscard]] std::int64_t steps() const { return step_; }

    void seed(std::span<const Route> routes, int tokens) {
        check(routes);
        tokens = std::max(1, std::min(tokens, p_.seed_tokens));
        for (const auto& r : routes)
            seeds_.push_back(r);
        // Several entries may name one expert, so the counts are summed before the division.
        std::sort(seeds_.begin(), seeds_.end(), [](const Route& a, const Route& b) {
            return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
        });
        for (std::size_t i = 0; i < seeds_.size();) {
            const auto at = index(seeds_[i].layer, seeds_[i].expert);
            std::uint64_t count = 0;
            for (; i < seeds_.size() && index(seeds_[i].layer, seeds_[i].expert) == at; ++i) count += std::uint64_t(seeds_[i].count);
            heat_[at] = experts::policy::seeded(count, std::uint64_t(tokens), p_.rule);
        }
        seeds_.clear();
    }

    // A layer the prompt never routed through (a backend may skip a layer's prefill work) takes the mean heat of the
    // observed layers for every expert, so the ranking gives it an average share instead of nothing.
    void flat_prior() {
        std::vector<char> seen(g_.layers, 0);
        std::uint64_t total = 0, observed = 0;
        for (int l = 0; l < g_.layers; ++l) {
            std::uint64_t sum = 0;
            for (int e = 0; e < g_.experts; ++e) sum += heat_[index(l, e)];
            seen[l] = sum != 0;
            observed += sum != 0;
            total += sum;
        }
        if (observed == 0 || observed == std::uint64_t(g_.layers)) return;
        const auto mean = experts::policy::Heat(total / (observed * std::uint64_t(g_.experts)));
        for (int l = 0; l < g_.layers; ++l)
            if (!seen[l]) for (int e = 0; e < g_.experts; ++e) heat_[index(l, e)] = mean;
    }

    // Choose each layer's capacity and residents from the global ranking. Published before step 0.
    std::vector<Publication> fill() {
        flat_prior();
        std::vector<experts::placement::Layer> layers(g_.layers);
        for (int l = 0; l < g_.layers; ++l) layers[l] = {{{g_.layer_bytes[l]}}, grants_.spares};
        std::vector<double> heat(heat_.size());
        for (std::size_t i = 0; i < heat.size(); ++i) heat[i] = score(i);
        const auto limits = grants_.layer_limits.empty() ? std::vector<int>(g_.layers, grants_.max_slots) : grants_.layer_limits;
        const auto slots = experts::placement::grow(layers, g_.experts, std::vector<int>(g_.layers, 0), grants_.device_bytes, heat, limits);
        std::vector<std::vector<int>> chosen(g_.layers);
        for (const int i : ranking())
            if (auto& residents = chosen[i / g_.experts]; int(residents.size()) < slots[i / g_.experts]) residents.push_back(i % g_.experts);
        std::vector<Publication> out;
        for (int layer = 0; layer < g_.layers; ++layer) {
            capacity_[layer] = int(chosen[layer].size());
            for (int slot = 0; slot < capacity_[layer]; ++slot) {
                slot_[index(layer, chosen[layer][slot])] = slot;
                out.push_back({-1, layer, chosen[layer][slot], slot, -1, -1});
            }
            if (capacity_[layer]) {
                spare_[layer].clear();
                for (int s = 0; s < grants_.spares; ++s) spare_[layer].push_back(capacity_[layer] + s);
            }
        }
        return out;
    }

    // Swaps due now become visible. A backend applies them before it launches the step.
    std::vector<Publication> begin_step() {
        StepResult scratch;
        publish(scratch);
        return std::move(scratch.published);
    }

    // Classify and count the routes the finished step selected, then decide swaps.
    StepResult end_step(std::span<const Route> routes) {
        check(routes);
        StepResult result;
        result.step = step_;
        for (const auto& r : routes) {
            const auto i = index(r.layer, r.expert);
            (slot_[i] != kNotResident ? result.hits : result.misses) += r.count;
            if (p_.ram_victims && slot_[i] != kNotResident && !ram_[i]) result.vram_only_hits += r.count;
        }
        observe(routes, result);
        replace(result);
        ++step_;
        return result;
    }

    StepResult step(std::span<const Route> routes) {
        auto published = begin_step();
        auto result = end_step(routes);
        result.step = step_ - 1;
        result.published = std::move(published);
        return result;
    }

    // Whether a swap still waits for its copy.
    [[nodiscard]] bool busy() const { return !pending_.empty() || !leaving_.empty(); }

    // The backend is idle and every copy has finished: publish without waiting for the steps between. An exchange
    // needs two calls, with the victim's copy to RAM in between, so call it until `busy` is false.
    std::vector<Publication> publish_all() {
        for (auto& s : leaving_) s.due = step_;
        for (auto& s : pending_) s.due = step_;
        return begin_step();
    }

    // Another grant while serving: the coldest residents that also have a RAM copy leave, or the hottest others join.
    // Whoever stays keeps its heat. Returns every resident of each layer whose capacity changed, and no other layer.
    std::vector<Relocation> resize(std::uint64_t device_bytes) {
        if (busy()) throw std::logic_error("a resize needs every swap published");
        grants_.device_bytes = device_bytes;
        std::uint64_t used = 0;
        for (int l = 0; l < g_.layers; ++l)
            if (capacity_[l]) used += g_.layer_bytes[l] * std::uint64_t(capacity_[l] + grants_.spares);
        const auto order = ranking();
        std::vector<char> changed(g_.layers, 0), joins(heat_.size(), 0);
        for (auto it = order.rbegin(); it != order.rend() && used > device_bytes; ++it) {
            const int layer = *it / g_.experts;
            if (slot_[*it] == kNotResident || !ram_[*it] || capacity_[layer] == 1) continue;
            slot_[*it] = kNotResident;
            --capacity_[layer];
            changed[layer] = 1;
            used -= g_.layer_bytes[layer];
        }
        if (std::find(changed.begin(), changed.end(), 1) == changed.end())
            for (const int i : order) {
                const int layer = i / g_.experts;
                const auto size = g_.layer_bytes[layer];
                if (slot_[i] != kNotResident || !ram_[i] || !capacity_[layer] || capacity_[layer] >= grants_.max_slots ||
                    used + size > device_bytes) continue;
                joins[i] = changed[layer] = 1;
                ++capacity_[layer];
                used += size;
            }
        std::vector<Relocation> out;
        for (int layer = 0; layer < g_.layers; ++layer) {
            if (!changed[layer]) continue;
            const int capacity = capacity_[layer];
            std::vector<char> taken(capacity, 0);
            for (int e = 0; e < g_.experts; ++e)
                if (const int slot = slot_[index(layer, e)]; slot != kNotResident && slot < capacity) taken[slot] = 1;
            int next = 0;
            for (int e = 0; e < g_.experts; ++e) {
                auto& slot = slot_[index(layer, e)];
                if (slot == kNotResident && !joins[index(layer, e)]) continue;
                const int from = slot;
                if (slot == kNotResident || slot >= capacity) {
                    while (taken[next]) ++next;
                    taken[next] = 1;
                    slot = next;
                }
                out.push_back({layer, e, from, slot});
            }
            spare_[layer].clear();
            for (int s = 0; s < grants_.spares; ++s) spare_[layer].push_back(capacity + s);
        }
        return out;
    }

private:
    // A route outside the geometry would count for another layer's expert, so nothing of the step is applied.
    void check(std::span<const Route> routes) const {
        for (const auto& r : routes)
            if (r.layer < 0 || r.layer >= g_.layers || r.expert < 0 || r.expert >= g_.experts)
                throw std::invalid_argument("invalid expert route");
    }
    [[nodiscard]] std::size_t index(int layer, int expert) const { return std::size_t(layer) * g_.experts + expert; }
    [[nodiscard]] experts::policy::Heat score(std::size_t i) const {
        return experts::policy::decayed(heat_[i], visits_[i / g_.experts] - last_[i], p_.rule);
    }

    [[nodiscard]] experts::policy::Standing standing(std::size_t i) const {
        return {score(i), visits_[i / g_.experts] - last_[i], int(i)};
    }

    // Every expert, hottest first. Equal heat goes by rank within the layer, so a short prompt, which leaves most experts
    // without heat, still spreads the rest of the grant over all layers instead of giving it to the first ones.
    [[nodiscard]] std::vector<int> ranking() const {
        std::vector<int> order(heat_.size()), rank(heat_.size());
        std::vector<experts::policy::Standing> now(heat_.size());
        for (std::size_t i = 0; i < order.size(); ++i) { order[i] = int(i); now[i] = standing(i); }
        for (int l = 0; l < g_.layers; ++l) {
            const auto first = order.begin() + std::ptrdiff_t(index(l, 0));
            std::sort(first, first + g_.experts, [&](int a, int b) { return experts::policy::hotter(now[a], now[b]); });
            for (int k = 0; k < g_.experts; ++k) rank[first[k]] = k;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return now[a].heat != now[b].heat ? now[a].heat > now[b].heat : rank[a] != rank[b] ? rank[a] < rank[b] : a < b;
        });
        return order;
    }

    void publish(StepResult& result) {
        std::size_t staying = 0;
        for (auto& s : leaving_) {
            if (s.due > step_) { leaving_[staying++] = s; continue; }
            const auto out = index(s.layer, s.victim);
            slot_[out] = kNotResident;
            left_[out] = ram_[out] = 1;
            pending_flag_[out] = 0;
            spare_[s.layer].push_back(s.victim_slot);
            result.published.push_back({step_, s.layer, s.expert, s.slot, s.victim, s.victim_slot, Move::Demote});
        }
        leaving_.resize(staying);
        std::size_t kept = 0;
        for (auto& s : pending_) {
            if (s.due > step_) { pending_[kept++] = s; continue; }
            const auto in = index(s.layer, s.expert), out = index(s.layer, s.victim);
            slot_[in] = s.slot;
            if (p_.ram_victims && !ram_[out]) {
                ram_[in] = 0;                     // its block now receives the victim
                pending_flag_[in] = 0;
                leaving_.push_back(s);
                leaving_.back().due = step_ + p_.lag;
                result.published.push_back({step_, s.layer, s.expert, s.slot, s.victim, s.victim_slot, Move::Promote});
                continue;
            }
            slot_[out] = kNotResident;
            left_[out] = 1;
            pending_flag_[in] = pending_flag_[out] = 0;
            spare_[s.layer].push_back(s.victim_slot);
            result.published.push_back({step_, s.layer, s.expert, s.slot, s.victim, s.victim_slot});
        }
        pending_.resize(kept);
    }

    // The distinct experts of the step in ascending order; each layer's visit clock and their heat.
    void observe(std::span<const Route> routes, StepResult& result) {
        routed_.clear();
        for (const auto& r : routes) routed_.push_back({int(index(r.layer, r.expert)), r.staged});
        std::sort(routed_.begin(), routed_.end(), [](const Visit& a, const Visit& b) {
            return a.expert != b.expert ? a.expert < b.expert : a.staged > b.staged;
        });
        routed_.erase(std::unique(routed_.begin(), routed_.end(), [](const Visit& a, const Visit& b) { return a.expert == b.expert; }),
                      routed_.end());
        int layer = -1;
        for (const auto& v : routed_) {
            if (slot_[v.expert] == kNotResident) result.returns += left_[v.expert];
            if (v.expert / g_.experts != layer) ++visits_[layer = v.expert / g_.experts];
            heat_[v.expert] = score(std::size_t(v.expert)) + experts::policy::kHeatOne;
            last_[v.expert] = visits_[layer];
        }
    }

    void replace(StepResult& result) {
        std::vector<Pair>& pairs = scratch_pairs_;
        pairs.clear();
        std::size_t begin = 0;
        while (begin < routed_.size()) {
            const int layer = routed_[begin].expert / g_.experts;
            std::size_t end = begin;
            while (end < routed_.size() && routed_[end].expert / g_.experts == layer) ++end;
            const std::span<const Visit> visit{routed_.data() + begin, end - begin};
            admit(layer, visit, result);
            if (!spare_[layer].empty()) consider(layer, visit, pairs);
            begin = end;
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
            return a.gain != b.gain ? a.gain > b.gain : a.layer < b.layer;
        });
        std::uint64_t spent = 0;
        for (const auto& pair : pairs) {
            const std::uint64_t size = g_.layer_bytes[pair.layer];
            if (spent + size > p_.budget_bytes && !result.issued.empty()) break;
            spent += size;
            const int slot = spare_[pair.layer].front();
            spare_[pair.layer].erase(spare_[pair.layer].begin());
            pending_flag_[pair.incoming] = pending_flag_[pair.victim] = 1;
            Swap swap{step_, step_ + p_.lag, pair.layer, int(pair.incoming % g_.experts), slot,
                      int(pair.victim % g_.experts), slot_[pair.victim]};
            pending_.push_back(swap);
            result.issued.push_back(swap);
        }
    }

    struct Pair { std::int64_t gain; int layer; std::size_t incoming, victim; };
    struct Visit { int expert, staged; };
    struct Candidate { experts::policy::Standing is; int staged; };

    // A miss may be kept when its weights can be read again after it leaves: an expert only the file holds waits for the next fill.
    [[nodiscard]] bool wanted(int i) const { return slot_[i] == kNotResident && !pending_flag_[i] && (!p_.ram_victims || ram_[i]); }

    // The idle residents of a layer whose loss costs no copy (`sole`: also those with no other copy).
    template<class Take>
    void idle(int layer, std::span<const Visit> visit, bool sole, Take take) const {
        const int lo = layer * g_.experts;
        std::size_t cursor = 0;
        for (int i = lo; i < lo + g_.experts; ++i) {
            while (cursor < visit.size() && visit[cursor].expert < i) ++cursor;
            if (slot_[i] == kNotResident || pending_flag_[i] || (cursor < visit.size() && visit[cursor].expert == i)) continue;
            if (p_.ram_victims && !ram_[i] && !sole) continue;
            take(i);
        }
    }

    void admit(int layer, std::span<const Visit> visit, StepResult& result) {
        incoming_.clear();
        for (const auto& v : visit)
            if (v.staged >= 0 && wanted(v.expert)) incoming_.push_back({standing(std::size_t(v.expert)), v.staged});
        if (incoming_.empty()) return;
        std::sort(incoming_.begin(), incoming_.end(), [](const Candidate& a, const Candidate& b) {
            return experts::policy::hotter(a.is, b.is);
        });
        idle_.clear();
        idle(layer, visit, false, [&](int i) { idle_.push_back({standing(std::size_t(i)), -1}); });
        const auto count = std::min(incoming_.size(), idle_.size());
        std::partial_sort(idle_.begin(), idle_.begin() + std::ptrdiff_t(count), idle_.end(), [](const Candidate& a, const Candidate& b) {
            return experts::policy::colder(a.is, b.is);
        });
        for (std::size_t k = 0; k < count && experts::policy::admits(incoming_[k].is.heat, idle_[k].is.heat, 0, p_.rule); ++k) {
            const int in = incoming_[k].is.expert, out = idle_[k].is.expert;
            result.admitted.push_back({layer, in % g_.experts, incoming_[k].staged, out % g_.experts, slot_[out]});
            slot_[in] = incoming_[k].staged;
            slot_[out] = kNotResident;
            left_[out] = 1;
        }
    }

    // The hottest miss of the layer that still has no slot against its coldest idle resident.
    void consider(int layer, std::span<const Visit> visit, std::vector<Pair>& pairs) const {
        using namespace experts::policy;
        int best = -1, victim = -1;
        for (const auto& v : visit)
            if (wanted(v.expert) && (best < 0 || hotter(standing(std::size_t(v.expert)), standing(std::size_t(best))))) best = v.expert;
        if (best < 0) return;
        idle(layer, visit, p_.exchange, [&](int i) {
            if (victim < 0 || colder(standing(std::size_t(i)), standing(std::size_t(victim)))) victim = i;
        });
        if (victim < 0) return;
        const auto gain = std::int64_t(score(std::size_t(best))) - std::int64_t(score(std::size_t(victim)));
        if (gain > p_.hysteresis) pairs.push_back({gain, layer, std::size_t(best), std::size_t(victim)});
    }

    Geometry g_;
    Grants grants_;
    Parameters p_;
    std::vector<experts::policy::Heat> heat_;     // as of the layer visit in last_
    std::vector<std::uint32_t> last_, visits_;    // visits_: per layer
    std::vector<std::int32_t> slot_;
    std::vector<std::uint8_t> pending_flag_, ram_, left_;   // left_: gave up a slot since the fill
    std::vector<int> capacity_;
    std::vector<std::vector<int>> spare_;
    std::vector<Swap> pending_, leaving_;         // leaving_: exchanges whose victim is on its way to RAM
    std::vector<Visit> routed_;
    std::vector<Candidate> incoming_, idle_;
    std::vector<Route> seeds_;
    std::vector<Pair> scratch_pairs_;
    std::int64_t step_ = 0;
};

} // namespace shifter_native::residency
