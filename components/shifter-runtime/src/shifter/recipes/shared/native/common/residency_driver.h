#pragma once
// The glue between a backend's per-layer expert slot caches and the shared placement policy: layer keys (the
// backend's own tensor index) to layer numbers, seeding from the prompt's routes, and the capacities that
// the global ranking gives each layer. Every primary uses this one class, so none of them can decide differently.
#include "shifter/recipes/shared/native/common/residency_policy.h"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace shifter_native::residency {

class Driver {
public:
    struct Layer { std::size_t key; std::uint64_t expert_bytes; };

    void configure(std::vector<Layer> layers, int experts, std::uint64_t grant_bytes, int max_slots, Parameters parameters, int spares = 1) {
        if (layers.empty() || experts <= 0 || max_slots <= 0 || spares <= 0) throw std::invalid_argument("invalid expert residency configuration");
        layers_ = std::move(layers);
        experts_ = experts;
        grant_ = grant_bytes;
        max_slots_ = max_slots;
        parameters_ = parameters;
        spares_ = spares;
        by_key_.clear();
        for (std::size_t i = 0; i < layers_.size(); ++i) by_key_.emplace(layers_[i].key, int(i));
        limits_.clear();
        discard();
    }

    [[nodiscard]] bool configured() const { return !layers_.empty(); }
    [[nodiscard]] bool filled() const { return filled_; }
    [[nodiscard]] int experts() const { return experts_; }
    [[nodiscard]] int spares() const { return spares_; }
    [[nodiscard]] bool covers(std::size_t key) const { return by_key_.contains(key); }
    [[nodiscard]] int layer_of(std::size_t key) const { return by_key_.at(key); }
    [[nodiscard]] std::size_t key_of(int layer) const { return layers_[std::size_t(layer)].key; }
    [[nodiscard]] int capacity(std::size_t key) const { return policy_->capacity(layer_of(key)); }
    [[nodiscard]] int spare_slots() const { return spares_; }
    // Shrink the byte grant (a backend whose allocation granularity rounds up) and rank again.
    void shrink_grant(std::uint64_t bytes) { grant_ = bytes; }

    // Count a prompt's routes: `ids` holds `paths` expert ids per token, the last tokens of the prompt.
    void seed(std::size_t key, std::span<const std::uint32_t> ids, int paths) {
        if (!covers(key) || filled_) return;
        std::map<std::uint32_t, int> counts;
        for (auto id : ids) {
            if (id >= std::uint32_t(experts_)) throw std::invalid_argument("invalid expert route");
            ++counts[id];
        }
        for (auto [id, n] : counts) seeds_.push_back({layer_of(key), int(id), n});
        seed_tokens_ = std::max<int>(seed_tokens_, int(ids.size()) / std::max(paths, 1));
    }

    // The same seeding from per-expert counts (a backend that already counted the prompt's routes).
    void seed_counts(std::size_t key, int expert, int count, int tokens) {
        if (!covers(key) || filled_ || count <= 0) return;
        if (expert < 0 || expert >= experts_) throw std::invalid_argument("invalid expert route");
        seeds_.push_back({layer_of(key), expert, count});
        seed_tokens_ = std::max(seed_tokens_, tokens);
    }

    // Rank every expert and give each layer its capacity. The first fill fixes the planes' sizes; later fills
    // (after a reset) never exceed them.
    std::vector<Publication> fill() {
        fill_limits_ = limits_;
        stepped_ = false;
        Grants grants{grant_, max_slots_, spares_, limits_};
        policy_ = std::make_unique<Residency>(geometry(), grants, parameters_);
        policy_->seed(seeds_, seed_tokens_);
        auto out = policy_->fill();
        if (limits_.empty()) {
            limits_.resize(layers_.size());
            for (std::size_t i = 0; i < layers_.size(); ++i) limits_[i] = policy_->capacity(int(i));
        }
        filled_ = true;
        return out;
    }

    // `fill` for a backend whose planes take whole pages: the ranking whose planes, `physical()` bytes, stay within `budget`. The grant first
    // shrinks by what is over, then by halves. With none left every layer keeps its spare slots alone, so this ends with a placement or an
    // error, never without a policy. `seed` counts the prompt's routes again for each ranking.
    template <class Seed, class Physical>
    std::vector<Publication> fill_within(std::uint64_t budget, Seed&& seed, Physical&& physical) {
        for (int attempt = 0;; ++attempt) {
            seed();
            auto placement = fill();
            const std::uint64_t size = physical();
            if (size <= budget) return placement;
            if (!grant_) throw std::runtime_error("the spare expert slots alone need " + std::to_string(size) + " bytes, " + std::to_string(budget) + " are granted");
            const auto left = grant_ - std::min(grant_, size - budget + (budget >> 6));
            grant_ = attempt < 16 ? left : std::min(left, grant_ / 2);
            limits_.clear();
            discard();
        }
    }

    void set_log(const char* path) {
        std::unique_ptr<FILE, int (*)(FILE*)> next(*path ? std::fopen(path, "w") : nullptr, &std::fclose);
        if (*path && !next) throw std::runtime_error("cannot open the residency log");
        log_ = std::move(next);
        // A log opened after loading still starts from the placement its first step uses.
        if (log_ && filled_ && !stepped_) {
            write_fill();
            log_ram();
        }
    }

    // Record only the final fill when a backend retries with a smaller grant for allocation granularity.
    void log_fill(std::span<const Publication> placement) {
        placement_.assign(placement.begin(), placement.end());
        write_fill();
    }

    // After fill: the experts each layer keeps in RAM (see Residency::plan_ram).
    std::vector<std::vector<int>> plan_ram(std::uint64_t ram_bytes, std::uint64_t block_bytes) {
        ram_plan_ = {ram_bytes, block_bytes, policy_->plan_ram(ram_bytes, block_bytes)};
        log_ram();
        return ram_plan_.kept;
    }

    std::vector<Publication> begin_step() {
        auto published = policy_ ? policy_->begin_step() : std::vector<Publication>{};
        if (auto* out = log_.get())
            for (const auto& p : published) {
                std::fprintf(out, "pub %d %d %d %d %d", p.layer, p.expert, p.slot, p.victim, p.victim_slot);
                if (p.move != Move::Replace) std::fprintf(out, " %d", int(p.move));
                std::fprintf(out, "\n");
            }
        return published;
    }

    StepResult end_step(std::span<const Route> routes) {
        auto result = policy_->end_step(routes);
        stepped_ = true;
        if (auto* out = log_.get()) {
            std::fprintf(out, "step %" PRId64 " %" PRId64 " %" PRId64 "\n", result.step, result.hits, result.misses);
            for (const auto& r : routes) std::fprintf(out, "r %d %d %d %d\n", r.layer, r.expert, r.count, r.staged);
            for (const auto& a : result.admitted)
                std::fprintf(out, "adm %d %d %d %d %d\n", a.layer, a.expert, a.slot, a.victim, a.victim_slot);
            for (const auto& q : result.issued)
                std::fprintf(out, "iss %" PRId64 " %" PRId64 " %d %d %d %d %d\n",
                             q.step, q.due, q.layer, q.expert, q.slot, q.victim, q.victim_slot);
        }
        return result;
    }

    [[nodiscard]] bool busy() const { return policy_ && policy_->busy(); }
    std::vector<Publication> publish_all() { return policy_->publish_all(); }
    [[nodiscard]] std::uint64_t grant() const { return grant_; }

    // Another grant. With a placement, the experts to move (see Residency::resize). Without one, the next fill ranks
    // every expert again, and the backend must drop its planes.
    std::vector<Relocation> resize(std::uint64_t bytes) {
        if (log_) throw std::invalid_argument("a logged placement keeps its grant");
        std::vector<Relocation> moves;
        if (filled_) moves = policy_->resize(bytes);
        grant_ = bytes;
        limits_.clear();
        if (filled_)
            for (std::size_t i = 0; i < layers_.size(); ++i) limits_.push_back(policy_->capacity(int(i)));
        return moves;
    }

    // Forget the heat and the placement but keep every layer's allocated capacity.
    void discard() {
        policy_.reset();
        seeds_.clear();
        seed_tokens_ = 0;
        filled_ = false;
        ram_plan_ = {};
    }

private:
    struct RamPlan {
        std::uint64_t bytes = 0, block_bytes = 0;
        std::vector<std::vector<int>> kept;
    };

    void write_fill() const {
        auto* out = log_.get();
        if (!out) return;
        const auto& p = parameters_;
        std::fprintf(out, "config %zu %d %" PRIu64 " %d %d\n", layers_.size(), experts_, grant_, max_slots_, spares_);
        std::fprintf(out, "bytes");
        for (const auto& layer : layers_) std::fprintf(out, " %" PRIu64, layer.expert_bytes);
        std::fprintf(out, "\nlimits");
        for (const int limit : fill_limits_) std::fprintf(out, " %d", limit);
        std::fprintf(out, "\nparams %u %u %" PRIu64 " %" PRId64 " %d %d %d %d\n", p.rule.keep, p.rule.margin,
                     p.budget_bytes, p.hysteresis, p.lag, p.seed_tokens, int(p.ram_victims), int(p.exchange));
        std::fprintf(out, "seed %d\n", seed_tokens_);
        for (const auto& r : seeds_) std::fprintf(out, "s %d %d %d\n", r.layer, r.expert, r.count);
        for (const auto& q : placement_) std::fprintf(out, "fill %d %d %d\n", q.layer, q.expert, q.slot);
    }

    void log_ram() const {
        auto* out = log_.get();
        if (!out || !ram_plan_.block_bytes) return;
        std::fprintf(out, "pool %" PRIu64 " %" PRIu64 "\n", ram_plan_.bytes, ram_plan_.block_bytes);
        for (std::size_t layer = 0; layer < ram_plan_.kept.size(); ++layer) {
            std::fprintf(out, "ram %zu", layer);
            for (const int expert : ram_plan_.kept[layer]) std::fprintf(out, " %d", expert);
            std::fprintf(out, "\n");
        }
    }

    [[nodiscard]] Geometry geometry() const {
        Geometry g;
        g.layers = int(layers_.size());
        g.experts = experts_;
        for (const auto& l : layers_) g.layer_bytes.push_back(l.expert_bytes);
        return g;
    }

    std::vector<Layer> layers_;
    std::map<std::size_t, int> by_key_;
    int experts_ = 0, max_slots_ = 0, spares_ = 1, seed_tokens_ = 0;
    std::uint64_t grant_ = 0;
    Parameters parameters_;
    std::vector<int> limits_, fill_limits_;
    std::unique_ptr<FILE, int (*)(FILE*)> log_{nullptr, &std::fclose};
    std::vector<Route> seeds_;
    std::unique_ptr<Residency> policy_;
    bool filled_ = false, stepped_ = false;
    std::vector<Publication> placement_;       // the last fill, for a log opened after it
    RamPlan ram_plan_;
};

} // namespace shifter_native::residency
