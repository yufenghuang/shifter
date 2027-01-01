#pragma once

#include "shifter/recipes/shared/native/common/region_ledger.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>

namespace shifter_native {

// Process-wide account for bytes on one memory tier.
struct SharedByteBudget {
    std::atomic<std::size_t> limit;
    std::atomic<std::size_t> used{0};
    std::shared_ptr<SharedByteBudget> parent;
    std::shared_ptr<RegionLedger> regions = std::make_shared<RegionLedger>();    // of every program that allocates here (a card)

    [[nodiscard]] bool try_charge(std::size_t bytes) {
        auto charged = used.load();
        do {
            const auto most = limit.load();
            if (charged > most || bytes > most - charged) return false;
        } while (!used.compare_exchange_weak(charged, charged + bytes));
        if (parent && !parent->try_charge(bytes)) {
            used -= bytes;
            return false;
        }
        return true;
    }

    [[nodiscard]] std::size_t available_here() const {
        const auto charged = used.load(), most = limit.load();
        return most > charged ? most - charged : 0;
    }

    [[nodiscard]] std::size_t available() const {
        const auto local = available_here();
        if (!parent) return local;
        const auto upstream = parent->available();
        return local < upstream ? local : upstream;
    }

    // A loan of bytes that something else on this tier leaves unused, or its return.
    void extend(std::int64_t bytes) { limit += static_cast<std::size_t>(bytes); }

    void release(std::size_t bytes) {
        used -= bytes;
        if (parent) parent->release(bytes);
    }
};

using SharedHostBudget = SharedByteBudget;

// A std::bad_alloc that says how much was asked for and whether the RAM budget or the system refused.
class HostGrantError : public std::bad_alloc {
public:
    HostGrantError(const SharedHostBudget& budget, std::size_t bytes, bool granted) {
        const auto mib = [](std::size_t value) { return std::to_string(value >> 20) + " MiB"; };
        // The grant that refused may be one further up: the outermost is what the machine had free when the engine started.
        const auto* refused = &budget;
        const auto left = [](const SharedHostBudget& at) { return at.available_here(); };
        for (const auto* at = budget.parent.get(); at; at = at->parent.get())
            if (left(*at) < left(*refused)) refused = at;
        text_ = granted ? "the system has no " + mib(bytes) + " of RAM, which the RAM budget would allow"
                        : "the RAM budget has no " + mib(bytes) + " left: " + mib(left(*refused)) + " of " + mib(refused->limit) +
                          " are free " + (refused == &budget ? "(memory.ram_limit_gib)"
                              : "of what all models may use, although this one was granted " + mib(budget.limit) +
                                ". The machine had too little free RAM when the engine started");
    }
    [[nodiscard]] const char* what() const noexcept override { return text_.c_str(); }

private:
    std::string text_;
};

} // namespace shifter_native
