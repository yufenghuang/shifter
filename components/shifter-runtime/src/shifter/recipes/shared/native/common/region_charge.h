// One allocation on the books: of its program's limit, of the card's shared ledger and of its region, taken together or not at all.
// A backend whose allocator is a plain "give me these bytes" holds one of these for each buffer, and needs no other accounting.
#pragma once

#include "shifter/recipes/shared/native/common/byte_budget.h"
#include "shifter/recipes/shared/native/common/region_ledger.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace shifter_native {

struct ProgramBudget {
    uint64_t limit{}, live{}, peak{};       // limit 0: only the card's
};

// What the bytes are taken from. Any part may be missing.
struct ChargeAccounts {
    std::shared_ptr<ProgramBudget> program;
    std::shared_ptr<SharedByteBudget> card;
    std::shared_ptr<RegionLedger> regions;
    RegionLedger::Owner owner = nullptr;

    static constexpr uint64_t kNoLimit = uint64_t(1) << 60;
    [[nodiscard]] uint64_t own_left() const {
        return program && program->limit ? program->limit - std::min(program->limit, program->live) : kNoLimit;
    }
    [[nodiscard]] uint64_t card_left() const { return card ? std::min<uint64_t>(card->available(), kNoLimit) : kNoLimit; }
    // What `region` may allocate now: what is left, less what the other regions are still owed.
    [[nodiscard]] uint64_t room(RegionLedger::Id region) const {
        return regions ? regions->room(region, owner, own_left(), card_left()) : std::min(own_left(), card_left());
    }
};

// Before `region` allocates `bytes`: where they do not fit, the caches of the same program give way, in their order (RegionLedger::claim). An
// allocator calls this for every allocation, so no recipe has to know who holds the memory it is short of. An elastic region is a cache
// itself and takes only what is free. Returns whether anything was asked to give; throws RegionShortfall if they cannot free enough.
inline bool make_room(const ChargeAccounts& accounts, RegionLedger::Id region, uint64_t bytes) {
    if (!accounts.regions || bytes <= accounts.room(region)) return false;
    for (const auto& row : accounts.regions->rows()) if (row.id == region && row.elastic) return false;
    accounts.regions->claim(region, accounts.owner, bytes, [&] { return std::pair(accounts.own_left(), accounts.card_left()); });
    return true;
}

class RegionCharge {
public:
    RegionCharge() = default;
    // Throws RegionShortfall, with nothing charged. Take it before asking the driver: if the driver then refuses, this gives all back.
    RegionCharge(ChargeAccounts accounts, RegionLedger::Id region, uint64_t bytes) : accounts_(std::move(accounts)), region_(region) {
        const auto lock = admission();
        const auto room = accounts_.room(region_);
        const auto mib = [](uint64_t value) { return std::to_string((value + (1 << 20) - 1) >> 20) + " MiB"; };
        if (bytes > room || (accounts_.card && !accounts_.card->try_charge(bytes)))
            throw RegionShortfall("an allocation of " + mib(bytes) + " would exceed the GPU memory budget, which has " + mib(room) + " free for it" +
                                      (accounts_.regions ? ": " + accounts_.regions->describe(accounts_.owner) : ""),
                                  bytes > room ? bytes - room : bytes);
        bytes_ = bytes;
        if (accounts_.program) {
            accounts_.program->live += bytes;
            accounts_.program->peak = std::max(accounts_.program->peak, accounts_.program->live);
        }
        if (accounts_.regions) accounts_.regions->charge(region_, std::int64_t(bytes));
    }
    ~RegionCharge() { release(); }
    RegionCharge(RegionCharge&& other) noexcept
        : accounts_(std::move(other.accounts_)), region_(other.region_), bytes_(std::exchange(other.bytes_, 0)) {}
    RegionCharge& operator=(RegionCharge&& other) noexcept {
        if (this != &other) {
            release();
            accounts_ = std::move(other.accounts_);
            region_ = other.region_;
            bytes_ = std::exchange(other.bytes_, 0);
        }
        return *this;
    }

    // The buffer goes on in another region (a cache's buffer that returns to the scratch pool, or one the pool hands out again).
    void move_to(RegionLedger::Id region) noexcept {
        if (region == region_ || !accounts_.regions || !bytes_) return;
        accounts_.regions->charge(region_, -std::int64_t(bytes_));
        accounts_.regions->charge(region, std::int64_t(bytes_));
        region_ = region;
    }
    // Only when the driver has the memory back. Again: nothing.
    void release() noexcept {
        if (!bytes_) return;
        const auto lock = admission();
        if (accounts_.program) accounts_.program->live -= bytes_;
        if (accounts_.card) accounts_.card->release(bytes_);
        if (accounts_.regions) accounts_.regions->charge(region_, -std::int64_t(bytes_));
        bytes_ = 0;
    }
    [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] RegionLedger::Id region() const noexcept { return region_; }

private:
    [[nodiscard]] std::unique_lock<std::mutex> admission() const {
        return accounts_.regions ? std::unique_lock(accounts_.regions->admission()) : std::unique_lock<std::mutex>();
    }
    ChargeAccounts accounts_;
    RegionLedger::Id region_ = 0;
    uint64_t bytes_ = 0;
};

} // namespace shifter_native
