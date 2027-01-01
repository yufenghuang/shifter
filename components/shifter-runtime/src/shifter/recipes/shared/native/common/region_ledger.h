// Who holds the memory of one card, and what each region is still owed. Every backend charges its device memory here, at the one
// place where it allocates, so the rules below hold for each allocation of each recipe, also for one that knows no other region.
//
// A region is what one part of a model allocates: experts, KV, index, workspace, a drafter, an image encoder. It declares, in whole
// physical pages with its staging and temporary buffers:
//   minimum   what it must hold to run at all. As long as it holds less, the rest is OWED to it: nobody else can take those bytes,
//             whichever of the two allocates first. Going below its minimum gives a region's bytes to nobody. From another program on
//             the card, everything is kept that its regions need up to their peaks and its own caches cannot give.
//   peak      the most it must hold at the workload it was admitted for (at least the minimum).
//   elastic   it can use more than that and give it back. Its bytes above the minimum are RECLAIMABLE.
// What it holds is measured by the charges, never reported.
//
//   room      what a region may allocate now: free memory less what is owed to others. The allocators enforce it.
//   grant     what an elastic region should take of that: it leaves the headroom.
//   uncommitted  what memory that is never given back may take: free memory less everything the others still need up to their peaks and
//             the headroom. Negative if they do not fit. A recipe sizes its fixed allocations (a KV pool) by it, and needs to know nothing
//             of what is loaded later.
//   attainable   the same with what the elastic regions can give: how far a mandatory region can still grow.
//   claim     makes room for mandatory memory. Elastic regions of the same owner give what they hold above their minimum, and no more.
//   shortfall what is missing for the promise that every region reaches its peak while the elastic ones are at their minimum, with
//             the headroom left. Checked before a placement is used; elastic growth cannot break it afterwards, as it only turns free
//             bytes into reclaimable ones.
// The headroom is for memory that no region holds: compiled graphs, library workspaces, buffers of a request.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace shifter_native {

class RegionShortfall : public std::runtime_error {
public:
    RegionShortfall(const std::string& text, std::size_t bytes) : std::runtime_error(text), missing(bytes) {}
    std::size_t missing;
};

class RegionLedger {
public:
    using Id = int;                         // 0: memory of no declared region. Mandatory, and owed nothing
    using Owner = const void*;              // the program (its budget) that a region belongs to
    using Release = std::function<void(std::size_t bytes)>;    // frees at least that much before it returns, if it can

    struct Row {
        Id id = 0;
        std::string name;
        Owner owner = nullptr;
        bool elastic = false;
        int order = 0;                      // elastic regions give in this order
        bool loan = false;                  // not memory: what the caches of this program have to be able to return to whoever lent it
        std::size_t minimum = 0, peak = 0, held = 0, most = 0;      // most: the largest held since the last declaration
        [[nodiscard]] std::size_t owed() const { return minimum > held ? minimum - held : 0; }
        [[nodiscard]] std::size_t reclaimable() const { return elastic && held > minimum ? held - minimum : 0; }
        [[nodiscard]] std::size_t to_peak() const { return peak > std::max(held, minimum) ? peak - std::max(held, minimum) : 0; }
        // A mandatory region that went above its peak: its declaration left something out (rounding, staging, a temporary buffer).
        [[nodiscard]] std::size_t undeclared() const { return !elastic && id && most > peak ? most - peak : 0; }
    };

    Id open(Owner owner, std::string name, bool elastic = false, int order = 0, Release release = {}) {
        const std::scoped_lock lock(mutex_);
        for (const auto& [id, entry] : entries_)
            if (entry.row.owner == owner && entry.row.name == name) throw std::invalid_argument("the memory region " + name + " exists already");
        const Id id = next_id();
        auto& entry = entries_[id];
        entry.row = {id, std::move(name), owner, elastic, order};
        entry.release = std::move(release);
        return id;
    }
    // Ends its promises. What it still holds goes on as memory of no region until its buffers are freed.
    void close(Id id) noexcept {
        const std::scoped_lock lock(mutex_);
        entries_.erase(id);
    }
    void close_owner(Owner owner) noexcept {
        const std::scoped_lock lock(mutex_);
        std::erase_if(entries_, [&](const auto& entry) { return entry.second.row.owner == owner; });
        headroom_.erase(owner);
    }
    // The region of that name, or 0.
    [[nodiscard]] Id find(Owner owner, const std::string& name) const {
        const std::scoped_lock lock(mutex_);
        for (const auto& [id, entry] : entries_) if (entry.row.owner == owner && entry.row.name == name) return id;
        return 0;
    }
    void on_release(Id id, Release release) {
        const std::scoped_lock lock(mutex_);
        at(id).release = std::move(release);
    }

    void declare(Id id, std::size_t minimum, std::size_t peak = 0) {
        const std::scoped_lock lock(mutex_);
        auto& row = at(id).row;
        row.minimum = minimum;
        row.peak = std::max(minimum, peak);
        row.most = row.held;                // the staging of loading ends with the declaration of what was loaded
    }
    // Bytes that something else on the card lent to this program. Its own caches must stay able to return them, but the other programs
    // on the card leave no room for them: they are nobody's need.
    void declare_loan(Id id, std::size_t bytes) {
        const std::scoped_lock lock(mutex_);
        auto& row = at(id).row;
        row.loan = true;
        row.peak = bytes;
    }
    void set_headroom(Owner owner, std::size_t bytes) {
        const std::scoped_lock lock(mutex_);
        headroom_[owner] = bytes;
    }

    // The allocators' side: physical bytes taken or (negative) returned.
    void charge(Id id, std::int64_t bytes) noexcept {
        const std::scoped_lock lock(mutex_);
        if (const auto found = entries_.find(id); found != entries_.end()) {
            auto& row = found->second.row;
            if (bytes < 0 && std::size_t(-bytes) > row.held) ++unbalanced_;
            row.held = std::size_t(std::max<std::int64_t>(std::int64_t(row.held) + bytes, 0));
            row.most = std::max(row.most, row.held);
        }
    }

    // Held between the check that an allocation fits and its charge, so that two programs cannot both take a card's last bytes.
    [[nodiscard]] std::mutex& admission() const noexcept { return admission_; }

    // The bytes charged to the regions of a program. What its allocators count beyond that belongs to no region: nobody declared it.
    [[nodiscard]] std::size_t held_by(Owner owner) const {
        const std::scoped_lock lock(mutex_);
        std::size_t bytes = 0;
        for (const auto& [id, entry] : entries_) if (entry.row.owner == owner) bytes += entry.row.held;
        return bytes;
    }
    // Returns of more than a region held: some allocation was never charged. Always 0.
    [[nodiscard]] std::size_t unbalanced() const { const std::scoped_lock lock(mutex_); return unbalanced_; }

    // What `id` may allocate now. `own` is what its owner may still take under its limit, `card` what the card has left for all.
    [[nodiscard]] std::size_t room(Id id, Owner owner, std::size_t own, std::size_t card) const {
        const std::scoped_lock lock(mutex_);
        return room_locked(id, owner, own, card);
    }

    [[nodiscard]] std::size_t grant(Id id, Owner owner, std::size_t own, std::size_t card) const {
        const std::scoped_lock lock(mutex_);
        const auto free = room_locked(id, owner, own, card), keep = headroom_locked(owner);
        const auto found = entries_.find(id);
        // What it is owed itself comes before the headroom.
        return std::max(free > keep ? free - keep : 0, std::min(free, found == entries_.end() ? 0 : found->second.row.owed()));
    }
    [[nodiscard]] std::int64_t uncommitted(Id id, Owner owner, std::size_t own, std::size_t card) const {
        const std::scoped_lock lock(mutex_);
        return uncommitted_locked(id, owner, own, card);
    }
    [[nodiscard]] std::int64_t attainable(Id id, Owner owner, std::size_t own, std::size_t card) const {
        const std::scoped_lock lock(mutex_);
        auto bytes = uncommitted_locked(id, owner, own, card);
        for (const auto& [other, entry] : entries_)
            if (other != id && entry.row.owner == owner) bytes += std::int64_t(entry.row.reclaimable());
        return bytes;
    }

    // Makes `bytes` of room for `id`. `measure` returns {own, card} and waits for freed memory where the driver returns it late.
    // Throws RegionShortfall, before anything gives way, if the elastic regions cannot free enough. With `keep_headroom` they are also
    // asked for the headroom, as far as they can.
    template <class Measure>
    void claim(Id id, Owner owner, std::size_t bytes, Measure&& measure, bool keep_headroom = false) {
        const auto room_now = [&] { const auto [own, card] = measure(); return room(id, owner, own, card); };
        const auto wanted = bytes + (keep_headroom ? headroom(owner) : 0);
        auto have = room_now();
        if (have >= wanted) return;
        std::vector<Row> donors;
        std::size_t possible = 0;
        for (auto& row : rows())
            if (row.owner == owner && row.id != id && row.reclaimable()) { possible += row.reclaimable(); donors.push_back(row); }
        // What an unpaid promise already keeps from `id` is not free either, so it adds to what has to be given.
        const auto [own, card] = measure();
        const auto debt = debt_of(id, owner, own, card);
        if (have < bytes && possible < bytes - have + debt)
            throw RegionShortfall(refusal(id, owner, bytes, own, card), bytes - have + debt - possible);
        std::stable_sort(donors.begin(), donors.end(), [](const Row& a, const Row& b) { return a.order < b.order; });
        for (const auto& donor : donors) {
            const auto [mine, all] = measure();
            const auto short_by = wanted - std::min(wanted, room(id, owner, mine, all)) + debt_of(id, owner, mine, all);
            if (!short_by) break;
            Release release;
            {
                const std::scoped_lock lock(mutex_);
                release = at(donor.id).release;
            }
            if (!release) continue;
            release(std::min(short_by, donor.reclaimable()));
            if (const auto after = row(donor.id); after.held < after.minimum)
                throw std::logic_error("the memory region " + after.name + " gave up " + mib(after.minimum - after.held) + " that it needs itself");
        }
        const auto [left, all] = measure();
        have = room(id, owner, left, all);
        if (have < bytes) throw RegionShortfall(refusal(id, owner, bytes, left, all), bytes - have);
    }

    // What a placement lacks, 0 if every promise can be kept.
    [[nodiscard]] std::size_t shortfall(Owner owner, std::size_t own, std::size_t card) const {
        const std::scoped_lock lock(mutex_);
        std::size_t need = 0, give = 0, others = 0;
        for (const auto& [other, promise] : promises())
            if (other == owner) need = promise.need + promise.lent, give = promise.give;
            else others += promise.kept();
        const auto have = std::min(own, card > others ? card - others : 0) + give;
        return need > have ? need - have : 0;
    }

    [[nodiscard]] Row row(Id id) const {
        const std::scoped_lock lock(mutex_);
        return entries_.at(id).row;
    }
    [[nodiscard]] std::vector<Row> rows() const {
        const std::scoped_lock lock(mutex_);
        std::vector<Row> out;
        for (const auto& [id, entry] : entries_) out.push_back(entry.row);
        return out;
    }
    [[nodiscard]] std::size_t headroom(Owner owner) const {
        const std::scoped_lock lock(mutex_);
        return headroom_locked(owner);
    }

    // Every promise by name, for a refusal that says what does not fit.
    [[nodiscard]] std::string describe(Owner owner) const {
        std::string text;
        for (const auto& row : rows()) {
            if (row.owner != owner || !(row.held || row.peak)) continue;
            text += (text.empty() ? "" : ", ") + row.name + " " + mib(row.held) + " held of " + mib(row.peak) + " needed" +
                    (row.reclaimable() ? " (" + mib(row.reclaimable()) + " can be given back)" : "");
        }
        return text + (text.empty() ? "" : ", ") + "headroom " + mib(headroom(owner));
    }

private:
    struct Entry { Row row; Release release; };

    static std::string mib(std::size_t bytes) { return std::to_string((bytes + (1 << 20) - 1) >> 20) + " MiB"; }
    [[nodiscard]] Entry& at(Id id) {
        const auto found = entries_.find(id);
        if (found == entries_.end()) throw std::invalid_argument("no such memory region");
        return found->second;
    }
    [[nodiscard]] std::size_t headroom_locked(Owner owner) const {
        const auto found = headroom_.find(owner);
        return found == headroom_.end() ? 0 : found->second;
    }
    struct Promise {
        std::size_t owed = 0, need = 0, give = 0;   // to minimums; to every peak with the headroom; what its elastic regions can give for that
        std::size_t lent = 0;                       // what those must be able to return
        // Free bytes of the card that no other owner may take. This owner cannot ask another one's caches to give way.
        [[nodiscard]] std::size_t kept() const { return std::max(owed, need > give ? need - give : 0); }
    };
    [[nodiscard]] std::map<Owner, Promise> promises() const {
        std::map<Owner, Promise> out;
        for (const auto& [owner, bytes] : headroom_) out[owner].need = bytes;
        for (const auto& [id, entry] : entries_) {
            auto& promise = out[entry.row.owner];
            if (entry.row.loan) { promise.lent += entry.row.peak; continue; }
            promise.owed += entry.row.owed();
            promise.need += entry.row.owed() + entry.row.to_peak();
            promise.give += entry.row.reclaimable();
        }
        return out;
    }
    // {owed to the other regions of this owner, the same with what other owners of the card are promised}
    [[nodiscard]] std::pair<std::size_t, std::size_t> owed_to_others(Id id, Owner owner) const {
        std::size_t own = 0, all = 0;
        for (const auto& [other, entry] : entries_)
            if (other != id && entry.row.owner == owner) own += entry.row.owed();
        for (const auto& [other, promise] : promises())
            if (other != owner) all += promise.kept();
        return {own, own + all};
    }
    [[nodiscard]] std::size_t room_locked(Id id, Owner owner, std::size_t own, std::size_t card) const {
        const auto [here, all] = owed_to_others(id, owner);
        return std::min(own > here ? own - here : 0, card > all ? card - all : 0);
    }
    [[nodiscard]] std::int64_t uncommitted_locked(Id id, Owner owner, std::size_t own, std::size_t card) const {
        std::int64_t others = 0, needed = std::int64_t(headroom_locked(owner));
        for (const auto& [other, promise] : promises()) if (other != owner) others += std::int64_t(promise.kept());
        for (const auto& [other, entry] : entries_)
            if (other != id && entry.row.owner == owner) needed += std::int64_t(entry.row.owed() + entry.row.to_peak());
        return std::min(std::int64_t(own), std::int64_t(card) - others) - needed;
    }
    // Unique in the process: a buffer may be charged to the ledger of another card than the one its scope belongs to.
    [[nodiscard]] static Id next_id() {
        static std::atomic<Id> last{0};
        return ++last;
    }
    // By how much the promises to others exceed what is free: memory that no region was charged for has taken it.
    [[nodiscard]] std::size_t debt_of(Id id, Owner owner, std::size_t own, std::size_t card) const {
        const std::scoped_lock lock(mutex_);
        const auto [here, all] = owed_to_others(id, owner);
        return std::max(here > own ? here - own : 0, all > card ? all - card : 0);
    }
    [[nodiscard]] std::string refusal(Id id, Owner owner, std::size_t bytes, std::size_t own, std::size_t card) const {
        std::string name = "memory of no region";
        for (const auto& row : rows()) if (row.id == id) name = row.name;
        return name + " needs " + mib(bytes) + " more GPU memory and " + mib(room(id, owner, own, card)) + " are free for it: " + describe(owner);
    }

    mutable std::mutex mutex_, admission_;
    std::size_t unbalanced_ = 0;
    std::map<Id, Entry> entries_;
    std::map<Owner, std::size_t> headroom_;
};

// The region that allocations of this thread belong to, for the scope's lifetime. A buffer keeps the region it was made in, also when
// it grows later. An inner scope wins, so a part of a region can be a region of its own.
// Defined once in each backend's core library: a module may consist of several.
[[nodiscard]] RegionLedger::Id& current_region() noexcept;

class RegionScope {
public:
    explicit RegionScope(RegionLedger::Id id) : previous_(std::exchange(current_region(), id)) {}
    ~RegionScope() { current_region() = previous_; }
    RegionScope(const RegionScope&) = delete;
    RegionScope& operator=(const RegionScope&) = delete;

private:
    RegionLedger::Id previous_;
};

// What `make` returns, allocated in this region: for members that a constructor's initializer list makes.
template <class Region, class Make>
[[nodiscard]] auto in_region(const Region& region, Make&& make) {
    const RegionScope scope(region.id());
    return make();
}

// One region of a program, closed with this object. Without a ledger (a development program outside the engine) it does nothing.
class MemoryRegion {
public:
    MemoryRegion() = default;
    MemoryRegion(std::shared_ptr<RegionLedger> ledger, RegionLedger::Owner owner, std::string name, bool elastic = false, int order = 0)
        : ledger_(std::move(ledger)), owner_(owner), id_(ledger_ ? ledger_->open(owner, std::move(name), elastic, order) : 0) {}
    ~MemoryRegion() { if (ledger_) ledger_->close(id_); }
    MemoryRegion(MemoryRegion&& other) noexcept
        : ledger_(std::move(other.ledger_)), owner_(other.owner_), id_(std::exchange(other.id_, 0)) {}
    MemoryRegion& operator=(MemoryRegion&& other) noexcept {
        std::swap(ledger_, other.ledger_);
        std::swap(owner_, other.owner_);
        std::swap(id_, other.id_);
        return *this;
    }

    void declare(std::size_t minimum, std::size_t peak = 0) { if (ledger_) ledger_->declare(id_, minimum, peak); }
    void declare_loan(std::size_t bytes) { if (ledger_) ledger_->declare_loan(id_, bytes); }
    void on_release(RegionLedger::Release release) { if (ledger_) ledger_->on_release(id_, std::move(release)); }
    [[nodiscard]] RegionLedger::Id id() const noexcept { return id_; }
    [[nodiscard]] std::size_t held() const { return ledger_ ? ledger_->row(id_).held : 0; }
    [[nodiscard]] RegionLedger::Row row() const { return ledger_ ? ledger_->row(id_) : RegionLedger::Row{}; }

private:
    std::shared_ptr<RegionLedger> ledger_;
    RegionLedger::Owner owner_ = nullptr;
    RegionLedger::Id id_ = 0;
};

} // namespace shifter_native
