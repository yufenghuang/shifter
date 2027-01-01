#pragma once

#include "shifter/recipes/shared/native/common/byte_budget.h"
#include "shifter/recipes/shared/native/common/host_store.h"
#include "shifter/regions/shared/experts/parallel/host_rows.h"

#include <cstdlib>
#include <map>
#include <tuple>
#include <sys/mman.h>

namespace shifter_native::host {

// One logical layer range may need a different packed format and device registration.
// Its storage and directory belong to the prepared store; the stage binds a view.
class PreparedExpertView {
public:
    PreparedExpertView(int first, int stop, bool inclusive, std::size_t grant,
                       std::shared_ptr<SharedHostBudget> ledger)
        : first_(first), stop_(stop), inclusive_(inclusive), grant_(grant), ledger_(std::move(ledger)),
          blocks_(std::make_shared<ExpertStore>()) {}

    [[nodiscard]] bool inclusive() const { return inclusive_; }
    [[nodiscard]] std::shared_ptr<ExpertStore> blocks() const { return blocks_; }
    [[nodiscard]] std::size_t bytes() const { return bytes_; }
    [[nodiscard]] std::size_t grant() const { return grant_; }

    void retain_block(std::size_t bytes, std::shared_ptr<void> backing) {
        if (!bytes || !backing) throw std::invalid_argument("invalid prepared expert block");
        check_grant(bytes);
        native_blocks_.push_back(std::move(backing));
        bytes_ += bytes;
    }

    const std::vector<std::shared_ptr<experts::HostExpertRows>>& allocate_blocks(
        std::size_t block_bytes, unsigned per_chunk, unsigned count, int first_index) {
        if (!chunks_.empty() || block_bytes == 0 || per_chunk == 0 || count == 0)
            throw std::invalid_argument("invalid prepared expert block allocation");
        block_first_index_ = first_index;
        try {
            for (unsigned first = 0; first < count; first += per_chunk) {
                auto chunk = std::make_shared<Chunk>(std::min(per_chunk, count - first) * block_bytes, ledger_);
                check_grant(chunk->bytes);
                const auto size = chunk->bytes;
                chunks_.push_back(std::move(chunk));
                bytes_ += size;
            }
        } catch (...) {
            clear();
            throw;
        }
        return chunks_;
    }

    // The CUDA VMM binding supplies its native page handles for the dense inclusive layout.
    // The prepared view retains the owner of those pages and the logical addresses of its planes.
    void retain_bank(int layer, const std::string& plane, const void* base, std::size_t stride,
                     std::size_t charged_bytes, std::size_t experts, std::shared_ptr<void> backing) {
        if (!inclusive_ || layer < first_ || layer >= stop_ || !base || !stride || !backing)
            throw std::invalid_argument("invalid prepared expert bank");
        check_grant(charged_bytes);
        if (!banks_.emplace(std::make_pair(layer, plane), Bank{base, stride, std::move(backing), experts}).second)
            throw std::invalid_argument("expert plane already belongs to the prepared store");
        bytes_ += charged_bytes;
    }

    [[nodiscard]] const std::byte* block_plane(int layer, int plane, int expert) const {
        if (layer < first_ || layer >= stop_ || (chunks_.empty() && native_blocks_.empty()) ||
            expert < 0 || expert >= blocks_->experts())
            return nullptr;
        const auto index = layer - block_first_index_;
        if (plane < 0 || plane >= blocks_->planes(index)) return nullptr;
        return blocks_->pointer(index, plane, expert);
    }

    [[nodiscard]] const std::byte* bank_plane(int layer, const std::string& plane, int expert) const {
        const auto it = banks_.find({layer, plane});
        if (it == banks_.end() || expert < 0 || std::size_t(expert) >= it->second.experts) return nullptr;
        return static_cast<const std::byte*>(it->second.base) + expert * it->second.stride;
    }

    // Only preparation can retry. Its backend has destroyed all imported mappings at this point.
    void clear() {
        *blocks_ = ExpertStore{};
        chunks_.clear();
        native_blocks_.clear();
        banks_.clear();
        bytes_ = 0;
    }

private:
    struct Chunk : experts::HostExpertRows {
        std::shared_ptr<SharedHostBudget> ledger;
        Chunk(std::size_t requested, std::shared_ptr<SharedHostBudget> account) : ledger(std::move(account)) {
            constexpr std::size_t alignment = 2 << 20;
            bytes = (requested + alignment - 1) / alignment * alignment;
            if (!ledger->try_charge(bytes)) throw HostGrantError(*ledger, bytes, false);
            data = std::aligned_alloc(alignment, bytes);
            if (!data) {
                ledger->release(bytes);
                throw HostGrantError(*ledger, bytes, true);
            }
            madvise(data, bytes, MADV_HUGEPAGE);
        }
        ~Chunk() {
            std::free(data);
            ledger->release(bytes);
        }
    };

    struct Bank {
        const void* base;
        std::size_t stride;
        std::shared_ptr<void> backing;
        std::size_t experts;
    };

    void check_grant(std::size_t bytes) const {
        if (bytes > grant_ - bytes_) throw std::runtime_error("prepared expert RAM grant exceeded");
    }

    int first_, stop_, block_first_index_ = 0;
    bool inclusive_;
    std::size_t grant_, bytes_ = 0;
    std::shared_ptr<SharedHostBudget> ledger_;
    std::shared_ptr<ExpertStore> blocks_;
    std::vector<std::shared_ptr<experts::HostExpertRows>> chunks_;
    std::vector<std::shared_ptr<void>> native_blocks_;
    std::map<std::pair<int, std::string>, Bank> banks_;
};

class PreparedExpertStore {
public:
    explicit PreparedExpertStore(std::shared_ptr<SharedHostBudget> ledger) : ledger_(std::move(ledger)) {
        if (!ledger_) throw std::invalid_argument("prepared expert storage requires a host grant");
    }

    std::shared_ptr<PreparedExpertView> add_view(int first, int stop, bool inclusive, std::size_t grant) {
        if (first < 0 || stop <= first || !grant || grant > ledger_->limit - granted_)
            throw std::invalid_argument("invalid prepared expert store grant");
        const auto at = views_.lower_bound(first);
        if ((at != views_.end() && at->first < stop) ||
            (at != views_.begin() && std::prev(at)->second.first > first))
            throw std::invalid_argument("prepared expert layer ranges overlap");
        auto view = std::make_shared<PreparedExpertView>(first, stop, inclusive, grant, ledger_);
        views_.emplace(first, std::make_pair(stop, view));
        granted_ += grant;
        return view;
    }

    [[nodiscard]] std::size_t bytes() const {
        std::size_t total = 0;
        for (const auto& [_, entry] : views_) total += entry.second->bytes();
        return total;
    }
    [[nodiscard]] std::size_t host_bytes() const { return ledger_->used.load(); }
    [[nodiscard]] std::size_t host_limit() const { return ledger_->limit; }
    [[nodiscard]] std::size_t layer_range_bytes(int layer) const { return lookup(layer).bytes(); }

    [[nodiscard]] const PreparedExpertView& lookup(int layer) const {
        const auto after = views_.upper_bound(layer);
        if (after == views_.begin() || layer >= std::prev(after)->second.first)
            throw std::out_of_range("no prepared expert backing for layer");
        return *std::prev(after)->second.second;
    }

private:
    std::shared_ptr<SharedHostBudget> ledger_;
    std::size_t granted_ = 0;
    std::map<int, std::pair<int, std::shared_ptr<PreparedExpertView>>> views_;
};

} // namespace shifter_native::host
