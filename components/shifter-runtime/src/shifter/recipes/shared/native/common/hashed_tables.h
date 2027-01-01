#pragma once
// Embedding rows and hashed n-gram (Engram) rows, read from the mapped model file or from a copy in memory (hold).
// Shared by the engines that gather those rows on the host. How rows are read and decoded stays with the engine.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

namespace shifter_native::host {

class HashedTables {
public:
    struct Bank {
        uint64_t base{}, scale_base{}, stride{}, rows{};
        const uint16_t* gains = nullptr;        // a copy of the per-row gains, if the engine keeps one
    };

    explicit HashedTables(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("cannot open the model file for host tables");
        struct stat info{};
        if (::fstat(fd_, &info) != 0 || info.st_size <= 0) {
            ::close(fd_);
            throw std::runtime_error("cannot size the model file");
        }
        size_ = static_cast<size_t>(info.st_size);
        void* mapped = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (mapped == MAP_FAILED) {
            ::close(fd_);
            throw std::runtime_error("cannot map the model file");
        }
        map_ = static_cast<const uint8_t*>(mapped);
        ::madvise(mapped, size_, MADV_RANDOM);
    }
    ~HashedTables() {
        stop_.store(true, std::memory_order_relaxed);
        if (prefault_.joinable()) prefault_.join();
        if (held_) ::munmap(held_, size_);
        ::munmap(const_cast<uint8_t*>(map_), size_);
        ::close(fd_);
    }
    HashedTables(const HashedTables&) = delete;
    HashedTables& operator=(const HashedTables&) = delete;

    std::span<const uint8_t> bytes(uint64_t offset, uint64_t length) const {
        if (offset > size_ || length > size_ - offset)
            throw std::out_of_range("host tensor lies outside the model file");
        return {map_ + offset, size_t(length)};
    }

    void configure(const Bank& embedding, std::vector<Bank> shards, uint32_t eos, uint32_t order, uint32_t heads,
                   uint32_t vocab, std::vector<uint64_t> multipliers, std::vector<int64_t> offsets,
                   std::vector<int64_t> sizes) {
        const auto check_bank = [&](const Bank& bank) {
            if (!bank.stride || !bank.rows || bank.base > size_ || bank.rows > (size_ - bank.base) / bank.stride ||
                bank.scale_base > size_ || bank.rows > (size_ - bank.scale_base) / 2)
                throw std::invalid_argument("host table bank lies outside the model file");
        };
        check_bank(embedding);
        starts_.assign(1, 0);
        for (const auto& bank : shards) {
            check_bank(bank);
            if (bank.stride != shards.front().stride) throw std::invalid_argument("Engram shards differ in stride");
            starts_.push_back(starts_.back() + bank.rows);
        }
        if (shards.empty() || order < 2 || order > 3 || multipliers.size() != order || vocab > embedding.rows ||
            offsets.size() != size_t(order - 1) * heads || sizes.size() != offsets.size())
            throw std::invalid_argument("invalid host table geometry");
        for (size_t i = 0; i < offsets.size(); ++i)
            if (sizes[i] <= 0 || offsets[i] < 0 || uint64_t(offsets[i] + sizes[i]) > starts_.back())
                throw std::invalid_argument("Engram head lies outside the table");
        embedding_ = embedding;
        shards_ = std::move(shards);
        eos_ = eos;
        order_ = order;
        heads_ = heads;
        vocab_ = vocab;
        multipliers_ = std::move(multipliers);
        offsets_ = std::move(offsets);
        sizes_ = std::move(sizes);
    }

    // Every decode step touches ~17 random rows (and as many 2-byte gains in other pages) per token of tables that
    // together span ~12 GB. A first touch is a minor fault (~4 us with MADV_RANDOM), ~100 of them per width-8 step
    // delayed the first kernel by 0.45 ms, so a low-priority thread maps the banks once, in the background.
    void start_prefault() {
        if (prefault_.joinable()) return;
        prefault_ = std::thread([this, ranges = ranges()] {
            for (const auto& [offset, bytes] : ranges)
                if (!each_piece(offset, bytes, [this](uint64_t at, uint64_t length) {
                        return !stop_.load(std::memory_order_relaxed) && populate(at, length);
                    })) return;
        });
    }

    // Blocks until every table page is in the page cache. The background prefault races the weight upload, which streams
    // ~20 GB through the same cache and leaves ~40% of the 10.7 GB Engram table resident: every cold row of a verification
    // window is a file read. Pieces that are fully resident are skipped (one mincore each). Returns the bytes it had to read.
    uint64_t warm() {
        if (held_) return 0;
        if (prefault_.joinable()) prefault_.join();
        std::vector<unsigned char> resident;
        uint64_t read = 0;
        for (const auto& [offset, bytes] : ranges())
            each_piece(offset, bytes, [&](uint64_t at, uint64_t length) {
                if (!cached(at, length, resident)) {
                    populate(at, length);
                    read += length;
                }
                return true;
            });
        return read;
    }

    // Copies the table rows into memory of this process. The page cache gives mapped pages back when another program reads
    // large files, and every row of a decode step is then a disk read. The copy keeps the file's offsets in a reserved
    // range, of which only the rows take memory. Call it before the first gather.
    void hold() {
        if (held_) return;
        stop_.store(true, std::memory_order_relaxed);
        if (prefault_.joinable()) prefault_.join();
        stop_.store(false, std::memory_order_relaxed);
        void* copy = ::mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (copy == MAP_FAILED) throw std::runtime_error("cannot reserve memory for the token tables");
        std::vector<std::pair<uint64_t, uint64_t>> pieces;
        for (const auto& [offset, bytes] : ranges())
            each_piece(offset, bytes, [&](uint64_t at, uint64_t length) { pieces.emplace_back(at, length); return true; });
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        const auto work = [&] {
            for (size_t i; !failed && (i = next.fetch_add(1)) < pieces.size();) {
                const auto [at, length] = pieces[i];
                for (uint64_t done = 0; done < length;) {
                    const auto got = ::pread(fd_, static_cast<uint8_t*>(copy) + at + done, length - done, static_cast<off_t>(at + done));
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) { failed = true; break; }
                    done += static_cast<uint64_t>(got);
                }
            }
        };
        {
            std::vector<std::jthread> helpers;
            for (unsigned i = 1; i < std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u); ++i) helpers.emplace_back(work);
            work();
        }
        if (failed) {
            ::munmap(copy, size_);
            throw std::runtime_error("cannot read the token tables into memory");
        }
        held_ = static_cast<uint8_t*>(copy);
    }

    bool held() const { return held_ != nullptr; }
    bool configured() const { return !shards_.empty(); }
    const Bank& embedding() const { return embedding_; }
    const std::vector<Bank>& shards() const { return shards_; }
    uint64_t engram_stride() const { return shards_.front().stride; }
    uint32_t slots() const { return (order_ - 1) * heads_; }

protected:
    // The tokens of a chunk behind the last tokens before it, which its first n-grams include.
    struct Sequence {
        std::vector<int64_t> tokens;
        size_t carried{}, keep{};
        // The history carried into the next chunk.
        std::vector<int64_t> history() const { return {tokens.end() - std::min(keep, tokens.size()), tokens.end()}; }
    };

    Sequence sequence(std::span<const int64_t> tokens, std::span<const int64_t> history) const {
        Sequence result;
        result.keep = order_ - 1;
        result.tokens.reserve(result.keep + tokens.size());
        result.tokens.insert(result.tokens.end(), history.end() - std::min(result.keep, history.size()), history.end());
        result.carried = result.tokens.size();
        result.tokens.insert(result.tokens.end(), tokens.begin(), tokens.end());
        for (const auto token : result.tokens)
            if (token < 0 || uint64_t(token) >= vocab_) throw std::invalid_argument("token outside the embedding vocabulary");
        return result;
    }

    // Tokens [first, last) of the chunk: `token(index, id)` once, then `engram(index * slots() + slot, row)` for every slot.
    template <class Token, class Engram>
    void visit(const Sequence& chunk, size_t first, size_t last, Token&& token, Engram&& engram) const {
        const size_t slots_per_token = slots();
        for (size_t t = first; t < last; ++t) {
            const size_t pos = chunk.carried + t;
            token(t, uint64_t(chunk.tokens[pos]));
            uint64_t hashed = uint64_t(chunk.tokens[pos]) * multipliers_[0];
            bool stopped = false;
            for (uint32_t k = 1; k < order_; ++k) {
                const int64_t previous = (pos >= k && !stopped) ? chunk.tokens[pos - k] : int64_t(eos_);
                stopped = previous == int64_t(eos_);
                hashed ^= uint64_t(previous) * multipliers_[k];
                const auto signed_hash = static_cast<int64_t>(hashed);
                for (uint32_t head = 0; head < heads_; ++head) {
                    const size_t slot = size_t(k - 1) * heads_ + head;
                    int64_t within = signed_hash % sizes_[slot];
                    if (within < 0) within += sizes_[slot];
                    engram(t * slots_per_token + slot, uint64_t(offsets_[slot] + within));
                }
            }
        }
    }

    // The shard that holds an Engram row, and the row inside it.
    std::pair<const Bank*, uint64_t> locate(uint64_t row) const {
        const size_t shard = std::upper_bound(starts_.begin(), starts_.end(), row) - starts_.begin() - 1;
        return {&shards_[shard], row - starts_[shard]};
    }

    // Table bytes at a file offset: the copy in memory if there is one.
    const uint8_t* table(uint64_t offset) const { return (held_ ? held_ : map_) + offset; }

    int fd_{-1};
    size_t size_{};
    const uint8_t* map_{};
    uint8_t* held_{};
    Bank embedding_;
    std::vector<Bank> shards_;

private:
    static constexpr uint64_t PAGE = 4096, PIECE = 64ull << 20;

    std::vector<std::pair<uint64_t, uint64_t>> ranges() const {
        std::vector<std::pair<uint64_t, uint64_t>> result;
        const auto add = [&](const Bank& bank) {
            result.emplace_back(bank.base, bank.rows * bank.stride);
            result.emplace_back(bank.scale_base, bank.rows * 2);
        };
        add(embedding_);
        for (const auto& bank : shards_) add(bank);
        return result;
    }

    template <class Work>
    bool each_piece(uint64_t offset, uint64_t bytes, Work&& work) const {
        const uint64_t end = std::min<uint64_t>((offset + bytes + PAGE - 1) & ~(PAGE - 1), size_);
        for (uint64_t at = offset & ~(PAGE - 1); at < end; at += PIECE)
            if (!work(at, std::min(PIECE, end - at))) return false;
        return true;
    }

    bool cached(uint64_t at, uint64_t length, std::vector<unsigned char>& pages) const {
        pages.resize((length + PAGE - 1) / PAGE);
        return ::mincore(const_cast<uint8_t*>(map_) + at, length, pages.data()) == 0 &&
               std::all_of(pages.begin(), pages.end(), [](unsigned char page) { return page & 1; });
    }

    // Maps a piece. What the page cache lacks is read in order first: the mapping is advised as random, so faults would fetch
    // it page by page (34 MB/s from a hard drive that streams 250), and WILLNEED reads one readahead window of a request.
    // False if the system does not know the request.
    bool populate(uint64_t at, uint64_t length) const {
        std::vector<unsigned char> scratch;
        if (!cached(at, length, scratch)) {
            scratch.resize(std::min<uint64_t>(length, 4 << 20));
            for (uint64_t done = 0; done < length && !stop_.load(std::memory_order_relaxed);) {
                const auto got = ::pread(fd_, scratch.data(), std::min<uint64_t>(scratch.size(), length - done),
                                         static_cast<off_t>(at + done));
                if (got <= 0) break;        // the faults below meet the same error
                done += static_cast<uint64_t>(got);
            }
        }
        return ::madvise(const_cast<uint8_t*>(map_) + at, length, MADV_POPULATE_READ) == 0 || errno != EINVAL;
    }

    std::thread prefault_;
    std::atomic<bool> stop_{false};
    std::vector<uint64_t> starts_;
    uint32_t eos_{}, order_{}, heads_{}, vocab_{};
    std::vector<uint64_t> multipliers_;
    std::vector<int64_t> offsets_, sizes_;
};

}  // namespace shifter_native::host
