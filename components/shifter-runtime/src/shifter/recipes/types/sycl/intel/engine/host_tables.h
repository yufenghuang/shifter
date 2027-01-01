#pragma once
// The token tables in host memory or in the file, and the thread that reads their rows ahead.
#include "operands.h"
#include "shifter/recipes/shared/native/common/hashed_tables.h"

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace shifter_sycl::engine {

// File-backed embedding and Engram rows: the host only copies the packed bytes of the rows a
// chunk needs (and hashes the n-gram row ids); the device decodes them.
// One persistent helper thread that runs a job at a time (the verification window's row reads, started at the top of a step).
class RowPrefetchWorker {
public:
    ~RowPrefetchWorker() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
    void start(std::function<void()> job) {
        std::unique_lock lock(mutex_);
        if (!thread_.joinable()) thread_ = std::thread([this] { loop(); });
        idle_ = false;
        job_ = std::move(job);
        wake_.notify_all();
    }
    void wait() {
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return idle_; });
    }
private:
    void loop() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [this] { return stop_ || job_; });
                if (stop_) return;
                job = std::move(job_);
                job_ = nullptr;
            }
            job();
            {
                std::lock_guard lock(mutex_);
                idle_ = true;
            }
            done_.notify_all();
        }
    }
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::function<void()> job_;
    std::thread thread_;
    bool stop_ = false, idle_ = true;
};

class HostTables : public shifter_native::host::HashedTables {
public:
    using HashedTables::HashedTables;
    ~HostTables() { gather_queue_.reset(); }        // its threads read the mapping

    void enable_queued_verifier_reads(bool enabled) { queued_verifier_reads_ = enabled; }

    void configure(const Bank& embedding, std::vector<Bank> shards, uint32_t eos, uint32_t order, uint32_t heads,
                   uint32_t vocab, std::vector<uint64_t> multipliers, std::vector<int64_t> offsets,
                   std::vector<int64_t> sizes) {
        HashedTables::configure(embedding, std::move(shards), eos, order, heads, vocab, std::move(multipliers),
                                std::move(offsets), std::move(sizes));
        // A row's gain is two bytes (a few MB for all banks): keep them in memory so a gather reads only the packed rows
        // (half the reads of a verification window were these tiny ones).
        gain_store_.clear();
        gain_store_.reserve(1 + shards_.size());
        const auto keep_gains = [&](Bank& bank) {
            auto& copy = gain_store_.emplace_back(bank.rows);
            std::memcpy(copy.data(), map_ + bank.scale_base, bank.rows * sizeof(uint16_t));
            bank.gains = copy.data();
        };
        keep_gains(embedding_);
        for (auto& bank : shards_) keep_gains(bank);
        start_prefault();
    }

    // What gather() returns, without reading a row.
    std::vector<int64_t> history_after(std::span<const int64_t> tokens, std::span<const int64_t> history) const { return sequence(tokens, history).history(); }

    // Copies the packed embedding row of every token and the packed Engram rows of every
    // (token, slot); returns the history carried into the next chunk.
    std::vector<int64_t> gather(std::span<const int64_t> tokens, std::span<const int64_t> history,
                                uint8_t* embedding_rows, uint32_t* embedding_gains,
                                uint8_t* engram_rows, uint32_t* engram_gains, bool verify = false, bool parallel_decode = false) const {
        const auto chunk = sequence(tokens, history);
        const auto copy_row = [&](const Bank& bank, uint64_t row, uint8_t* out, uint32_t* gains, size_t index) {
            copy_packed_row({&bank, row, out, gains, index});
        };
        const auto visit_rows = [&](size_t first, size_t last, const auto& copy) {
            visit(chunk, first, last,
                  [&](size_t at, uint64_t token) { copy(embedding_, token, embedding_rows, embedding_gains, at); },
                  [&](size_t at, uint64_t id) {
                      const auto [bank, row] = locate(id);
                      copy(*bank, row, engram_rows, engram_gains, at);
                  });
        };
        const auto gather_range = [&](size_t first, size_t last) {
            visit_rows(first, last, copy_row);
        };
        // A prefill chunk gathers ~17 random rows per token from tables spanning ~12 GB (a cache miss each): the rows of
        // different tokens are independent, so long chunks are split over a few threads (16 ms -> ~3 ms for 7,691 tokens).
        const size_t workers = sycl_options.token_row_worker_limit(false);
        // Tables held in memory: a window's rows are a few dozen memory copies, far less than waking the pool below and
        // waiting for every one of its threads (~150 us a window). Read them here.
        if (verify && !parallel_decode && held() && tokens.size() <= 32) {
            visit_rows(0, tokens.size(), [&](const Bank& bank, uint64_t row, uint8_t*, uint32_t*, size_t) {
                __builtin_prefetch(table(bank.base + row * bank.stride));      // the rows' first lines miss side by side
            });
            gather_range(0, tokens.size());
            return chunk.history();
        }
        if (parallel_decode || (verify && (queued_verifier_reads_))) {
            std::vector<GatherRow> rows;
            rows.reserve(tokens.size() * (slots() + 1));
            visit_rows(0, tokens.size(), [&](const Bank& bank, uint64_t row, uint8_t* out, uint32_t* gains, size_t index) {
                rows.push_back({&bank, row, out, gains, index});
            });
            const std::lock_guard serialize(gather_queue_submission_);
            bool read = false;
            if ((parallel_decode || queued_verifier_reads_) && !read_ring_failed_ && !held()) {
                if (!read_ring_) read_ring_ = std::make_unique<ReadRing>();
                read = read_ring_->run(fd_, rows);
                if (!read) {
                    read_ring_failed_ = true;
                }
            }
            if (!read) {
                if (!gather_queue_) gather_queue_ = std::make_unique<GatherQueue>(this, std::min<size_t>(workers, 8) + 3);
                gather_queue_->run(rows);
            }
            return chunk.history();
        }
        // Selected verification tokens reference independent file pages.
        // Issue their reads concurrently so cold pages do not serialize the verifier.
        const auto count = verify ? std::min(workers, tokens.size())
                                  : sycl_options.prefill_token_row_workers(tokens.size());
        if (count > 1) {
            std::vector<std::jthread> helpers;
            helpers.reserve(count - 1);
            for (size_t i = 1; i < count; ++i)
                helpers.emplace_back(gather_range, tokens.size() * i / count, tokens.size() * (i + 1) / count);
            gather_range(0, tokens.size() / count);
        } else {
            gather_range(0, tokens.size());
        }
        return chunk.history();
    }

private:
    struct GatherRow {
        const Bank* bank;
        uint64_t row;
        uint8_t* output;
        uint32_t* gains;
        size_t index;
    };

    void copy_packed_row(const GatherRow& row) const {
        const auto& bank = *row.bank;
        std::memcpy(row.output + row.index * bank.stride, table(bank.base + row.row * bank.stride), bank.stride);
        uint16_t gain;
        if (bank.gains) gain = bank.gains[row.row];
        else std::memcpy(&gain, table(bank.scale_base + row.row * 2), sizeof(gain));
        row.gains[row.index] = gain;
    }

    // Submit all packed-row and gain reads together. A bounded scratch
    // buffer keeps asynchronous reads away from the card's mappings.
    class ReadRing {
    public:
#if defined(SHIFTER_HAVE_IO_URING) && defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
        ReadRing() {
            fd_ = int(::syscall(SYS_io_uring_setup, 512u, &params_));
            if (fd_ < 0) return;
            sq_bytes_ = params_.sq_off.array + params_.sq_entries * sizeof(uint32_t);
            cq_bytes_ = params_.cq_off.cqes + params_.cq_entries * sizeof(io_uring_cqe);
            submissions_ = ::mmap(nullptr, sq_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, IORING_OFF_SQ_RING);
            completions_ = ::mmap(nullptr, cq_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, IORING_OFF_CQ_RING);
            entries_ = ::mmap(nullptr, params_.sq_entries * sizeof(io_uring_sqe),
                              PROT_READ | PROT_WRITE, MAP_SHARED, fd_, IORING_OFF_SQES);
        }

        ~ReadRing() {
            if (submissions_ != MAP_FAILED) ::munmap(submissions_, sq_bytes_);
            if (completions_ != MAP_FAILED) ::munmap(completions_, cq_bytes_);
            if (entries_ != MAP_FAILED) ::munmap(entries_, params_.sq_entries * sizeof(io_uring_sqe));
            if (fd_ >= 0) ::close(fd_);
        }

        bool run(int model, std::span<const GatherRow> rows) {
            if (fd_ < 0 || submissions_ == MAP_FAILED || completions_ == MAP_FAILED || entries_ == MAP_FAILED ||
                rows.size() * 2 > params_.sq_entries) return false;
            gains_.resize(rows.size());
            size_t bytes = 0;
            for (const auto& row : rows) bytes += row.bank->stride;
            staging_.resize(bytes);
            auto& sq_tail = word(submissions_, params_.sq_off.tail);
            auto& cq_head = word(completions_, params_.cq_off.head);
            auto& cq_tail = word(completions_, params_.cq_off.tail);
            uint32_t tail = std::atomic_ref(sq_tail).load(std::memory_order_relaxed);
            uint32_t head = std::atomic_ref(cq_head).load(std::memory_order_relaxed);
            auto* sq = static_cast<io_uring_sqe*>(entries_);
            auto* order = &word(submissions_, params_.sq_off.array);
            auto* cq = reinterpret_cast<io_uring_cqe*>(static_cast<char*>(completions_) + params_.cq_off.cqes);
            const auto append = [&](uint64_t offset, void* dst, uint32_t bytes) {
                const uint32_t index = tail++ & word(submissions_, params_.sq_off.ring_mask);
                auto& e = sq[index];
                e = {};
                e.opcode = IORING_OP_READ;
                e.fd = model;
                e.off = offset;
                e.addr = reinterpret_cast<uintptr_t>(dst);
                e.len = bytes;
                e.user_data = bytes;
                order[index] = index;
            };
            size_t offset = 0, operations = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& r = rows[i];
                const auto& bank = *r.bank;
                append(bank.base + r.row * bank.stride, staging_.data() + offset, bank.stride);
                ++operations;
                if (!bank.gains) {
                    append(bank.scale_base + 2 * r.row, &gains_[i], sizeof(uint16_t));
                    ++operations;
                }
                offset += bank.stride;
            }
            std::atomic_ref(sq_tail).store(tail, std::memory_order_release);
            uint32_t pending = uint32_t(operations), submitted = 0;
            bool ok = true;
            while (pending) {
                const auto sent = ::syscall(SYS_io_uring_enter, fd_, operations - submitted,
                    1, IORING_ENTER_GETEVENTS, nullptr, 0);
                if (sent < 0 && errno == EINTR) continue;
                if (sent < 0) {
                    // The optional reader is disabled after a failed submission.
                    // Its scratch stays alive while the caller falls back.
                    return false;
                }
                submitted += uint32_t(sent);
                const uint32_t ready = std::atomic_ref(cq_tail).load(std::memory_order_acquire);
                for (; head != ready; ++head) {
                    const auto& result = cq[head & word(completions_, params_.cq_off.ring_mask)];
                    if (result.res != int32_t(result.user_data)) ok = false;
                    --pending;
                }
                std::atomic_ref(cq_head).store(head, std::memory_order_release);
            }
            if (!ok) return false;
            offset = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& row = rows[i];
                const size_t stride = row.bank->stride;
                std::memcpy(row.output + row.index * stride, staging_.data() + offset, stride);
                row.gains[row.index] = row.bank->gains ? row.bank->gains[row.row] : gains_[i];
                offset += stride;
            }
            return true;
        }

    private:
        static uint32_t& word(void* map, uint32_t offset) {
            return *reinterpret_cast<uint32_t*>(static_cast<char*>(map) + offset);
        }
        int fd_{-1};
        io_uring_params params_{};
        size_t sq_bytes_{}, cq_bytes_{};
        void *submissions_{MAP_FAILED}, *completions_{MAP_FAILED}, *entries_{MAP_FAILED};
        std::vector<uint16_t> gains_;
        std::vector<uint8_t> staging_;
#else
        bool run(int, std::span<const GatherRow>) { return false; }
#endif
    };

    class GatherQueue {
    public:
        GatherQueue(const HostTables* tables, size_t count) : tables_(tables) {
            threads_.reserve(count);
            try {
                for (size_t i = 0; i < count; ++i)
                    threads_.emplace_back([this] { worker(); });
            } catch (...) {
                stop();
                throw;
            }
        }
        ~GatherQueue() { stop(); }

        void run(std::span<const GatherRow> rows) {
            std::unique_lock lock(mutex_);
            rows_ = rows;
            next_.store(0, std::memory_order_relaxed);
            pending_ = threads_.size();
            ++generation_;
            lock.unlock();
            ready_.notify_all();
            drain();
            lock.lock();
            done_.wait(lock, [this] { return pending_ == 0; });
            rows_ = {};
        }

    private:
        void stop() {
            {
                const std::lock_guard lock(mutex_);
                closed_ = true;
            }
            ready_.notify_all();
            for (auto& thread : threads_) thread.join();
        }

        void drain() {
            for (size_t i = next_.fetch_add(1, std::memory_order_relaxed); i < rows_.size();
                 i = next_.fetch_add(1, std::memory_order_relaxed)) {
                tables_->copy_packed_row(rows_[i]);
            }
        }

        void worker() {
            std::unique_lock lock(mutex_);
            size_t seen = 0;
            for (;;) {
                ready_.wait(lock, [this, &seen] { return closed_ || generation_ != seen; });
                if (closed_) return;
                seen = generation_;
                lock.unlock();
                drain();
                lock.lock();
                if (--pending_ == 0) done_.notify_one();
            }
        }

        const HostTables* tables_;
        std::vector<std::thread> threads_;
        std::mutex mutex_;
        std::condition_variable ready_, done_;
        std::span<const GatherRow> rows_;
        std::atomic<size_t> next_{0};
        size_t pending_{}, generation_{};
        bool closed_{};
    };

    bool queued_verifier_reads_ = false;
    mutable std::mutex gather_queue_submission_;
    mutable std::unique_ptr<GatherQueue> gather_queue_;
    mutable std::unique_ptr<ReadRing> read_ring_;
    mutable bool read_ring_failed_{};
    std::vector<std::vector<uint16_t>> gain_store_;
};

}  // namespace shifter_sycl::engine
