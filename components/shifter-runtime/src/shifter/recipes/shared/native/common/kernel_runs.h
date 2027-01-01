#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace shifter_native {

// The kernels an engine has launched, by region, phase and weight format, and why a launch took a slower path.
//
// The branch that launches a kernel calls ran(). One thread at a time launches the work of an engine, so a launch costs a
// few loads and one store: no lock, no atomic read-modify-write, no query of the device. Any thread may read the record.
// A replayed command buffer or graph repeats launches that were counted when it was recorded; passes() counts the passes.
class KernelRuns {
public:
    enum Phase : std::uint8_t { Prefill, Decode, Verify };
    static constexpr std::array<const char*, 3> kPhases{"prefill", "decode", "verify"};
    // region, phase, path, weight formats, why it is not the optimized path ("" if it is), launches
    using Row = std::tuple<std::string, std::string, std::string, std::string, std::string, std::uint64_t>;

    // A pass begins: what it launches belongs to this phase.
    void begin(Phase phase) noexcept {
        phase_.store(phase, std::memory_order_relaxed);
        bump(passes_[phase]);
    }

    // `region`, `path` and `why` are string literals. The formats are bits a weight, 16 for BF16, 12 / 14 / 17 for the codebooks.
    void ran(const char* region, const char* path, const char* why, std::uint32_t first, std::uint32_t second = 0,
             std::uint32_t third = 0) noexcept {
        const auto phase = phase_.load(std::memory_order_relaxed);
        const std::uint32_t formats = first | second << 8 | third << 16;
        auto at = (reinterpret_cast<std::uintptr_t>(region) * 31 + reinterpret_cast<std::uintptr_t>(path) * 17 +
                   reinterpret_cast<std::uintptr_t>(why) * 7 + formats * 13 + phase) % kEntries;
        for (std::size_t probe = 0; probe < kEntries; ++probe, at = (at + 1) % kEntries) {
            auto& entry = entries_[at];
            if (!entry.runs.load(std::memory_order_relaxed)) {
                entry.region = region, entry.path = path, entry.why = why;
                entry.formats = formats, entry.phase = phase;
            } else if (entry.path != path || entry.region != region || entry.why != why || entry.formats != formats ||
                       entry.phase != phase) {
                continue;
            }
            bump(entry.runs);       // published last, so a reader sees a whole entry
            return;
        }
        bump(lost_);
    }

    std::vector<Row> rows() const {
        std::map<std::tuple<std::string, std::string, std::string, std::string, std::string>, std::uint64_t> merged;
        for (const auto& entry : entries_) {
            const auto runs = entry.runs.load(std::memory_order_acquire);
            if (runs) merged[{entry.region, kPhases[entry.phase], entry.path, names(entry.formats), entry.why ? entry.why : ""}] += runs;
        }
        std::vector<Row> found;
        for (const auto& [key, runs] : merged)
            found.push_back(std::tuple_cat(key, std::tuple{runs}));
        return found;
    }

    std::map<std::string, std::uint64_t> passes() const {
        std::map<std::string, std::uint64_t> found;
        for (std::size_t i = 0; i < kPhases.size(); ++i) found[kPhases[i]] = passes_[i].load(std::memory_order_relaxed);
        return found;
    }

    std::uint64_t lost() const noexcept { return lost_.load(std::memory_order_relaxed); }

    static std::string names(std::uint32_t formats) {
        std::string text;
        for (; formats; formats >>= 8) {
            const auto bits = formats & 0xffu;
            if (!text.empty()) text += "/";
            text += bits == 12 ? "SIQ3.00" : bits == 14 ? "SIQ3.50" : bits == 17 ? "SIQ4.25" : bits == 16 ? "BF16"
                                                                                               : "SQ" + std::to_string(bits);
        }
        return text;
    }

private:
    static constexpr std::size_t kEntries = 256;
    struct Entry {
        const char *region{}, *path{}, *why{};
        std::uint32_t formats{};
        Phase phase{};
        std::atomic<std::uint64_t> runs{0};
    };

    static void bump(std::atomic<std::uint64_t>& count) noexcept {
        count.store(count.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    }

    std::atomic<Phase> phase_{Prefill};
    std::array<Entry, kEntries> entries_{};
    std::array<std::atomic<std::uint64_t>, 3> passes_{};
    std::atomic<std::uint64_t> lost_{0};
};

// The region that the projections launched in this scope belong to.
class KernelRegion {
public:
    KernelRegion(const char*& region, const char* name) : region_(region), outer_(region) { region = name; }
    ~KernelRegion() { region_ = outer_; }
    KernelRegion(const KernelRegion&) = delete;
    KernelRegion& operator=(const KernelRegion&) = delete;

private:
    const char*& region_;
    const char* outer_;
};

} // namespace shifter_native
