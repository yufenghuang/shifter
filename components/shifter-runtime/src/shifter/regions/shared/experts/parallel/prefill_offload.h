#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace shifter_native::experts::prefill {

enum class Source { device, ram, file };

struct Place {
    Source source;
    int index; // Published device slot or host RAM block. File reads use the logical expert ID.
};

// Resolve logical expert IDs once for all planes of a layer. The adapter owns
// the storage and native handles behind each place. Only published slots may
// be supplied, and their view must remain valid through the last GPU reader.
template<class Slot, class RamBlock>
void plan_layer(std::span<Place> places, Slot slot_of, RamBlock block_of) {
    for (int expert = 0; expert < int(places.size()); ++expert) {
        const int slot = slot_of(expert);
        if (slot >= 0) {
            places[expert] = {Source::device, slot};
        } else {
            const int block = block_of(expert);
            places[expert] = block >= 0 ? Place{Source::ram, block} : Place{Source::file, expert};
        }
    }
}

// How a prompt chunk gets its missing experts. Copying all of them ahead runs beside the kernels; copying only the routed ones waits for
// each layer's router. A short chunk routes to about 0.3 of the missing experts, so routing first wins while the kernels take under 0.7 of
// the whole copy's time. Measured: 11-17% faster at 0.6 (SQ4_K_XL, 4090), 7% faster at 0.65 and 15% slower at 0.9 (SQ5_K_XL, 5090).
constexpr bool routes_first(double kernels_ms, double whole_copy_ms) {
    return kernels_ms > 0 && kernels_ms < 0.7 * whole_copy_ms;
}

// What a program measured on its own card at its own placement while it warmed up. Zero: not measured, or it no longer holds.
struct Rates {
    double token_ms = 0;            // a prompt token's share of a chunk's kernels, without expert copies
    double link_bytes_per_ms = 0;   // expert bytes the host link moves
};

// The same choice for a chunk of `tokens`, with the expert bytes that are not on the card now, so a cache that grew or shrank counts at
// once. Without both rates everything is copied ahead: that is correct for any chunk, and costs time only on short ones.
constexpr bool routes_first(int tokens, const Rates& rates, std::uint64_t missing_bytes) {
    return rates.link_bytes_per_ms > 0 && routes_first(tokens * rates.token_ms, double(missing_bytes) / rates.link_bytes_per_ms);
}

// Tokens whose kernels take as long as copying `missing_bytes`, in whole blocks between `least` and `most`: a shorter chunk waits for the
// copy, a longer one gains nothing. `kernels_ms` is the time of `columns` tokens. Zero, no preference: something was not measured.
inline int chunk_that_hides_copies(double missing_bytes, double link_bytes_per_ms, double kernels_ms, int columns, int block, int least,
                                   int most) {
    if (!(link_bytes_per_ms > 0) || !(kernels_ms > 0) || columns < 1 || block < 1 || most < 1) return 0;
    const double tokens = std::clamp(missing_bytes / link_bytes_per_ms * columns / kernels_ms, 1., double(most));
    return std::clamp(int(std::ceil(tokens / block)) * block, std::min(least, most), most);
}

struct ReaderPlace {
    std::uint32_t index;
    bool resident;
};

// Keep resident slot indices and number misses densely in logical expert
// order. Both banks can then have independent storage and GPU readers.
inline unsigned compact_misses(std::span<const Place> places, std::span<ReaderPlace> readers) {
    unsigned misses = 0;
    for (std::size_t expert = 0; expert < places.size(); ++expert) {
        const auto place = places[expert];
        const bool resident = place.source == Source::device;
        readers[expert] = {resident ? std::uint32_t(place.index) : misses++, resident};
    }
    return misses;
}

struct TransferWork {
    std::uint64_t ram_bytes{}, slot_bytes{}, file_bytes{};
    std::uint64_t copy_batches{}, copy_regions{}, gather_dispatches{};
};

// Diagnostic records use portable logical placements and native transfer
// counts. A copy batch is a recorded copy call, not a queue submission.
class TrafficTrace {
public:
    using Row = std::array<std::uint64_t, 10>;

    bool enabled() const { return enabled_; }

    std::vector<Row> take(bool enable) {
        enabled_ = enable;
        return std::exchange(rows_, {});
    }

    void record(unsigned layer, std::span<const Place> plan, const TransferWork& work) {
        std::array<std::uint64_t, 3> counts{};
        for (const auto& place : plan) ++counts[static_cast<unsigned>(place.source)];
        rows_.push_back({layer, counts[0], counts[1], counts[2], work.ram_bytes, work.slot_bytes,
                         work.file_bytes, work.copy_batches, work.copy_regions, work.gather_dispatches});
    }

private:
    bool enabled_{};
    std::vector<Row> rows_;
};

// Acquire the current layer before its first reader. The adapter may record
// the next layer early, and must order bank reuse after its last reader.
template<class Acquire, class ReadAhead>
void prepare_layer(Acquire acquire, ReadAhead read_ahead) {
    acquire();
    read_ahead();
}

} // namespace shifter_native::experts::prefill
