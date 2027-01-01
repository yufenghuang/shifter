#include "shifter/regions/shared/experts/parallel/prefill_offload.h"

#include <array>

int main() {
    // Routing first pays while the kernels take under 0.7 of the whole copy; without a measured rate, or with nothing missing, never.
    if (!shifter_native::experts::prefill::routes_first(10, 15) || shifter_native::experts::prefill::routes_first(10, 14) || shifter_native::experts::prefill::routes_first(0, 100) || shifter_native::experts::prefill::routes_first(10, 0)) return 90;
    namespace prefill = shifter_native::experts::prefill;
    using prefill::Source;

    // The same choice from measured rates: 1,000 tokens compute in 10 ms, the link moves 1,000 bytes/ms, so 14,286 missing bytes decide.
    constexpr prefill::Rates card{0.01, 1000};
    static_assert(prefill::routes_first(1000, card, 14300) && !prefill::routes_first(1000, card, 14200));
    static_assert(prefill::routes_first(990, card, 14200) && !prefill::routes_first(1010, card, 14300));      // the chunk decides too
    if (prefill::routes_first(1000, {}, 1 << 30) || prefill::routes_first(1000, {0.01, 0}, 1 << 30) ||
        prefill::routes_first(1000, {0, 1000}, 1 << 30)) return 91;                                     // a rate was not measured
    if (prefill::routes_first(1000, card, 0)) return 92;                                                // a grant that holds every expert
    if (!prefill::routes_first(1000, {0.01, 500}, 14200)) return 93;                                    // another card, its own link
    // The chunk that hides the copies: 512,000 bytes take 512 ms, a token 0.5 ms.
    if (prefill::chunk_that_hides_copies(512000, 1000, 50, 100, 32, 96, 4096) != 1024) return 94;
    if (prefill::chunk_that_hides_copies(512500, 1000, 50, 100, 32, 96, 4096) != 1056) return 95;       // whole blocks
    if (prefill::chunk_that_hides_copies(1000, 1000, 50, 100, 32, 96, 4096) != 96) return 96;           // a grant that holds nearly all
    if (prefill::chunk_that_hides_copies(1e9, 1000, 50, 100, 32, 96, 4096) != 4096) return 97;
    if (prefill::chunk_that_hides_copies(1000, 1000, 50, 100, 32, 96, 64) != 64) return 98;             // the batch limit wins
    if (prefill::chunk_that_hides_copies(1000, 0, 50, 100, 32, 96, 4096) ||
        prefill::chunk_that_hides_copies(1000, 1000, 0, 100, 32, 96, 4096)) return 99;

    const std::array slots{4, -1, -1, 1};
    const std::array blocks{7, 9, -1, -1};
    std::array<prefill::Place, slots.size()> places{};
    unsigned block_lookups = 0;
    prefill::plan_layer(places, [&](int expert) { return slots[expert]; },
                        [&](int expert) { ++block_lookups; return blocks[expert]; });
    if (block_lookups != 2) return 1;
    if (places[0].source != Source::device || places[0].index != 4) return 2;
    if (places[1].source != Source::ram || places[1].index != 9) return 3;
    if (places[2].source != Source::file || places[2].index != 2) return 4;
    if (places[3].source != Source::device || places[3].index != 1) return 5;
    std::array<prefill::ReaderPlace, slots.size()> readers{};
    if (prefill::compact_misses(places, readers) != 2) return 7;
    if (!readers[0].resident || readers[0].index != 4 ||
        readers[1].resident || readers[1].index != 0 ||
        readers[2].resident || readers[2].index != 1 ||
        !readers[3].resident || readers[3].index != 1) return 8;

    prefill::TrafficTrace traffic;
    if (traffic.enabled() || !traffic.take(true).empty()) return 9;
    traffic.record(17, places, {64, 0, 128, 3, 4, 2});
    const auto rows = traffic.take(false);
    if (rows.size() != 1 || rows[0] != prefill::TrafficTrace::Row{17, 2, 1, 1, 64, 0, 128, 3, 4, 2})
        return 10;
    if (traffic.enabled() || !traffic.take(false).empty()) return 11;

    int sequence = 0;
    prefill::prepare_layer([&] { sequence = 1; }, [&] { sequence = sequence == 1 ? 2 : -1; });
    return sequence == 2 ? 0 : 6;
}
