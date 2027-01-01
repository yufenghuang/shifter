// Readers beside waiting launches (intel_reader_progress.h), random runs:
//   g++ -std=c++20 -O2 -Wall -I<types/sycl/intel> intel_reader_progress.cpp && ./a.out
#include "intel_reader_progress.h"

#include <cstdlib>

using namespace shifter_sycl::native;
#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

int main() {
    const Card card{6, 16, 65536, 8};                                                   // small: the exact fit rule is asked for every wait
    std::mt19937 rng(11);
    std::size_t runs = 0, waits = 0, squeezed = 0, outlived = 0, blind_squeezed = 0, stuck = 0, stuck_alone = 0, free_waits = 0, in_time = 0, one_late = 0;
    for (int run = 0; run < 20000; ++run) {
        std::vector<Work> works;
        std::vector<progress::Reads> readers;
        for (int i = 0, n = 6 + int(rng() % 14); i < n; ++i) {
            Work w;
            const std::uint32_t threads = 1u << (rng() % 5);
            w.shape = {1 + std::uint32_t(rng() % (rng() % 5 ? 56 / threads + 1 : 140 / threads + 1)), threads, std::uint32_t(rng() % 3) * 8192, 128};
            w.waits = rng() % 4 != 0, w.early_bytes = w.waits ? 4096 : 0, w.signals = rng() % 6 ? w.shape.groups : 0;
            works.push_back(w);
            if (rng() % 3 == 0) {
                const std::uint32_t group = rng() % 3 ? 1 : 16;
                readers.push_back({std::uint32_t(i), Shape{std::uint32_t(rng() % 70) / group + 1, group, 0, 128, false}});
            }
        }
        for (const bool blind : {false, true}) {                                        // blind, the control: a ledger that is not told of the readers
            Ledger ledger(card);
            std::vector<Placed> placed;
            std::size_t r = 0;
            for (std::size_t i = 0; i < works.size(); ++i) {
                placed.push_back(ledger.place(works[i]));
                for (; r < readers.size() && readers[r].behind == i; ++r) if (!blind) ledger.reader(readers[r].shape);
            }
            const auto needs = progress::producers(placed);
            bool safe = true;                                                           // no wait can sit where its producer has to go, whatever is handed out first
            for (std::size_t w = 0; w < works.size(); ++w) {
                if (!blind) waits += placed[w].hold == Hold::wait;
                for (const auto m : needs[w]) safe = safe && fits(card, works[m].shape, works[w].shape) && needs[w].size() == 1;
            }
            for (int order = 0; order < 6; ++order) {
                const auto a = progress::run(card, placed, works, readers, true, 0, rng);
                CHECK(!a.stuck);                                                        // with A1: the pass always ends, also with readers that outlive the span
                (blind ? blind_squeezed : squeezed) += a.squeezed;
                if (blind) continue;
                ++runs, outlived += a.outlived != 0;
                stuck_alone += progress::run(card, placed, works, {}, false, 0, rng).stuck;
                const auto any = progress::run(card, placed, works, readers, false, 0, rng);
                CHECK(!any.reader_there);
                stuck += any.stuck;
                CHECK(!safe || !any.stuck);
                free_waits += safe;
                in_time += progress::run(card, placed, works, readers, false, Ledger::kReaderSpan + 1, rng).stuck;
                one_late += progress::run(card, placed, works, readers, false, Ledger::kReaderSpan + 2, rng).stuck;
            }
        }
    }
    CHECK(!squeezed && blind_squeezed && outlived);
    std::printf("ok: %zu runs, %zu waits. Handed out in order: never stuck, %zu runs with a reader beyond its span among them; a producer squeezed by a counted reader: 0 (ledger "
                "blind to readers: %zu)\n", runs, waits, outlived, blind_squeezed);
    std::printf("blocked launches skipped: stuck runs without readers %zu; readers gone before launch behind + %u is handed out %zu; before the next one %zu; readers that stay %zu. "
                "None in the %zu runs where every producer fits beside its waiting launch\n", stuck_alone, Ledger::kReaderSpan + 1, in_time, one_late, stuck, free_waits);
    CHECK(!stuck_alone && !in_time && one_late && stuck);
}
