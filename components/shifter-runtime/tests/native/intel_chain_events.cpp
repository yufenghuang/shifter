// Host test of the chain's holds (native/core/chain.h as it is, over host_sycl): whatever the plan says and however wrong next_beside is, every launch must
// wait, through its queue's order and the events it was given, for all launches up to Placed::behind, and the end of a run for all of the run. No card.
//   g++ -std=c++20 -Wall -fsanitize=address,undefined -Itests/native/host_sycl -I<sycl/intel> tests/native/intel_chain_events.cpp && ./a.out
#include "native/core/chain.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>

using namespace shifter_sycl::native;

static bool is_light = true;
namespace shifter_sycl::native {
bool light() { return is_light; }
void post(sycl::queue& q, std::uint32_t* host, const std::uint32_t* words) { q.memcpy(host, words, 8); }
}  // namespace shifter_sycl::native

// Is command `early` over when `late` starts?
static bool behind(long late, long early) {
    std::vector<long> open{late};
    std::set<long> seen;
    while (!open.empty()) {
        const long c = open.back();
        open.pop_back();
        if (c == early) return true;
        if (c < early || !seen.insert(c).second) continue;
        open.push_back(sycl::host_commands()[std::size_t(c)].front);
        open.push_back(sycl::host_commands()[std::size_t(c)].outside);
    }
    return false;
}

int main() {
    std::size_t launches = 0, beside = 0, really = 0;
    for (int run = 0; run < 240; ++run) {
        std::mt19937 dice(run);
        const auto one_in = [&](unsigned n) { return dice() % n == 0; };
        is_light = run % 4 != 0;
        sycl::queue engine;
        Lanes lanes(engine);
        Chain chain(lanes);
        const int honest = run % 3;                      // next_beside: 0 right, 1 always no, 2 left alone (always yes)
        for (int pass = 0; pass < 3; ++pass) {
            chain.every_event = is_light && one_in(4);
            chain.finish();
            chain.end();
            const long other = engine.single_task([] {}).command;            // the engine's own work between two runs
            chain.begin();
            std::vector<long> command;                   // of the launches of this pass
            std::vector<std::int64_t> number;
            bool side = false;
            for (int n = 0; n < 40; ++n) {
                const bool next_side = !side && one_in(4);
                if (honest == 0) chain.next_beside = next_side;
                if (honest == 1) chain.next_beside = false;
                Launch reader;
                if (one_in(8)) {
                    reader.shape = {4, 8, 0, 128};
                    reader.entry = [](sycl::queue& q, const void*, const Link*) { q.single_task([] {}); };
                    chain.read_ahead(reader);
                }
                Work w;
                w.shape = {16, 8, 0, one_in(12) ? 256u : 128u};
                long made = -1;
                const Placed p = chain.launch(w, side ? After::frontier : After::issued, Hold::edge, [&](sycl::queue& q, const Link*) { made = q.single_task([] {}).command; });
                bool good = behind(made, other);
                for (std::size_t k = 0; k < command.size(); ++k)
                    if (number[k] <= p.behind) good &= behind(made, command[k]);
                if (!good) { std::printf("run %d pass %d launch %d starts too early\n", run, pass, n); return 1; }
                ++launches;
                if (side && p.behind < number.back()) ++beside, really += !behind(made, command.back());
                command.push_back(made);
                number.push_back(p.number);
                side = next_side;
            }
            chain.end();
            const long after = engine.single_task([] {}).command;
            for (const long c : command)
                if (!behind(after, c)) { std::printf("run %d pass %d: the end is not behind everything\n", run, pass); return 1; }
        }
    }
    std::printf("ok: %zu launches, none too early; %zu planned beside the one in front, %zu of them free of it\n", launches, beside, really);
}
