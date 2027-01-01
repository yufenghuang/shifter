// Two streams in one queue (aql/weave.h), without a card: random programs, and each packet checked against what its launch needs.
#include "shifter/recipes/types/hip/native/aql/weave.h"

#include <cstdio>
#include <functional>
#include <random>
#include <set>
#include <vector>

namespace {

// `itself`: a chained kernel behind another one, which waits for the main stream by itself and has no bit.
struct Packet { int launch; bool bit; bool itself = false; };
// What each launch needs, and the packets in the order of the queue.
struct Program { std::vector<std::set<int>> needs; std::vector<Packet> queue; };

// How many launches may start before something they need has ended. A packet with the bit starts once all before it have ended. One without it
// starts once the one in front has started: what that one waited for has ended, and nothing more is known.
int early(const Program& program) {
    std::vector<int> place(program.needs.size(), -1);
    for (int i = 0; i < int(program.queue.size()); ++i) place[program.queue[i].launch] = i;
    int bad = 0, ended = 0;
    for (int i = 0; i < int(program.queue.size()); ++i) {
        const auto& packet = program.queue[i];
        if (packet.bit) ended = i;
        if (packet.itself) continue;
        for (const int need : program.needs[packet.launch])
            if (place[need] < 0 || place[need] >= ended) { ++bad; break; }
    }
    return bad;
}

// A random program in the order that the class gives it. `taking`: as in the first version, where a launch let out at a join took the next along.
Program random_program(unsigned seed, int steps, bool taking, int& beside) {
    std::mt19937 random(seed);
    const auto chance = [&](int percent) { return int(random() % 100) < percent; };
    Program program;
    shifter_native::aql::Waiting<int> waiting;
    std::set<int> main, joined;          // the main stream's launches, and those of the side stream that it has waited for
    std::vector<int> side;
    std::vector<std::size_t> marks;      // events recorded on the side stream: how many it had launched
    const std::function<int(int, bool)> issue = [&](int launch, bool with) {
        program.queue.push_back({launch, !with});
        beside += with;
        return taking ? waiting.behind_main(!with, issue) : 0;
    };
    const auto join = [&](std::size_t upto) {
        waiting.let_out(upto, issue);
        joined.insert(side.begin(), side.begin() + upto);
    };
    const int joins = 2 + int(random() % 30), sides = 10 + int(random() % 60), chained = int(random() % 60);
    for (int i = 0; i < steps; ++i) {
        const int launch = int(program.needs.size());
        if (chance(joins)) {
            if (!marks.empty()) join(marks[random() % marks.size()]);
        } else if (chance(20)) {
            marks.push_back(waiting.taken());
        } else if (chance(sides)) {
            program.needs.push_back(main);
            program.needs.back().insert(side.begin(), side.end());
            side.push_back(launch);
            waiting.add() = launch;
        } else {
            // Only directly behind another main launch can a chained one do without the bit.
            const bool itself = !program.queue.empty() && main.count(program.queue.back().launch) && chance(chained);
            program.needs.push_back(main);
            program.needs.back().insert(joined.begin(), joined.end());
            main.insert(launch);
            program.queue.push_back({launch, !itself, itself});
            waiting.behind_main(!itself, issue);
        }
    }
    join(side.size());
    return program;
}

int fail(const char* what, int n = 0) { std::printf("%s (%d)\n", what, n); return 1; }

} // namespace

int main() {
    // The check itself: launch 2 needs the launches 0 and 1.
    if (early({{{}, {0}, {0, 1}}, {{0, true}, {1, true}, {2, false}}}) != 1) return fail("the check misses a launch beside the one it needs");
    if (early({{{}, {}, {0, 1}}, {{0, true}, {1, false}, {2, true}}}) != 0) return fail("the check refuses a good order");
    int launches = 0, beside = 0, bad = 0, lost = 0, first = 0, ignored = 0;
    for (unsigned seed = 0; seed < 3000; ++seed) {
        const auto program = random_program(seed, 120, false, beside);
        launches += int(program.needs.size());
        lost += program.queue.size() != program.needs.size();
        bad += early(program);
        first += early(random_program(seed, 120, true, ignored));
    }
    if (lost) return fail("programs with launches lost or doubled", lost);
    if (bad) return fail("launches before something they need", bad);
    if (!first) return fail("the first version's order passes too");
    if (beside * 20 < launches) return fail("hardly a launch runs beside another", beside);
    std::puts("every launch behind what it needs");
}
