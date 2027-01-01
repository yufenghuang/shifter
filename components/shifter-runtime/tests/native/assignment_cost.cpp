// Prints assign() for each "stage cpu lanes overlap misses" line of the input file, plus cpu_min_misses per
// calibration; tests/test_assignment_reference.py compares it with the Python reference.
#include "shifter/recipes/shared/native/common/assignment_cost.h"

#include <cstdio>
#include <fstream>

using namespace shifter_native::assignment;

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::ifstream in(argv[1]);
    Calibration c;
    long long misses;
    while (in >> c.stage_us_per_expert >> c.cpu_us_per_route >> c.cpu_lanes >> c.overlap_us >> misses) {
        const Split s = assign(c, misses);
        std::printf("%lld %lld %lld %lld %lld\n", (long long)s.cpu, (long long)s.stage, (long long)s.finish_us,
                    (long long)s.exposed_us, (long long)cpu_min_misses(c, 256));
    }
}
