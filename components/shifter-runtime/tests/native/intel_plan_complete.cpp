// native/core/work.h: a launch of a kernel whose declaration was never checked is complete in no plan, without a device:
//   g++ -std=c++20 -O2 -Wall -I<types/sycl/intel> intel_plan_complete.cpp && ./a.out
#include "native/core/work.h"

#include <cstdio>
#include <set>
#include <vector>

using namespace shifter_sycl::native;
static int bad = 0;
#define CHECK(x) do { if (!(x)) { ++bad; std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

int main() {
    const std::set<int> unchecked{7};
    CHECK(complete_with(true, std::vector<int>{1}, unchecked));
    CHECK(complete_with(true, std::vector<int>{}, unchecked));            // a copy or a fill
    CHECK(!complete_with(false, std::vector<int>{1}, unchecked));         // never made complete
    CHECK(!complete_with(true, std::vector<int>{7}, unchecked));
    CHECK(!complete_with(true, std::vector<int>{1, 7}, unchecked));       // one dispatch of a fused launch is enough
    static std::byte bytes[128];
    Work a, b;
    a.ranges = {{bytes, 64, Access::write}};
    b.ranges = {{bytes + 64, 64, Access::write}};
    CHECK(independent(a, b));
    b.complete = complete_with(true, std::vector<int>{7}, unchecked);
    CHECK(!independent(a, b) && !independent(b, a));
    std::printf(bad ? "%d failed\n" : "ok\n", bad);
    return bad ? 1 : 0;
}
