// The search for a placement that fits planes of whole pages (Driver::fill_within), as an expert of several planes needs them: each plane rounds up by itself.
#include "shifter/recipes/shared/native/common/residency_driver.h"

#include <cstdio>
#include <cstdlib>

using namespace shifter_native::residency;

int main(int argc, char** argv) {
    if (argc != 7) return 2;
    const auto number = [&](int i) { return std::strtoull(argv[i], nullptr, 10); };
    const int layers = int(number(1)), experts = 64;
    const std::uint64_t expert = number(2), page = number(3), grant = number(4), budget = number(5), planes = number(6);
    Driver driver;
    std::vector<Driver::Layer> geometry;
    for (int l = 0; l < layers; ++l) geometry.push_back({std::size_t(l), expert});
    driver.configure(geometry, experts, grant, experts - 1, {});
    int tries = 0;
    const auto physical = [&] {
        std::uint64_t bytes = 0;
        for (int l = 0; l < layers; ++l) bytes += planes * ((std::uint64_t(driver.capacity(std::size_t(l)) + driver.spares()) * (expert / planes) + page - 1) / page * page);
        return bytes;
    };
    try {
        const auto placement = driver.fill_within(budget, [&] {
            ++tries;
            for (int l = 0; l < layers; ++l)
                for (int e = 0; e < experts; ++e) driver.seed_counts(std::size_t(l), e, 1 + (l * 7 + e * 13) % 29, 100);
        }, physical);
        driver.log_fill(placement);         // both read the policy, which has to be there
        std::printf("placed %zu physical %llu tries %d\n", placement.size(), (unsigned long long)physical(), tries);
    } catch (const std::runtime_error& error) {
        std::printf("refused: %s\n", error.what());
    }
}
