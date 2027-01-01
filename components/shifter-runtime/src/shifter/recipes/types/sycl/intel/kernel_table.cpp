#include "kernel_table.h"

#include <algorithm>
#include <array>
#include <iterator>

namespace shifter_sycl {
namespace {
struct Row { std::string_view name; std::uint16_t declared, writable; bool addresses; };
constexpr Row kRows[] = {       // sorted by name
#include "kernel_bindings.inc"
};
static_assert(std::ranges::is_sorted(kRows, {}, &Row::name));
}  // namespace

const KernelBindings* bindings_of(std::string_view name) {
    static const auto known = [] {
        std::array<KernelBindings, std::size(kRows)> all;
        std::ranges::transform(kRows, all.begin(), [](const Row& r) { return KernelBindings{r.declared, r.writable, true, r.addresses}; });
        return all;
    }();
    const auto at = std::ranges::lower_bound(kRows, name, {}, &Row::name);
    return at != std::end(kRows) && at->name == name ? &known[std::size_t(at - kRows)] : nullptr;
}
}  // namespace shifter_sycl
