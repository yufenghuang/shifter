#pragma once
// Which bindings each kernel of the engine has and which of them it may write: what the dependency analysis knows about a launch, beside
// the bindings the kernel itself reads (touched_bindings, kernel.h).
#include <cstdint>
#include <string_view>

namespace shifter_sycl {
struct KernelBindings {
    std::uint16_t declared = 0, writable = 0;       // a bit for each of the 12 bindings
    bool known = false;                             // false: every binding the kernel reads counts as written
    bool addresses = false;                         // it also reaches memory through addresses, which the bindings do not show
};
const KernelBindings* bindings_of(std::string_view name);       // null: not in the table
inline bool kernel_known(std::string_view name) { return bindings_of(name) != nullptr; }
}  // namespace shifter_sycl
