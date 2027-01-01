#pragma once
// Today's kernels (kernel.h) as typed launches, until each has an entry of its own. The only file of the core that knows their calling form.
#include "../../kernel.h"
#include "launch.h"

#include <algorithm>
#include <stdexcept>

namespace shifter_sycl::native {

// A launch of one kernel, of a fused pair, or of several unordered dispatches of one kernel, with everything it points to.
struct Adapted {
    static constexpr std::uint32_t kParts = 4, kViews = 12, kConstants = 256;
    struct Part {
        View views[kViews];
        alignas(8) std::byte constants[kConstants];
        std::uint32_t constant_bytes;
        Groups groups;
        const std::uint32_t* indirect;
    };
    Kernel kernel;                     // one of the three
    FusedPair pair;
    MultiKernel multi;
    std::uint32_t parts;
    Part part[kParts];
};

template <class D> void set_link(D& d, const Link* link) {
    if constexpr (requires { d.link; }) d.link = link;
    else if (link) throw std::logic_error("adapt: this build's kernels take no link");
}

inline void run_adapted(sycl::queue& q, const Adapted& a, const Link* link) {
    Dispatch d[Adapted::kParts];
    for (std::uint32_t i = 0; i < a.parts; ++i) {
        const auto& p = a.part[i];
        d[i].bindings = p.views;
        d[i].push = p.constants;
        d[i].push_bytes = p.constant_bytes;
        d[i].groups = p.groups;
        d[i].indirect = p.indirect;
        set_link(d[i], link);
    }
    if (a.pair) a.pair(q, d[0], d[1]);
    else if (a.multi) a.multi(q, d, a.parts);
    else a.kernel(q, d[0]);
}

// Copies the dispatches' views and constants. The description (shape, ranges, what the kernel can do) is the caller's to fill in.
inline Launch adapt(Kernel kernel, FusedPair pair, MultiKernel multi, const Dispatch* dispatches, std::size_t count) {
    if (bool(kernel) + bool(pair) + bool(multi) != 1 || !count || count > Adapted::kParts || (kernel && count != 1) || (pair && count != 2))
        throw std::invalid_argument("adapt: not one way to launch");
    Adapted a{};
    a.kernel = kernel;
    a.pair = pair;
    a.multi = multi;
    a.parts = std::uint32_t(count);
    for (std::size_t i = 0; i < count; ++i) {
        const Dispatch& d = dispatches[i];
        if (d.push_bytes > Adapted::kConstants) throw std::invalid_argument("adapt: constants too large");
        std::copy(d.bindings, d.bindings + Adapted::kViews, a.part[i].views);
        if (d.push_bytes) std::memcpy(a.part[i].constants, d.push, d.push_bytes);
        a.part[i].constant_bytes = d.push_bytes;
        a.part[i].groups = d.groups;
        a.part[i].indirect = d.indirect;
    }
    return make<&run_adapted>(a);
}
inline Launch adapt(Kernel kernel, const Dispatch& d) { return adapt(kernel, nullptr, nullptr, &d, 1); }

}  // namespace shifter_sycl::native
