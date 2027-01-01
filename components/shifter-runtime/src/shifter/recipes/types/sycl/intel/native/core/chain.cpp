#include "shifter/native/host/sycl_overrides.h"
#include "chain.h"

#include <cstdlib>
#include <string_view>

namespace shifter_sycl::native {

// A kernel, not a memcpy: that would go to the copy engine, behind this queue and in front of whatever comes next on it.
void post(sycl::queue& q, std::uint32_t* host, const std::uint32_t* words) {
    q.single_task([=] {
        host[0] = words[0];
        host[1] = words[1];
    });
}

bool light() {
    static const bool on = [] { const char* v = shifter::host::sycl_diagnostics.chain_light.get(); return v && *v && std::string_view(v) != "0"; }();
    return on;
}

}  // namespace shifter_sycl::native
