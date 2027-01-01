#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear_attention/gated_delta_net/recurrence/plan.h"
#include <climits>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace shifter_native::ops::detail::gated_delta_net {
RecurrenceRoute select_recurrence_route(int /*qk_heads*/, int /*value_heads*/, int tokens) {
    return tokens < 16 ? RecurrenceRoute::Recurrent : RecurrenceRoute::Chunked;
}

int select_value_tile(int /*qk_heads*/, int value_heads, int tokens, int multiprocessor_count) {
    // RTX 5090 stripe model of the ported four-stage packet recurrence: residency is limited by
    // shared memory; service times (ns per 16-token chunk, one and two CTAs per SM) measured at T=1024.
    struct Stripe { int width, resident, one_ns, full_ns; };
    constexpr std::array stripes{Stripe{8, 2, 463, 621}, Stripe{16, 2, 486, 812},
                                 Stripe{32, 2, 530, 912}, Stripe{64, 1, 884, 884}};
    const auto time = [multiprocessor_count](double blocks, Stripe stripe) {
        const auto capacity  = double(std::int64_t(multiprocessor_count) * stripe.resident);
        const auto remainder = std::fmod(blocks, capacity);
        double ns            = std::floor(blocks / capacity) * stripe.full_ns;
        if (remainder) {
            ns += stripe.one_ns;
            if (remainder > multiprocessor_count)
                ns += (remainder - multiprocessor_count) / multiprocessor_count * (stripe.full_ns - stripe.one_ns);
        }
        return ns;
    };
    int best = 32;
    double lowest = std::numeric_limits<double>::infinity();
    for (const Stripe stripe : stripes) {
        const double work = time(double(value_heads) * (kStateDim / stripe.width), stripe) * chunked::chunk_count(tokens);
        if (work < lowest) { best = stripe.width; lowest = work; }
    }
    return best;
}

} // namespace shifter_native::ops::detail::gated_delta_net
