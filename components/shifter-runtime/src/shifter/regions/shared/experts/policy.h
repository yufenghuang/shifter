#pragma once
// The default rules for which experts stay on a GPU (design.md 7.1, "Shared default policy and native execution").
//
// Every backend and recipe uses these functions, on the host or inside a kernel. They are pure integer arithmetic, so
// identical inputs give identical decisions everywhere. recipes/types/memory/residency.py is the independent reference.
// A backend owns the rest: its directory, its copies, their order and the protection of readers.
//
// Demand. Each layer counts its visits. An expert routed in a visit gains one `kHeatOne`, however many rows selected it:
// it costs one transfer either way. A drafted row that is rejected later still counts, because its weights were read.
// Heat then loses a fixed share per visit of its layer.
//
// Replacement. A miss has already brought the weights to the GPU, so keeping them costs only the reuse of the expert
// they replace. The hottest miss is compared with the coldest idle resident, the next miss with the next one, and so
// on. Free slots go first. A resident routed in this visit, or part of an unfinished exchange, is not eligible, and
// neither is the only copy of an expert: that one needs an exchange (residency_policy.h). At equal heat the
// expert unused for longer leaves first, then the lower number: integer heat ends at zero, and a layer that routes few experts
// per visit leaves most residents there. A miss that is not kept is still served from temporary staging.
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SHIFTER_POLICY_FN __host__ __device__ inline
#else
#define SHIFTER_POLICY_FN inline
#endif

namespace shifter_native::experts::policy {

using Heat = std::uint32_t;
// Fine enough that experts unused for 80 visits still differ, and small enough that a float holds any heat exactly (24 bits).
inline constexpr Heat kHeatOne = 1u << 20;

struct Rule {
    std::uint32_t keep = 55706;     // share of heat kept per visit of the layer, of 65536 (0.85)
    Heat margin = 0;                // heat a miss must have beyond its victim
};

// The most heat an expert can hold: one routed in every visit.
SHIFTER_POLICY_FN Heat ceiling(const Rule& rule) { return Heat((std::uint64_t(kHeatOne) << 16) / (65536u - rule.keep)); }

// `heat` as it was `age` visits ago, now.
SHIFTER_POLICY_FN Heat decayed(Heat heat, std::uint32_t age, const Rule& rule) {
    std::uint64_t keep = rule.keep, value = heat;
    for (; age && value; age >>= 1) {
        if (age & 1u) value = value * keep >> 16;
        keep = keep * keep >> 16;
    }
    return Heat(value);
}

// An expert as the rule compares it: its heat now, and how many visits of its layer ago it was last routed.
struct Standing {
    Heat heat;
    std::uint32_t idle;
    int expert;
};

// Whether `a` leaves before `b`, and whether `a` is admitted before `b`.
SHIFTER_POLICY_FN bool colder(const Standing& a, const Standing& b) {
    return a.heat != b.heat ? a.heat < b.heat : a.idle != b.idle ? a.idle > b.idle : a.expert < b.expert;
}
SHIFTER_POLICY_FN bool hotter(const Standing& a, const Standing& b) {
    return a.heat != b.heat ? a.heat > b.heat : a.idle != b.idle ? a.idle < b.idle : a.expert < b.expert;
}

// Whether a miss takes its victim's slot. `cost`: what keeping it costs beyond serving it, in heat (one miss = kHeatOne).
SHIFTER_POLICY_FN bool admits(Heat incoming, Heat victim, Heat cost, const Rule& rule) {
    return std::uint64_t(incoming) > std::uint64_t(victim) + cost + rule.margin;
}

// The heat a prompt gives an expert it routed `count` times in its last `tokens` tokens: what it would hold in decode
// if each visit routed it with that probability.
SHIFTER_POLICY_FN Heat seeded(std::uint64_t count, std::uint64_t tokens, const Rule& rule) {
    const std::uint64_t most = ceiling(rule), share = tokens ? count * most / tokens : 0;
    return Heat(share < most ? share : most);
}

} // namespace shifter_native::experts::policy
#undef SHIFTER_POLICY_FN
