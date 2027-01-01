#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <string>
#include <thread>

namespace shifter::host {

// The development switches of the SYCL engine, read once by each owner: kernels and their geometry must see the same settings
// as long as it lives.
struct SyclOverrides {
    struct Value {
        explicit Value(const char* name) {
            if (const char* value = std::getenv(name)) text.emplace(value);
        }
        const char* get() const { return text ? text->c_str() : nullptr; }
    private:
        std::optional<std::string> text;
    };

    Value gather_threads{"SHIFTER_SYCL_GATHER_THREADS"};
    [[nodiscard]] unsigned token_row_worker_limit(bool prefill) const {
        if (const auto* value = gather_threads.get()) return unsigned(std::max(1, std::atoi(value)));
        const auto cores = std::thread::hardware_concurrency();
        // File-backed rows can block on independent page faults. Keep more
        // reads in flight on wide prefill without changing decode workers.
        return prefill ? std::clamp(cores * 3, 8u, 32u) : std::clamp(cores / 3, 1u, 8u);
    }
    [[nodiscard]] std::size_t prefill_token_row_workers(std::size_t tokens) const {
        constexpr std::size_t tokens_per_worker = 32;
        return std::clamp<std::size_t>(tokens / tokens_per_worker, 1, token_row_worker_limit(true));
    }
    Value export_memory{"SHIFTER_SYCL_EXPORT_MEMORY"};   // Intel: device memory the in-process SYCL prefill imports (D50)
    // The Intel SYCL kernels (recipes/types/sycl/intel/kernels): off switches for A/B runs.
    Value sycl_gdn_xor{"SHIFTER_GDN_XOR"};               // 0: the GDN lane sums through shared memory (same bits)
    Value sycl_hc_pf{"SHIFTER_HC_PF"};                   // 0: HyperConnection projection without the up-mix read-ahead
    Value sycl_hcf_split_max{"SHIFTER_HCF_SPLIT_MAX"};   // widest pass of the narrow HyperConnection kernels (default 4)
    Value sycl_moe_down{"SHIFTER_SYCL_MOE_DOWN"};        // scalar: the routed down projection on FMA at every width
    Value sycl_gdn_state_fp16{"SHIFTER_GDN_STATE_FP16"}; // 1: repeatable verification windows keep the GDN state in FP16: 0.15 ms a round less, and rounded once a window, so the text depends on the widths
    Value sycl_gdn_lazy{"SHIFTER_GDN_LAZY"};             // 0: lazy GDN verification off (windows write state and checkpoints)
    Value sycl_verify_repeat{"SHIFTER_VERIFY_REPEAT"};   // 0: a verification pass writes over what it reads, so it cannot be run again
    Value sycl_gdn_esimd{"SHIFTER_GDN_ESIMD"};           // 0: the lazy GDN recurrence in the sub-group form (same bits)
};

// What the diagnostics and A/B runs of the native execution path ask for (types/sycl/intel). Read when the module is loaded.
struct SyclDiagnostics {
    using Value = SyclOverrides::Value;
    Value round_clock{"SHIFTER_ROUND_CLOCK"};                        // FILE: when each launch of a round was submitted and ran
    Value round_clock_first{"SHIFTER_ROUND_CLOCK_FIRST"};            // how many launches behind a host wait are followed one by one (default 60)
    Value capture_check{"SHIFTER_SYCL_CAPTURE_CHECK"};               // 1: compare what the launches of a pass wrote with what they declare
    Value capture_check_reads{"SHIFTER_SYCL_CAPTURE_CHECK_READS"};   // 1: the same for what they read
    Value capture_check_mib{"SHIFTER_SYCL_CAPTURE_CHECK_MIB"};       // the largest binding compared (default 256)
    Value capture_read_drop{"SHIFTER_SYCL_CAPTURE_READ_DROP"};       // the control: labels whose first state read goes undeclared
    Value capture_mib{"SHIFTER_SYCL_CAPTURE_MB"};                    // the largest pass that is copied to host memory twice (default 4096)
    Value capture_dump{"SHIFTER_SYCL_CAPTURE_DUMP"};                 // PREFIX: a captured pass as text
    Value capture_drop{"SHIFTER_SYCL_CAPTURE_DROP"};                 // the control: launches that a replay leaves out
    Value moe_gate_up{"SHIFTER_SYCL_MOE_GATE_UP"};                   // a8, a16: the routed gate and up projection in INT8
    Value up_plain{"SHIFTER_B70_UP_PLAIN"};                          // 0: unlinked up-mix launches in the older form
    Value moe_down{"SHIFTER_B70_DOWN"};                              // the forms of the routed down projection (moefuse_down_xmx.cpp)
    Value plan_off{"SHIFTER_NATIVE_PLAN_OFF"}, plan_on{"SHIFTER_NATIVE_PLAN_ON"};      // parts of the plan of a chained pass
    Value replay{"SHIFTER_NATIVE_REPLAY"}, replay_log{"SHIFTER_NATIVE_REPLAY_LOG"};    // forms in which a captured pass is run again
    Value replay_rounds{"SHIFTER_NATIVE_REPLAY_ROUNDS"}, replay_timeline{"SHIFTER_NATIVE_REPLAY_TIMELINE"};
    Value chain_log{"SHIFTER_NATIVE_CHAIN_LOG"}, chain_miss{"SHIFTER_NATIVE_CHAIN_MISS"}, chain_bound_us{"SHIFTER_NATIVE_CHAIN_BOUND_US"};
    Value chain_light{"SHIFTER_NATIVE_CHAIN_LIGHT"};
    Value verify_dump{"SHIFTER_NATIVE_VERIFY_DUMP"};                 // FILE: what each launch of a verification pass touches
};
inline const SyclDiagnostics sycl_diagnostics;

} // namespace shifter::host
