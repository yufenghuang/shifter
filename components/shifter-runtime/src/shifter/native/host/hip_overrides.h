#pragma once

#include <cstdlib>
#include <optional>
#include <string>

namespace shifter::host {

// The development switches of the HIP submission path (recipes/types/hip/native), read once, at the first use.
struct HipOverrides {
    struct Value {
        explicit Value(const char* name) {
            if (const char* value = std::getenv(name)) text.emplace(value);
        }
        const char* get() const { return text ? text->c_str() : nullptr; }
    private:
        std::optional<std::string> text;
    };

    Value submission{"SHIFTER_HIP_SUBMISSION"};           // aql, hip: goes before what the profile asks for
    Value host_arguments{"SHIFTER_HOST_ARGUMENTS"};
    Value log{"SHIFTER_AQL_LOG"};                         // level of the messages
    Value packets{"SHIFTER_AQL_PACKETS"}, packets_from{"SHIFTER_AQL_PACKETS_FROM"};   // FILE: the packets of single launches
    Value host_kargs{"RADIANCE_AQL_HOST_KARGS"};          // 1: kernel arguments stay in host memory
    Value chain{"RADIANCE_AQL_CHAIN"};                    // 0: no chained launches
    Value chain_fence{"RADIANCE_AQL_CHAIN_FENCE"};        // 1: every chained launch keeps its acquire
    Value host_chain{"RADIANCE_AQL_HOST_CHAIN"};          // 1: chained launches also where they are off by default
    Value stamp{"RADIANCE_AQL_STAMP"}, stamp_out{"RADIANCE_AQL_STAMP_OUT"};           // N: times of every Nth pass, into FILE
    Value profile{"RADIANCE_AQL_PROFILE"};
    Value numa_node{"RADIANCE_PINNED_NUMA_NODE"}, numa_policy{"RADIANCE_PINNED_NUMA_POLICY"};
    Value hsa_tools{"HSA_TOOLS_LIB"};                     // what the user's own tools put there; ours is added in front
};

// A function, because the first reader runs while the library is being loaded.
inline const HipOverrides& hip_overrides() {
    static const HipOverrides record;
    return record;
}

} // namespace shifter::host
