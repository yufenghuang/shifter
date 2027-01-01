#pragma once

namespace shifter_native::cuda_slots {

// Shared by the expert and QSA block caches. A client publishes to readers
// only after its copy is ordered. Negative entries are never addresses.
inline constexpr int missing = -1, claimed = -2, evicted = -3;

struct Map {
    int* slot_of_key;
    int* key_of_slot;

    __device__ void retire(int slot, bool remember) const {
        const int previous = key_of_slot[slot];
        if (previous >= 0) slot_of_key[previous] = remember ? evicted : missing;
    }

    __device__ void bind(int key, int slot) const {
        key_of_slot[slot] = key;
        slot_of_key[key] = slot;
    }
};

}  // namespace shifter_native::cuda_slots
