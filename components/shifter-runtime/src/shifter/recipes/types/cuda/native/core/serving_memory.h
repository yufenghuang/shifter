#pragma once

#include "shifter/recipes/types/cuda/native/core/allocation_budget.h"

#include <memory>

namespace shifter_native::runtime {

// The engine creates one host ledger for the process, one device ledger per GPU and one budget
// per served instance. Host allocations are charged to the instance's limit and to the host
// ledger; device allocations to the instance's limit, checked against the GPU's ceiling.
std::shared_ptr<SharedHostBudget> make_host_ledger(std::size_t limit);
std::shared_ptr<SharedDeviceBudget> make_device_ledger(int device, std::size_t ceiling);
std::shared_ptr<AllocationBudget> make_budget(std::size_t device_limit, std::size_t host_limit,
                                              bool host_offload, bool file_offload,
                                              std::shared_ptr<SharedDeviceBudget> device,
                                              std::shared_ptr<SharedHostBudget> host);

} // namespace shifter_native::runtime
