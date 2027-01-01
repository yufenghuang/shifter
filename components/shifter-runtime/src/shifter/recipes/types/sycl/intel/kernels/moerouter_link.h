#pragma once
// The form of the matrix router that takes a link (moerouter_xmx.cpp: one launch; the plain form is two, moerouter_matrix.cpp).
#include "../kernel.h"

namespace mr {
void router_linked(sycl::queue& queue, const shifter_sycl::Dispatch& d, std::uint32_t tokens);        // 1 .. 8

// Its work-groups, of 16 threads: 17 score, the rest rotate the input, 12 blocks of 512 columns a row. Few groups leave cores free for gate/up behind it.
constexpr std::uint32_t router_groups(std::uint32_t tokens) { return 17 + (12 * tokens + 15) / 16; }
constexpr std::uint32_t router_local_memory(std::uint32_t tokens) { return tokens <= 4 ? 4096 : 8192; }
constexpr std::uint32_t router_early_bytes() { return 17 * 16 * 4 * 512; }
}  // namespace mr
