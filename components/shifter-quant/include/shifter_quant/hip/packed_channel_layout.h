// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace shifter_native {

// Extended native panels use the existing four-bit codes and states.
// Coalesced panels store K32-major planes after a 16-byte aligned header.
inline constexpr unsigned kCoalescedA1S1Panel = 7;
inline constexpr unsigned kCoalescedSignedPanel = 8;
inline constexpr unsigned kCoalescedPanelHeaderBytes = 16;

} // namespace shifter_native
