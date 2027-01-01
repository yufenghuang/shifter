#pragma once
#include "shifter/recipes/shared/native/common/draft_policy.h"

namespace shifter_native::models::qwen4_moe {
// What the depth policy assumes before it has measured this device: a draft step, then rounds of one to four rows.
inline DraftCosts draft_costs() { return {0.36, {4.2, 4.95, 5.55, 6.0}}; }
}
