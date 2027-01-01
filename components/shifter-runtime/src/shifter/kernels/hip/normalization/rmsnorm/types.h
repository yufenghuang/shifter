#pragma once

namespace shifter_native::ops::detail::rmsnorm {
enum class Epilogue { Plain, Offset, SiluGated, SigmoidGated };

constexpr bool gated(Epilogue kind) {
    return kind == Epilogue::SiluGated || kind == Epilogue::SigmoidGated;
}

template <Epilogue Kind>
inline constexpr bool is_gated = gated(Kind);
} // namespace shifter_native::ops::detail::rmsnorm
