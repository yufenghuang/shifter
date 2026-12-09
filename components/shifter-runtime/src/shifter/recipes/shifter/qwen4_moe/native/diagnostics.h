#pragma once

#include <array>
#include <cstdio>
#include <functional>
#include <string_view>

namespace shifter_native::models::qwen4_moe {

enum class LogLevel { Debug, Info, Warning };
using DiagnosticSink = std::function<void(LogLevel, std::string_view)>;

template <typename... Args>
void report(const DiagnosticSink& sink, LogLevel level, const char* format, Args... args) noexcept {
    if (!sink) return;
    std::array<char, 1024> text{};
    const auto length = std::snprintf(text.data(), text.size(), format, args...);
    if (length < 0) return;
    auto message = std::string_view{text.data()};
    if (message.ends_with('\n')) message.remove_suffix(1);
    try { sink(level, message); } catch (...) {
        // Diagnostics must not interrupt execution or mask the original failure.
    }
}

} // namespace shifter_native::models::qwen4_moe
