#pragma once

// Development switches: one resident server measures several implementations without loading the model again
// (tools/rtx5090/screen.py).  SHIFTER_SWITCHES names a file of "name=value" lines.  generation() reads it again when it
// changes; a program that sees a new generation drops its captured graphs, so a launch site may choose its kernel with
// value("name") while it records.  Without SHIFTER_SWITCHES, value("name") is the fallback and nothing ever changes.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <sys/stat.h>

namespace shifter_native::dev {

// The program or drafter whose graphs depend on the switches owns one of these.
class Switches {
public:
    Switches() { if (const char* name = std::getenv("SHIFTER_SWITCHES")) path = name; }

    // A number that changes whenever a switch value changed: graphs captured before the change are stale.
    std::uint64_t generation() {
        if (path.empty()) return count;
        const std::lock_guard lock(mutex);
        refresh();
        return count;
    }

    // The current value of a switch. It changes only in generation(), so one graph records with one set of values.
    // The first read of each name after a change is printed, so that a screen can check that the switch was consulted.
    long value(const char* name, long fallback = 0) {
        if (path.empty()) return fallback;
        const std::lock_guard lock(mutex);
        if (!loaded) refresh();
        const auto found = values.find(std::string_view(name));
        if (found == values.end()) return fallback;
        if (reported.insert(found->first).second) std::fprintf(stderr, "dev switch read: %s=%ld\n", name, found->second);
        return found->second;
    }

private:
    std::mutex mutex;
    std::string path;
    std::map<std::string, long, std::less<>> values;
    std::set<std::string, std::less<>> reported;
    std::uint64_t count = 1;
    std::chrono::steady_clock::time_point checked{};
    std::string content;
    bool loaded = false;

    // Reads the file again at most every 20 ms; counts a change of its content.
    void refresh() {
        if (path.empty()) return;
        const auto now = std::chrono::steady_clock::now();
        if (loaded && now - checked < std::chrono::milliseconds(20)) return;
        checked = now;
        struct stat info{};
        if (stat(path.c_str(), &info) != 0) return;     // being replaced: the next look finds it
        std::ifstream file(path);
        if (!file) return;
        std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (loaded && text == content) return;
        content = std::move(text);
        std::map<std::string, long, std::less<>> next;
        std::size_t at = 0;
        while (at < content.size()) {
            auto end = content.find('\n', at);
            if (end == std::string::npos) end = content.size();
            const std::string line = content.substr(at, end - at);
            at = end + 1;
            const auto equals = line.find('=');
            if (line.empty() || line.front() == '#' || equals == std::string::npos) continue;
            next[line.substr(0, equals)] = std::strtol(line.c_str() + equals + 1, nullptr, 0);
        }
        if (loaded && next == values) return;
        values = std::move(next);
        reported.clear();
        if (loaded) ++count;
        loaded = true;
    }
};

}  // namespace shifter_native::dev
