// What a cache resize may leave behind, for every backend (see runtime/regions.py).
//
//   ResizeRefused             nothing was changed, or the cache is whole at the size it reports: serving goes on.
//   any other exception       the directory, the contents and the allocations may disagree: the program is not used again.
//
// `ResizeGuard` keeps the second case: it is entered before the first change and left after the last one. An exception in
// between leaves the mark, and whoever starts the next step calls `check`.
#pragma once

#include <stdexcept>
#include <string>

namespace shifter_native::resize {

struct ResizeRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class ResizeMark {
public:
    void check() const {
        if (set_) throw std::runtime_error("a cache resize failed part way: the program must be prepared again");
    }

private:
    friend class ResizeGuard;
    bool set_ = false;
};

class ResizeGuard {
public:
    explicit ResizeGuard(ResizeMark& mark) : mark_(mark) { mark_.check(); mark_.set_ = true; }
    void complete() { mark_.set_ = false; }

private:
    ResizeMark& mark_;
};

// Tests stop a resize at a named point: `moved` (contents copied, directory not published), `published` (directory
// written, memory not trimmed), `sized` (memory changed, the last device value not written).
inline std::string& planned_failure() {
    static std::string point;
    return point;
}

inline void point(const char* name) {
    if (planned_failure().empty() || planned_failure() != name) return;
    planned_failure().clear();
    throw std::runtime_error(std::string("injected resize failure: ") + name);
}

} // namespace shifter_native::resize
