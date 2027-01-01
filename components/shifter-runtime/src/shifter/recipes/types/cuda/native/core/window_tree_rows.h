#pragma once
#include "shifter/native/host/window_tree.h"
#include <stdexcept>

// A verification window that is a draft tree (native/host/window_tree.h), as the kernels of a pass read it from device memory: written before
// the pass, so that one recorded graph takes every tree of its width. A pass over several sequences has one for each window, a line's too.
namespace shifter_native {

namespace window_tree = shifter::window_tree;

struct WindowTreeRows {
    std::int32_t position[window_tree::kRows];      // of each row in the text: that of row 0 and the row's depth
    std::int32_t slot[window_tree::kRows];          // where its keys, values and features lie: row 0's position and the row
    std::uint32_t path[window_tree::kRows];         // its ancestors and itself, window_tree::path
    std::uint32_t order, save, restore, word;       // window_tree::Walk, and the tree
};

// Those of the window `word` (0: a line) of `rows` rows whose first has position `start`.
inline WindowTreeRows window_tree_rows(std::uint32_t word, int rows, int start) {
    window_tree::Walk walk;
    if (word && !window_tree::walk(word, std::uint32_t(rows), walk)) throw std::invalid_argument("invalid draft tree of a verification window");
    if (!word)
        for (std::uint32_t row = 0; row < window_tree::kRows; ++row) walk.order |= row << (4 * row);
    WindowTreeRows out{};
    for (int row = 0; row < int(window_tree::kRows); ++row) {
        out.position[row] = start + (row < rows ? int(window_tree::depth(word, row)) : row);
        out.slot[row] = start + row;
        out.path[row] = row < rows ? window_tree::path(word, row) : window_tree::kLinePath;
    }
    out.order = walk.order; out.save = walk.save; out.restore = walk.restore; out.word = word;
    return out;
}

} // namespace shifter_native
