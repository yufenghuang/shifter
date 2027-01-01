// A verification window that is a draft tree, as one 32-bit word (recipes/drafting.py: Window). For the kernels and engines of every backend.
//
// Bit 0 is set, and bits [4 j, 4 j + 4) hold the parent row of row j, 1 <= j < 8. Row 0 is the pending token, a parent stands in front of its children,
// and 0 is a line (each row follows the one before it). A row has the position of row 0 plus its depth and sees its ancestors and itself; its key and value
// lie at row 0's place plus its row until the path that the target confirms is moved to its positions.
// The representation, and the walk of a recurrence over it with one state in registers, follow B-Line (Apache-2.0, include/xenithium/kernels/rows.hpp:
// kSegTree, tree_aux_word), itself after DDTree (Ringel and Romano, arXiv:2604.12989).
#pragma once
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define SHIFTER_TREE_FN __host__ __device__ constexpr
#else
#define SHIFTER_TREE_FN constexpr
#endif

namespace shifter::window_tree {

inline constexpr std::uint32_t kRows = 8, kLinePath = 0x76543210u;
inline constexpr std::uint32_t kInTable = 2;       // in place of a tree word, for a launch over windows of several sequences: each row's place and path are in its table

SHIFTER_TREE_FN std::uint32_t parent(std::uint32_t tree, std::uint32_t row) { return tree ? (tree >> (4 * row)) & 15u : row - 1; }       // row >= 1
SHIFTER_TREE_FN std::uint32_t depth(std::uint32_t tree, std::uint32_t row) {
    if (!tree) return row;
    std::uint32_t d = 0;
    for (std::uint32_t step = 0; step + 1 < kRows; ++step)
        if (row) { row = (tree >> (4 * row)) & 15u; ++d; }
    return d;
}
// The rows from row 0 to `row`, four bits each: bits [4 d, 4 d + 4) name the one at depth d. Only the first depth(row) + 1 mean anything.
SHIFTER_TREE_FN std::uint32_t path(std::uint32_t tree, std::uint32_t row) {
    if (!tree) return kLinePath;
    std::uint32_t word = 0;
    for (std::uint32_t step = 0; step < kRows; ++step) {
        word = (word << 4) | row;
        if (!row) break;
        row = (tree >> (4 * row)) & 15u;
    }
    return word;
}
SHIFTER_TREE_FN std::uint32_t on_path(std::uint32_t path, std::uint32_t depth) { return (path >> (4 * depth)) & 15u; }

// In which order a recurrence takes the rows with one state at hand and room for one more. order: four bits a step, the row and, above it (8), whether the
// row is taken beside the state (it has nothing behind it: computed from the state, which stays). save: rows behind which the state is put away.
// restore: rows in front of which it is taken back. The smaller branch goes first, so a tree of eight rows never needs a second place: a branch that does
// has five rows at least, and two of those with their parent would be eleven.
struct Walk { std::uint32_t order = 0, save = 0, restore = 0; };
struct WalkSpace { std::uint32_t kids[kRows], need[kRows], size[kRows], stack[kRows + 1]; };        // what the walk works in: a card's shared memory
SHIFTER_TREE_FN bool walk(std::uint32_t tree, std::uint32_t rows, Walk& out, WalkSpace& space) {
    out = {};
    if (!tree || !rows || rows > kRows) return false;
    auto &kids = space.kids, &need = space.need, &size = space.size;
    for (std::uint32_t row = 0; row < kRows; ++row) kids[row] = need[row] = size[row] = 0;
    for (std::uint32_t row = 1; row < rows; ++row) {
        if (parent(tree, row) >= row) return false;
        kids[parent(tree, row)] |= 1u << row;
    }
    const auto inner = [&](std::uint32_t row) { std::uint32_t n = 0; for (std::uint32_t k = row + 1; k < rows; ++k) n += (kids[row] >> k & 1u) && kids[k]; return n; };
    for (std::uint32_t row = rows; row-- > 0;) {
        size[row] = 1; need[row] = inner(row) > 1;
        for (std::uint32_t k = row + 1; k < rows; ++k)
            if (kids[row] >> k & 1u) { size[row] += size[k]; if (need[k] > need[row]) need[row] = need[k]; }
    }
    auto& stack = space.stack;
    std::uint32_t top = 0, step = 0;                                 // rows still to take; bit 8: the state is put back first
    stack[top++] = 0;
    bool kept = false; std::uint32_t keeper = 0, waiting = 0;        // whose state is put away, and how many branches still start from it
    while (top) {
        const std::uint32_t entry = stack[--top], row = entry & 15u;
        if (entry & 256u) { if (!kept || keeper != parent(tree, row)) return false; out.restore |= 1u << row; if (!--waiting) kept = false; }
        out.order |= row << (4 * step++);
        for (std::uint32_t k = row + 1; k < rows; ++k)
            if ((kids[row] >> k & 1u) && !kids[k]) out.order |= (k | 8u) << (4 * step++);
        std::uint32_t left = 0, count = inner(row);
        for (std::uint32_t k = row + 1; k < rows; ++k) if ((kids[row] >> k & 1u) && kids[k]) left |= 1u << k;
        if (count > 1) {
            if (kept) return false;
            kept = true; keeper = row; waiting = count - 1; out.save |= 1u << row;
        }
        for (std::uint32_t n = count; n > 0; --n) {                  // the largest first onto the stack: it is taken last
            std::uint32_t pick = kRows;
            for (std::uint32_t k = 0; k < rows; ++k)
                if ((left >> k & 1u) && (pick == kRows || need[k] > need[pick] || (need[k] == need[pick] && size[k] > size[pick]))) pick = k;
            left &= ~(1u << pick);
            stack[top++] = pick | (n > 1 ? 256u : 0u);
        }
    }
    return step == rows;
}
constexpr bool walk(std::uint32_t tree, std::uint32_t rows, Walk& out) {
    WalkSpace space{};
    return walk(tree, rows, out, space);
}

// Four bits a step, the rows of an accepted path; 0 for the first rows of the window themselves.
constexpr std::uint32_t path_rows(std::uint32_t path, std::uint32_t count) {        // how many rows of the window the path reaches into
    std::uint32_t last = 0;
    for (std::uint32_t n = 0; n < count; ++n) { const std::uint32_t row = path ? on_path(path, n) : n; if (row + 1 > last) last = row + 1; }
    return last;
}

}  // namespace shifter::window_tree
