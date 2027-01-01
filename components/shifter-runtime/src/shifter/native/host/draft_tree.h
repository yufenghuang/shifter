// Which rows a round verifies: the draft tree and its price, one rule for every GPU. The Python form is recipes/drafting.py (best_first, Window.grown) and
// WindowPolicy.tree, which tests/test_draft_tree.py holds against this file.
// DDTree (Ringel and Romano, arXiv:2604.12989); the walk over a block drafter's candidates as in B-Line's df_tree (Apache-2.0).
//
// A tree is grown best first from all sixteen candidates of every parent, with the chances of the drafter's scores over a temperature: drafters are too sure of
// themselves, and the temperature decides between depth and breadth. What a node is worth is the drafter's own chance, without the temperature.
// A card may grow it (types/sycl/intel/kernels/dflash_tree.cpp) or leave its scores for `grow`: both give the same kGrownWords words, and what follows
// (`nodes_of`, `paid`, `grown`) is the same code.
#pragma once
#include "shifter/native/host/window_tree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <span>
#include <vector>

namespace shifter::draft_tree {

inline constexpr int kCandidates = 16, kNodes = 7;
// Words of a block's table: the candidates' tokens [guesses][16], then their scores (float) for every step the drafter can take [1 + 16 (guesses - 1)][16]:
// group 0 behind the pending token, group 1 + 16 (d - 1) + p for guess d behind candidate p of the guess before.
constexpr int table_words(int guesses) { return kCandidates * guesses + kCandidates * (1 + kCandidates * (guesses - 1)); }

struct Table {
    const std::uint32_t* words;
    int guesses;
    std::uint32_t token(int depth, int candidate) const { return words[depth * kCandidates + candidate]; }
    std::array<float, kCandidates> scores(int depth, int before) const {
        std::array<float, kCandidates> out;
        std::memcpy(out.data(), words + (guesses + (depth ? 1 + kCandidates * (depth - 1) + before : 0)) * kCandidates, sizeof(out));
        return out;
    }
};

// A grown tree: the count, the tokens at 1, the parents at 9 (a node's number from 1, 0 the pending token) and the logarithms of the chances at 17, without
// the temperature. The nodes stand in the order in which they were chosen.
inline constexpr int kGrownWords = 24;
using Grown = std::array<std::uint32_t, kGrownWords>;
inline Grown grow(const Table& table, float temperature) {
    struct Rows { std::array<int, kCandidates> order; std::array<float, kCandidates> chance, plain; };
    Rows rows[kNodes + 1];
    int depth[kNodes + 1] = {}, before[kNodes + 1] = {}, taken[kNodes + 1] = {};
    float chance[kNodes + 1] = {}, belief[kNodes + 1] = {}, offer[kNodes + 1];
    constexpr float never = -3.0e38f;
    std::fill(std::begin(offer), std::end(offer), never);
    const auto logs = [](std::array<float, kCandidates> scores) {
        const float top = *std::max_element(scores.begin(), scores.end());
        float sum = 0;
        for (const float score : scores) sum += std::exp(score - top);
        for (float& score : scores) score -= top + std::log(sum);
        return scores;
    };
    const auto expand = [&](int node) {
        auto scores = table.scores(depth[node], before[node]);
        for (const float score : scores)
            if (!std::isfinite(score)) return;                  // no numbers: nothing grows behind this node
        Rows& row = rows[node];
        row.plain = logs(scores);
        for (int i = 0; i < kCandidates; ++i) row.order[i] = i;
        std::stable_sort(row.order.begin(), row.order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        for (float& score : scores) score *= 1.0f / temperature;
        row.chance = logs(scores);
        offer[node] = chance[node] + row.chance[row.order[0]];
    };
    Grown out{};
    const int most = std::min(kNodes, table.guesses);
    int count = 0;
    expand(0);
    while (count < most) {
        const int from = int(std::max_element(std::begin(offer), std::end(offer)) - std::begin(offer));
        if (!(offer[from] > -1.0e30f)) break;
        const int candidate = rows[from].order[taken[from]], node = ++count;
        out[node] = table.token(depth[from], candidate);
        out[8 + node] = std::uint32_t(from);
        depth[node] = depth[from] + 1;
        before[node] = candidate;
        chance[node] = offer[from];
        belief[node] = belief[from] + rows[from].plain[candidate];
        std::memcpy(&out[16 + node], &belief[node], sizeof(float));
        offer[from] = ++taken[from] < kCandidates ? chance[from] + rows[from].chance[rows[from].order[taken[from]]] : never;
        if (depth[node] < table.guesses && node < most) expand(node);
    }
    out[0] = std::uint32_t(count);
    return out;
}

struct Node { double reach; int parent, depth, token, rank; };       // recipes/drafting.py: Node

// The `side_depth` of a window of up to `rows` rows whose first has position `start`. While its rows see all of their keys, up to `every`, a tree may have
// any shape. Past that a row chooses among pooled blocks of `ratio` tokens, and a block that ends behind the pending token has the key of the likeliest
// path: other rows stay in front of its last position.
SHIFTER_TREE_FN int side_depth(int start, int rows, int every, int ratio) { return start + rows <= every ? -1 : ratio - 1 - (start + 1) % ratio; }

// The first `most` nodes of a grown tree. Nodes off the likeliest path stay in front of `side_depth` (negative: anywhere; 0: the tree is a line), and what
// stands behind a node that falls away falls with it.
inline std::vector<Node> nodes_of(const std::uint32_t* words, int most, int side_depth = -1) {
    std::vector<Node> nodes;
    int kept[8] = {-1}, depth[8] = {-1};        // by the card's numbers: the place among `nodes`, the depth
    bool main[8] = {true}, there[8] = {true}, followed[8] = {};
    const int count = std::min(int(words[0]), kNodes);
    for (int number = 1; number <= count && int(nodes.size()) < most; ++number) {
        const int from = int(words[8 + number]);
        if (from < 0 || from >= number) break;
        depth[number] = depth[from] + 1;
        main[number] = main[from] && !followed[from];
        const int rank = followed[from] ? 1 : 0;
        followed[from] = true;
        there[number] = there[from] && (side_depth < 0 || depth[number] < side_depth || main[number]);
        if (!there[number]) continue;
        float chance;
        __builtin_memcpy(&chance, words + 16 + number, sizeof(chance));
        kept[number] = int(nodes.size());
        nodes.push_back({std::isfinite(chance) ? std::exp(double(chance)) : 0.0, kept[from], depth[number], int(words[number]), rank});
    }
    return nodes;
}

// `grow`, `nodes_of`, `paid` and `grown` for a kernel that has a node's continuations only once it has taken the node: the same nodes, in the same order,
// on the same rows. Node 0 is the pending token. The kernel holds the ranked continuations; `next[n]` is the rank of node n's best free one.
struct Walker {
    static constexpr int kPlaces = kNodes + 1;
    float chance[kPlaces], belief[kPlaces], offer[kPlaces];     // logarithms: a node's own with the temperature, without it, its best free continuation's
    int parent[kPlaces], depth[kPlaces], next[kPlaces], main[kPlaces], count;       // nodes 1 .. count; depth: guesses in front of the continuations
    int row_of[kPlaces], stack[kPlaces];
    static constexpr float kNever = -3.0e38f;

    SHIFTER_TREE_FN void begin() {
        count = 0;
        chance[0] = belief[0] = 0; parent[0] = -1; depth[0] = next[0] = 0; main[0] = 1; offer[0] = kNever;
    }
    // `value`: the logarithm of the chance of the node's continuation of rank `next`. No number: nothing grows behind the node.
    SHIFTER_TREE_FN void offers(int node, float value) { offer[node] = chance[node] + value; }
    SHIFTER_TREE_FN int likeliest() const {
        int best = -1;
        float value = -1.0e30f;
        for (int node = 0; node <= count; ++node) if (offer[node] > value) { value = offer[node]; best = node; }
        return best;
    }
    // The best free continuation of `from` becomes a node; `plain`: the logarithm of its chance without the temperature.
    SHIFTER_TREE_FN int take(int from, float plain) {
        const int node = ++count, rank = next[from]++;
        chance[node] = offer[from];
        belief[node] = belief[from] + plain;
        parent[node] = from; depth[node] = depth[from] + 1; next[node] = 0; main[node] = main[from] && !rank;
        offer[from] = offer[node] = kNever;
        return node;
    }
    // Which nodes the window has: the first `most` that `side_depth` allows, and of them those that pay by `worth`; how many. `kept[n]`: node n is one of them.
    template <class Exp>
    SHIFTER_TREE_FN int keep(int most, int side_depth, const float* worth, const Exp& exp, bool (&kept)[kPlaces]) const {
        float earned = 1, best = 0;
        int pick = 0, there = 0, last = 0;
        kept[0] = true;
        for (int node = 1; node <= count; ++node) {
            kept[node] = kept[parent[node]] && (side_depth < 0 || depth[node] - 1 < side_depth || main[node]);
            if (!kept[node] || there == most) continue;
            earned += exp(belief[node]);
            ++there;
            const float gain = earned - worth[there];
            if (!pick || gain > best) { best = gain; pick = there; last = node; }
        }
        for (int node = last + 1; node <= count; ++node) kept[node] = false;
        return pick;
    }
    // The rows of the kept nodes, and the window's word. `rows`: how many rows there are at most; the first nodes get them.
    SHIFTER_TREE_FN std::uint32_t lay_out(bool (&kept)[kPlaces], int rows) {
        for (int node = 1, taken = 1; node <= count; ++node) if (kept[node] && ++taken > rows) kept[node] = false;
        std::uint32_t tree = 1;
        bool line = true;
        int top = 0, row = 0;
        stack[top++] = 0;
        while (top) {
            const int node = stack[--top];
            row_of[node] = row;
            if (row) {
                tree |= std::uint32_t(row_of[parent[node]]) << (4 * row);
                line = line && row_of[parent[node]] == row - 1;
            }
            ++row;
            for (int child = count; child > node; --child) if (kept[child] && parent[child] == node) stack[top++] = child;
        }
        return line ? 0 : tree;
    }
};

// How many of `nodes` pay: together they must earn worth[count], the tokens that a round with so many guesses costs.
inline int paid(std::span<const Node> nodes, std::span<const double> worth) {
    double value = 1, best = 0;
    int pick = 0;
    for (int count = 1; count <= int(nodes.size()) && count < int(worth.size()); ++count) {
        value += nodes[count - 1].reach;
        if (const double gain = value - worth[count]; !pick || gain > best) best = gain, pick = count;
    }
    return pick;
}

struct Window {
    std::vector<int> tokens, parents;       // row 0 is the pending token, its parent -1
    int line() const {                      // rows of the leading chain
        int rows = 1;
        while (rows < int(parents.size()) && parents[rows] == rows - 1) ++rows;
        return rows;
    }
    std::uint32_t word() const {
        if (line() == int(parents.size())) return 0;
        std::uint32_t tree = 1;
        for (std::size_t row = 1; row < parents.size(); ++row) tree |= std::uint32_t(parents[row]) << (4 * row);
        return tree;
    }
    std::vector<int> path(int row) const {  // the tokens from row 0 to `row`
        std::vector<int> out;
        for (; row >= 0; row = parents[row]) out.push_back(tokens[row]);
        return {out.rbegin(), out.rend()};
    }
};
// Each row's likeliest continuation follows it, so the likeliest path has the first rows.
inline Window grown(int pending, std::span<const Node> nodes) {
    Window window{{pending}, {-1}};
    const auto visit = [&](const auto& self, int node, int row) -> void {
        for (int child = node + 1; child < int(nodes.size()); ++child)
            if (nodes[child].parent == node) {
                window.tokens.push_back(nodes[child].token);
                window.parents.push_back(row);
                self(self, child, int(window.tokens.size()) - 1);
            }
    };
    visit(visit, -1, 0);
    return window;
}

// The rows that the target's choices behind every row confirm, as window_tree::path has them, and how many.
struct Accepted { std::uint32_t path = 0; int count = 1, last = 0; };
template <class Token, class Winner>
SHIFTER_TREE_FN Accepted accepted(std::uint32_t tree, const Token* tokens, const Winner* winners, int rows) {
    Accepted out;
    for (int row = 1; row < rows; ++row)            // a row stands behind its parent, so one pass finds the path
        if (int(window_tree::parent(tree, row)) == out.last && int(tokens[row]) == int(winners[out.last])) {
            out.path |= std::uint32_t(row) << (4 * out.count++);
            out.last = row;
        }
    return out;
}

} // namespace shifter::draft_tree
