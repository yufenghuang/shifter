// The host's choice of a draft tree, for tests/test_draft_tree.py. Input, one case after another: guesses, most, temperature, side_depth, how many worths,
// the worths, and the table's words. Output, a line a case: the rows of the window as parent:token, then the window's word. What a card
// makes of the same scores itself (Walker) has to be the same window, and its rows must have an order for the recurrent states.
#include "shifter/native/host/draft_tree.h"

#include <iostream>

// Past the keys that every row sees, rows off the likeliest path stay in front of the end of the block behind the pending token.
static_assert(shifter::draft_tree::side_depth(2043, 8, 2051, 4) == -1 && shifter::draft_tree::side_depth(2044, 8, 2051, 4) == 2 &&
              shifter::draft_tree::side_depth(2046, 8, 2051, 4) == 0 && shifter::draft_tree::side_depth(2047, 8, 2051, 4) == 3);

namespace {
bool walker_agrees(const shifter::draft_tree::Table& table, int most, float temperature, int side_depth, const std::vector<double>& worth,
                   const shifter::draft_tree::Window& window) {
    namespace tree = shifter::draft_tree;
    using tree::Walker, tree::kCandidates;
    Walker walker;
    float chance[8][Walker::kPlaces - 1] = {}, plain[8][Walker::kPlaces - 1] = {};       // by node and rank: as many as a parent may have children
    int choice[8][Walker::kPlaces - 1] = {}, candidate[8] = {}, token[8] = {7};
    const auto expand = [&](int node) {
        const auto scores = table.scores(walker.depth[node], candidate[node]);
        const float peak = *std::max_element(scores.begin(), scores.end());
        float sum = 0, sharp = 0;
        for (const float score : scores) sum += std::exp(score - peak), sharp += std::exp((score - peak) * (1 / temperature));
        for (int c = 0; c < kCandidates; ++c) {
            int rank = 0;
            for (int other = 0; other < kCandidates; ++other) rank += scores[other] > scores[c] || (scores[other] == scores[c] && other < c);
            if (rank >= tree::kNodes) continue;
            choice[node][rank] = c;
            plain[node][rank] = scores[c] - peak - std::log(sum);
            chance[node][rank] = (scores[c] - peak) * (1 / temperature) - std::log(sharp);
        }
        walker.offers(node, chance[node][0]);
    };
    walker.begin();
    expand(0);
    while (walker.count < std::min(tree::kNodes, table.guesses)) {
        const int from = walker.likeliest();
        if (from < 0) break;
        const int rank = walker.next[from], node = walker.take(from, plain[from][rank]);
        candidate[node] = choice[from][rank];
        token[node] = table.token(walker.depth[from], candidate[node]);
        if (rank + 1 < tree::kNodes) walker.offers(from, chance[from][rank + 1]);
        if (walker.depth[node] < table.guesses && walker.count < tree::kNodes) expand(node);
    }
    float price[8];
    for (int n = 0; n < 8; ++n) price[n] = n < int(worth.size()) ? float(worth[n]) : 1e30f;
    bool kept[Walker::kPlaces];
    if (walker.keep(most, side_depth, price, [](float x) { return std::exp(x); }, kept) != int(window.tokens.size()) - 1) return false;
    const auto word = walker.lay_out(kept, 8);
    if (word != window.word()) return false;
    for (int node = 0; node <= walker.count; ++node) if (kept[node] && window.tokens[walker.row_of[node]] != token[node]) return false;
    shifter::window_tree::Walk order;
    return !word || shifter::window_tree::walk(word, 8, order);
}
}

int main() {
    namespace tree = shifter::draft_tree;
    int guesses, most, side_depth, count;
    float temperature;
    while (std::cin >> guesses >> most >> temperature >> side_depth >> count) {
        std::vector<double> worth(count);
        for (auto& value : worth) std::cin >> value;
        std::vector<std::uint32_t> words(tree::table_words(guesses));
        for (auto& word : words) std::cin >> word;
        const auto nodes = tree::nodes_of(tree::grow(tree::Table{words.data(), guesses}, temperature).data(), most, side_depth);
        const auto window = tree::grown(7, std::span(nodes).first(tree::paid(nodes, worth)));
        if (!walker_agrees(tree::Table{words.data(), guesses}, most, temperature, side_depth, worth, window)) std::cout << "the walker chose another tree ";
        for (std::size_t row = 0; row < window.tokens.size(); ++row) std::cout << window.parents[row] << ':' << window.tokens[row] << ' ';
        std::cout << window.word() << '\n';
    }
}
