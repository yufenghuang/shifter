"""native/host/window_tree.h: every draft tree of up to eight rows, walked with one state at hand and one put away."""
import shutil
import subprocess
from pathlib import Path

import pytest

SOURCE = Path(__file__).parents[1] / "src"
PROGRAM = r'''
#include "shifter/native/host/window_tree.h"
#include <cstdio>
using namespace shifter::window_tree;
int main() {
    long trees = 0, bad = 0;
    for (unsigned rows = 1; rows <= 8; ++rows) {
        unsigned p[8]{}; long all = 1;
        for (unsigned r = 1; r < rows; ++r) all *= r;
        for (long code = 0; code < all; ++code) {
            long c = code; std::uint32_t tree = 1;
            for (unsigned r = 1; r < rows; ++r) { p[r] = c % r; c /= r; tree |= p[r] << (4 * r); }
            Walk w; ++trees;
            if (!walk(tree, rows, w)) { ++bad; continue; }
            int state = -1, saved = -1; unsigned seen = 0; bool ok = true;
            for (unsigned s = 0; s < rows; ++s) {
                const unsigned e = (w.order >> (4 * s)) & 15, row = e & 7;
                if (w.restore >> row & 1) state = saved;
                ok &= state == (row ? int(p[row]) : -1) && !(seen >> row & 1); seen |= 1u << row;
                if (!(e & 8)) state = row;
                if (w.save >> row & 1) saved = row;
                unsigned d = 0; for (unsigned r = row; r; r = p[r]) ++d;
                ok &= depth(tree, row) == d && on_path(path(tree, row), d) == row && on_path(path(tree, row), 0) == 0;
            }
            bad += !ok || seen != (1u << rows) - 1;
        }
    }
    Walk w;
    bad += walk(1u | 3u << 4, 4, w);                      // a parent behind its child
    bad += path_rows(0, 3) != 3 || path_rows(0x640u, 3) != 7;
    std::printf("%ld %ld\n", trees, bad);
}
'''


def test_every_tree_is_walked_from_the_state_behind_each_parent(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    (tmp_path / "walk.cpp").write_text(PROGRAM)
    subprocess.run([compiler, "-std=c++20", "-O1", "-I", SOURCE, tmp_path / "walk.cpp", "-o", tmp_path / "walk"], check=True)
    trees, bad = subprocess.run([tmp_path / "walk"], check=True, capture_output=True, text=True).stdout.split()
    assert (int(trees), int(bad)) == (sum((1, 1, 2, 6, 24, 120, 720, 5040)), 0)
