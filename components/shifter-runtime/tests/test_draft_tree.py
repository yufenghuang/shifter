"""Best-first draft trees: their construction, their order in a window, and the word that the kernels read."""
import itertools
import math
import random
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from shifter.recipes.proposals import Candidates, Node, SharedWidth, Window, best_first, exactly, side_depth, tree_tokens
from shifter.recipes.native_tree import packed, parents, GROWN_WORDS, GrownTree
from shifter.recipes.proposals import WindowPolicy
from shifter.recipes.shifter.qwen4_moe.dflash2_policy import Tuning, tuning_from


def candidates(seed, depth=7, width=16):
    rng = random.Random(seed)
    return Candidates([[100 * d + c for c in range(width)] for d in range(depth)],
                      [[[rng.random() * 6 for _ in range(width)] for _ in range(width if d else 1)] for d in range(depth)])


def shares(scores, temperature=1.0):
    weights = [math.exp(score / temperature) for score in scores]
    return [weight / sum(weights) for weight in weights]


def likeliest(offer, temperature, count):
    """The chances of the `count` likeliest nodes of the whole tree. A node of the `count` likeliest has every ancestor among them."""
    out, layer = [], [(1.0, 0)]
    for depth in range(count):
        layer = sorted(((reach * share, c) for reach, before in layer for c, share in enumerate(shares(offer.scores[depth][before], temperature))), reverse=True)[:count]
        out += [reach for reach, _ in layer]
    return sorted(out, reverse=True)[:count]


@pytest.mark.parametrize("temperature", [1.0, 1.5])
def test_every_prefix_is_the_best_tree_of_its_size_by_the_chances_over_the_temperature(temperature):
    for seed in range(40):
        offer = candidates(seed)
        nodes = best_first(offer, 7, temperature)
        assert all(node.parent < index for index, node in enumerate(nodes)) and len({(node.parent, node.token) for node in nodes}) == len(nodes) == 7
        by_heat, plain = [], []
        for node in nodes:
            before = nodes[node.parent].token % 100 if node.parent >= 0 else 0
            scores = offer.scores[node.depth][before]
            for reach, heat in ((by_heat, temperature), (plain, 1.0)):
                reach.append((reach[node.parent] if node.parent >= 0 else 1.0) * shares(scores, heat)[node.token % 100])
        assert by_heat == pytest.approx(likeliest(offer, temperature, 7))
        assert [node.reach for node in nodes] == pytest.approx(plain)           # what a node is worth is the drafter's own chance


def test_a_grown_window_starts_with_the_likeliest_path_and_goes_on_behind_an_alternative():
    nodes = [Node(0.6, -1, 0, 1, 0), Node(0.54, 0, 1, 3, 0), Node(0.4, -1, 0, 2, 1), Node(0.38, 2, 1, 4, 0), Node(0.34, 3, 2, 6, 0), Node(0.27, 1, 2, 5, 0)]
    window = Window.grown(9, nodes)
    assert window.tokens == (9, 1, 3, 5, 2, 4, 6) and window.parents == (-1, 0, 1, 2, 0, 4, 5) and window.line == 4
    assert window.accepted([2, 0, 0, 0, 4, 6, 7]) == (0, 4, 5, 6)              # three levels behind the second choice
    assert packed(window.tree) == 1 | 0 << 4 | 1 << 8 | 2 << 12 | 0 << 16 | 4 << 20 | 5 << 24
    assert Window.chain(9, (1, 3)).tree == () and packed(()) == 0 and parents(packed(window.tree), 7) == window.tree


def test_every_gpu_has_the_same_defaults():
    """One tree rule: a recipe or a program may not bring its own settings of the draft window."""
    assert (Tuning().tree, Tuning().tree_temperature) == (True, 1.5) and tuning_from({}) == Tuning() and tuning_from({}, False) == Tuning(tree=False)
    names = {"draft_tree", "draft_tree_temp", "verify_width", "fixed_rows", "alone_window", "adaptive_window"}
    recipes = Path(__file__).resolve().parents[1] / "src/shifter/recipes/shifter/qwen4_moe"
    kept = {"dflash2_policy.py"}
    for path in recipes.rglob("*.py"):
        if path.name not in kept:
            assert not [name for name in names if f"'{name}':" in (text := path.read_text()) or f'"{name}":' in text], path


def test_side_rows_stay_in_front_of_the_given_depth():
    for seed, limit in itertools.product(range(10), (0, 1, 2)):
        nodes = best_first(candidates(seed), 7, 1.5, limit)
        assert limit or Window.grown(9, nodes).linear                           # 0: a line
        main = {-1}
        for index, node in enumerate(nodes):
            if node.parent in main and node.rank == 0:
                main.add(index)
            else:
                assert node.depth < limit


def test_the_policy_buys_rows_while_they_pay():
    offer = candidates(3)
    nodes = best_first(offer, 7, 1.5)
    dear = WindowPolicy(Tuning(trust=False), costs=tuple(5 + 3.0 * rows for rows in range(1, 9)))
    cheap = WindowPolicy(Tuning(trust=False), costs=tuple(5 + 1e-6 * rows for rows in range(1, 9)))
    assert 1 <= len(dear.kept(nodes, 7)) < len(cheap.kept(nodes, 7)) == 7
    assert len(cheap.kept(nodes, 3)) == 3
    for policy in (WindowPolicy(Tuning(fixed_rows=4), costs=dear.costs), WindowPolicy(Tuning(fixed_rows=4))):       # a fixed budget, measured or not
        assert policy.branches and policy.kept(nodes, 7) == nodes[:3] and policy.kept(nodes, 2) == nodes[:2] and policy.window(7, [0.1] * 7) == 3
    unmeasured, chances = WindowPolicy(Tuning()), [0.9] * 7                     # as many nodes as the line rule takes guesses
    assert unmeasured.kept(nodes, 7, chances) == nodes[:unmeasured.window(7, chances)]


def test_the_native_choice_is_the_python_choice(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler")
    here = Path(__file__).resolve().parent
    program = tmp_path / "draft_tree"
    subprocess.run([compiler, "-std=c++20", "-O2", "-I", str(here.parent / "src"), str(here / "native/draft_tree.cpp"), "-o", str(program)], check=True)
    rng, cases, expected = random.Random(5), [], []
    for case in range(400):
        guesses, most, temperature = rng.choice((1, 3, 7)), rng.randint(1, 7), rng.choice((1.0, 1.5, 2.5))
        side_depth, sharp = rng.choice((None, None, 0, 1, 3)), rng.choice((1, 4, 12))
        tokens = [[rng.randrange(1000) for _ in range(16)] for _ in range(guesses)]
        scores = [[[struct.unpack("f", struct.pack("f", rng.random() * sharp))[0] for _ in range(16)] for _ in range(16 if depth else 1)] for depth in range(guesses)]
        for group in (group for depth in scores for group in depth):
            if rng.random() < 0.3:
                group[rng.randrange(16)] = max(group)                           # equal scores: the first of them comes first
        words = [*itertools.chain(*tokens), *(struct.unpack("I", struct.pack("f", value))[0] for depth in scores for group in depth for value in group)]
        policy = WindowPolicy(Tuning(tree_temperature=temperature), costs=tuple(5 + rng.choice((1e-6, 0.5, 2.0)) * rows for rows in range(1, 9)))
        worth = policy.row_worth(most)
        cases.append(" ".join(map(str, [guesses, most, temperature, -1 if side_depth is None else side_depth, len(worth), *(repr(value) for value in worth), *words])))
        window = Window.grown(7, policy.kept(best_first(Candidates(tokens, scores), min(most, guesses), temperature, side_depth, grow=min(7, guesses)), most))
        expected.append(" ".join([*(f"{parent}:{token}" for parent, token in zip(window.parents, window.tokens)), str(packed(window.tree))]))
    found = subprocess.run([str(program)], input="\n".join(cases), capture_output=True, text=True, check=True).stdout.splitlines()
    assert found == expected and sum(line.split()[-1] != "0" for line in expected) > 50


def record_of(nodes):
    """What a card writes for these nodes (native/host/draft_tree.h: Grown), all of them in the order of their choice."""
    words = [0] * GROWN_WORDS
    words[0] = len(nodes)
    for n, node in enumerate(nodes):
        words[1 + n], words[9 + n] = node.token, node.parent + 1
        words[17 + n] = struct.unpack("I", struct.pack("f", math.log(node.reach)))[0]
    return words


def test_the_record_of_a_card_gives_the_nodes_of_best_first():
    for seed, side, most in itertools.product(range(30), (None, 0, 1, 3), (1, 4, 7)):
        offer = candidates(seed)
        wanted, found = best_first(offer, most, 1.5, side), GrownTree(record_of(best_first(offer, 7, 1.5))).nodes(most, side_depth=side)
        assert [(n.parent, n.depth, n.token, n.rank) for n in found] == [(n.parent, n.depth, n.token, n.rank) for n in wanted]
        assert [n.reach for n in found] == pytest.approx([n.reach for n in wanted], rel=1e-5)


def test_sequences_of_one_round_have_trees_of_one_width():
    for seed, side, count in itertools.product(range(30), (None, 0, 1, 2), range(1, 8)):
        offer = candidates(seed)
        after, line = 0, []
        for depth in range(7):                                                  # the likeliest continuation, step by step
            scores = offer.scores[depth][after]
            after = max(range(16), key=lambda i: scores[i])
            line.append(offer.tokens[depth][after])
        nodes = best_first(offer, 7, 1.5, side)
        window = Window.grown(9, exactly(nodes, count, line))
        assert len(window.tokens) == count + 1
        assert list(window.tokens[1:window.line]) == line[:window.line - 1]      # its first rows are the likeliest path
        curve = tree_tokens(nodes, 7)
        assert curve[0] == 1 and curve == sorted(curve) and len(curve) == 8
        assert 1 <= SharedWidth(lambda sequences, rows, drafted: 5 + rows).width([curve, curve], 7) <= 7


def test_rows_beside_the_path_stay_in_front_of_the_block_that_ends_behind_the_pending_token():
    assert side_depth(100, 7, 2051, 4) is None and side_depth(2044, 7, 2051, 4) == 2 and side_depth(2046, 7, 2051, 4) == 0


def test_a_window_knows_the_text_in_front_of_its_rows():
    window = Window((9, 1, 3, 2, 4), (-1, 0, 1, 0, 3))
    assert Window.of(window.tokens, window.tree) == window and Window.of((9, 1, 3)) == Window.chain(9, (1, 3))
    front, behind = window.histories((7, 8), 2)
    assert front == [[7, 8], [8, 9], [9, 1], [8, 9], [9, 2]] and behind[2] == [1, 3] and behind[4] == [2, 4]
    assert window.histories((), 0) == ([[]] * 5, [[]] * 5)
