"""The draft head that all drafters and backends share: its rows, its proxy and the refinement."""

from dataclasses import dataclass
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from shifter.recipes.draft_head import UNUSED, ProposalTail, propose, proxy_rows, quantize_hidden, select
from shifter.recipes.draft_head import DraftHead as SharedDraftHead, hold_control_tokens
from shifter.recipes.shifter.qwen4_moe.draft_head import CONTROL_TOKENS, DraftHead, base_vocabulary
from shifter.recipes.shifter.qwen4_moe.proposal_tokens import BANK, VOCABULARY


class File:
    def __init__(self, ids=None):
        self.banks = {} if ids is None else {BANK: ids}

    def host_vector(self, name, dtype):
        return np.asarray(self.banks[name], dtype)


def test_the_plan():
    assert DraftHead.resolve() == DraftHead(65536, 1024, 32) and DraftHead().rows == 66560
    assert DraftHead.resolve(32768).tokens == 32768
    assert DraftHead.resolve(0) == DraftHead.resolve(5000, 4000) == DraftHead(0, 0, 32)
    with pytest.raises(ValueError):
        DraftHead(candidates=0)


@pytest.mark.parametrize("count", [32, 32768, 65536])
def test_the_base_holds_the_control_tokens_and_the_most_frequent_ones(count):
    ids, plain = (base_vocabulary(File(), VOCABULARY, count, *control) for control in ((), ((),)))
    assert ids.size == count == len(set(ids.tolist())) and set(CONTROL_TOKENS) <= set(ids.tolist())
    kept = count - len(set(CONTROL_TOKENS) - set(plain.tolist()))
    changed = np.flatnonzero(ids != plain)
    assert changed.size == count - kept and changed.min() >= kept - len(CONTROL_TOKENS)


def test_a_base_without_room_for_the_control_tokens_is_refused():
    with pytest.raises(ValueError):
        base_vocabulary(File(ids=None), VOCABULARY, 0)


def test_the_proxy_has_four_levels_a_step_of_the_rows_size():
    rows = np.random.default_rng(1).normal(0, [[3.0], [40.0]], (2, 4096))
    codes, step = proxy_rows(rows)
    assert codes.max() == 3 and codes.min() == 0 and np.allclose(step, [3, 40], rtol=0.08)
    error = ((2.0 * codes - 3) / 2 * step[:, None] - rows).std(1) / step
    assert (error < 0.36).all()                         # 1 - 0.8825: the least a 2-bit quantizer leaves of a normal row is 0.345 of its size
    codes, step = proxy_rows(np.zeros((1, 32)))
    assert step[0] == 0 and (codes == 2).all()


def test_hidden_rows_as_int8():
    rows, scale = quantize_hidden([[0.0, 0.0], [127.0, -63.4]])
    assert rows.tolist() == [[0, 0], [127, -63]] and scale.tolist() == [1, 1]


def head(rows, seed=0, columns=512):
    rng = np.random.default_rng(seed)
    weights, gains, hidden = rng.integers(-120, 120, (rows, columns)), rng.uniform(0.5, 2, rows).astype(np.float32), rng.normal(size=(5, columns))
    hidden += weights[rng.integers(0, rows, 5)] / 100       # a row that stands out, as for text
    return hidden.astype(np.float32) / 300, weights, gains, rng.permutation(5 * rows)[:rows]


@pytest.mark.parametrize("seed", range(4))
def test_the_head_finds_the_exact_best_row_and_its_share(seed):
    hidden, weights, gains, ids = head(900, seed)
    whole = (hidden @ weights.astype(np.float32).T) * gains
    for got, row in zip(propose(hidden, ids, weights, gains), whole):
        exact = dict(zip(ids.tolist(), row))
        assert got.token == ids[row.argmax()] and np.allclose(got.scores, [exact[i] for i in got.ids.tolist()], rtol=1e-4)
        assert (np.diff(got.scores) <= 0).all() and got.ids.size == 32
        assert abs(got.share - 1 / np.exp(row - row.max()).sum()) < 0.05


def chosen(approximate, ids=None, exact=None, count=32):
    approximate = np.asarray(approximate, np.float32)
    exact = approximate if exact is None else np.asarray(exact, np.float32)
    return select(approximate, np.arange(len(approximate)) if ids is None else ids, lambda rows: exact[rows], count)


def test_the_exact_score_decides_among_the_best_screened_rows():
    got = chosen([1, 9, 4, 8, 3.99], exact=[0, 6, 7, 5, 99], count=3)
    assert got.ids.tolist() == [2, 1, 3] and got.scores.tolist() == [7, 6, 5] and got.token == 2
    assert chosen([3, 1]).ids.tolist() == [0, 1]                            # fewer rows than candidates


def test_equal_scores_go_to_the_lower_token_wherever_its_row_is():
    ids = np.array([9, 3, 1, 8, 7, 0])
    assert chosen([5, 7, 5, 9, 5, 5], ids, count=4).ids.tolist() == [8, 3, 0, 1]
    assert chosen(np.zeros(500), np.arange(500)[::-1] + 7).ids.tolist() == list(range(7, 39))


def test_the_selection_does_not_depend_on_the_order_of_the_rows():
    rng = np.random.default_rng(5)
    scores, order = rng.integers(0, 300, 3000) / 100, rng.permutation(3000)
    a, b = chosen(scores), chosen(scores[order], order)
    assert a.ids.tolist() == b.ids.tolist() and np.isclose(a.share, b.share)


def test_masked_rows():
    none = chosen([-np.inf] * 5)
    assert (none.token, none.share, none.ids.size) == (0, 1.0, 0)
    assert chosen([-np.inf, 2, -np.inf]).ids.tolist() == [1]
    assert chosen([99, 1, 99, 2], [UNUSED, 5, UNUSED, 6]).ids.tolist() == [6, 5]
    assert chosen([1.0, 2.0], exact=[-np.inf, -np.inf]).ids.size == 0
    assert chosen([1.0, 2.0], [UNUSED, UNUSED]).ids.size == 0


def test_what_a_method_adds_to_a_score_counts_before_the_selection():
    hidden, weights, gains, ids = head(896)
    plain = propose(hidden, ids, weights, gains)[0]
    bias = np.where(ids == plain.token, -1000, 0)
    got = propose(hidden, ids, weights, gains, bias=bias)[0]
    assert plain.token not in got.ids and got.token != plain.token
    rare = int(ids[np.argmin((hidden[0] @ weights.astype(np.float32).T) * gains)])
    assert propose(hidden, ids, weights, gains, bias=np.where(ids == rare, 1000, 0))[0].token == rare


def test_the_share_is_the_softmax_with_exact_terms_where_they_are_known():
    rng = np.random.default_rng(2)
    exact = rng.normal(0, 3, 4000).astype(np.float32)
    whole = 1 / np.exp(exact - exact.max()).sum()
    assert np.isclose(chosen(exact).share, whole, rtol=1e-4)
    assert abs(chosen(exact + rng.normal(0, 0.3, 4000), exact=exact).share - whole) < 0.1 * whole
    assert chosen([0.0, 0.0], exact=[50.0, -50.0]).share == 1.0           # the refined rows' screened terms leave the sum


def test_a_context_row_leaves_when_the_ring_is_full_and_with_the_request():
    static = np.zeros(100, bool)
    static[:10] = True
    tail = ProposalTail(static, rows=4)
    assert tail.refresh([1, 50, 51, 50, 52], 53) and tail.table.tolist() == [51, 50, 52, 53]
    assert tail.refresh([1, 50, 51, 50, 52, 53], 60) and 60 in tail.table and 51 not in tail.table
    assert not tail.refresh([1, 50, 51, 50, 52, 53, 60], 2)
    assert not tail.refresh([1, 50, 51, 50, 52, 53, 60, 2], 50)            # 50 is the newest again, so 52 leaves
    assert tail.refresh([1, 50, 51, 50, 52, 53, 60, 2, 50], 70) and set(tail.table.tolist()) == {50, 53, 60, 70}
    tail.reset()
    assert (tail.table == 0xffffffff).all()


def test_a_refresh_that_is_taken_back_and_a_text_that_is_cut():
    static = np.zeros(400, bool)
    tail = ProposalTail(static, rows=64)
    text = [int(t) for t in np.random.default_rng(1).integers(0, 400, 300)]
    tail.refresh(text[:200], text[200])
    table, order = tail.table.copy(), list(tail.place_of)
    tail.refresh(text[:240], text[240])
    tail.undo()
    assert (tail.table == table).all() and list(tail.place_of) == order
    assert tail.refresh(text[:200], text[200])              # the card may hold the newer table
    tail.refresh(text[:240], text[240])
    tail.refresh(text[:100], text[100])                     # cut: only what the shorter text has
    newest = list(dict.fromkeys(reversed(text[:101])))[:64]
    assert set(tail.table.tolist()) - {UNUSED} == set(newest) and list(tail.place_of) == newest[::-1]
    other = ProposalTail(static, rows=64)
    assert other.refresh([], 5) and set(other.table.tolist()) == {5, UNUSED}


def test_the_pending_token_of_an_aborted_draft_leaves_its_row():
    tail = ProposalTail(np.arange(100) < 10, rows=3)
    tail.refresh([20, 21, 22], 5)
    kept = tail.table.tolist()
    tail.refresh([20, 21, 22, 5], 30)           # takes the place of 20
    assert 30 in tail.table and 20 not in tail.table
    tail.refresh([20, 21, 22, 5], 6)            # the draft behind 30 was given up
    assert tail.table.tolist() == kept


@pytest.mark.parametrize("seed", range(6))
def test_the_native_context_rows_follow_the_reference(seed, tmp_path):
    """Texts that grow, stand still after an abort, are cut, start again, repeat tokens and hold control and invalid ones."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("no C++ compiler")
    tests = Path(__file__).resolve().parent
    program = tmp_path / "tail"
    subprocess.run([compiler, "-std=c++20", "-O1", "-D_GLIBCXX_ASSERTIONS", f"-I{tests.parent / 'src'}", tests / "native" / "proposal_tail.cpp", "-o", program],
                   check=True)
    random = np.random.default_rng(seed)
    rows, reach, vocabulary, base = (4, 9, 40, 8) if seed % 2 else (16, 64, 120, 30)
    reference = ProposalTail(np.arange(vocabulary) < base, rows, reach)
    text, calls, expected = [], [], []
    for _ in range(1500):
        what = random.random()
        if what < 0.02:
            reference.reset()
            text = []
            calls.append("-1 0")
            continue
        if what < 0.05:
            text = text[:random.integers(0, len(text) + 1)]
        elif what < 0.7:
            text = text + random.integers(-1, vocabulary + 1, random.integers(1, 9 if what < 0.6 else 90)).tolist()
        text = text[-300:] if len(text) > 400 else text
        pending = int(random.integers(0, vocabulary))
        reference.refresh(text, pending)
        expected.append(reference.table.astype(np.int32).tolist())
        calls.append(" ".join(map(str, (len(text), pending, *text))))
    lines = subprocess.run([program], input="\n".join((f"{rows} {reach} {vocabulary} {base} {len(calls)}", *calls)), text=True, capture_output=True,
                           check=True).stdout.splitlines()
    card = [-1] * rows
    for line, table in zip(lines, expected, strict=True):
        changed, *native = map(int, line.split())
        assert native == table
        if changed:
            card = native
        assert card == native               # a change is always reported


def test_another_model_brings_its_own_sizes_and_uses_the_same_head():
    """A model of 700 tokens and 128 columns: what a recipe has to give is its frequency order, control tokens and default size."""
    @dataclass(frozen=True)
    class SmallHead(SharedDraftHead):
        tokens: int = 200
        context: int = 24
        candidates: int = 8

    vocabulary, control = 700, (650, 699)
    plan = SmallHead.resolve(None, vocabulary)
    assert (plan.tokens, plan.context, plan.rows) == (200, 24, 224) and SmallHead.resolve(None, 150) == SmallHead(0, 0)
    random = np.random.default_rng(3)
    order = random.permutation(vocabulary)
    base = hold_control_tokens(order[:plan.tokens], vocabulary, control)
    assert len(set(base.tolist())) == plan.tokens and set(control) <= set(base.tolist())
    weights, gains = random.integers(-60, 60, (vocabulary, 128)).astype(np.int8), random.uniform(0.5, 1.5, vocabulary).astype(np.float32)
    static = np.isin(np.arange(vocabulary), base)
    tail = ProposalTail(static, plan.context)
    rare = np.flatnonzero(~static)
    tail.refresh(rare[:40].tolist(), int(rare[40]))             # more than the table holds: the 24 newest stay
    own = tail.table[tail.table != UNUSED].astype(np.int64)
    assert sorted(own) == rare[17:41].tolist()
    ids = np.concatenate([base, own])
    for token, there in ((base[5], True), (control[1], True), (rare[30], True), (rare[2], False)):
        (found,) = propose(weights[token] * 0.1, ids, weights[ids], gains[ids], plan.candidates)
        assert (found.token == token) == there and len(found.ids) == plan.candidates
