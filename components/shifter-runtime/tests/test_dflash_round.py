"""The round of the block drafter with a stand-in for the card: whatever the host keeps of a window, a draft submitted ahead and a restore behind it
must give the windows and winners of the plain round, and leave nothing behind when the host wants something else."""
import random
import threading
import zlib
from contextlib import nullcontext

import numpy as np
import pytest

from shifter.recipes.shifter.qwen4_moe import sycl_dflash2 as dflash
from shifter.recipes.shifter.qwen4_moe.sycl_speculation import Mark

VOCAB = 50      # small, so that drafts are often right


def token(*key):
    return zlib.crc32(repr(key).encode()) % VOCAB


class Card:
    """What was submitted takes effect in order; `rows` is the recurrent state's text, `rows_after` the snapshots of the last window."""

    def __init__(self):
        self.rows, self.base, self.recorded, self.batching, self.submitted, self.waited = [], 0, [], False, 0, 0

    def record(self, work):
        assert self.batching, "recorded outside a batch"
        self.recorded.append(work)

    def flush(self):
        work, self.recorded = self.recorded, []
        for each in work:
            each()
            self.submitted += 1


class Weights:
    def __init__(self, card):
        self.card, self.device = card, self

    def begin_batch(self):
        self.card.batching = True
        return True

    def kick(self):
        self.card.flush()

    def end_batch(self, abort=False):
        self.card.flush()
        self.card.batching, self.card.waited = False, self.card.submitted

    def leave_batch(self):
        self.card.flush()
        self.card.batching = False
        return True


class Program:
    verify_graph = overlap_verification_restore = True
    capacity, verification_rows = 4000, 8

    def __init__(self):
        self.card = Card()
        self.weights, self._lock, self.position, self._history, self.settled = Weights(self.card), threading.RLock(), 0, (), 0

    def external_verification(self, method=None, depth=0):
        return None

    def enable_taps(self):
        pass

    def mark(self):
        return Mark(self.position, self._history)

    def prefill(self, ids):
        self.card.rows, self.position, self._history = list(ids), len(ids), tuple(ids[-2:])
        return token("target", *ids[-6:])

    def read_ahead(self, ids):
        self.read = (list(ids), self._history)

    def verify_window(self, ids, greedy=False, then=None):
        engine, card = self.engine, self.card
        if engine._ahead is not None:
            engine.settle()                    # settle_drafter of a real program
        self.weights.begin_batch()
        engine.launch_pending_restore(True)
        self.weights.end_batch()
        assert len(card.rows) == self.position, "the card is not where the host thinks"
        card.base = len(card.rows)
        winners = []
        for each in ids:
            card.rows.append(each)
            winners.append(token("target", *card.rows[-6:]))
        self.position += len(ids)
        if then is not None:
            then(np.asarray(winners))
        return np.asarray(winners)

    def restore_verified(self, count, position, path=()):
        assert not path         # these rounds verify lines
        def run():
            assert self.card.base + count == position
            del self.card.rows[position:]
        self.card.record(run)

    def rewind(self, mark, ids, count):
        self.position = mark.start + count
        self._history = (*mark.history, *ids[:count])[-2:]

    def settle_histories(self):
        self.settled += 1


class Drafter:
    """Guesses the target's token most of the time. It may read the text up to `hist` only, and the proposal tail."""
    static = np.zeros(VOCAB, bool)

    def __init__(self, program):
        self.program, self.running, self.control, self.table = program, None, None, None

    def catch_up(self, ends, first):
        assert self.running is None

    def _guess(self, hist, anchor, tail):
        assert self.running is None, "the control block of a running draft was written"
        if tail is not None:
            self.table = sorted(int(t) for t in tail if t != 0xffffffff)
        text = [*self.program.card.rows[:hist], anchor]
        assert len(text) == hist + 1, "a draft in front of the text it follows"
        guesses = []
        for i in range(7):
            guess = token("target", *text[-6:])
            if token("miss", hist, i, tuple(self.table)) % 5 == 0:
                guess = (guess + 1) % VOCAB
            guesses.append(guess)
            text.append(guess)
        return guesses, [0.9] * 7, [0.5] * 7

    def cycle(self, hist, first, anchor, row, presence=0.0, frequency=0.0, tail=None, behind=None):
        result = self._guess(hist, anchor, tail)
        with dflash._submission(self.program.weights):
            if behind is not None:
                behind()
        return result

    def launch(self, hist, first, anchor, row, tail=None):
        self.running = self._guess(hist, anchor, tail)

    def take(self, behind=None):
        assert self.running is not None
        result, self.running = self.running, None
        with dflash._submission(self.program.weights):
            if behind is not None:
                behind()
        return result

    def close(self):
        assert self.running is None


def play(monkeypatch, ahead, behind, seed, rounds=400):
    monkeypatch.setenv("SHIFTER_DFLASH_AHEAD", str(int(ahead)))
    monkeypatch.setenv("SHIFTER_DFLASH_RESTORE_BEHIND", str(int(behind)))
    program = Program()
    engine = program.engine = dflash.DflashEngine(program, 7, "none")
    assert (engine.launch_ahead, engine.restore_behind) == (ahead, behind)
    engine.drafter = drafter = Drafter(program)
    engine._packed_row = lambda token: None
    settle = engine.settle

    def settled():
        if engine._ahead is not None:
            drafter.running = None             # the wait
        settle()
    engine.settle = settled
    rng, seen = random.Random(seed), []
    for prompt in range(3):
        engine.reset()
        ids = [rng.randrange(VOCAB) for _ in range(20)]
        pending = program.prefill(ids)
        engine.extend(ids, 0)
        for _ in range(rounds // 3):
            kind = rng.choice(("greedy", "greedy", "greedy", "all", "some", "abort", "undrafted", "no count"))
            if kind == "no count":
                assert engine.draft(pending, 0) == []
                continue
            window = [pending] + (engine.draft(pending, rng.choice((7, 7, 3))) if kind != "undrafted" else [rng.randrange(VOCAB) for _ in range(3)])
            winners = [int(w) for w in engine.verify(window, argmax=True)]
            seen.append((kind, tuple(window), tuple(winners)))
            kept = 1
            while kept < len(window) and window[kept] == winners[kept - 1]:
                kept += 1
            if kind == "abort":
                engine.abort()
                continue
            kept = len(window) if kind == "all" else rng.randrange(1, len(window) + 1) if kind == "some" else kept
            engine.commit(kept)
            pending = rng.randrange(VOCAB) if kind == "some" else winners[kept - 1]
    engine.close()
    return seen, engine.statistics


@pytest.mark.parametrize("seed", range(6))
def test_switches_change_nothing_but_the_order(monkeypatch, seed):
    plain, statistics = play(monkeypatch, False, False, seed)
    assert not statistics["ahead"] and not statistics["ahead_dropped"]
    for ahead, behind in ((True, False), (False, True), (True, True)):
        seen, statistics = play(monkeypatch, ahead, behind, seed)
        assert seen == plain
        assert bool(statistics["ahead"]) == bool(statistics["ahead_dropped"]) == ahead


def test_on_by_default_only_where_a_batch_can_be_left(monkeypatch):
    monkeypatch.delenv("SHIFTER_DFLASH_AHEAD", raising=False)
    monkeypatch.delenv("SHIFTER_DFLASH_RESTORE_BEHIND", raising=False)
    engine = dflash.DflashEngine(Program(), 7, "none")
    assert engine.launch_ahead and engine.restore_behind
    monkeypatch.delattr(Weights, "leave_batch")             # another card's primary
    engine = dflash.DflashEngine(Program(), 7, "none")
    assert not engine.launch_ahead and not engine.restore_behind


@pytest.mark.parametrize("seed", range(4))
def test_the_tail_takes_back_its_last_refresh(seed):
    rng = random.Random(seed)
    static = np.zeros(300, bool)
    static[:20] = True
    tail, text, undone = dflash.ProposalTail(static, rows=32), [], 0
    for _ in range(600):
        if rng.random() < 0.05:
            text = text[:rng.randrange(len(text) + 1)]          # another sequence: refresh starts anew
        text += [rng.randrange(300) for _ in range(rng.randrange(6))]
        # At an unchanged text the refresh before was for a draft that was given up: it is taken back first, then this one.
        table, places, seen = tail.before if tail.before and len(text) == tail.seen else (tail.table, tail.place_of, tail.seen)
        before = table.copy(), list(places.items()), seen
        tail.refresh(text, rng.randrange(300))
        if rng.random() < 0.5:
            tail.undo()
            undone += 1
            assert (tail.table == before[0]).all() and (list(tail.place_of.items()), tail.seen) == before[1:] and tail.dirty
    assert undone > 200
