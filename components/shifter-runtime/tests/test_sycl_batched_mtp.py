"""The bookkeeping of the draft blocks of several sequences, on a device that stores labels instead of numbers: every draft cache must hold the
pairs (final row of position q, embedding of the token at q + 1) of its own sequence, whatever is accepted, dropped or reused, and every pass
writes over the rows that the program lends out."""
import random
from contextlib import contextmanager
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.recipes.shifter.qwen4_moe.sycl_batched_mtp import BatchedMtp, BatchedMtpProgram, MtpLane
from shifter.recipes.shifter.qwen4_moe.staged.mtp import StagedMtpDrafter
from shifter.recipes.shifter.qwen4_moe.sycl_speculation import Mark

DEPTH, WIDTH = 3, 1
LISTED = np.zeros(8_010_000, bool)       # no token is in the base vocabulary: each needs a context row


class Rows(dict):
    """Row number to label."""


class Device:
    def create_rows(self, _elements):
        return Rows()

    def fit_rows(self, rows, _elements):
        pass

    def copy_rows(self, to, at, source, first, count, _width):
        labels = [source[first + i] for i in range(count)]
        to.update({at + i: label for i, label in enumerate(labels)})


class Program:
    """A target whose token at every position depends on the sequence alone."""

    def __init__(self, slots, group_limit=16):
        self.slots, self.group_limit, self.verification_rows, self.capacity = slots, group_limit, DEPTH + 1, 10_000
        self.positions, self._history = [0] * slots, [()] * slots
        self._lock, self._media = RLock(), {}
        self.tap, self.tap_embedding, self.tap_count = Rows(), Rows(), 0
        self.weights = SimpleNamespace(device=Device(), begin_batch=lambda: True, end_batch=lambda failed=False: None)
        self.kept = [None] * slots              # rows of an open or committed window that can still be taken back
        self.restored, self.passes = [], []

    def group_lanes(self, width):
        return max(1, min(self.group_limit // width, 16))

    @contextmanager
    def wide_step(self, count):
        assert count <= self.group_limit
        yield

    def has_media(self, slot):
        return bool(self._media.get(slot))

    def token_history(self, slot=0):
        return self._history[slot]

    def mark(self, slot=0):
        return Mark(self.positions[slot], self._history[slot])

    def rewind(self, mark, ids, count, slot):
        self.positions[slot], self._history[slot] = mark.start + count, (*mark.history, *ids[:count])

    def restore_verified(self, count, position, slot):
        assert self.kept[slot] is not None and self.kept[slot] == position - count, "a window that a later pass has replaced"
        self.restored.append((slot, count))

    def _pass(self, slots, windows):
        self.drafter.settle()                   # as SyclProgram does in front of every pass
        self.passes.append((len(slots), len(windows[0])))
        self.tap.clear(), self.tap_embedding.clear()
        row, winners = 0, []
        for slot, ids in zip(slots, windows, strict=True):
            self.kept[slot] = self.positions[slot]
            for token in ids:
                at = self.positions[slot]
                self.tap[row], self.tap_embedding[row] = ("tap", slot, at), ("token", slot, at, token)
                self.positions[slot] += 1
                self._history[slot] += (token,)
                winners.append(target(slot, at + 1))
                row += 1
        self.tap_count = row
        return winners

    def verify_windows_scored(self, slots, windows, *, greedy, tap):
        assert tap and len(slots) * len(windows[0]) <= self.group_limit
        return self._pass(slots, windows)

    def verify_window(self, ids, *, greedy, slot, tap):
        return self._pass([slot], [ids])


def target(slot, position):
    return slot * 1_000_000 + position


class Block:
    """In place of the draft layer's kernels: records what each draft cache receives and proposes the target's token, or a wrong one."""
    wrong = 0.0

    def write(self, slot, start, prior, embedding, count, at=0):
        for i in range(count):
            self.caches[slot][start + i] = (prior[at + i], embedding[at + i])

    def propose(self, slot, start, prior, row, token):
        """The step at draft position `start` reads the token of position start + 1."""
        assert prior[row] in (("tap", slot, start), ("draft", slot, start)), "another sequence's rows, or older ones"
        for q in range(start - self.steps.get(slot, 0)):
            held = self.caches[slot][q]
            assert held == (("tap", slot, q), ("token", slot, q + 1, target(slot, q + 1))), (slot, q, held)
        self.steps[slot] = self.steps.get(slot, 0) + 1
        self.caches[slot][start] = (prior[row], ("token", slot, start + 1, token))      # true for the first step, which reads the target's own row
        return target(slot, start + 2) if self.random.random() >= self.wrong else -1


def own_context(lane, pending):
    """The card gets the context rows that changed. It then holds the committed text of this sequence and nothing else, whoever had the slot."""
    slot, cards = lane._slot, lane._group.kernels.contexts
    if lane._context is not None:
        cards[slot], lane._context = lane._context.copy(), None
    rows = set(cards[slot].tolist()) - {0xffffffff}
    assert lane.history == [target(slot, q) for q in range(lane.program.positions[slot])]
    assert {pending, *lane.history[-100:]} <= rows <= {pending, *lane.history}


class Lane(MtpLane):
    def block(self, embedding, prior, tokens, start, kv_only, token=None, submit=True, step=None):
        if kv_only:
            return self._group.kernels.write(self._slot, start, prior, embedding, tokens)
        if start == self.program.positions[self._slot] - 1:
            own_context(self, token)
        return [(self._group.kernels.propose(self._slot, start, prior, 0, token), 0.5)], Rows({0: ("draft", self._slot, start + 1)})


class Kernels:
    LANE = Lane

    def __init__(self, program, wrong, seed):
        self.program, self.depth, self.max_rows, self.width, self.streams, self.row = program, DEPTH, DEPTH + 1, WIDTH, 4, 4 * WIDTH
        self.statistics, self._scratch, self._group_rows, self._held = {"drafted": 0, "rounds": 0, "accepted": 0}, {}, {}, {}
        self.candidates = self.record = self._embedding_gain = self._hidden_gain = None
        self.head, self._wide = SimpleNamespace(static=LISTED), 0
        program.drafter = self
        self.kernels = Block()
        self.kernels.wrong, self.kernels.random = wrong, random.Random(seed)
        self.kernels.contexts = [None] * program.slots
        self.kernels.caches, self.kernels.steps = [{} for _ in range(program.slots)], {}
        self.lanes = [self.LANE(self, slot) for slot in range(program.slots)]
        for lane in self.lanes:
            lane._layer = (SimpleNamespace(reset=lambda: None), None, None)

    def _embeddings(self, lanes, tokens):
        return Rows({i: int(token) for i, token in enumerate(tokens)})

    def _group_block(self, lanes, starts, window, embedding, prior, step=None):
        if step is None:
            for i, (lane, start) in enumerate(zip(lanes, starts, strict=True)):
                self.kernels.write(lane._slot, start, prior, embedding, window, i * window)
            return None, None
        if step == 0:
            for i, lane in enumerate(lanes):
                own_context(lane, embedding[i])
        winners = [(self.kernels.propose(lane._slot, start, prior, i, embedding[i]), 0.5) for i, (lane, start) in enumerate(zip(lanes, starts, strict=True))]
        return winners, Rows({i: ("draft", lane._slot, start + 1) for i, (lane, start) in enumerate(zip(lanes, starts, strict=True))})


class Group(Kernels, BatchedMtp):
    pass


class Staged(Kernels, StagedMtpDrafter):
    """The block behind a layer split: the stages run the passes and take the target back."""

    def __init__(self, *args):
        super().__init__(*args)
        self.stage, self.lock, self._inputs, self._windows = SimpleNamespace(program=self.program), RLock(), None, {}

    def pass_(self, slots, windows, opened):
        self.entering(slots, windows, [self.program.positions[slot] for slot in slots])
        self.program._pass(slots, windows)
        self.ran(opened)


def prompt(group, slot, length):
    """A prompt processed in one piece: the drafter's cache gets its pairs."""
    program = group.program
    group.reset(slot)
    program.positions[slot], program._history[slot], program.kept[slot] = 0, (), None
    group.kernels.caches[slot].clear()
    program._pass([slot], [[target(slot, q) for q in range(length)]])
    group.lanes[slot].extend([target(slot, q) for q in range(length)], 0)


def play(group, slots, drafts=DEPTH, most=DEPTH + 1):
    """One round of `slots`: draft, verify, keep the matching prefix. Returns the tokens kept of each."""
    program, front = group.program, BatchedMtpProgram.__new__(BatchedMtpProgram)
    front.drafter = group
    group.kernels.steps = {}
    pending = [target(slot, program.positions[slot]) for slot in slots]
    proposed = group.draft_batch(slots, pending, drafts)
    windows = [[token, *more] for token, more in zip(pending, proposed, strict=True)]
    winners, counts, width = group.verify_batch(slots, windows, True), [], drafts + 1
    for i, window in enumerate(windows):
        keep = 1
        while keep < width and window[keep] == winners[i * width + keep - 1]:
            keep += 1
        counts.append(min(keep, most))
    front.commit_batch(slots, counts)
    return front, counts


@pytest.mark.parametrize("group_limit", (8, 16, 32))
@pytest.mark.parametrize("wrong", (0.0, 0.4, 1.0))
def test_every_draft_cache_holds_its_own_true_pairs(wrong, group_limit):
    program = Program(8, group_limit)
    group, choose = Group(program, wrong, 5), random.Random(7)
    for slot in range(8):
        prompt(group, slot, 3 + slot)
    kept = 0
    for _ in range(300):
        slots = choose.sample(range(8), choose.choice((1, 2, 3, 5, 8)))     # sequences join and leave, in any order
        before = [program.positions[slot] for slot in slots]
        _, counts = play(group, slots)
        assert [program.positions[slot] for slot in slots] == [at + n for at, n in zip(before, counts, strict=True)]
        assert all(program._history[slot] == tuple(target(slot, q) for q in range(program.positions[slot])) for slot in slots)
        kept += sum(counts)
        if choose.random() < 0.1:               # a slot goes to another request
            prompt(group, choose.randrange(8), choose.randrange(2, 9))
    assert kept and (wrong or group.statistics["accepted"] == group.statistics["drafted"])


def test_a_cancelled_round_leaves_the_others_and_itself_usable():
    program = Program(4)
    group = Group(program, 0.0, 1)
    for slot in range(4):
        prompt(group, slot, 6)
    group.kernels.steps = {}
    slots, pending = [0, 1, 2, 3], [target(slot, 6) for slot in range(4)]
    drafts = group.draft_batch(slots, pending, DEPTH)
    group.verify_batch(slots, [[token, *more] for token, more in zip(pending, drafts, strict=True)], True)
    front = BatchedMtpProgram.__new__(BatchedMtpProgram)
    front.drafter = group
    front.abort(2)                              # its client went away between verification and commit
    front.commit_batch([0, 1, 3], [4, 1, 2])
    assert program.positions == [10, 7, 6, 8] and (2, 0) in program.restored
    for _ in range(3):
        play(group, slots)
    front.reset_slot(2)
    with pytest.raises(ValueError):
        group.draft_batch([2, 0], [1, 2], DEPTH)      # no prompt yet
    prompt(group, 2, 4)
    play(group, slots)


def test_ordinary_steps_between_rounds_reach_the_draft_caches():
    program = Program(3)
    group = Group(program, 0.3, 2)
    for slot in range(3):
        prompt(group, slot, 5)
    for turn in range(20):
        if turn % 3 == 2:                       # one token each without a draft, taps kept
            slots, starts = [0, 1, 2], list(program.positions)
            tokens = [target(slot, at) for slot, at in zip(slots, starts, strict=True)]
            program._pass(slots, [[token] for token in tokens])
            group.follow(slots, tokens, starts)
        else:
            play(group, [0, 1, 2] if turn % 2 else [1])


def test_windows_past_one_pass_run_in_several_and_keep_their_rows():
    program = Program(8, 16)
    group = Group(program, 0.5, 3)
    for slot in range(8):
        prompt(group, slot, 4)
    program.passes.clear()
    play(group, list(range(8)))
    assert program.passes == [(4, 4), (4, 4)]
    play(group, list(range(8)))                 # reads the rows of both passes


def test_rounds_without_a_draft_and_cut_commits_keep_the_caches_true():
    """The engine may choose width 1 for a shared round, and a request near its last token commits less than was accepted."""
    program = Program(4)
    group, choose = Group(program, 0.3, 4), random.Random(9)
    for slot in range(4):
        prompt(group, slot, 4)
    for _ in range(120):
        slots = choose.sample(range(4), choose.choice((1, 2, 4)))
        play(group, slots, choose.choice((0, 1, 3)), most=choose.choice((1, 2, 4)))


@pytest.mark.parametrize("wrong", (0.0, 0.4, 1.0))
def test_behind_a_split_rounds_may_overlap_and_keep_every_cache_true(wrong):
    """Groups of sequences are drafted, verified and committed in any order; prompts and ordinary steps come between them."""
    program, choose = Program(8, 32), random.Random(11)
    group, waiting, opened, last = Staged(program, wrong, 5), [], [], {}

    def text(slot, count):
        return [target(slot, program.positions[slot] + i) for i in range(count)]

    def admit(slot):
        program.reset(slot), group.reset(slot), group.kernels.caches[slot].clear()
        for size in (choose.randrange(2, 7), choose.randrange(1, 4)):          # a prompt in two chunks
            group.pass_([slot], [text(slot, size)], False)

    program.reset = lambda slot: (program.positions.__setitem__(slot, 0), program._history.__setitem__(slot, ()))
    for slot in range(8):
        admit(slot)
    idle = set(range(8))
    for _ in range(800):
        step = choose.random()
        if step < 0.35 and idle:
            slots, width = choose.sample(sorted(idle), choose.randint(1, len(idle))), choose.choice((0, 1, 3))
            idle -= set(slots)
            group.kernels.steps = {}
            pending = [text(slot, 1)[0] for slot in slots]
            drafts = group.draft_batch(slots, pending, width)
            waiting.append((slots, [[token, *more] for token, more in zip(pending, drafts, strict=True)]))
        elif step < 0.6 and waiting:
            slots, windows = waiting.pop(0)
            group.pass_(slots, windows, True)
            opened.append((slots, windows))
        elif step < 0.85 and opened:
            slots, windows = opened.pop(0)
            for slot, window in zip(slots, windows, strict=True):
                start = program.positions[slot] - len(window)
                right = 1
                while right < len(window) and window[right] == target(slot, start + right):
                    right += 1
                count = choose.choice((0, 1, right))                          # 0: its client went away
                program.positions[slot], program._history[slot] = start + count, program._history[slot][:start + count]
                group.commit(slot, window[:count])
                idle.add(slot)
        elif step < 0.93 and idle:
            slots = choose.sample(sorted(idle), choose.randint(1, len(idle)))
            group.pass_(slots, [text(slot, 1) for slot in slots], False)
        elif idle:
            admit(choose.choice(sorted(idle)))
    assert group.statistics["rounds"] > 100
    group.settle()
    for slot in idle:
        for q in range(program.positions[slot] - 1):
            assert group.kernels.caches[slot][q] == (("tap", slot, q), ("token", slot, q + 1, target(slot, q + 1)))


def test_behind_a_split_a_sequence_needs_its_whole_past():
    group = Staged(Program(2), 0.0, 1)
    group.program.positions[0] = 5
    with pytest.raises(RuntimeError, match="has not seen the tokens"):
        group.entering([0], [[1]], [5])
    with pytest.raises(ValueError, match="invalid Qwen4 MTP proposal"):
        group.draft_batch([0], [1], 1)


@pytest.mark.parametrize("kind", (Group, Staged))
def test_a_sequence_that_runs_alone_has_the_shared_depth_policy(kind):
    """The policy that a program with one seat and the native engines ask after each draft, with several seats and behind a split too."""
    class Policy:
        last_width, settled = None, ()

        def open(self):
            self.asked = 0

        def step_done(self, step):
            self.asked += 1

        def decide(self, step, count, share):
            return step < 1, step < 1           # the second draft is not worth its row

        def settle(self, accepted):
            self.settled += accepted,

    program = Program(3, 16)
    group = kind(program, 0.0, 1)
    for slot in range(3):
        if kind is Group:
            prompt(group, slot, 5)
        else:
            group.pass_([slot], [[target(slot, q) for q in range(5)]], False)
        group.lanes[slot].policy = Policy()
    alone = group.lanes[1].policy
    drafts = group.draft_batch([1], [target(1, 5)], DEPTH)
    assert drafts == [[target(1, 6)]] and (alone.asked, alone.last_width) == (2, 2)
    window = [target(1, 5), *drafts[0]]
    if kind is Group:
        group.verify_batch([1], [window], True)
        front = BatchedMtpProgram.__new__(BatchedMtpProgram)
        front.drafter = group
        front.commit_batch([1], [2])
        play(group, [0, 1, 2])
        assert alone.last_width == 0 and alone.asked == 2       # a shared round has its own rule
    else:
        group.pass_([1], [window], True)
        group.commit(1, window)
    assert alone.settled[0] == 1


def test_a_lone_window_commits_a_path_only_where_there_is_one():
    """MTP takes no draft trees, so its commit has no argument for one; a round of one sequence goes through the shared entry."""
    from shifter.recipes.shifter.qwen4_moe.sycl_batched_mtp import BatchedMtpProgram

    program, seen = object.__new__(BatchedMtpProgram), []
    program.drafter = SimpleNamespace(lanes={2: SimpleNamespace(commit=lambda count: seen.append(count), abort=lambda: seen.append("abort"))})
    program.commit(2, 3)
    program.commit(2, 0)
    assert seen == [3, "abort"]
