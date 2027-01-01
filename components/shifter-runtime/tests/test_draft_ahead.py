"""Work issued before the target has committed (Review 006, R01), on a stand-in for the card. Its drafts depend on the text the card held
when it drafted, so a draft of an earlier request, or of a commit that failed, would show as other tokens."""
import zlib

import numpy as np
import pytest

from shifter.recipes.native_tree import packed
from shifter.recipes.shifter.qwen4_moe.cuda_block_drafter import CudaBlockDrafter, CudaDflash2Drafter, _Sequence, _Slot
from shifter.recipes.shifter.qwen4_moe.cuda_dflash2 import Dflash2Program
from shifter.recipes.shifter.qwen4_moe.dflash2_policy import Tuning, tuning_from

VOCAB = 40


def token(*key):
    return zlib.crc32(repr(key).encode()) % VOCAB


def follower(text):
    return token("target", *text[-3:])


class Program:
    """The target: `rows` are the feature rows it recorded, accepted or not; `text` is what it committed."""

    def __init__(self):
        self.rows, self.text, self.open, self.broken, self.aborted = [[], []], [[], []], {}, False, []
        self.drafter = None

    def adopt_proposals(self, slots, ids, width):
        pass

    def prompt(self, slot, ids):
        self.text[slot] = list(ids)
        self.rows[slot][:len(ids)] = ids
        return follower(ids)

    def _window(self, slot, window):
        text = self.text[slot]
        self.rows[slot][len(text):len(text) + len(window)] = window
        self.open[slot] = list(window)
        return [follower(text + window[:i + 1]) for i in range(len(window))]

    def verify_greedy(self, slots, ids, width, native=None, first=0, next_rows=0):
        winners = [w for i, slot in enumerate(slots) for w in self._window(slot, ids[i * width:(i + 1) * width])]
        if native is not None:                                   # the card accepts by itself and drafts behind the window
            taken = next((i for i in range(width - 1) if ids[i + 1] != winners[i]), width - 1)
            native.launch([(slots[0], len(self.text[slots[0]]) + taken + 1, first, winners[taken])], [None], [None])
        return winners

    def verify(self, slot, ids):
        scores = np.zeros((len(ids), VOCAB), np.float32)
        scores[range(len(ids)), self._window(slot, list(ids))] = 1
        return scores, None

    def commit_batch(self, slots, counts):
        if self.broken:
            raise OSError("device lost")
        for slot, count in zip(slots, counts):
            self.text[slot] += self.open.pop(slot)[:count]

    def commit(self, slot, count):
        self.commit_batch([slot], [count])

    def abort(self, slot):
        self.open.pop(slot, None)
        self.aborted.append(slot)


class Native:
    def __init__(self, program, follows):
        self.program, self.follows, self.queued, self.taken = program, follows, {}, 0

    def catch_up(self, sequence, hist, first):
        pass

    def launch(self, drafts, rows, tails):
        for slot, hist, _, anchor in drafts:
            seen, result = [*self.program.rows[slot][:hist], anchor], np.zeros(24, np.uint32)
            assert len(seen) == hist + 1, "a draft of rows that no window wrote"
            for i in range(7):                                   # right for most rows, and different for every text
                seen.append(follower(seen) if token("right", *seen) % 4 else token("wrong", *seen))
                result[i] = seen[-1]
            result[8:15] = np.full(7, .9, np.float32).view(np.uint32)
            self.queued[slot] = result

    def take(self, sequence):
        self.taken += 1
        return self.queued.pop(sequence)[None]

    def cycle(self, drafts, rows, tails):
        self.launch(drafts, rows, tails)
        return np.concatenate([self.take(draft[0]) for draft in drafts])


class Drafter(CudaDflash2Drafter):
    def _load(self, *_):
        self.drafter = object.__new__(CudaBlockDrafter)
        self.drafter.native, self.drafter.static = Native(self.program, self.follow), None
        self.drafter.slots = [_Slot(slot, None) for slot in range(2)]
        self.sequences = [_Sequence(slot, self.strategy.policy(self.round_ms)) for slot in self.drafter.slots]

    def _packed_row(self, _):
        return None


def engine(follows):
    program = Program()
    drafter = type("", (Drafter,), {"follow": follows})(program, 2, None, None, 7, None, Tuning())
    return Dflash2Program(program, drafter, None), program


def begin(engine, program, slot, prompt):
    engine.reset_slot(slot)
    first = program.prompt(slot, prompt)
    engine.processed(slot, prompt, 0)
    return first


def verified(engine, slot, pending):
    """The drafts of one greedy round and what it accepts, its window left open."""
    if engine.propose_verify_greedy_batch:
        (draft,), (winners,) = engine.propose_verify_greedy_batch([slot], [pending], 7)
    else:
        draft = engine.draft(slot, pending, 7)
        winners = engine.verify_batch([slot], [[pending, *draft]])[0].argmax(-1).tolist()
    count = next((i for i, (a, b) in enumerate(zip(draft, winners)) if a != b), len(draft)) + 1
    return draft, count, winners[count - 1]


def committed(engine, slot, count, following):
    engine.expect_next(slot, following)                          # as SpeculationSession.commit does
    engine.commit_batch([slot], [count])


def rounds(engine, slot, pending, number):
    drafts, counts = [], []
    for _ in range(number):
        draft, count, pending = verified(engine, slot, pending)
        committed(engine, slot, count, pending)
        drafts.append(draft)
        counts.append(count)
    return drafts, counts, pending


@pytest.fixture(params=[False, True], ids=["launched at commit", "queued behind the window"])
def follows(request, monkeypatch):
    # The stand-in has no batched verification of its own: both entries give the winners of the same text.
    monkeypatch.setattr(Program, "verify_batch", lambda self, slots, ids, *_: self.verify(slots[0], ids[0]), raising=False)
    return request.param


PROMPT = [3, 1, 4, 1, 5, 9, 2, 6]


def test_text_is_the_target_s_whatever_was_drafted_ahead(follows):
    subject, program = engine(follows)
    pending = begin(subject, program, 0, PROMPT)
    _, counts, pending = rounds(subject, 0, pending, 30)
    text = list(PROMPT)
    while len(text) < len(program.text[0]):
        text.append(follower(text))
    assert program.text[0] == text and pending == follower(text)
    assert 1 in counts and max(counts) > 2 and subject.drafter.drafter.native.taken == 30


@pytest.mark.parametrize("end", ["cancelled behind a commit", "cancelled with an open window", "commit failed"])
def test_a_slot_used_again_at_the_same_position_and_token_sees_nothing_of_the_request_before(follows, end):
    subject, program = engine(follows)
    pending = begin(subject, program, 0, PROMPT)
    _, _, pending = rounds(subject, 0, pending, 3)
    length = len(program.text[0])
    if end != "cancelled behind a commit":
        _, count, following = verified(subject, 0, pending)
        if end == "commit failed":
            program.broken = True
            with pytest.raises(OSError, match="device lost"):
                committed(subject, 0, count, following)
            program.broken = False
            assert len(program.text[0]) < len(subject.drafter.sequences[0].history)     # the drafter went ahead
        length, pending = length + count, following
    subject.abort(0)                                             # SpeculationSession.close
    assert program.aborted == [0] and not subject._next and not subject._windows
    # The next request has the length and the token that the draft in flight was issued for, but another text.
    prompt = [token("other", i) for i in range(length)]
    fresh, other = engine(follows)
    for each, target in ((subject, program), (fresh, other)):
        begin(each, target, 0, prompt)
    assert subject.drafter.drafter.native.queued or (end == "cancelled with an open window" and not follows)
    assert rounds(subject, 0, pending, 6) == rounds(fresh, 0, pending, 6)
    assert program.text[0] == other.text[0]


def test_another_sequence_goes_on_while_one_is_cancelled(follows):
    subject, program = engine(follows)
    alone, target = engine(follows)
    pending = [begin(subject, program, slot, [*PROMPT, slot]) for slot in (0, 1)]
    reference = rounds(alone, 1, begin(alone, target, 1, [*PROMPT, 1]), 8)
    first = rounds(subject, 1, pending[1], 4)
    rounds(subject, 0, pending[0], 2)
    verified(subject, 0, pending[0])
    subject.abort(0)
    second = rounds(subject, 1, first[2], 4)
    assert (first[0] + second[0], first[1] + second[1], second[2]) == reference


@pytest.mark.parametrize("tree", [0, 7])
def test_a_queued_round_passes_the_profile_s_tree_and_follows_the_path_the_card_accepted(tree, monkeypatch):
    """A window's tree is the program's: it hands back the accepted path as a chain, and the text goes on behind its last token."""
    monkeypatch.setattr(Program, "verify_batch", lambda self, slots, ids, *_: self.verify(slots[0], ids[0]), raising=False)
    program = Program()
    drafter = type("", (Drafter,), {"follow": True})(program, 2, None, None, 7, None, tuning_from({}, bool(tree)))
    sequence, seen = drafter.sequences[0], []
    sequence.history, sequence.first, sequence.ctx_end, sequence.ahead = [1, 2, 3], 0, 3, (3, 9)
    monkeypatch.setattr(sequence.policy, "row_worth", lambda count: [0.1] * count)
    words = np.zeros((1, 40), np.uint32)
    words[0, :7], words[0, 24:31] = range(10, 17), range(20, 27)
    words[0, 8:15] = np.full(7, .9, np.float32).view(np.uint32)

    def verify_drafted(*round_):
        seen.append(round_[-3:-1])
        return words, [10, 21, 30], [10, 21], 6, 5, 1       # 21, the second choice behind 10, was accepted beside the likeliest path

    program.verify_drafted = verify_drafted
    drafts, winners = drafter.drafted_round(program, 0, 9, 7)
    assert seen == [(tree, 1.5)] and (drafts, winners) == ([10, 21], [10, 21, 30])
    assert sequence.ahead == (3 + 2 + 1, 30)                # both drafts are text, and the target's own token follows
    assert drafter.statistics["drafted"] == 5               # every row but the first was a proposal, the side rows too
    assert {name: drafter.statistics[name] for name in ("tree_rounds", "tree_rows", "side_rows", "side_rounds", "side_tokens", "behind_side")} == {
        "tree_rounds": 1, "tree_rows": 6, "side_rows": 1, "side_rounds": 1, "side_tokens": 1, "behind_side": 0}


@pytest.mark.parametrize("kept, room, rows", [(6, 7, 7), (6, 2, 3), (0, 7, None)])
def test_a_round_with_room_for_less_than_the_card_kept_takes_a_smaller_tree(kept, room, rows, monkeypatch):
    """The card keeps `kept` guesses of the block that it queued. The last rounds of a request have room for fewer: then the host makes the window, from the
    tree that every block leaves for it, whoever was to choose."""
    program = Program()
    drafter = type("", (Drafter,), {"follow": True})(program, 2, None, None, 7, None, tuning_from({}, True))
    sequence, native, asked = drafter.sequences[0], drafter.drafter.native, []
    sequence.history, sequence.first, sequence.ctx_end, sequence.ahead = [1, 2, 3], 0, 3, (3, 9)
    monkeypatch.setattr(type(program), "tree_side_depth", lambda self, start, rows, longest: -1, raising=False)
    monkeypatch.setattr(type(program), "takes_trees", True, raising=False)
    native.set_cut = lambda *_: None
    words = np.zeros(56, np.uint32)
    words[:7], words[7], words[23] = range(10, 17), kept, 1 + kept
    words[8:15] = np.full(7, .9, np.float32).view(np.uint32)
    if kept:
        words[24], words[25:25 + kept] = packed((0, 0, 1, 1, 2, 3)[:kept]), range(20, 20 + kept)
    grown = np.zeros(24, np.uint32)                             # two children of the pending token, then the likelier one's
    grown[0], grown[1:8], grown[9:16] = 7, range(20, 27), (0, 0, 1, 1, 2, 3, 4)
    grown[17:24] = np.log(np.linspace(.9, .3, 7), dtype=np.float32).view(np.uint32)
    native.queued[0] = words
    native.grown = lambda index, temperature: asked.append(index) or grown
    (draft,) = drafter.draft_window([0], [9], room)
    assert asked == ([] if kept and kept <= room else [0])
    assert len(draft) <= room and (rows is None or len(draft) == rows - 1) and draft.tree
    assert draft[0] == 20                                       # the likeliest path comes first
