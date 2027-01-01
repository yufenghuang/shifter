"""Draft trees in rounds of several sequences, greedy and sampled: the text is that of ordinary decoding, whatever the trees propose."""
import random
import zlib
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.processing.sampling import GenerationSampler
from shifter.recipes.contracts import SpeculativeProposal
from shifter.recipes.proposals import Draft, Window
from shifter.recipes.speculation import BatchedSpeculation
from shifter.processing.generation import GenerationPolicy

VOCAB = 12
NEUTRAL = dict(top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0, repeat_last_n=-1, stop=(),
               stop_token_ids=(), ignore_eos=False)


def logits(text):
    """The target: scores that depend on the whole text."""
    return np.random.default_rng(zlib.crc32(np.asarray(text, np.int32).tobytes())).normal(size=VOCAB).astype(np.float32) * 2


class Program:
    """A target that keeps the committed text of every slot and scores each window row behind its own ancestors."""

    def __init__(self, texts, seed):
        self.texts, self.open, self.random, self.trees = texts, {}, random.Random(seed), 0

    def draft_batch(self, slots, pending, count, overlapped=False):
        drafts = []
        for slot, token in zip(slots, pending):
            tokens, parents = [token], [-1]
            while len(tokens) <= count:         # a random tree without equal siblings; half of its nodes are the target's best tokens
                parent = self.random.randrange(len(tokens))
                likely = np.argsort(-logits(self.behind(slot, tokens, parents, parent)))[:3]
                guess = int(self.random.choice(likely)) if self.random.random() < 0.5 else self.random.randrange(VOCAB)
                if guess not in [t for t, p in zip(tokens, parents) if p == parent]:
                    tokens.append(guess)
                    parents.append(parent)
            window = Window(tuple(tokens), tuple(parents))
            self.trees += bool(window.tree)
            drafts.append(Draft(tokens[1:], window.tree))
        return drafts

    def behind(self, slot, tokens, parents, row):
        path = []
        while row >= 0:
            path.append(tokens[row])
            row = parents[row]
        return self.texts[slot] + path[::-1]

    def verify_batch(self, slots, ids, trees=None):
        rows = []
        for slot, window, tree in zip(slots, ids, trees or [()] * len(slots)):
            parents = Window.of(window, tree).parents
            self.open[slot] = window
            rows += [logits(self.behind(slot, window, parents, row)) for row in range(len(window))]
        return np.stack(rows), None

    def commit_batch(self, slots, counts, paths=None):
        for slot, count, path in zip(slots, counts, paths or [None] * len(slots)):
            window = self.open.pop(slot)
            assert path is None or len(path) == count
            self.texts[slot] += [window[row] for row in (path or range(count))]


@pytest.mark.parametrize("policy", [dict(temperature=0), dict(temperature=0.8, top_k=5, top_p=0.9),
                                    dict(temperature=0.7, top_k=6, presence_penalty=0.6, frequency_penalty=0.2, repeat_last_n=-1)])
def test_the_text_is_that_of_ordinary_decoding(policy):
    count, length, prompts = 7, 60, [[1, 2, 3], [4, 5], [6, 7, 8, 9]]

    def samplers():
        return [GenerationSampler(GenerationPolicy(**{**NEUTRAL, **policy}, max_tokens=length, seed=11 + i)) for i in range(len(prompts))]

    wanted = []
    for prompt, sampler in zip(prompts, samplers()):
        text = list(prompt)
        while len(text) < len(prompt) + length:
            text.append(sampler.sample(logits(text), text))
        wanted.append(text)
    program = Program([list(prompt[:-1]) for prompt in prompts], 3)
    backend = SimpleNamespace(_lock=RLock(), resources=SimpleNamespace(capacity=3, _live={0, 1, 2}), program=program, vocabulary=VOCAB, closed=False)
    speculation = BatchedSpeculation(backend, count)
    sessions, drawn = [speculation.admit(slot, "default") for slot in range(3)], samplers()
    for session, prompt in zip(sessions, prompts):
        session.accept_initial(prompt[-1])
    accepted = 0
    while min(map(len, program.texts)) < max(map(len, wanted)):
        proposals, checks = speculation.propose_verify_batch(sessions, [s.pending for s in sessions], [count] * 3, drawn)
        decisions = []
        for session, proposal, check, sampler in zip(sessions, proposals, checks, drawn):
            tokens, right = sampler.verify(check.scores, program.texts[session.slot] + [session.pending], proposal.tokens, follow=proposal.follow)
            decisions.append((tokens, right, True))
            accepted += right
        speculation.commit_batch(sessions, checks, decisions)
    assert [text[:len(w)] for text, w in zip(program.texts, wanted)] == wanted and program.trees and accepted


def test_a_proposal_names_its_path():
    window = Window((1, 5, 6, 7, 6), (-1, 0, 1, 0, 3))
    tree, line = SpeculativeProposal(window.tokens[1:], tree=window.tree), SpeculativeProposal((5, 6, 7))
    assert tree.path([7, 6]) == (0, 3, 4) and tree.path([5, 6]) == (0, 1, 2) and tree.path([]) == (0,)
    assert line.path([5, 6, 7]) == (0, 1, 2, 3) and line.follow(3, 9) is None and line.follow(0, 6) is None
    with pytest.raises(ValueError, match="differ"):
        tree.path([6])


@pytest.mark.parametrize("together", [False, True])
def test_a_sampler_that_verifies_lines_follows_a_tree(together):
    """`verify_along`: leading chains and branches one by one draw what a sampler that knows the tree draws. A draw depends on its position and text."""
    from shifter.processing.sampling import verify_along

    draws = random.Random(5)
    left = 0
    for case in range(300):
        text, tokens, parents = [case % VOCAB], [case % VOCAB], [-1]
        choice = lambda behind: zlib.crc32(np.asarray([case, *behind], np.int32).tobytes()) % 4
        rows = draws.randrange(2, 9)
        while len(tokens) < rows:
            parent, guess = draws.randrange(len(tokens)), draws.randrange(4)
            if (parent, guess) not in zip(parents, tokens):
                tokens.append(guess)
                parents.append(parent)
        proposal = SpeculativeProposal(tuple(tokens[1:]), tree=Window(tuple(tokens), tuple(parents)).tree)

        def line(row, history, chain):
            drawn, held = [choice(history)], 0
            while held < len(chain) and drawn[-1] == chain[held]:
                held += 1
                drawn.append(choice([*history, *drawn]))
            return drawn, held

        expected, row = [], 0
        while row is not None:
            expected.append(choice([*text, *expected]))
            row = proposal.follow(row, expected[-1])
        first = line(0, text, list(proposal.tokens)) if together else None
        assert verify_along(line, text, list(proposal.tokens), proposal.follow, first) == (expected, len(expected) - 1)
        left += bool(proposal.tree) and len(expected) > 1
    assert left > 50
