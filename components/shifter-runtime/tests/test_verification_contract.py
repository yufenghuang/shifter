"""One contract for every source of tokens: what a target verifies, accepts and keeps does not depend on who proposed them.

The target is a chain of synthetic stages whose layers keep a running state, so one row too many or too few changes every later row."""
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.recipes.drafting import DrafterNeeds, VerifierCapability, check_verification, common_verification
from shifter.recipes.staged_speculation import SpeculativeStagedExecution
from test_stage_chain import VOCAB, VerifyingKernel, build
from test_staged_speculation import step

GREEDY, SAMPLED = SimpleNamespace(can_reuse_argmax=True), SimpleNamespace(can_reuse_argmax=False)
WIDTHS = (2, 4, 8, 16)
PROMPT = [(11 * i + 3) % VOCAB for i in range(13)]


class Proposer:
    """An MTP or block drafter as the target sees it: up to ``depth`` tokens that a test chose."""

    def __init__(self):
        self.next, self.history = [], {}

    def draft_batch(self, slots, pending, count, overlapped=False):
        return [self.next[:count] for _ in slots]

    def extend(self, slot, tokens, start):
        self.history[slot] += list(tokens)

    def commit(self, slot, tokens):
        self.history[slot] += list(tokens)

    def reset(self, slot):
        self.history[slot] = []

    def close(self):
        pass


class Target(SpeculativeStagedExecution):
    def reserve(self, count):
        slots = super().reserve(count)
        for slot in slots:
            self.program.reset(slot)
        return slots

    def _processed(self, slot, tokens, start):
        self.program.processed(slot, tokens, start)


def target(cuts, devices, depth=3, widths=None):
    """``widths``: the windows each stage takes, if they differ."""
    alone, _ = build(cuts, devices)
    for stage in alone.bridge.stages:
        stage.kernel.__class__ = VerifyingKernel
    execution = Target(alone.stages, alone.bridge, None, capacity=2, context_size=256, batch_size=16, vocabulary=VOCAB,
                       min_prefill=4, close=alone.bridge.close)
    able = [VerifierCapability(rows=8, window=16, widths=each, sampled_window=8) for each in widths or [WIDTHS] * len(devices)]
    execution.speculate(Proposer(), depth, method="test", external=common_verification(able))
    return execution


def admit(execution, slots=1):
    sessions = []
    for slot in execution.reserve(slots):
        session = execution.speculation.admit(slot, "default")
        session.accept_initial(int(np.argmax(session.prefill(PROMPT))))
        sessions.append(session)
    return sessions


def state(execution, slot):
    return np.concatenate([stage.kernel.state[slot] for stage in execution.bridge.stages])


@pytest.fixture(scope="module")
def ordinary():
    """Greedy tokens of ordinary steps after the prompt, and the recurrent state before each of them."""
    execution = target([], "a")
    execution.reserve(1)
    tokens, states = [step(execution, 0, PROMPT, 0)], []
    for i in range(60):
        states.append(state(execution, 0).copy())
        tokens.append(step(execution, 0, [tokens[-1]], len(PROMPT) + i))
    execution.close()
    return tokens, states


def wrong_after(tokens, right):
    return [t if i < right else (t + 1) % VOCAB for i, t in enumerate(tokens)]


def play(execution, session, tokens, source, sampler=GREEDY):
    if source == "drafted":
        execution.program.drafter.next = tokens
        return session.propose_verify(session.pending, len(tokens), sampler)
    return session.verify_given(session.pending, tokens, sampler)


def settle(session, proposal, check):
    """What the runtime does with a greedy round: the accepted prefix, then the target's own next token."""
    picks = np.argmax(check.scores, axis=-1).tolist()
    accepted = next((i for i, token in enumerate(proposal.tokens) if picks[i] != token), len(proposal.tokens))
    committed = [*proposal.tokens[:accepted], picks[accepted]]
    session.commit(check, committed, accepted, True)
    return accepted


@pytest.mark.parametrize("cuts,devices", [([], "a"), ([3], "ab"), ([2, 5], "aba")])
@pytest.mark.parametrize("source,rows", [("drafted", 2), ("drafted", 4), *(("supplied", rows) for rows in WIDTHS)])
@pytest.mark.parametrize("share", ["none", "part", "all"])
def test_any_window_continues_like_ordinary_decode(cuts, devices, source, rows, share, ordinary):
    tokens, states = ordinary
    execution = target(cuts, devices)
    (session,) = admit(execution)
    right = {"none": 0, "part": (rows - 1) // 2, "all": rows - 1}[share]
    done = 0                                                    # tokens after the prompt that every stage has processed
    for _ in range(3):
        assert session.pending == tokens[done]
        proposal, check = play(execution, session, wrong_after(tokens[done + 1:done + rows], right), source)
        assert len(check.scores) == rows and settle(session, proposal, check) == right
        done += right + 1
        np.testing.assert_array_equal(state(execution, 0), states[done])
        assert execution._positions[0] == len(PROMPT) + done == len(execution.program.drafter.history[0])
    session.close()
    assert step(execution, 0, [tokens[done]], len(PROMPT) + done) == tokens[done + 1]          # and ordinary steps go on from there
    execution.close()


@pytest.mark.parametrize("source", ["drafted", "supplied"])
def test_a_cancelled_round_and_a_reused_slot_start_clean(source, ordinary):
    tokens, states = ordinary
    execution = target([3], "ab")
    first, second = admit(execution, 2)
    play(execution, first, tokens[1:4], source)
    first.close()                                               # cancelled between verification and commit
    assert execution._positions[0] == len(PROMPT) and not execution.program.windows
    np.testing.assert_array_equal(state(execution, 0), states[0])
    assert settle(second, *play(execution, second, tokens[1:4], source)) == 3                  # the other request goes on
    execution.release([0])
    (again,) = admit(execution)
    assert again.slot == 0 and again.pending == tokens[0]
    assert settle(again, *play(execution, again, wrong_after(tokens[1:4], 1), source)) == 1
    np.testing.assert_array_equal(state(execution, 0), states[2])
    np.testing.assert_array_equal(state(execution, 1), states[4])
    execution.close()


@pytest.mark.parametrize("source", ["drafted", "supplied"])
@pytest.mark.parametrize("failing", [0, 1])
def test_a_stage_that_fails_commits_nothing_and_stops_the_target(source, failing, ordinary):
    tokens, _ = ordinary
    execution = target([3], "ab")
    (session,) = admit(execution)
    execution.bridge.stages[failing].kernel.verify = lambda *args: (_ for _ in ()).throw(OSError("device lost"))
    with pytest.raises(OSError, match="device lost"):
        play(execution, session, tokens[1:4], source)
    assert execution._positions[0] == len(PROMPT) == len(execution.program.drafter.history[0])
    session.close()
    with pytest.raises(RuntimeError, match="failed"):
        step(execution, 0, [tokens[0]], len(PROMPT))


def test_a_split_uses_the_widths_that_all_its_stages_take(ordinary):
    tokens, states = ordinary
    execution = target([2, 5], "aba", widths=[(2, 4, 8, 16), (4, 8), (2, 3, 4, 8)])
    external = execution.speculation.external
    assert external.greedy_rows == external.sampled_rows == (4, 8)
    (session,) = admit(execution)
    ran = []
    for stage in execution.bridge.stages:
        verify = stage.kernel.verify
        stage.kernel.verify = lambda *args, verify=verify: ran.append(len(args[1][0])) or verify(*args)
    for rows in (16, 6):                                        # no stage starts a window that another one cannot run
        with pytest.raises(ValueError, match=rf"cannot verify {rows} rows .*\[4, 8\]"):
            session.verify_given(session.pending, tokens[1:rows], GREEDY)
    assert not ran and session.proposal is None
    assert settle(session, *session.verify_given(session.pending, tokens[1:8], GREEDY)) == 7
    np.testing.assert_array_equal(state(execution, 0), states[8])
    assert ran == [8, 8, 8]
    execution.close()


def test_a_width_for_greedy_scores_alone_is_refused_for_a_sampled_request(ordinary):
    tokens, _ = ordinary
    execution = target([], "a")
    (session,) = admit(execution)
    with pytest.raises(ValueError, match="cannot verify 16 rows"):
        session.verify_given(session.pending, tokens[1:16], SAMPLED)
    assert len(session.verify_given(session.pending, tokens[1:8], SAMPLED)[1].scores) == 8
    execution.close()


def test_a_drafter_wider_than_a_stage_is_refused_before_loading():
    stages = [SimpleNamespace(first_layer=0, stop_layer=3), SimpleNamespace(first_layer=3, stop_layer=7)]
    able = [VerifierCapability(rows=8, window=8), VerifierCapability(rows=8, window=8, widths=(2, 4))]
    check_verification(DrafterNeeds(max_window=4), stages, able, 1)
    with pytest.raises(ValueError, match="layers 3:7"):
        check_verification(DrafterNeeds(max_window=8), stages, able, 1)
