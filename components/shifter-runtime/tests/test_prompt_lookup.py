from threading import Event

import numpy as np
import pytest

from shifter.processing import resolve_generation
from shifter.recipes.contracts import BatchFailureScope, FailureReport, OperationRefused, ExternalVerification, SpeculativeProposal, SpeculativeVerification, StepResult
from shifter.runtime.lookup import LEAST, PromptLookup
from shifter.runtime.scheduler import ContinuousBatchScheduler
from shifter.runtime.service import ModelDeployment

WIDE = ExternalVerification(tuple(range(2, 33)), tuple(range(2, 9)))
PASSAGE = list(range(100, 140))


def test_a_long_match_is_continued_and_a_short_one_is_not():
    assert PromptLookup(WIDE).propose([*PASSAGE, 1, 2], PASSAGE[:LEAST], 5) == tuple(PASSAGE[LEAST:LEAST + 5])
    assert PromptLookup(WIDE).propose([*PASSAGE, 1, 2], PASSAGE[:LEAST - 1], 5) == ()
    assert PromptLookup(WIDE).propose([1], [], 5) == () and PromptLookup(WIDE).propose(PASSAGE, PASSAGE[:20], 0) == ()


def test_the_longest_match_wins_over_the_latest():
    end = list(range(20, 32))
    prompt = [7, *end, 50, 51, 52, 53, 9, *end[2:], 60, 61, 62, 63, 5]
    assert PromptLookup(WIDE).propose(prompt, end, 4) == (50, 51, 52, 53)


def test_a_copy_that_reaches_the_end_repeats_itself():
    assert PromptLookup(WIDE).propose([1, 2, 3] * 6, [1], 5) == (2, 3, 1, 2, 3)


def test_the_text_may_grow_between_rounds():
    lookup, output = PromptLookup(WIDE), PASSAGE[:LEAST]
    for _ in range(3):
        copied = lookup.propose(PASSAGE, output, 4)
        assert copied == tuple(PASSAGE[len(output):len(output) + 4])
        output = [*output, *copied, PASSAGE[len(output) + 4]]
        lookup.settle(output[-5:], len(copied), 5)
    assert lookup.record() == {"rounds": 3, "proposed_tokens": 12, "accepted_tokens": 12, "longest_proposal": 4, "drafts_avoided": 0}


def test_wrong_copies_give_the_round_back():
    lookup, used = PromptLookup(WIDE, depth=7), 0
    for _ in range(60):
        copied = lookup.propose(PASSAGE, PASSAGE[:LEAST], 7)
        used += bool(copied)
        lookup.settle([1] if copied else [1, 2, 3], len(copied), 8)
    assert 0 < used < 40 and lookup.accepted == 0


def test_a_short_match_waits_for_the_drafter_to_agree():
    lookup = PromptLookup(WIDE, depth=7)
    copied = lookup.propose(PASSAGE, PASSAGE[:LEAST], 5)
    assert copied and not lookup.direct
    assert lookup.confirmed(copied, copied[:2] + (7,)) and not lookup.confirmed(copied, (copied[0], 7)) and not lookup.confirmed(copied, ())
    long = PromptLookup(WIDE, depth=7)
    assert long.propose(PASSAGE * 2, PASSAGE[:35], 4) and long.direct
    alone = PromptLookup(WIDE)
    assert alone.propose(PASSAGE, PASSAGE[:LEAST], 5) and alone.direct


def test_only_supported_row_counts_are_proposed_and_costs_choose_among_them():
    gaps = (4, 8, 16)
    cheap = ExternalVerification(gaps, (), {1: 1.0, 16: 1.1})
    assert len(PromptLookup(cheap).propose(PASSAGE, PASSAGE[:LEAST], 31)) == 15
    assert len(PromptLookup(cheap).propose(PASSAGE, PASSAGE[:LEAST], 9)) == 7
    cliff = ExternalVerification(gaps, (), {1: 1.0, 8: 1.1, 9: 9.0, 16: 9.0})
    assert len(PromptLookup(cliff).propose(PASSAGE, PASSAGE[:LEAST], 31)) == 7
    assert PromptLookup(cheap).propose(PASSAGE, PASSAGE[:LEAST], 31, greedy=False) == ()


def test_costs_between_and_beyond_the_measurements():
    known = ExternalVerification(round_ms={1: 6.0, 8: 13.0})
    assert known.cost(1) == 6.0 and known.cost(4) == 9.0 and known.cost(16) == 26.0
    assert ExternalVerification().cost(1) == 1 < ExternalVerification().cost(8)


class Target:
    """A target without drafter or snapshots: its state is the token history itself, and any wrong token changes what follows."""

    failure_scope = BatchFailureScope.REQUEST
    capacity, batch_size, vocabulary, depth, method = 2, 64, 256, 0, "lookup"

    def __init__(self, script, external=ExternalVerification((4, 8, 16), (4,))):
        self.script, self.external, self.resources = script, external, self
        self.live, self.histories, self.windows, self.steps, self.open = set(), {}, [], 0, 0

    # resources
    def reserve(self, count):
        free = [slot for slot in range(self.capacity) if slot not in self.live][:count]
        self.live.update(free)
        self.histories.update({slot: [] for slot in free})
        return free

    def release(self, slots):
        self.live.difference_update(slots)

    def frontiers(self):
        return [len(self.histories.get(slot, ())) for slot in range(self.capacity)]

    def _scores(self, history):
        right = history == self.script[:len(history)]
        logits = np.zeros(self.vocabulary, np.float32)
        logits[self.script[len(history)] if right else 255] = 10
        return logits

    # execution
    def speculation(self):
        return None

    def verifier(self):
        return self

    def execute_batch(self, batch):
        scores, self.steps = [], self.steps + 1
        for token, slot, wanted in zip(batch.tokens, batch.sequences, batch.outputs):
            self.histories[int(slot)].append(int(token))
            if wanted:
                scores.append(self._scores(self.histories[int(slot)]))
        return StepResult(np.flatnonzero(batch.outputs), None, .001, np.asarray(scores) if scores else None)

    # external verification
    def admit(self, slot):
        self.slot, self.open = slot, self.open + 1
        return self

    def accept_initial(self, token):
        self.pending = token

    def verify_given(self, pending, tokens, sampler):
        assert pending == self.pending and len(tokens) + 1 in self.external.rows(sampler.can_reuse_argmax)
        self.windows.append(len(tokens) + 1)
        history, scores = list(self.histories[self.slot]), []
        for token in (pending, *tokens):
            history.append(int(token))
            scores.append(self._scores(history))
        return SpeculativeProposal(tuple(tokens)), SpeculativeVerification(SpeculativeProposal(tuple(tokens)), np.asarray(scores))

    def commit(self, verification, tokens, accepted, continuing):
        self.histories[self.slot] += [self.pending, *verification.proposal.tokens][:len(tokens)]

    def close(self):
        self.open -= 1


class Processor:
    @staticmethod
    def is_eos(_token):
        return False


def run(target, prompt, count, lookup=True, requests=1, **sampling):
    model = ModelDeployment("m", "m", "mode", target, 512, processor=Processor(),
                            scheduling={"max_sequences": 2, "max_batch_tokens": 64, "prompt_lookup": lookup})
    scheduler = ContinuousBatchScheduler([model])
    settings = resolve_generation({"max_tokens": count, "temperature": 0, **sampling}, {}, set(), 512)
    submitted = [scheduler.submit(model, prompt, settings) for _ in range(requests)]
    texts = [list(scheduler.generate(request)) for request in submitted]
    scheduler.close()
    assert not target.live and not target.open
    return texts, submitted


CHANGED = [*PASSAGE[:18], 7, 8, *PASSAGE[20:]]          # the passage once more, with a change in it
SCRIPT = [*PASSAGE, 1, 2, 3, *CHANGED, 4, 5, 6, *range(10, 40), 0]


def test_a_target_without_a_drafter_copies_and_otherwise_takes_ordinary_steps():
    count = len(CHANGED) + 12
    plain = Target(SCRIPT)
    expected, _ = run(plain, SCRIPT[:43], count, lookup=False)
    target = Target(SCRIPT)
    texts, (request,) = run(target, SCRIPT[:43], count)
    assert texts == expected == [SCRIPT[43:43 + count]]
    assert not plain.windows and target.windows and set(target.windows) <= {4, 8, 16} and target.steps < plain.steps
    record = request.lookup.record()
    assert request.speculative_method == "lookup" and record["rounds"] == len(target.windows)
    assert 0 < record["accepted_tokens"] < record["proposed_tokens"]        # the change was met and rejected


@pytest.mark.parametrize("sampling", [{"presence_penalty": 0.5}, {"temperature": 0.7, "seed": 3}])
def test_other_policies_use_their_own_row_counts(sampling):
    target = Target(SCRIPT)
    texts, _ = run(target, SCRIPT[:43], 40, **sampling)
    assert texts == [SCRIPT[43:83]] and set(target.windows) == {4}


def test_requests_together_keep_their_own_text_and_slots_are_reused():
    target = Target(SCRIPT)
    texts, requests = run(target, SCRIPT[:43], 40, requests=5)
    assert texts == [SCRIPT[43:83]] * 5
    assert len({id(request.lookup) for request in requests}) == 5


def test_a_recipe_that_verifies_nothing_supplied_says_so(caplog):
    target = Target(SCRIPT, external=None)
    texts, (request,) = run(target, SCRIPT[:43], 40)
    assert texts == [SCRIPT[43:83]] and request.lookup is None and "prompt_lookup has no effect" in caplog.text


def test_lookup_sizes_the_verifier_without_changing_what_the_drafter_needs():
    from shifter.recipes.shifter.qwen4_moe.staged.model import TargetNeeds
    from shifter.recipes.shifter.qwen4_moe.sycl_speculation import lookup_needs

    drafter = TargetNeeds(tap_layers=(1, 2), verification_rows=8, consistent_verification=True, device_bytes=5)
    wide = lookup_needs(drafter, 32)
    assert (wide.verification_rows, wide.tap_layers, wide.device_bytes) == (32, (1, 2), 5) and lookup_needs(drafter, 4) == drafter
    assert lookup_needs(TargetNeeds(verification_rows=4), 32).consistent_verification
    alone = lookup_needs(None, 32)
    assert alone.verification_rows == 32 and alone.consistent_verification and not alone.tap_layers and not alone.device_bytes


def test_a_drafter_takes_the_smallest_block_for_its_depth():
    from shifter.recipes.shifter.qwen4_moe.sycl_dflash2 import _Ws, block_rows

    assert [block_rows(depth) for depth in (1, 7, 8, 9, 10, 15)] == [8, 8, 10, 10, 16, 16]
    with pytest.raises(ValueError, match="between 1 and 15"):
        block_rows(16)
    for rows in (8, 10, 16):
        offsets = _Ws(rows).off
        assert offsets["attn_out"] - offsets["attn_scratch"] >= 2 * 65 * rows * 8 * 130 * 4


def test_a_long_block_is_cut_where_its_rows_stop_paying():
    from shifter.recipes.proposals import WindowPolicy

    costs = tuple(6 + 0.7 * rows for rows in range(1, 17))
    assert WindowPolicy(costs=costs).window(15, [0.99] * 15) == 15
    assert WindowPolicy(costs=costs).window(15, [0.99] * 4 + [0.1] * 11) in (4, 5)


class Drafted(Target):
    """The same target with a drafter of three tokens, which is right except where the text repeats itself."""

    depth, method = 3, "test"

    def __init__(self, script, agrees):
        super().__init__(script, ExternalVerification((2, 3, 4, 8, 16), (4,)))
        self.agrees, self.drafts, self.rounds = agrees, 0, 0

    def speculation(self):
        return self

    def prefill_chunk(self, tokens, start, final):
        self.histories[self.slot] += tokens
        return self._scores(self.histories[self.slot]) if final else None

    def draft(self, pending, count, sampler):
        self.drafts += 1
        at = len(self.histories[self.slot]) + 1
        right = self.script[at:at + count]
        return tuple(right if self.agrees else [254] * len(right))

    def propose_verify(self, pending, count, sampler):
        self.rounds += 1
        return self.verify_given(pending, self.draft(pending, count, sampler) or (254,), sampler)

    def verify_given(self, pending, tokens, sampler):
        assert tokens, "the sessions of the real targets refuse a window of one row"
        if len(tokens) <= self.depth:
            self.windows.append(len(tokens) + 1)
            history, scores = list(self.histories[self.slot]), []
            for token in (pending, *tokens):
                history.append(int(token))
                scores.append(self._scores(history))
            proposal = SpeculativeProposal(tuple(tokens))
            return proposal, SpeculativeVerification(proposal, np.asarray(scores))
        return super().verify_given(pending, tokens, sampler)

    def commit(self, verification, tokens, accepted, continuing):
        super().commit(verification, tokens, accepted, continuing)
        self.pending = tokens[-1]


@pytest.mark.parametrize("agrees", [True, False])
def test_copies_and_drafts_take_turns(agrees):
    target = Drafted(SCRIPT, agrees)
    count = len(CHANGED) + 12
    texts, (request,) = run(target, SCRIPT[:43], count)
    assert texts == [SCRIPT[43:43 + count]]
    record = request.lookup.record()
    assert target.rounds and request.speculative_method == "test3"          # drafting went on where nothing was copied
    assert bool(record["accepted_tokens"]) == agrees                        # a short match needs the drafter's word
    assert record["drafts_avoided"] <= record["rounds"]


@pytest.mark.parametrize("drafter", [False, True])
def test_a_refused_copy_costs_the_request_its_lookup_and_nothing_else(drafter, caplog):
    """An execution that turns a copy down before any work, as a layer split did with copies longer than its drafter's window."""
    count, base = len(CHANGED) + 12, Drafted if drafter else Target

    class Refusing(base):
        refused = 0
        reason = OperationRefused("invalid external proposal batch")

        began = False

        def failure_report(self, error, before=None):
            scope = BatchFailureScope.PREPARATION if self.began else BatchFailureScope.UNCHANGED
            return FailureReport(scope, str(error), self.began, self.began, isinstance(error, OperationRefused))

        def verify_given(self, pending, tokens, sampler):
            if len(tokens) > 3 - (not drafter):
                self.refused += 1
                raise self.reason
            return super().verify_given(pending, tokens, sampler)

    def target():
        return Refusing(SCRIPT, True) if drafter else Refusing(SCRIPT)
    first = target()
    texts, (request,) = run(first, SCRIPT[:43], count)
    assert texts == [SCRIPT[43:43 + count]] and first.refused == 1 and request.lookup is None
    assert "Insufficient memory for lookup." in caplog.text or "Lookup stopped for this request." in caplog.text
    broken = target()
    broken.began = True         # the same words, but a stage had written state: nothing goes on
    with pytest.raises(RuntimeError):
        run(broken, SCRIPT[:43], count)


def refusing(base, applies):
    """An execution that refuses every call for which ``applies`` holds, before it begins, or with ``began`` after."""
    class Refusing(base):
        began, refused, defect = False, 0, False

        def work_mark(self):
            return self.steps + len(self.windows)

        def failure_report(self, error, before=None):
            return FailureReport(BatchFailureScope.PREPARATION if self.began else BatchFailureScope.UNCHANGED, str(error), self.began, self.began,
                                 isinstance(error, OperationRefused))

        def _check(self, *call):
            if applies(self, *call):
                self.refused += 1
                raise (ValueError if self.defect else OperationRefused)("no kernel takes this")

        def execute_batch(self, batch):
            self._check("batch", batch)
            return super().execute_batch(batch)

        def propose_verify(self, *args):
            self._check("draft", None)
            return super().propose_verify(*args)
    return Refusing


@pytest.mark.parametrize("fault", ["", "began", "defect"])
def test_a_request_whose_drafts_are_refused_goes_on_without_them(fault):
    target = refusing(Drafted, lambda self, call, _: call == "draft" and self.rounds == 2)(SCRIPT, True)
    target.began, target.defect, count = fault == "began", fault == "defect", len(CHANGED) + 12
    if fault:           # state was written, or an invalid argument, which no fallback may hide
        with pytest.raises(RuntimeError):
            run(target, SCRIPT[:43], count, lookup=False)
        return
    texts, (request,) = run(target, SCRIPT[:43], count, lookup=False)
    assert texts == [SCRIPT[43:43 + count]]             # no token twice, none lost
    assert target.refused == 1 and target.rounds == 2 and target.steps > 4


@pytest.mark.parametrize("culprit", [False, True])
def test_a_refused_step_of_two_requests_costs_only_the_one_that_is_refused_alone(culprit):
    both = Event()          # a busy machine finished the first request before the second one came

    def applies(self, call, batch):
        both.wait(10)
        slots = set(np.asarray(batch.sequences).tolist())
        return len(slots) > 1 or culprit and slots == {1} and self.steps > 6
    target = refusing(Target, applies)(SCRIPT)
    model = ModelDeployment("m", "m", "mode", target, 512, processor=Processor(), scheduling={"max_sequences": 2, "max_batch_tokens": 64})
    scheduler = ContinuousBatchScheduler([model])
    settings = resolve_generation({"max_tokens": 30, "temperature": 0}, {}, set(), 512)
    requests, texts = [scheduler.submit(model, SCRIPT[:43], settings) for _ in range(2)], []
    both.set()
    for request in requests:
        try:
            texts.append(list(scheduler.generate(request)))
        except RuntimeError:
            texts.append(None)
    counts = scheduler.snapshot()["recoveries"]
    scheduler.close()
    assert texts.count(SCRIPT[43:73]) == 2 - culprit and texts.count(None) == culprit
    assert counts["batch run apart"] == (target.refused if not culprit else counts["batch run apart"]) > 0 and not target.live


def test_a_drafter_that_drafts_nothing_leaves_the_copy_to_the_target():
    # MTP's adaptive depth may stop at no draft at all: there is then nothing to confirm a short match with.
    class Silent(Drafted):
        def draft(self, pending, count, sampler):
            self.drafts += 1
            return ()

    count = len(CHANGED) + 12
    texts, _ = run(Silent(SCRIPT, False), SCRIPT[:43], count)
    assert texts == [SCRIPT[43:43 + count]]


def test_cancelling_during_a_copy_keeps_nothing_and_frees_the_slot():
    target = Target(SCRIPT)
    model = ModelDeployment("m", "m", "mode", target, 512, processor=Processor(),
                            scheduling={"max_sequences": 2, "max_batch_tokens": 64, "prompt_lookup": True})
    scheduler = ContinuousBatchScheduler([model])
    verify = target.verify_given

    def cancel(*args):
        result = verify(*args)
        request.cancel()
        return result

    target.verify_given = cancel
    committed = []
    target.commit = lambda *args: committed.append(args)
    settings = resolve_generation({"max_tokens": 40, "temperature": 0}, {}, set(), 512)
    request = scheduler.submit(model, SCRIPT[:43], settings)
    try:
        list(scheduler.generate(request))
    except Exception:
        pass
    del target.verify_given, target.commit
    again = scheduler.submit(model, SCRIPT[:43], settings)
    assert list(scheduler.generate(again)) == SCRIPT[43:83]
    scheduler.close()
    assert len(target.windows) > 1 and not committed and not target.live and not target.open


def test_work_on_the_memory_waits_for_a_proposed_copy():
    """A recall asked for while a copy is proposed runs after its round, not between the proposal and the commit."""
    target, seen, asked = Target(SCRIPT), [], []
    target.supports_decode_token = True         # the loop of one sequence, which proposes before it returns to the scheduler

    many = target.execute_batch

    def execute_batch(batch):
        if hasattr(batch, "tokens"):
            return many(batch)
        history = target.histories[batch.sequence]
        history.append(int(batch.token))
        return StepResult(np.asarray([0]), None, .001, target._scores(history)[None])

    target.execute_batch, target.estimate = execute_batch, lambda batch: {}
    model = ModelDeployment("m", "m", "mode", target, 512, processor=Processor(),
                            scheduling={"max_sequences": 2, "max_batch_tokens": 64, "prompt_lookup": True})
    scheduler = ContinuousBatchScheduler([model])
    propose = scheduler._copy

    def proposed(lane, request):
        copied = propose(lane, request)
        if copied:
            asked.append(scheduler.between_steps(lambda: seen.append(request.copied)))
        return copied

    scheduler._copy = proposed
    settings = resolve_generation({"max_tokens": 40, "temperature": 0}, {}, set(), 512)
    assert list(scheduler.generate(scheduler.submit(model, SCRIPT[:43], settings))) == SCRIPT[43:83]
    for future in asked:
        future.result(5)
    scheduler.close()
    assert target.windows and len(seen) == len(asked) and not any(seen)


def test_cuda_offers_no_wider_copy_than_its_sampler_verifies():
    import re
    from pathlib import Path

    from shifter.processing.cuda import native_sampling
    from shifter.recipes.shifter.qwen4_moe.cuda import SUPPLIED_ROWS, VERIFY_MS, supplied_windows
    from shifter.recipes.shifter.qwen4_moe.staged.speculation import Qwen4Drafting
    from shifter.recipes.split.speculation import verifier

    most = native_sampling.NativeGenerationSampler.verify_rows
    source = (Path(__file__).resolve().parents[1] / "src/shifter/processing/cuda/native/binding.cpp").read_text()
    assert most == int(re.search(r"kVerifyRows = (\d+)", source)[1]) < SUPPLIED_ROWS
    for resident in (True, False):
        able = supplied_windows(SUPPLIED_ROWS, resident)
        assert able.greedy_rows == able.sampled_rows == tuple(range(2, most + 1))
        assert PromptLookup(able).propose(SCRIPT[:43] * 3, [], 100) and all(
            len(PromptLookup(able).propose(SCRIPT * 3, [], count, greedy)) < most for count in (15, 16, 31, 100) for greedy in (True, False))
    able = supplied_windows(SUPPLIED_ROWS, True, "dflash2")
    assert [able.cost(rows) for rows in (1, 8, most)] == [VERIFY_MS[rows] for rows in (1, 8, most)] and able.draft_ms > 0
    assert supplied_windows(8, True).greedy_rows[-1] == 8                  # a narrower program still counts
    last, inner = (verifier(Qwen4Drafting(), "cuda", resident=True, final=final) for final in (True, False))
    assert max(last.windows()) == max(last.windows(False)) == most and max(inner.windows()) == SUPPLIED_ROWS


class Beside(Drafted):
    """A drafted target that can run its next round while the last one's tokens are published."""

    def __init__(self, script, agrees=True, able=True):
        super().__init__(script, agrees)
        self.able, self.begun, self.log = able, None, []

    def begin_next(self, pending, count, sampler):
        assert self.begun is None and pending == self.pending
        self.log.append(("begin", pending, count))
        if self.able:
            self.begun = pending, count
        return self.able

    def propose_verify(self, pending, count, sampler):
        assert self.begun in (None, (pending, count))           # the round that was begun, and no other
        self.log.append(("round", pending, self.begun is not None))
        self.begun = None
        return super().propose_verify(pending, count, sampler)

    def close(self):
        self.begun = None
        super().close()


def alone(target, count, watch=None, **scheduling):
    model = ModelDeployment("m", "m", "mode", target, 512, processor=Processor(),
                            scheduling={"max_sequences": 1, "max_batch_tokens": 64, "prompt_lookup": False, **scheduling})
    scheduler = ContinuousBatchScheduler([model])
    request = scheduler.submit(model, SCRIPT[:43], resolve_generation({"max_tokens": count, "temperature": 0}, {}, set(), 512))
    if watch:
        watch(request)
    text = list(scheduler.generate(request))
    scheduler.close()
    assert not target.live and not target.open and target.begun is None
    return text, request


@pytest.mark.parametrize("agrees", [True, False])
@pytest.mark.parametrize("able", [True, False])
def test_a_sole_request_begins_its_next_round_before_it_publishes(agrees, able):
    target = Beside(SCRIPT, agrees, able)
    text, request = alone(target, 30)
    assert text == SCRIPT[43:73] and len(request.output_tokens) == 30
    rounds, begins = [x for x in target.log if x[0] == "round"], [x for x in target.log if x[0] == "begin"]
    assert len(begins) == len(rounds) - 1                       # every round but the first; none behind the last one
    assert [x[2] for x in rounds] == [False] + [able] * len(begins)
    assert [x[1] for x in rounds[1:]] == [x[1] for x in begins]


def test_a_begun_round_of_a_cancelled_request_is_given_up():
    target = Beside(SCRIPT)

    def watch(request):
        begin = target.begin_next

        def cancel(*args):
            result = begin(*args)
            if len(target.log) > 4:
                request.cancel()
            return result
        target.begin_next = cancel

    try:
        text, _ = alone(target, 40, watch)
    except Exception:
        text = []
    assert text == SCRIPT[43:43 + len(text)] and len(text) < 40 and target.begun is None and not target.live
