import threading
import json
import time

import numpy as np
import pytest

from shifter.processing import resolve_generation
from shifter.recipes.contracts import (
    BatchFailureScope, SpeculativeProposal, SpeculativeVerification, StepResult,
)
from shifter.runtime import ContinuousBatchScheduler, ModelDeployment
from shifter.runtime.requests import RequestStatus, Started, Terminal
from shifter.runtime.state import SequenceStatePool


class Processor:
    @staticmethod
    def is_eos(_token):
        return False


class Resources:
    def __init__(self, capacity=2, batch_size=8):
        self.capacity = capacity
        self.batch_size = batch_size
        self.live = set()
        self.released = []

    def reserve(self, count):
        free = [x for x in range(self.capacity) if x not in self.live][:count]
        self.live.update(free)
        return free

    def release(self, slots):
        self.live.difference_update(slots)
        self.released.extend(slots)


class Execution:
    failure_scope = BatchFailureScope.REQUEST

    def __init__(self, *, capacity=2, block_first=False, fail=False):
        self.resources = Resources(capacity)
        self.batches = []
        self.block_first = block_first
        self.fail = fail
        self.entered = threading.Event()
        self.release = threading.Event()

    def speculation(self):
        return None

    def execute_batch(self, batch):
        self.batches.append(batch)
        if self.block_first and len(self.batches) == 1:
            self.entered.set()
            assert self.release.wait(2)
        if self.fail:
            raise RuntimeError("forward failed")
        rows = np.flatnonzero(batch.outputs)
        scores = []
        for row in rows:
            logits = np.zeros(64, np.float32)
            logits[(int(batch.tokens[row]) + 1) % 64] = 10
            scores.append(logits)
        return StepResult(rows, None, .001, np.asarray(scores) if scores else None)


def deployment(name, execution, **scheduling):
    return ModelDeployment(
        name, name, "mode", execution, 128, processor=Processor(),
        scheduling={"max_sequences": execution.resources.capacity,
                    "max_batch_tokens": 8, "prefill_chunk_size": 4,
                    **scheduling},
    )


def policy(count=6):
    return resolve_generation({"max_tokens": count, "temperature": 0}, {}, set(), 100)


def collect(scheduler, request):
    return list(scheduler.generate(request))



def test_continuous_batching_combines_compatible_decode_work():
    execution = Execution(block_first=True)
    model = deployment("demo", execution)
    scheduler = ContinuousBatchScheduler([model])
    first = scheduler.submit(model, [1, 2, 3, 4], policy())
    assert execution.entered.wait(1)
    second = scheduler.submit(model, [8, 9, 10, 11], policy())
    execution.release.set()
    first_tokens = collect(scheduler, first)
    second_tokens = collect(scheduler, second)
    scheduler.close()

    assert len(first_tokens) == len(second_tokens) == 6
    assert any(len(set(batch.sequences.tolist())) == 2 for batch in execution.batches)
    assert execution.resources.live == set()


def test_waiting_cancellation_never_acquires_sequence_state():
    execution = Execution(capacity=1, block_first=True)
    model = deployment("demo", execution)
    scheduler = ContinuousBatchScheduler([model])
    first = scheduler.submit(model, [1], policy(2))
    assert execution.entered.wait(1)
    cancellation = threading.Event()
    second = scheduler.submit(model, [2], policy(2), cancellation)
    cancellation.set()
    execution.release.set()
    assert collect(scheduler, first)
    assert collect(scheduler, second) == []
    scheduler.close()

    assert second.started_at is None
    assert second.status is RequestStatus.CANCELLED
    assert execution.resources.released == [0]


def test_failure_isolated_from_an_independent_execution_lane():
    broken, healthy = Execution(fail=True), Execution()
    broken_model, healthy_model = deployment("broken", broken), deployment("healthy", healthy)
    scheduler = ContinuousBatchScheduler([broken_model, healthy_model])
    bad = scheduler.submit(broken_model, [1], policy(2))
    good = scheduler.submit(healthy_model, [4], policy(2))

    try:
        collect(scheduler, bad)
        assert False, "failed execution did not reach the caller"
    except RuntimeError as error:
        assert str(error) == "forward failed"
    assert collect(scheduler, good) == [5, 6]
    scheduler.close()


def test_logical_modes_queue_on_one_shared_sequence_pool():
    shared = Resources(capacity=1)
    first_execution = Execution(block_first=True)
    second_execution = Execution()
    first_execution.resources = second_execution.resources = shared
    first_model = deployment("fast", first_execution, max_sequences=1)
    second_model = deployment("strong", second_execution, max_sequences=1)
    scheduler = ContinuousBatchScheduler([first_model, second_model])
    first = scheduler.submit(first_model, [1], policy(2))
    assert first_execution.entered.wait(1)
    second = scheduler.submit(second_model, [4], policy(2))
    time.sleep(.02)
    assert second.status is RequestStatus.WAITING
    first_execution.release.set()

    assert collect(scheduler, first) == [2, 3]
    assert collect(scheduler, second) == [5, 6]
    scheduler.close()
    assert shared.live == set()


def test_preparation_failure_fails_every_bound_logical_mode():
    shared = Resources(capacity=2)
    broken, sibling = Execution(fail=True, block_first=True), Execution()
    broken.resources = sibling.resources = shared
    broken.failure_scope = sibling.failure_scope = BatchFailureScope.PREPARATION
    broken.preparation_identity = sibling.preparation_identity = 17
    broken_model, sibling_model = deployment("fast", broken), deployment("strong", sibling)
    scheduler = ContinuousBatchScheduler([broken_model, sibling_model])
    first = scheduler.submit(broken_model, [1], policy(1))
    assert broken.entered.wait(1)
    second = scheduler.submit(sibling_model, [2], policy(1))
    broken.release.set()

    for request in (first, second):
        try:
            collect(scheduler, request)
            assert False, "shared preparation failure was not propagated"
        except RuntimeError as error:
            assert str(error) == "forward failed"
    scheduler.close()
    assert sibling.batches == []
    assert shared.live == set()


def test_unchunked_prefill_rejects_work_larger_than_iteration_budget():
    execution = Execution()
    model = deployment("demo", execution, max_batch_tokens=4,
                       prefill_chunk_size=4, chunked_prefill=False)
    scheduler = ContinuousBatchScheduler([model])
    request = scheduler.submit(model, list(range(5)), policy(1))
    try:
        collect(scheduler, request)
        assert False, "oversized unchunked prefill was accepted"
    except ValueError as error:
        assert "unchunked prefill" in str(error)
    scheduler.close()
    assert execution.batches == []


def test_speculative_work_uses_transaction_and_reports_request_local_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("SHIFTER_ROUND_LOG", str(log := tmp_path / "rounds.jsonl"))

    class Session:
        depth = 2
        vocabulary = 64

        def __init__(self):
            self.commits = []
            self.closed = False

        def prefill(self, tokens):
            logits = np.zeros(64, np.float32)
            logits[tokens[-1] + 1] = 10
            return logits

        def prefill_chunk(self, tokens, _start, final):
            return self.prefill(tokens) if final else None

        def accept_initial(self, _token):
            pass

        def propose(self, pending, count, _sampler):
            return SpeculativeProposal(tuple(pending + x + 1 for x in range(count)))

        def verify(self, proposal):
            scores = []
            for token in (*proposal.tokens, proposal.tokens[-1] + 1):
                logits = np.zeros(64, np.float32)
                logits[token] = 10
                scores.append(logits)
            return SpeculativeVerification(proposal, np.asarray(scores))

        def commit(self, _verification, tokens, accepted, continuing):
            self.commits.append((tokens, accepted, continuing))

        def close(self):
            self.closed = True

    class Speculation:
        depth = 2
        def __init__(self): self.session = Session()
        def admit(self, _slot): return self.session

    execution = Execution()
    speculation = Speculation()
    execution.speculation = lambda: speculation
    model = deployment("demo", execution)
    scheduler = ContinuousBatchScheduler([model])
    request = scheduler.submit(model, [1], policy(4))

    assert collect(scheduler, request) == [2, 3, 4, 5]
    scheduler.close()
    assert request.speculative_method == "mtp2"
    assert request.speculative_rounds == 1
    assert request.speculative_proposed == 2
    assert request.speculative_accepted == 2
    assert request.speculative_emitted == 4
    assert speculation.session.closed
    live = scheduler.serving_snapshot()
    assert (live.prefill, live.decode, live.proposed, live.accepted) == (1, 3, 2, 2)
    assert live.prefill_seconds > 0 and not live.prefill_in_flight
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [event[3:] for event in events if event[0] == "commit"] == [[None, 0, 1, []], [2, 2, 3, []]]     # the exact committed tokens
    assert [event[3:] for event in events if event[0] == "step"] == [["prefill", 1, 0, 0, 1, 1], ["verify", 1, 1, 0, 1, 3]]


def test_serial_speculative_binding_queues_additional_requests():
    entered, release = threading.Event(), threading.Event()

    class Session:
        depth = 1
        vocabulary = 64
        def prefill(self, tokens):
            entered.set(); assert release.wait(2)
            logits = np.zeros(64, np.float32); logits[tokens[-1] + 1] = 10
            return logits
        def prefill_chunk(self, tokens, _start, final):
            return self.prefill(tokens) if final else None
        def accept_initial(self, _token): pass
        def close(self): pass

    class Speculation:
        depth = 1
        capacity = 1
        def admit(self, _slot): return Session()

    execution = Execution()
    execution.speculation = lambda: Speculation()
    model = deployment("demo", execution)
    scheduler = ContinuousBatchScheduler([model])
    first = scheduler.submit(model, [1], policy(1))
    assert entered.wait(1)
    second = scheduler.submit(model, [2], policy(1))
    time.sleep(.02)
    assert second.status is RequestStatus.WAITING
    release.set()
    assert collect(scheduler, first) == [2]
    assert collect(scheduler, second) == [3]
    scheduler.close()


def test_speculative_prefill_obeys_scheduler_chunk_budget():
    chunks = []

    class Session:
        depth = 1
        vocabulary = 64
        def prefill_chunk(self, tokens, start, final):
            chunks.append((start, list(tokens), final))
            if not final: return None
            logits = np.zeros(64, np.float32); logits[tokens[-1] + 1] = 10
            return logits
        def accept_initial(self, _token): pass
        def close(self): pass

    class Speculation:
        depth = 1
        def admit(self, _slot): return Session()

    execution = Execution()
    execution.speculation = lambda: Speculation()
    model = deployment("demo", execution, max_batch_tokens=2,
                       prefill_chunk_size=2)
    scheduler = ContinuousBatchScheduler([model])
    request = scheduler.submit(model, [1, 2, 3, 4, 5], policy(1))

    assert collect(scheduler, request) == [6]
    scheduler.close()
    assert chunks == [(0, [1, 2], False), (2, [3, 4], False), (4, [5], True)]


class StatefulResources(Resources):
    def __init__(self, capacity=2, batch_size=8):
        super().__init__(capacity, batch_size)
        self.frontiers = [0] * capacity
        self.restored = []

    def snapshot(self, slot):
        frontier = self.frontiers[slot]
        return (bytes([frontier]), frontier, 0)

    def restore(self, slot, data, frontier, _offset):
        assert data == bytes([frontier])
        assert self.frontiers[slot] == 0
        self.frontiers[slot] = frontier
        self.restored.append((slot, frontier))

    def truncate(self, slot, frontier):
        self.frontiers[slot] = frontier

    def release(self, slots):
        for slot in slots:
            self.frontiers[slot] = 0
        super().release(slots)


def test_state_pool_accepts_native_callable_frontiers():
    class NativeResources(Resources):
        def frontiers(self):
            return [0] * self.capacity

    reservation = SequenceStatePool(NativeResources(capacity=1)).reserve(0, 0, 1)
    assert reservation.slot == 0 and reservation.count == 1


class StatefulExecution(Execution):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.resources = StatefulResources(kwargs.get("capacity", 2))

    def execute_batch(self, batch):
        result = super().execute_batch(batch)
        for slot, position in zip(batch.sequences, batch.positions):
            self.resources.frontiers[int(slot)] = int(position) + 1
        return result


def test_prefill_checkpoint_restores_the_longest_exact_compatible_prefix():
    execution = StatefulExecution(capacity=1)
    model = deployment("demo", execution)
    model = ModelDeployment(**{
        **vars(model),
        "recurrent_checkpoints": {"boundaries": ["prefill_end"]},
    })
    scheduler = ContinuousBatchScheduler([model])
    first = scheduler.submit(model, [1, 2, 3], policy(1))
    assert collect(scheduler, first) == [4]
    before = len(execution.batches)
    second = scheduler.submit(model, [1, 2, 3, 9], policy(1))
    assert collect(scheduler, second) == [10]
    scheduler.close()

    live = scheduler.serving_snapshot()
    assert (live.prefill, live.reused, live.decode) == (4, 3, 0)
    assert live.prefill_seconds > 0 and not live.prefill_in_flight
    assert second.cached_prompt_tokens == 3
    assert execution.resources.restored == [(0, 3)]
    assert sum(len(batch.tokens) for batch in execution.batches[before:]) == 1


def test_token_checkpoint_is_published_only_after_the_token_is_consumed():
    execution = StatefulExecution(capacity=1)
    model = deployment("demo", execution)
    model = ModelDeployment(**{
        **vars(model), "recurrent_checkpoints": {"token_ids": [2]},
    })
    scheduler = ContinuousBatchScheduler([model])
    first = scheduler.submit(model, [1], policy(2))
    assert collect(scheduler, first) == [2, 3]
    second = scheduler.submit(model, [1, 2, 8], policy(1))
    assert collect(scheduler, second) == [9]
    scheduler.close()
    assert second.cached_prompt_tokens == 2


def test_periodic_prefill_checkpoint_reuses_an_intermediate_prefix():
    execution = StatefulExecution(capacity=1)
    model = deployment("demo", execution)
    model = ModelDeployment(**{
        **vars(model),
        "scheduling": {"prefill_chunk_size": 2},
        "recurrent_checkpoints": {"interval_tokens": 2},
    })
    scheduler = ContinuousBatchScheduler([model])
    try:
        assert collect(scheduler, scheduler.submit(model, [1, 2, 3, 4, 5], policy(1))) == [6]
        second = scheduler.submit(model, [1, 2, 3, 4, 9], policy(1))
        assert collect(scheduler, second) == [10]
        assert second.cached_prompt_tokens == 4
    finally:
        scheduler.close()


def test_turn_end_consumes_final_token_before_checkpoint_and_cleanup():
    execution = StatefulExecution(capacity=1)
    model = deployment("demo", execution)
    model = ModelDeployment(**{
        **vars(model), "recurrent_checkpoints": {"boundaries": ["turn_end"]},
    })
    scheduler = ContinuousBatchScheduler([model])
    first = scheduler.submit(model, [1], policy(1))
    assert collect(scheduler, first) == [2]
    second = scheduler.submit(model, [1, 2, 7], policy(1))
    assert collect(scheduler, second) == [8]
    scheduler.close()
    assert second.cached_prompt_tokens == 2
    assert any(not batch.outputs.any() for batch in execution.batches)


def test_a_reader_that_leaves_with_the_last_token_does_not_lose_the_turn():
    """The service stops reading, and cancels, when it sees the end token: the state behind the whole answer is kept all the same."""
    execution = StatefulExecution(capacity=1)
    model = deployment("demo", execution)
    model = ModelDeployment(**{**vars(model), "recurrent_checkpoints": {"boundaries": ["turn_end"]}})
    scheduler = ContinuousBatchScheduler([model])
    first = scheduler.submit(model, [1], policy(1))
    stream = scheduler.generate(first)
    assert next(stream) == 2
    stream.close()                      # as the service does: the request may not be over yet
    second = scheduler.submit(model, [1, 2, 7], policy(1))
    assert collect(scheduler, second) == [8]
    scheduler.close()
    assert second.cached_prompt_tokens == 2


def test_a_whole_answer_gives_its_slot_back_while_others_go_on():
    """Its last step comes before the rounds of the requests that still generate, with or without a drafter."""
    from types import SimpleNamespace
    from shifter.runtime.scheduler import Operation

    execution = StatefulExecution(capacity=2)
    model = deployment("demo", execution)
    scheduler = ContinuousBatchScheduler([model])
    lane = next(iter(scheduler._lanes.values()))
    def running(ident, **more):
        return SimpleNamespace(**{**dict(id=ident, terminal=False, cancelled=False, finalize_turn=False, speculative_session=None, speculative_pending=None,
                                         prompt_position=1, input_tokens=[1], output_tokens=[2], history_length=2, slot=0), **more})
    whole = running("whole", finalize_turn=True)
    for other in (running("rounds", slot=1, speculative_session=object(), speculative_pending=2), running("steps", slot=1)):
        lane.running[:] = [other, whole]
        work = scheduler._plan(lane)
        assert work.plan.operation is Operation.FINALIZE and work.requests == (whole,)
    lane.running.clear()
    scheduler.close()


def test_the_first_token_does_not_wait_for_the_checkpoint_of_the_prompt():
    execution = StatefulExecution(capacity=1)
    model = deployment("demo", execution)
    model = ModelDeployment(**{**vars(model), "recurrent_checkpoints": {"boundaries": ["prefill_end"]}})
    scheduler = ContinuousBatchScheduler([model])
    snapshot, release, seen = execution.resources.snapshot, threading.Event(), []
    def held(slot):
        seen.append(release.wait(10))
        return snapshot(slot)
    execution.resources.snapshot = held
    request = scheduler.submit(model, [1, 2, 3], policy(2))
    stream = scheduler.generate(request)
    assert next(stream) == 4 and not release.is_set()
    release.set()
    assert list(stream) == [5] and seen == [True]
    scheduler.close()


def test_checkpoint_configuration_rejects_a_backend_without_state_snapshots():
    execution = Execution()
    model = deployment("demo", execution)
    model = ModelDeployment(**{
        **vars(model), "recurrent_checkpoints": {"boundaries": ["prefill_end"]},
    })
    try:
        ContinuousBatchScheduler([model])
        assert False, "unsupported state checkpointing was silently ignored"
    except ValueError as error:
        assert "does not support" in str(error)


def test_backend_completion_is_observed_before_sampling_and_lease_release():
    order = []

    class CompletionEvent:
        def wait(self):
            order.append("completed")

    class AsyncExecution(Execution):
        def execute_batch(self, batch):
            result = super().execute_batch(batch)
            return StepResult(result.rows, result.tokens, result.native_seconds,
                              result.scores, CompletionEvent())

    execution = AsyncExecution()
    model = deployment("demo", execution)
    scheduler = ContinuousBatchScheduler([model])
    request = scheduler.submit(model, [1], policy(1))
    assert collect(scheduler, request) == [2]
    assert order == ["completed"]
    assert scheduler.resources.statistics()["active_leases"] == 0
    scheduler.close()


@pytest.mark.parametrize('joint_commit', [False, True])
@pytest.mark.parametrize('cancel_during_verify', [False, True])
def test_speculative_verification_batches_when_recipe_declares_support(joint_commit, cancel_during_verify):
    cancellation = threading.Event()
    committed = []
    class Session:
        depth = 1
        vocabulary = 64
        def prefill_chunk(self, tokens, _start, final):
            if not final: return None
            scores = np.zeros(64, np.float32); scores[tokens[-1] + 1] = 10
            return scores
        def accept_initial(self, _token): pass
        def propose(self, pending, count, _sampler):
            return SpeculativeProposal(tuple([pending + 1] * count))
        def verify(self, proposal):
            scores = []
            for token in (*proposal.tokens, proposal.tokens[-1] + 1):
                row = np.zeros(64, np.float32); row[token] = 10; scores.append(row)
            return SpeculativeVerification(proposal, np.asarray(scores))
        def commit(self, _, tokens, *_args): committed.extend(tokens)
        def close(self): pass

    class Speculation:
        depth = 1
        capacity = 2
        supports_batch_verification = True
        supports_batch_commit = joint_commit
        def __init__(self): self.batch_sizes = []; self.commits = []
        def commit_batch(self, sessions, verifications, decisions):
            self.commits.append(len(sessions))
            for session, verification, decision in zip(sessions, verifications, decisions):
                if decision is not None: session.commit(verification, *decision)
        def admit(self, _slot): return Session()
        def verify_batch(self, sessions, proposals):
            self.batch_sizes.append(len(sessions))
            if cancel_during_verify and len(sessions) == 2:
                cancellation.set()
            return tuple(session.verify(proposal)
                         for session, proposal in zip(sessions, proposals))

    execution = Execution(capacity=2)
    speculation = Speculation()
    execution.speculation = lambda: speculation
    model = deployment("demo", execution, max_sequences=2)
    scheduler = ContinuousBatchScheduler([model])
    with scheduler._condition:
        first = scheduler.submit(model, [1], policy(3), cancellation)
        second = scheduler.submit(model, [5], policy(3))
    assert collect(scheduler, first) == ([2] if cancel_during_verify else [2, 3, 4])
    assert collect(scheduler, second) == [6, 7, 8]
    scheduler.close()
    assert 2 in speculation.batch_sizes
    assert (2 in speculation.commits) == joint_commit
    assert sorted(committed) == ([7, 8] if cancel_during_verify else [3, 4, 7, 8])
    assert sorted(execution.resources.released) == [0, 1]
    if cancel_during_verify:
        assert first.status is RequestStatus.CANCELLED
    live = scheduler.serving_snapshot()
    assert (live.prefill, live.proposed, live.slots) == (2, 2, 2)
    assert (live.decode, live.accepted) == ((2, 1) if cancel_during_verify else (4, 2))


def _overlapping_speculation(events, fail_begin=False):
    from concurrent.futures import Future
    from types import SimpleNamespace

    class Session:
        depth = 1
        vocabulary = 64

        def __init__(self, slot):
            self.slot = slot

        def prefill_chunk(self, tokens, _start, final):
            if not final:
                return None
            scores = np.zeros(64, np.float32)
            scores[tokens[-1] + 1] = 10
            return scores

        def accept_initial(self, _token):
            pass

        def close(self):
            pass

    class Speculation:
        depth = 1
        capacity = 4
        supports_batch_verification = True
        supports_batch_commit = True
        supports_overlapped_rounds = True

        def admit(self, slot):
            return Session(slot)

        def begin_round(self, sessions, pending, counts, samplers):
            events.append(("begin", tuple(s.slot for s in sessions)))
            if fail_begin:
                raise RuntimeError("draft failed")
            proposals = tuple(SpeculativeProposal(tuple([token + 1] * count)) for token, count in zip(pending, counts))
            future = Future()
            future.set_result(None)
            return SimpleNamespace(sessions=sessions, proposals=proposals, future=future)

        def finish_round(self, handle):
            events.append(("finish", tuple(s.slot for s in handle.sessions)))
            handle.future.result()
            verifications = []
            for proposal in handle.proposals:
                scores = []
                for token in (*proposal.tokens, proposal.tokens[-1] + 1):
                    row = np.zeros(64, np.float32)
                    row[token] = 10
                    scores.append(row)
                verifications.append(SpeculativeVerification(proposal, np.asarray(scores)))
            return handle.proposals, tuple(verifications)

        def commit_round(self, sessions, verifications, decisions):
            events.append(("commit", tuple(s.slot for s in sessions)))

        def abandon_rounds(self):
            events.append(("abandon",))

        def flush_rounds(self):
            events.append(("flush",))

    return Speculation()


def test_overlapped_speculative_rounds_keep_two_groups_in_flight_and_match_serial_tokens():
    events = []
    execution = Execution(capacity=2)
    execution.speculation = lambda: _overlapping_speculation(events)
    model = deployment("demo", execution, max_sequences=2)
    scheduler = ContinuousBatchScheduler([model])
    with scheduler._condition:
        first = scheduler.submit(model, [1], policy(7))
        second = scheduler.submit(model, [5], policy(7))
    assert collect(scheduler, first) == [2, 3, 4, 5, 6, 7, 8]
    assert collect(scheduler, second) == [6, 7, 8, 9, 10, 11, 12]
    scheduler.close()
    kinds = [event[0] for event in events]
    # both groups are begun before the first is finished; a finished group is committed, then begun again before the
    # other group finishes; the queue is flushed once the rounds end
    assert kinds[:5] == ["begin", "begin", "finish", "commit", "begin"]
    assert events[0][1] != events[1][1] and events[4][1] == events[2][1]
    assert kinds.count("flush") >= 1 and kinds[-1] == "flush"
    assert execution.resources.released and sorted(execution.resources.released) == [0, 1]


def test_overlapped_round_failure_fails_the_requests_and_still_flushes():
    events = []
    execution = Execution(capacity=2)
    execution.speculation = lambda: _overlapping_speculation(events, fail_begin=True)
    model = deployment("demo", execution, max_sequences=2)
    scheduler = ContinuousBatchScheduler([model])
    with scheduler._condition:
        first = scheduler.submit(model, [1], policy(5))
        second = scheduler.submit(model, [5], policy(5))
    for request in (first, second):
        with pytest.raises(RuntimeError, match="draft failed"):
            collect(scheduler, request)
    scheduler.close()
    assert events[-2:] == [("abandon",), ("flush",)]      # work that waits for a round that will not commit is released first


def test_completed_argmax_avoids_resampling_only_for_neutral_greedy_policy(monkeypatch):
    from shifter.processing import GenerationSampler
    from dataclasses import replace
    omitted = []
    class GreedyExecution(Execution):
        def execute_batch(self,batch):
            result=super().execute_batch(batch)
            greedy = result.scores.argmax(-1)
            if batch.request_argmax and not batch.return_scores:
                omitted.append(int(batch.positions[0]))
                return replace(result, scores=None, greedy_tokens=greedy)
            return replace(result, greedy_tokens=greedy)
    samples=[]
    original=GenerationSampler.sample
    def sample(self,scores,history):
        samples.append(self.policy)
        return original(self,scores,history)
    monkeypatch.setattr(GenerationSampler,'sample',sample)
    for settings,should_sample in [
        ({'temperature':0},False),
        ({'temperature':0,'repeat_penalty':2},True),
        ({'temperature':0,'presence_penalty':1},True),
        ({'temperature':0,'frequency_penalty':1},True),
        ({'temperature':.7,'seed':17},True),
        ({'temperature':0,'repeat_penalty':2,'repeat_last_n':0},False),
    ]:
        execution=GreedyExecution(capacity=1);model=deployment('demo',execution)
        scheduler=ContinuousBatchScheduler([model]);samples.clear();omitted.clear()
        try:
            request=scheduler.submit(model,[4],resolve_generation({'max_tokens':2,**settings},{},set(),100))
            assert len(collect(scheduler,request))==2
            assert bool(samples)==should_sample
            assert omitted == ([] if should_sample else [0, 1])
        finally:scheduler.close()


@pytest.mark.parametrize("offered", [False, True])
def test_a_step_of_several_requests_takes_the_backends_tokens_or_draws_them_together(offered):
    """Greedy requests take the backend's best tokens where it offers them; any other step draws all its rows in one call, if the
    backend has one. Each request gets the tokens it gets alone."""
    from dataclasses import replace
    from shifter.processing import GenerationSampler

    class Rows(Execution):
        batch_argmax = offered

        def __init__(self, joint):
            super().__init__(capacity=2, block_first=True)
            self.joint, self.drawn, self.asked = joint, [], []

        def create_sampler(self, policy):
            execution = self

            class Sampler(GenerationSampler):
                @staticmethod
                def batch_sample(samplers, scores, histories):
                    if not execution.joint:
                        return None
                    execution.drawn.append(len(samplers))
                    return [s.sample(row, history) for s, row, history in zip(samplers, scores, histories)]
            return Sampler(policy)

        def execute_batch(self, batch):
            result = super().execute_batch(batch)
            if len(set(batch.sequences.tolist())) == 2:
                self.asked.append(batch.request_argmax and not batch.return_scores)
            if batch.request_argmax and not batch.return_scores:
                return replace(result, scores=None, greedy_tokens=result.scores.argmax(-1))
            return result

    def run(settings, joint=True):
        execution = Rows(joint)
        model = deployment("demo", execution)
        scheduler = ContinuousBatchScheduler([model])
        requests = [scheduler.submit(model, [1], resolve_generation({"max_tokens": 6, **settings[0]}, {}, set(), 100))]
        assert execution.entered.wait(1)
        requests.append(scheduler.submit(model, [20], resolve_generation({"max_tokens": 6, **settings[1]}, {}, set(), 100)))
        execution.release.set()
        try:
            assert [collect(scheduler, request) for request in requests] == [[2, 3, 4, 5, 6, 7], [21, 22, 23, 24, 25, 26]]
        finally:
            scheduler.close()
        assert execution.asked
        return execution

    greedy, sampled = {"temperature": 0}, {"temperature": 0.1, "top_k": 1, "seed": 3}
    both = run([greedy, greedy])
    assert all(both.asked) == any(both.asked) == offered
    assert bool(both.drawn) == (not offered)
    mixed = run([greedy, sampled])
    assert not any(mixed.asked) and set(mixed.drawn) == {2}
    assert not run([greedy, sampled], joint=False).drawn


def test_speculative_argmax_reuse_preserves_penalty_fallback(monkeypatch):
    from shifter.processing import GenerationSampler
    calls=[];original=GenerationSampler.verify
    def verify(self,*args,**kwargs):
        calls.append(True);return original(self,*args,**kwargs)
    monkeypatch.setattr(GenerationSampler,'verify',verify)
    for settings,reuse in [({'temperature':0},True),({'temperature':0,'presence_penalty':1},False)]:
        class Session:
            depth=1;vocabulary=64
            def prefill_chunk(self,tokens,start,final):
                row=np.zeros(64,np.float32);row[tokens[-1]+1]=10;return row
            def accept_initial(self,token):pass
            def propose(self,pending,count,sampler):
                return SpeculativeProposal(tuple(range(pending+1,pending+count+1)),state=pending)
            def verify(self,proposal):
                ids=np.arange(proposal.state+1,proposal.state+len(proposal.tokens)+2)
                scores=np.zeros((len(ids),64),np.float32);scores[np.arange(len(ids)),ids]=10
                return SpeculativeVerification(proposal,scores,greedy_tokens=ids if reuse else np.zeros_like(ids))
            def commit(self,*args):pass
            def close(self):pass
        class Speculation:
            depth=1;capacity=1
            def admit(self,slot):return Session()
        execution=Execution(capacity=1);execution.speculation=lambda:Speculation()
        model=deployment('demo',execution);scheduler=ContinuousBatchScheduler([model]);calls.clear()
        try:
            request=scheduler.submit(model,[1],resolve_generation({'max_tokens':5,**settings},{},set(),100))
            assert collect(scheduler,request)==[2,3,4,5,6]
            assert bool(calls)==(not reuse)
        finally:scheduler.close()


def test_greedy_commit_respects_each_rejection_stop_budget_and_cancellation():
    from types import SimpleNamespace
    from shifter.runtime.requests import Request
    # Explicit complete target decisions; the oracle only truncates these
    # known sequences to the declared stop and output budget.
    windows=[([21,12,13,14],[21],0),([11,22,13,14],[11,22],1),
             ([11,12,23,14],[11,12,23],2),([11,12,13,14],[11,12,13,14],3)]
    for ids,decision,accepted in windows:
        for budget in range(1,5):
            for stop_at in (None,*range(len(decision))):
                for eos in (False,True):
                    terminal_token=decision[stop_at] if stop_at is not None else -1
                    execution=object()
                    model=SimpleNamespace(execution=execution,processor=SimpleNamespace(is_eos=lambda token: eos and token==terminal_token))
                    policy=resolve_generation({'max_tokens':budget,'temperature':0,'ignore_eos':not eos,
                        'stop_token_ids':[] if eos or stop_at is None else [terminal_token]}, {},set(),100)
                    request=Request(model,(1,),policy)
                    calls=[];request.speculative_session=SimpleNamespace(commit=lambda *args:calls.append(args))
                    scheduler=ContinuousBatchScheduler.__new__(ContinuousBatchScheduler)
                    scheduler._lanes={id(execution):SimpleNamespace(checkpoint_token_ids=(), checkpoint_boundaries=(), checkpoint_interval=0)}
                    proposal=SpeculativeProposal((11,12,13))
                    verification=SpeculativeVerification(proposal,None,greedy_tokens=np.asarray(ids,np.int32))
                    scheduler._commit_speculative(request,proposal,verification)
                    size=min(budget,len(decision),len(decision) if stop_at is None else stop_at+1)
                    expected=decision[:size]
                    continuing=size<budget and (stop_at is None or size<stop_at+1)
                    assert request.output_tokens==expected
                    assert calls==[(verification,expected,min(accepted,size),continuing)]
                    assert request.speculative_accepted==min(accepted,size)
                    assert request.history_length==len(request.history)
    request=Request(model,(1,),policy,cancellation=threading.Event())
    request.cancellation.set();request.speculative_session=SimpleNamespace(commit=lambda *args: (_ for _ in ()).throw(AssertionError('cancelled commit')))
    scheduler._commit_speculative(request,proposal,verification)
    assert request.status is RequestStatus.CANCELLED and not request.output_tokens


@pytest.mark.parametrize("speculative", [False, True], ids=["ordinary", "mtp"])
@pytest.mark.parametrize("chunk,batch,idle,mixed", [
    ("auto", 4096, 4096, 512),
    ("auto", 256, 256, 256),
    ("auto", 8192, 4096, 512),
    (1024, 4096, 1024, 1024),
    (4096, 1024, 1024, 1024),
])
def test_prefill_uses_turn_budget(speculative, chunk, batch, idle, mixed):
    from types import SimpleNamespace
    from shifter.runtime.planning import Operation
    from shifter.runtime.requests import Request

    execution = Execution()
    execution.resources.batch_size = 4096
    model = deployment("demo", execution, prefill_chunk_size=chunk, max_batch_tokens=batch)
    scheduler = ContinuousBatchScheduler([model])
    lane = scheduler._lanes[id(execution)]
    prompt = Request(model, (1,) * 7680, policy())
    stream = Request(model, (2,), policy())
    prompt.slot, stream.slot = 0, 1
    stream.prompt_position = 1
    if speculative:
        prompt.speculative_session = stream.speculative_session = SimpleNamespace(depth=1)
        stream.speculative_pending = 3
    try:
        with scheduler._condition:
            try:
                lane.running = [prompt]
                work = scheduler._plan(lane)
                assert work.plan.operation is Operation.PREFILL
                assert work.plan.token_count == idle
                lane.running.append(stream)
                lane.iteration, prompt.turn = 3, -1         # the prompt's turn
                work = scheduler._plan(lane)
                assert work.plan.operation is Operation.PREFILL
                assert work.plan.token_count == mixed
            finally:
                lane.running.clear()
    finally:
        scheduler.close()


def test_auto_mixed_prefill_budget_is_shared_across_prompts_and_lanes():
    from shifter.runtime.requests import Request

    prefill_execution, decode_execution = Execution(), Execution()
    prefill_execution.resources.batch_size = 4096
    prefill_model = deployment("prefill", prefill_execution, prefill_chunk_size="auto",
                               max_batch_tokens="auto")
    decode_model = deployment("decode", decode_execution)
    scheduler = ContinuousBatchScheduler([prefill_model, decode_model])
    lane = scheduler._lanes[id(prefill_execution)]
    decode_lane = scheduler._lanes[id(decode_execution)]
    first = Request(prefill_model, (1,) * 256, policy())
    second = Request(prefill_model, (2,) * 7680, policy())
    stream = Request(decode_model, (3,), policy())
    first.slot, second.slot, stream.slot = 0, 1, 0
    stream.prompt_position = 1
    try:
        with scheduler._condition:
            try:
                lane.running = [first, second]
                decode_lane.running = [stream]
                work = scheduler._plan(lane)
                assert [item.token_count for item in work.plan.items] == [256, 256]
                decode_lane.running.clear()
                work = scheduler._plan(lane)
                assert work.plan.token_count == 4096
            finally:
                lane.running.clear()
                decode_lane.running.clear()
    finally:
        scheduler.close()


def test_a_prompt_chunk_ends_where_it_would_without_other_prompts():
    from shifter.runtime.requests import Request

    execution = Execution()
    execution.resources.batch_size = 64
    model = deployment("prefill", execution, prefill_chunk_size=8, max_batch_tokens=12)
    scheduler = ContinuousBatchScheduler([model])
    lane = scheduler._lanes[id(execution)]
    first, second = (Request(model, (token,) * 20, policy()) for token in (1, 2))
    first.slot, second.slot = 0, 1
    try:
        with scheduler._condition:
            try:
                lane.running = [first, second]
                assert [item.token_count for item in scheduler._plan(lane).plan.items] == [8]     # not 8 and a rest of 4
                second.prompt_position = 16
                assert sorted(item.token_count for item in scheduler._plan(lane).plan.items) == [4, 8]    # its own end fits
            finally:
                lane.running.clear()
    finally:
        scheduler.close()


def test_ready_speculative_batches_do_not_starve_prefill_rows():
    from types import SimpleNamespace
    from shifter.runtime.planning import Operation
    scheduler = object.__new__(ContinuousBatchScheduler)
    requests = []
    for index in range(6):
        pending_prefill = index in (1, 3)
        requests.append(SimpleNamespace(
            id=str(index), slot=index, terminal=False, cancelled=False, finalize_turn=False,
            speculative_session=SimpleNamespace(depth=1),
            speculative_pending=None if pending_prefill else 2,
            input_tokens=[1], prompt_position=0 if pending_prefill else 1, checkpoint_branch=0,
            policy=SimpleNamespace(max_tokens=100), output_tokens=[2], history_length=2, media=None, turn=0, deployment=SimpleNamespace(context_size=128),
        ))
    lane = SimpleNamespace(running=requests, turn=0, iteration=0, drafted_last=False, execution=object(),
                           speculation=SimpleNamespace(supports_batch_verification=True),
                           max_batch_tokens=8, max_sequences=6, prefill_chunk_size=4,
                           chunked_prefill=True, checkpoint_interval=0)
    prefilled = set()
    for _ in range(6):
        work = scheduler._plan(lane)
        if work.plan.operation is Operation.PREFILL:
            prefilled.add(work.requests[0].id)
    assert prefilled == {'1', '3'}


def test_a_new_method_inherits_batching_rollback_completion_and_slot_reuse():
    """A method with a window of five and its own acceptance lengths (Review 007 R03): the scheduler knows neither. Requests finish inside a
    window while their neighbours go on, near-finished ones stay in the shared round, and later requests take over the slots."""
    kept, rounds, open_slots = {}, [], set()

    class Session:
        depth, vocabulary = 5, 64

        def __init__(self, slot):
            assert slot not in open_slots
            open_slots.add(slot)
            self.slot, self.rounds = slot, 0
            kept[slot] = []

        def prefill_chunk(self, tokens, _start, final):
            scores = np.zeros(64, np.float32)
            scores[tokens[-1] + 1] = 10
            return scores if final else None

        def accept_initial(self, _token):
            pass

        def propose(self, pending, count, _sampler):
            self.pending, self.rounds = pending, self.rounds + 1
            right = (self.slot + self.rounds) % (count + 1)          # so many drafts are right, then one is wrong
            return SpeculativeProposal(tuple(pending + 1 + i if i < right else 60 for i in range(count)))

        def verify(self, proposal):
            scores = np.zeros((len(proposal.tokens) + 1, 64), np.float32)
            for row, token in enumerate((self.pending, *proposal.tokens)):
                scores[row, min(token + 1, 63)] = 10
            return SpeculativeVerification(proposal, scores)

        def commit(self, _verification, tokens, *_rest):
            kept[self.slot].extend(tokens)

        def close(self):
            open_slots.discard(self.slot)

    class Speculation:
        depth, capacity = 5, 3
        supports_batch_verification = supports_batch_commit = True

        def admit(self, slot):
            return Session(slot)

        def verify_batch(self, sessions, proposals):
            assert len({len(proposal.tokens) for proposal in proposals}) == 1
            rounds.append(len(sessions))
            return tuple(session.verify(proposal) for session, proposal in zip(sessions, proposals))

        def commit_batch(self, sessions, verifications, decisions):
            for session, verification, decision in zip(sessions, verifications, decisions):
                if decision is not None:
                    session.commit(verification, *decision)

    execution = Execution(capacity=3)
    execution.resources.batch_size = 32         # room for three windows of six
    speculation = Speculation()
    execution.speculation = lambda: speculation
    model = deployment("demo", execution, max_sequences=3, max_batch_tokens=32)
    scheduler = ContinuousBatchScheduler([model])
    lengths = (3, 11, 17, 6, 2, 9)
    with scheduler._condition:
        requests = [scheduler.submit(model, [first], policy(length)) for first, length in enumerate(lengths, 1)]
    for first, (request, length) in enumerate(zip(requests, lengths), 1):
        assert collect(scheduler, request) == list(range(first + 1, first + 1 + length))       # exactly as many as asked, none wrong
    scheduler.close()
    assert max(rounds) == 3 and not open_slots
    assert len(execution.resources.released) == len(lengths) and set(execution.resources.released) == {0, 1, 2}


@pytest.mark.parametrize("cancel_on_batch", [1, 2], ids=["prefill", "decode"])
def test_cancelled_inflight_request_releases_slot_only_after_completion(cancel_on_batch):
    entered = threading.Event()
    finish = threading.Event()

    class Completion:
        def wait(self):
            entered.set()
            assert finish.wait(3)

    class AsyncExecution(Execution):
        def execute_batch(self, batch):
            result = super().execute_batch(batch)
            if len(self.batches) == cancel_on_batch:
                return StepResult(result.rows, result.tokens, result.native_seconds,
                                  result.scores, Completion())
            return result

    execution = AsyncExecution(capacity=1)
    model = deployment("demo", execution)
    scheduler = ContinuousBatchScheduler([model])
    try:
        first = scheduler.submit(model, [1], policy(3))
        assert entered.wait(2)
        scheduler.cancel(first)
        replacement = scheduler.submit(model, [9], policy(1))
        assert replacement.started_at is None
        assert execution.resources.live == {0}
        assert execution.resources.released == []
        finish.set()
        assert collect(scheduler, first) == ([] if cancel_on_batch == 1 else [2])
        assert collect(scheduler, replacement) == [10]
        assert first.status == RequestStatus.CANCELLED
        assert execution.batches[-1].positions.tolist() == [0]
    finally:
        finish.set()
        scheduler.close()
    assert execution.resources.released == [0, 0]


def test_unchunked_prefills_that_fit_individually_get_separate_iterations():
    execution = Execution(capacity=2)
    model = deployment("demo", execution, max_batch_tokens=8, chunked_prefill=False)
    scheduler = ContinuousBatchScheduler([model])
    try:
        with scheduler._condition:
            first = scheduler.submit(model, [1] * 5, policy(1))
            second = scheduler.submit(model, [7] * 5, policy(1))
        assert collect(scheduler, first) == [2]
        assert collect(scheduler, second) == [8]
        assert [len(batch.tokens) for batch in execution.batches] == [5, 5]
    finally:
        scheduler.close()


def test_page_pressure_parks_and_resumes_a_request_with_its_pending_token():
    class ParkingResources(Resources):
        def __init__(self):
            super().__init__(capacity=2)
            self.positions = [0, 0]
            self.restored = []

        def frontiers(self):
            return self.positions

        def reserve_request(self, _tokens):
            return self.reserve(1) if not self.live else []

        def can_park_for(self, slot, _tokens):
            return slot in self.live

        def snapshot(self, slot):
            frontier = self.positions[slot]
            return bytes([frontier]), frontier, 0

        def restore(self, slot, data, frontier, _offset):
            assert data == bytes([frontier])
            self.positions[slot] = frontier
            self.restored.append((slot, frontier))

        def release(self, slots):
            for slot in slots:
                self.positions[slot] = 0
            super().release(slots)

    class ParkingExecution(Execution):
        def __init__(self):
            super().__init__(block_first=True)
            self.resources = ParkingResources()

        def execute_batch(self, batch):
            result = super().execute_batch(batch)
            for slot, position in zip(batch.sequences, batch.positions):
                self.resources.positions[int(slot)] = int(position) + 1
            return result

    execution = ParkingExecution()
    model = deployment("demo", execution)
    scheduler = ContinuousBatchScheduler([model])
    try:
        first = scheduler.submit(model, [1, 2], policy(3))
        assert execution.entered.wait(1)
        second = scheduler.submit(model, [8], policy(1))
        execution.release.set()
        assert collect(scheduler, second) == [9]
        assert collect(scheduler, first) == [3, 4, 5]
        assert first.preemptions == 1
        assert execution.resources.restored == [(0, 2)]
    finally:
        execution.release.set()
        scheduler.close()


def test_prefix_radix_preserves_branching_checkpoints_under_byte_eviction():
    from shifter.runtime.state import CheckpointRef, PrefixIndex

    index = PrefixIndex(4)
    first = CheckpointRef("first", 3, 1)
    second = CheckpointRef("second", 3, 1)
    common = CheckpointRef("common", 2, 1)
    index.publish("model", [1, 2, 3], first, 2)
    index.publish("model", [1, 2, 4], second, 2)
    assert index.lookup("model", [1, 2, 3, 5]) is first
    index.publish("model", [1, 2], common, 2)
    assert index.lookup("model", [1, 2, 4, 5]) is common
    assert index.lookup("model", [1, 2, 3]) is common
    assert index.lookup("model", [1, 2, 3, 5]) is first
    assert index.lookup("other", [1, 2, 3, 5]) is None
    assert index.statistics()["retained_bytes"] == 2


def test_divergent_prefill_saves_the_branch_point_for_later_requests():
    execution = StatefulExecution(capacity=1)
    execution.resources.checkpoint_byte_budget = 256
    model = ModelDeployment(**{
        **vars(deployment("demo", execution)),
        "scheduling": {"prefill_chunk_size": 4},
        "recurrent_checkpoints": {"interval_tokens": 8, "boundaries": ["prefill_end"]},
    })
    scheduler = ContinuousBatchScheduler([model])
    try:
        for prompt, expected_cache in [([1, 2, 3, 4, 5], 0), ([1, 2, 3, 8, 9], 0), ([1, 2, 3, 7], 3)]:
            request = scheduler.submit(model, prompt, policy(1))
            assert collect(scheduler, request) == [prompt[-1] + 1]
            assert request.cached_prompt_tokens == expected_cache
    finally:
        scheduler.close()


def test_weighted_prefix_history_keeps_multiple_points_for_one_serving_slot():
    from shifter.runtime.state import CheckpointRef, PrefixIndex

    index = PrefixIndex(1)
    for position in range(1, 9):
        item = CheckpointRef(position, position, 1)
        index.publish("model", list(range(position)), item, 4, periodic=True)
    assert index.statistics()["entries"] == 4
    assert index.lookup("model", list(range(9))).position == 8
    assert index.lookup("model", [0, 1, 2, 99]).position <= 3


@pytest.mark.parametrize("error", [TypeError("takes 2 arguments"), ValueError("bad shape"), KeyError("layer"),
                                   PermissionError("denied"), OverflowError("too large"), NotImplementedError("no kernel")])
@pytest.mark.parametrize("speculative", [False, True])
def test_a_failure_of_the_engine_is_not_reported_as_a_fault_of_the_request(error, speculative, caplog):
    from shifter.server.http import _execution_error

    class Broken(Execution):
        def execute_batch(self, batch):
            raise error

    execution = Broken(capacity=2)
    if speculative:
        execution = Execution(capacity=2)
        speculation = _overlapping_speculation([])
        def begin(*args, **kwargs):
            raise error
        speculation.begin_round = begin
        execution.speculation = lambda: speculation
    model = deployment("demo", execution, max_sequences=2)
    scheduler = ContinuousBatchScheduler([model])
    with scheduler._condition:
        requests = [scheduler.submit(model, [token], policy(5)) for token in (1, 5)]
    for request in requests:
        with pytest.raises(RuntimeError) as failure:
            collect(scheduler, request)
        assert failure.value.__cause__ is error
        caplog.clear()
        assert _execution_error(failure.value).status == 500
        assert caplog.records[0].exc_info[1].__cause__ is error     # the client gets no reason, the log does
    scheduler.close()
