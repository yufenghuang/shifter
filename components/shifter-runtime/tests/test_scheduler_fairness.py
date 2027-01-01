"""Every request that can run gets a turn within the bound that `_plan` declares, whatever arrives meanwhile and whatever was refused."""
import numpy as np
import pytest

from shifter.processing import resolve_generation
from shifter.recipes.contracts import (BatchFailureScope, FailureReport, OperationRefused, SpeculativeProposal, SpeculativeVerification,
                                       StepResult)
from shifter.runtime import ContinuousBatchScheduler, ModelDeployment
from shifter.runtime.planning import Operation


class Processor:
    @staticmethod
    def is_eos(_token):
        return False


class Engine:
    """Counts up from the prompt's last token. A state is its token history, so a token that is lost or repeated shows in the text."""

    failure_scope = BatchFailureScope.REQUEST
    batch_size, depth, vocabulary, method = 16, 3, 1024, "test"
    supports_batch_verification = True

    def __init__(self, capacity=2, refuse=lambda slot, history: False):
        self.capacity, self.refuse, self.resources = capacity, refuse, self
        self.live, self.histories, self.begun, self.refused = set(), {}, 0, 0

    # state
    def reserve(self, count):
        free = [slot for slot in range(self.capacity) if slot not in self.live][:count]
        self.live.update(free)
        self.histories.update({slot: [] for slot in free})
        return free

    def release(self, slots):
        self.live.difference_update(slots)

    def frontiers(self):
        return [len(self.histories.get(slot, ())) for slot in range(self.capacity)]

    def scores(self, token):
        row = np.zeros(self.vocabulary, np.float32)
        row[(token + 1) % self.vocabulary] = 10
        return row

    def work_mark(self):
        return self.begun

    def failure_report(self, error, before=None):
        same = isinstance(error, OperationRefused)
        return FailureReport(BatchFailureScope.UNCHANGED if same else BatchFailureScope.PREPARATION, str(error), not same, not same, same)

    # work
    def speculation(self):
        return self

    def admit(self, slot):
        return Session(self, slot)

    def execute_batch(self, batch):
        self.begun += 1
        rows = []
        for token, slot, position, wanted in zip(batch.tokens, batch.sequences, batch.positions, batch.outputs):
            assert position == len(self.histories[int(slot)])
            self.histories[int(slot)].append(int(token))
            if wanted:
                rows.append(self.scores(int(token)))
        return StepResult(np.flatnonzero(batch.outputs), None, .001, np.asarray(rows) if rows else None)

    def propose_verify_batch(self, sessions, pending, counts, samplers):
        if any(self.refuse(session.slot, self.histories[session.slot]) for session in sessions):
            self.refused += 1
            raise OperationRefused("no room to draft")
        return zip(*[session.propose_verify(token, count, None) for session, token, count in zip(sessions, pending, counts)])

    def verify_batch(self, *_):
        raise AssertionError


class Session:
    def __init__(self, engine, slot):
        self.engine, self.slot, self.depth, self.vocabulary = engine, slot, engine.depth, engine.vocabulary

    def prefill_chunk(self, tokens, start, final):
        history = self.engine.histories[self.slot]
        assert tokens and start == len(history)
        history += tokens
        self.engine.begun += 1
        return self.engine.scores(tokens[-1]) if final else None

    def accept_initial(self, token):
        self.pending = token

    def propose_verify(self, pending, count, sampler):
        assert pending == self.pending
        if self.engine.refuse(self.slot, self.engine.histories[self.slot]):
            self.engine.refused += 1
            raise OperationRefused("no room to draft")
        self.engine.begun += 1
        proposal = SpeculativeProposal(tuple(pending + 1 + index for index in range(max(1, count))))
        return proposal, SpeculativeVerification(proposal, np.asarray([self.engine.scores(token) for token in (pending, *proposal.tokens)]))

    def commit(self, verification, tokens, accepted, continuing):
        self.engine.histories[self.slot] += [self.pending, *tokens[:-1]]
        self.pending = tokens[-1]

    def close(self):
        pass


class Traffic:
    """Steps a scheduler by hand, so that arrivals fall between any two steps."""

    def __init__(self, engine, **scheduling):
        self.engine = engine
        self.model = ModelDeployment("m", "m", "mode", engine, 900, processor=Processor(),
                                     scheduling={"max_sequences": engine.capacity, "max_batch_tokens": 16, **scheduling})
        self.scheduler = ContinuousBatchScheduler([self.model])
        self.lane = self.scheduler._lanes[id(engine)]
        self.turns = 0
        self.steps = []             # (operation, the requests of the step)
        self.scheduler.close()      # its thread; everything else goes on by hand
        self.scheduler._closing = False

    def submit(self, prompt, count):
        settings = resolve_generation({"max_tokens": count, "temperature": 0}, {}, set(), 900)
        return self.scheduler.submit(self.model, prompt, settings)

    def step(self):
        scheduler, lane = self.scheduler, self.lane
        self.turns += 1
        assert self.turns < 2000, "somebody waits for ever"
        with scheduler._condition:
            scheduler._reap_cancellations()
            scheduler._admit(lane)
            work = scheduler._plan(lane)
        if work is None:
            return None
        mark = self.engine.work_mark()
        try:
            scheduler._execute(work)
        except Exception as error:
            if len(work.requests) == 1 or not scheduler._execute_apart(work, error, mark):
                scheduler._fail_batch(work, error, mark)
        scheduler._release_terminal(lane)
        self.steps.append((work.plan.operation, work.requests))
        return work


def right(request):
    first = request.input_tokens[-1] + 1
    return request.output_tokens == [token % Engine.vocabulary for token in range(first, first + len(request.output_tokens))]


def skipped(steps, request):
    """The longest run of steps without this request, among those from its first to its last."""
    at = [index for index, (_, members) in enumerate(steps) if request in members]
    return max((later - earlier - 1 for earlier, later in zip(at, at[1:])), default=0)


@pytest.mark.parametrize("capacity", [2, 3, 8])
def test_a_request_that_lost_its_drafter_goes_on_while_drafted_ones_keep_coming(capacity):
    engine = Engine(capacity, refuse=lambda slot, history: slot == 0 and len(history) >= 8)
    traffic = Traffic(engine)
    fallen = traffic.submit([1, 2, 3], 60)
    others, alone = [traffic.submit([100 + index], 9) for index in range(capacity - 1)], 0
    for index in range(400):
        traffic.step()
        alone = alone or bool(fallen.declined) and len(traffic.steps)
        if fallen.terminal:
            break
        for _ in range(sum(request.terminal for request in others) - len(others) + capacity):
            others.append(traffic.submit([200 + index], 9))          # a slot never stays free and the queue never empties
    assert fallen.terminal and len(fallen.output_tokens) == 60 and right(fallen)
    assert fallen.speculative_session is None and fallen.declined == {"drafting", "lookup"}
    assert engine.refused == (2 if traffic.scheduler.recoveries["batch run apart"] else 1)
    assert alone and skipped(traffic.steps[alone - 1:], fallen) <= 1    # it takes turns with the drafted ones, however many
    done = [request for request in others if request.terminal]
    assert len(done) > 10 and all(len(request.output_tokens) == 9 and right(request) for request in done)
    drafted = [operation for operation, members in traffic.steps if members[0] is not fallen]
    assert drafted.count(Operation.VERIFY) > 10


@pytest.mark.parametrize("drafting", [False, True])
def test_long_prompts_short_requests_and_steady_arrivals_all_move(drafting):
    engine = Engine(4, refuse=lambda slot, history: slot == 1 and len(history) > 3)
    if not drafting:
        engine.speculation = lambda: None
    traffic = Traffic(engine, prefill_chunk_size=8)
    long = traffic.submit([7] * 400, 4)
    stream = traffic.submit([20], 80)
    short = [traffic.submit([300 + index], 5) for index in range(4)]
    for index in range(1500):
        traffic.step()
        if long.terminal and stream.terminal:
            break
        while sum(not request.terminal for request in short) < 4:
            short.append(traffic.submit([300 + index % 500], 5))
    assert long.terminal and stream.terminal and right(long) and right(stream)
    finished = [request for request in short if request.terminal]
    assert len(finished) > 10 and all(map(right, finished))
    assert all(skipped(traffic.steps, request) <= 8 * engine.capacity for request in (long, stream, *finished))


def test_windows_of_different_width_and_short_tails_take_turns():
    engine = Engine(4)
    traffic = Traffic(engine)
    near = ModelDeployment("m", "m", "mode", engine, 12, processor=Processor())      # its context ends soon: narrower windows
    requests = [traffic.submit([index * 100 + 1], 40) for index in range(3)]
    tail = traffic.submit([500], 11)
    tail.deployment = near
    while any(not request.terminal for request in (*requests, tail)):
        assert len(traffic.steps) < 200
        traffic.step()
    assert all(map(right, (*requests, tail))) and len(tail.output_tokens) == 11
    assert all(skipped(traffic.steps, request) <= 2 * engine.capacity for request in (*requests, tail))


def test_a_parked_request_does_not_get_back_what_was_refused():
    engine = Engine(2, refuse=lambda slot, history: slot == 0 and len(history) >= 4)

    class Kept:
        def __init__(self, tokens): self.position, self.tokens, self.size_bytes, self.storage = len(tokens), tokens, 1, {}
        def close(self): pass
    traffic = Traffic(engine)
    request = traffic.submit([1, 2, 3], 20)
    while not request.declined:
        traffic.step()
    lane, scheduler = traffic.lane, traffic.scheduler
    kept = Kept(list(engine.histories[0]))
    scheduler._save = lambda *_: kept
    engine.can_park_for = lambda slot, tokens: True
    lane.state_pool.restore = lambda slot, checkpoint, history: engine.histories.update({slot: list(checkpoint.tokens)})
    assert scheduler._park_for_admission(lane, traffic.submit([50], 3), 8) and request.parked is kept
    while not request.terminal:
        assert len(traffic.steps) < 100
        traffic.step()
    assert len(request.output_tokens) == 20 and right(request) and engine.refused == 1


def test_a_request_that_nobody_can_make_room_for_is_refused_and_the_next_is_served():
    engine = Engine(2)
    engine.reserve_request = lambda tokens: [] if tokens > 100 else engine.reserve(1)
    traffic = Traffic(engine)
    before, large, after = traffic.submit([1], 6), traffic.submit([1] * 90, 20), traffic.submit([5], 6)
    for _ in range(40):
        traffic.step()
    assert before.output_tokens and right(before) and right(after) and len(after.output_tokens) == 6
    assert large.terminal and not large.output_tokens and traffic.scheduler.idle()
    with pytest.raises(RuntimeError, match="no memory for a sequence"):
        list(traffic.scheduler.generate(large))


def test_a_request_cancelled_among_drafted_ones_frees_its_slot_once():
    engine = Engine(2)
    released, release = [], engine.release
    engine.release = lambda slots: (released.extend(slots), release(slots))
    traffic = Traffic(engine)
    first, second = traffic.submit([1], 50), traffic.submit([400], 30)
    for _ in range(6):
        traffic.step()
    first.cancel()
    third = traffic.submit([600], 12)
    while not (second.terminal and third.terminal):
        assert len(traffic.steps) < 100
        traffic.step()
    assert right(second) and right(third) and len(third.output_tokens) == 12 and len(released) == 3 and not engine.live


def test_a_chunk_counts_when_the_step_after_it_ends():
    """A card may still work on a part of a prompt when its step returns: counted at once, a pipelined prompt would look too fast."""
    from shifter.runtime.scheduler import ContinuousBatchScheduler

    counts = ContinuousBatchScheduler.__new__(ContinuousBatchScheduler)
    counts._prefill = counts._decode = counts._proposed = counts._accepted = counts._verified_rounds = counts._verified = counts._chunk_open = 0
    counts._prefill_seconds = counts._decode_seconds = 0.0
    counts._stepped = None
    now = __import__("time").monotonic
    counts._count(now(), prefill=512, chunk_open=True)
    assert counts._prefill == 0 and counts._chunk_open == 512
    before = counts._prefill_seconds
    counts._count(now(), decode=3)
    assert counts._prefill == 512 and counts._decode == 3 and counts._prefill_seconds > before and counts._decode_seconds > 0
    counts._count(now(), prefill=100)
    assert counts._prefill == 612 and counts._chunk_open == 0
