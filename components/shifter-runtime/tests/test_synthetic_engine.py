"""The shared engine end to end without a model: the real scheduler, prepared recipe, speculation driver, staged
verification, feature collector and stage chain. Only the layer kernels, the transfers' memory and the drafter are
synthetic. They compute exactly, so any mix of requests must give the tokens that each request gives alone.

Nothing here waits for time to pass: a test holds one stage at a known point and looks at what is visible then.
"""
from ctypes import memmove
from itertools import cycle
from threading import Event
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from shifter.processing import resolve_generation
from shifter.recipes.features import FeatureCollector
from shifter.recipes.prepared import SharedPreparedRecipe
from shifter.recipes.staged_speculation import QueuedRound, SpeculativeStagedExecution, StagedVerification
from shifter.recipes.contracts import ExecutionQuarantinedError
from shifter.runtime import ContinuousBatchScheduler, ModelDeployment
from shifter.runtime.requests import RequestStatus, Terminal, Token
from shifter.recipes.proposals import Draft, Window
from test_stage_chain import VOCAB, WIDTH, ScoreTable, build, view
from test_staged_speculation import RING, SPEC, CapturingKernel

DEPTH, PATIENCE = 3, 20
PROMPTS = [[(7 * i + 3 * j) % VOCAB for j in range(5 + 3 * i)] for i in range(6)]
SAMPLED = {"temperature": 0.8, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.5}


class Scores:
    """Score rows a stage writes at an address, read after its round is done."""

    def __init__(self, rows, shape=None):
        self.rows, self.shape = rows, shape

    def data_ptr(self):
        return ScoreTable(self.rows)

    def view(self, *shape):
        return Scores(self.rows, shape)

    def __getitem__(self, i):
        if self.shape is None:
            return self.rows[i]
        return np.stack([self.rows[i * self.shape[1] + j] for j in range(self.shape[1])])


class Drafter:
    """Knows the answer of every request and proposes some of it, then a wrong token. It finds the answer by the exact
    history of the slot, so a history that mixes two requests is an error, and it reads every feature row."""

    def __init__(self, features, answers):
        self.features, self.answers, self.right = features, answers, cycle((3, 0, 1, 3, 2))
        self.history, self.read, self.before_draft = {}, {}, lambda slots: None

    def reset(self, slot):
        self.history[slot], self.read[slot] = [], 0

    def extend(self, slot, tokens, start):
        assert start == len(self.history[slot])
        self.history[slot] += map(int, tokens)

    def commit(self, slot, tokens):
        self.history[slot] += tokens

    def draft_batch(self, slots, pending, count, overlapped=False):
        self.before_draft(slots)
        drafts = []
        for slot, token in zip(slots, pending):
            known = [*self.history[slot], token]
            for _, rows in self.features.rows(slot, self.read[slot], len(known) - 1):
                self.read[slot] += rows.shape[1]
            rest = next((a[len(known):] for a in self.answers if a[:len(known)] == known), [])
            assert rest or not self.answers, "the drafter's history belongs to no request"
            good = next(self.right)
            drafts.append([rest[i] if i < min(good, len(rest)) else (known[-1] + i + 1) % VOCAB for i in range(count)])
        return drafts

    def close(self):
        pass


class Backend(SpeculativeStagedExecution):
    """All that a recipe adds: its kernels, a collector for what its drafter reads, and the drafter."""

    def prepare(self, answers, device_scores):
        self.device_scores = device_scores
        for stage in self.bridge.stages:
            stage.kernel.__class__ = CapturingKernel
            stage.kernel.layers = ()
        for stage in self.bridge.stages[:-1]:
            stage.kernel.open_rounds = 8
        features = FeatureCollector(SPEC, [stage.spec for stage in self.bridge.stages],
                                    [stage.kernel for stage in self.bridge.stages], self.capacity, DEPTH + 1)
        if answers is None:                 # an ordinary request alone: nothing is drafted
            self.program = StagedVerification(self, Drafter(features, ()), features)
            return self
        return self.speculate(Drafter(features, answers), DEPTH, features=features, method="synthetic")

    def _score_buffer(self, count):
        return Scores({})

    def is_eos(self, token):
        return False


class Engine:
    def __init__(self, cuts=(3,), devices="ab", answers=None, capacity=4, device_scores=True):
        alone, _ = build(list(cuts), devices)
        self.backend = Backend(alone.stages, alone.bridge, None, capacity=capacity, context_size=256, batch_size=16,
                               vocabulary=VOCAB, min_prefill=4, close=alone.bridge.close).prepare(answers, device_scores)
        self.kernels = [stage.kernel for stage in self.backend.bridge.stages]
        self.recipe = SharedPreparedRecipe(self.backend, {"default": None})
        self.model = ModelDeployment("synthetic", "synthetic", "default", self.recipe.bind("default"), 256,
                                     processor=self.backend, scheduling={"max_sequences": capacity, "max_batch_tokens": 16,
                                                                         "prefill_chunk_size": 8})
        self.scheduler, self.requests = ContinuousBatchScheduler([self.model]), []

    def submit(self, *prompts, tokens=24, cancellation=None, **settings):
        policies = [resolve_generation({"max_tokens": tokens, "temperature": 0, "seed": 11 + i, **settings}, {}, set(), 200)
                    for i in range(len(prompts))]
        with self.scheduler._condition:         # admitted together
            requests = [self.scheduler.submit(self.model, prompt, policy, cancellation)
                        for prompt, policy in zip(prompts, policies)]
            self.requests += requests
        return requests

    def at(self, slot):
        return next(request for request in self.requests if request.slot == slot)

    def close(self):
        self.scheduler.close()


def delivered(request):
    """What a client has received so far: its tokens, and the terminal event or None."""
    events = []
    while not request.events.empty():
        events.append(request.events.get_nowait())
    seen = getattr(request, "seen", [])
    request.seen = seen + events
    return ([e.value for e in request.seen if isinstance(e, Token)],
            next((e for e in request.seen if isinstance(e, Terminal)), None))


def finished(request):
    while delivered(request)[1] is None:
        request.seen.append(request.events.get(timeout=PATIENCE))
    return delivered(request)


def alone(prompt, tokens=24, seed_offset=0, **settings):
    engine = Engine(cuts=(), devices="a", capacity=1)
    try:
        [request] = engine.submit(prompt, tokens=tokens, **{"seed": 11 + seed_offset, **settings})
        answer, end = finished(request)
        assert end.status is RequestStatus.COMPLETED and len(answer) == tokens
        return answer
    finally:
        engine.close()


@pytest.fixture(scope="module")
def answers():
    return [alone(prompt, 40) for prompt in PROMPTS]


def known(answers):
    return [[*prompt, *answer] for prompt, answer in zip(PROMPTS, answers)]


@pytest.mark.parametrize("cuts,devices", [((), "a"), ((3,), "ab"), ((5,), "ba"), ((2, 5), "abc"), ((2, 5), "aba")])
@pytest.mark.parametrize("count", [1, 2, 4, 6])
@pytest.mark.parametrize("device_scores", [True, False])
def test_any_mix_of_requests_gives_the_answers_each_gives_alone(cuts, devices, count, device_scores, answers, monkeypatch):
    engine, overlapped = Engine(cuts, devices, known(answers), device_scores=device_scores), []
    queue = engine.backend.program.verify_async
    monkeypatch.setattr(engine.backend.program, "verify_async", lambda *args: overlapped.append(1) or queue(*args))
    requests = engine.submit(*PROMPTS[:count])
    got = [finished(request) for request in requests]
    engine.close()
    assert [tokens for tokens, _ in got] == [answer[:24] for answer in answers[:count]]
    assert all(end.status is RequestStatus.COMPLETED for _, end in got)
    assert all(request.speculative_accepted for request in requests)
    assert bool(overlapped) == (len(devices) > 1 and count > 1)     # on any engine, wherever the scores are


@pytest.mark.parametrize("speculative", [True, False])
@pytest.mark.parametrize("cuts,devices", [((), "a"), ((3,), "ab"), ((2, 5), "aba")])
def test_requests_that_come_and_go_never_meet(cuts, devices, speculative, answers):
    """Prompts of unequal length on fewer slots than requests; every second one is cancelled at some step, and a new
    request takes its slot at once. Ordinary, sampled and speculative steps mix."""
    engine = Engine(cuts, devices, known(answers) if speculative else None, capacity=3)
    sampled = [alone(prompt, 24, 0, **SAMPLED) for prompt in PROMPTS]
    waves = []
    for wave in range(4):
        for i, prompt in enumerate(PROMPTS):
            settings = SAMPLED if not speculative and (i + wave) % 3 == 0 else {}
            token = Event()
            [request] = engine.submit(prompt, cancellation=token, **settings)
            waves.append((request, (sampled if settings else answers)[i][:24]))
            if (i + wave) % 2:
                seen = request.events.get(timeout=PATIENCE)
                request.seen = [seen]
                token.set()
    ended = 0
    for request, expected in waves:
        tokens, end = finished(request)
        assert tokens == expected[:len(tokens)]
        ended += end.status is RequestStatus.COMPLETED
        assert end.status is not RequestStatus.COMPLETED or len(tokens) == 24
        assert end.error is None
    engine.close()
    assert ended >= 12


def test_a_recipe_learns_at_preparation_what_its_drafter_or_kernels_lack():
    closed = []

    class Bare:
        def close(self):
            closed.append(1)
    engine = Engine()
    with pytest.raises(TypeError, match="drafter Bare cannot speculate: it has no draft_batch, extend, commit, reset"):
        engine.backend.speculate(Bare(), DEPTH, method="synthetic")
    engine.kernels[0].commit = None
    with pytest.raises(TypeError, match="stage kernel CapturingKernel cannot speculate: it has no commit"):
        engine.backend.speculate(Drafter(None, ()), DEPTH, method="synthetic")
    assert closed == [1] and engine.backend.speculation is None
    engine.close()


def test_sampled_requests_draw_alone_or_together_from_the_same_scores(answers):
    """Without speculation a seeded request must not notice its neighbours at all."""
    expected = [alone(prompt, 16, i, **SAMPLED) for i, prompt in enumerate(PROMPTS[:4])]
    engine = Engine((2, 5), "aba")
    requests = engine.submit(*PROMPTS[:4], tokens=16, **SAMPLED)
    assert [finished(request)[0] for request in requests] == expected
    assert [request.output_tokens for request in requests] == expected
    engine.close()


def hold(kernel, name, when=lambda *args: True, error=None):
    """Stop ``kernel.name`` the first time ``when`` holds. Returns the events (reached, go on)."""
    reached, go_on, original = Event(), Event(), getattr(kernel, name)

    def held(*args):
        if not reached.is_set() and when(*args):
            reached.set()
            assert go_on.wait(PATIENCE)
            if error is not None:
                raise error
        return original(*args)
    setattr(kernel, name, held)
    return reached, go_on


def waits_for_commit(monkeypatch):
    """Set when the scheduler waits for the commits of a round that is not done."""
    waiting, original = Event(), QueuedRound.result

    def result(self):
        if not self.done() and all(f.__class__.__name__ == "Future" for f in self.futures) and self.commits:
            waiting.set()
        return original(self)
    monkeypatch.setattr(QueuedRound, "result", result)
    commit = StagedVerification.commit_overlapped

    def commit_overlapped(self, slots, counts):
        queued = commit(self, slots, counts)
        queued.commits = True
        return queued
    monkeypatch.setattr(QueuedRound, "commits", False, raising=False)
    monkeypatch.setattr(StagedVerification, "commit_overlapped", commit_overlapped)
    return waiting


@pytest.mark.parametrize("cuts,devices", [((3,), "ab"), ((2, 5), "abc")])
@pytest.mark.parametrize("stage", [0, -2])
@pytest.mark.parametrize("fails", [False, True])
def test_the_last_round_is_published_only_after_every_stage_committed_it(cuts, devices, stage, fails, answers, monkeypatch):
    engine = Engine(cuts, devices, known(answers))
    waiting = waits_for_commit(monkeypatch)
    engine.backend.program.drafter.right = cycle((DEPTH,))
    reached, go_on = hold(engine.backend.bridge.stages[stage], "commit", error=OSError("device lost") if fails else None)
    requests = engine.submit(*PROMPTS[:2], tokens=DEPTH + 2)    # the first round is also the last one
    assert reached.wait(PATIENCE) and waiting.wait(PATIENCE)    # the last stage has committed, this one has not
    for request, answer in zip(requests, answers):
        assert delivered(request) == (answer[:1], None)         # the first token came from the prompt
        assert not request.terminal
    go_on.set()
    got = [finished(request) for request in requests]
    if fails:
        assert [tokens for tokens, _ in got] == [answer[:1] for answer in answers[:2]]
        assert [request.output_tokens for request in requests] == [answer[:1] for answer in answers[:2]]
        assert all(end.status is RequestStatus.FAILED and "device lost" in str(end.error) for _, end in got)
        assert engine.recipe.health()["status"] == "quarantined"
        [late] = engine.submit(PROMPTS[2])
        assert finished(late)[1].status is RequestStatus.FAILED
    else:
        assert [tokens for tokens, _ in got] == [answer[:DEPTH + 2] for answer in answers[:2]]
        assert all(end.status is RequestStatus.COMPLETED for _, end in got)
    engine.close()


@pytest.mark.parametrize("fails", [False, True])
def test_the_next_round_is_drafted_while_the_tokens_of_an_uncommitted_one_stay_hidden(fails, answers):
    engine = Engine(answers=known(answers))
    again, held, before, after = Event(), [], [], []
    bridge, state = engine.backend.bridge, lambda: [delivered(engine.at(slot)) for slot in held]
    commit_async = bridge.commit_async

    def committing(slots, counts):
        if not held:
            held.extend(slots)
            before.extend(state())
        return commit_async(slots, counts)

    def before_draft(slots):
        if held == list(slots) and not after:
            after.extend(state())
            again.set()
    bridge.commit_async = committing
    engine.backend.program.drafter.before_draft = before_draft
    reached, go_on = hold(bridge.stages[0], "commit_queued")
    requests = engine.submit(*PROMPTS[:2])             # a round each
    assert reached.wait(PATIENCE) and again.wait(PATIENCE)      # overlap is preserved
    assert after == before and all(end is None for _, end in after)
    if fails:
        engine.kernels[0].commit = lambda *args: (_ for _ in ()).throw(OSError("device lost"))
    go_on.set()
    got = [finished(request) for request in requests]
    engine.close()
    if fails:
        assert all(end.status is RequestStatus.FAILED for _, end in got)
        for (tokens, _), answer, request in zip(got, answers, requests):
            assert tokens == answer[:len(tokens)] == request.output_tokens
        # nothing of the round whose commit failed
        assert all(tokens in [answer for answer, _ in got] for tokens, _ in before)
    else:
        assert [tokens for tokens, _ in got] == [answer[:24] for answer in answers[:2]]


@pytest.mark.parametrize("cuts,devices", [((3,), "ab"), ((2, 5), "aba")])
@pytest.mark.parametrize("where", ["features", "verify", "commit"])
def test_a_slot_given_away_after_a_cancellation_carries_nothing_over(cuts, devices, where, answers):
    """Cancel one of four requests while a stage reads its features, verifies its window or commits it. A fifth request
    waits for the slot. The survivors and the newcomer answer as if alone."""
    engine = Engine(cuts, devices, known(answers))
    method = {"features": "read_features", "verify": "verify", "commit": "commit"}[where]
    reached, go_on = hold(engine.kernels[0], method,
                          when=lambda slots, *rest: 1 in (slots if isinstance(slots, list) else [slots]))
    requests = engine.submit(*PROMPTS[:4])
    [newcomer] = engine.submit(PROMPTS[5])
    assert reached.wait(PATIENCE)
    victim = next(request for request in requests if request.slot == 1)
    victim.cancel()
    go_on.set()
    for request, answer in zip(requests, answers):
        tokens, end = finished(request)
        if request is victim:
            assert end.status is RequestStatus.CANCELLED and tokens == answer[:len(tokens)] and len(tokens) < 24
        else:
            assert end.status is RequestStatus.COMPLETED and tokens == answer[:24]
    tokens, end = finished(newcomer)
    assert end.status is RequestStatus.COMPLETED and tokens == answers[5][:24]
    assert engine.recipe.health()["status"] == "ready"
    engine.close()


def test_a_reader_of_an_old_sequence_gets_no_row_of_the_new_one(answers):
    engine = Engine(answers=known(answers))
    features = engine.backend.program.features
    features.CHUNK = 2
    [slot] = engine.backend.reserve(1)
    engine.backend.execute_batch(type("Batch", (), dict(
        tokens=PROMPTS[1], positions=list(range(8)), sequences=[slot] * 8, outputs=[0] * 7 + [1], token_mask=None,
        sampling=None, request_argmax=True, return_scores=False)), mode="default")
    rows, unread = features.rows(slot, 0, 8), features.rows(slot, 0, 8)     # neither names the sequence
    assert next(rows)[0] == 0
    engine.backend.release([slot])
    assert engine.backend.reserve(1) == [slot]
    for reader in (rows, unread):
        with pytest.raises(RuntimeError, match="another sequence"):
            next(reader)
    engine.backend.release([slot])
    engine.close()


@pytest.mark.parametrize("where", ["reserve", "release"])
def test_a_slot_that_cannot_be_taken_or_returned_ends_the_model_and_not_the_scheduler(where, answers):
    """The error is not the request's: every request gets an answer or an error, and nobody waits for ever."""
    engine = Engine(answers=known(answers))
    [first] = engine.submit(PROMPTS[0], tokens=4)
    if where == "reserve":
        finished(first)
    def broken(*args):
        raise OSError("device lost")
    setattr(engine.backend, where, broken)
    requests = engine.submit(*PROMPTS[1:3], tokens=4)
    ends = [finished(request)[1] for request in requests]
    assert engine.recipe.health()["status"] == "quarantined"
    assert ends[-1].status is RequestStatus.FAILED
    [late] = engine.submit(PROMPTS[3])
    assert finished(late)[1].status is RequestStatus.FAILED
    engine.close()


def test_a_resize_that_fails_part_way_ends_its_model_and_no_other(answers):
    """The arbiter runs inside a stage's step, on the stage's own thread."""
    from shifter.runtime.arbitration import Arbiter, ResizeFailed
    from shifter.runtime.memory import Claim, MemoryManager
    from shifter.runtime.regions import Offer, ResizeRefused

    class Cache:
        error, sizes = None, 0

        def offer(self, pool):
            return Offer(current=account.reserved, minimum=0, wanted=account.reserved + 1, gain_per_byte=1.0)

        def granted(self, pool):
            self.sizes += 1
            if self.error is not None:
                raise self.error
    memory, cache = MemoryManager(0, {"gpu": 1 << 20}), Cache()
    [account] = memory.reserve([Claim("model", "experts", "gpu", 0)])
    account.bind(lambda: account.reserved)
    arbiter = Arbiter(memory)
    arbiter.register("experts", cache, account)

    engine, other = Engine(answers=known(answers)), Engine((2, 5), "abc", known(answers))
    run = engine.kernels[0].run

    def arbitrated(*args):
        arbiter.balance("gpu")
        return run(*args)
    engine.kernels[0].run = arbitrated
    cache.error = ResizeRefused("the driver is out of memory")
    [served] = engine.submit(PROMPTS[0])
    assert finished(served)[0] == answers[0][:24] and cache.sizes and arbiter.failures     # a refusal costs nothing
    cache.error, arbiter._resting = OSError("the copy did not finish"), {}
    [lost], [kept] = engine.submit(PROMPTS[1]), other.submit(PROMPTS[1])
    tokens, end = finished(lost)
    assert end.status is RequestStatus.FAILED and isinstance(end.error, ResizeFailed)
    assert tokens == [] and engine.recipe.health()["status"] == "quarantined"
    cache.error, tried = None, cache.sizes
    [late] = engine.submit(PROMPTS[2])
    assert finished(late)[1].status is RequestStatus.FAILED and cache.sizes == tried
    assert finished(kept)[0] == answers[1][:24] and other.recipe.health()["status"] == "ready"
    engine.close(), other.close()


@pytest.mark.parametrize("last", [False, True], ids=["another-round-follows", "the-last-rounds"])
@pytest.mark.parametrize("device_scores", [True, False])
def test_queued_work_ends_before_its_slots_are_given_back_after_a_failure(last, device_scores, answers, monkeypatch):
    """One round's commit is still queued on the first stage when the other round fails on the last one. The model is
    quarantined at once and takes nothing new, but slots and score rows are only given back when that commit has ended."""
    engine, log = Engine(answers=known(answers), device_scores=device_scores), []
    first, final = engine.backend.bridge.stages
    if last:
        monkeypatch.setattr(engine.scheduler, "_overlap_continues", lambda *_: False)
    draining, bridge = Event(), engine.backend.bridge

    def logged(owner, name, note, before=None):
        original = getattr(owner, name)

        def call(*args):
            if before is not None:
                before.set()
            try:
                return original(*args)
            finally:
                log.append(note)
        monkeypatch.setattr(owner, name, call)
    logged(first.kernel, "commit", "commit ended")
    committing, go_on = hold(first.kernel, "commit")
    verify, rounds = final.kernel.verify, []

    def second_round_fails(*args):
        rounds.append(None)
        if len(rounds) == 2:
            assert committing.wait(PATIENCE)
            raise OSError("device lost")
        return verify(*args)
    monkeypatch.setattr(final.kernel, "verify", second_round_fails)
    logged(bridge, "abandon_rounds", "abandoned")
    logged(bridge, "finish_rounds", "drained", draining)
    logged(engine.backend, "release", "released")
    requests = engine.submit(*PROMPTS[:2])
    assert draining.wait(PATIENCE)              # the scheduler waits for the commit
    assert engine.recipe.health()["status"] == "quarantined" and log == ["abandoned"]
    with pytest.raises(ExecutionQuarantinedError):
        engine.model.execution.speculation().begin_round([], [], [], [])
    go_on.set()
    for request, answer in zip(requests, answers):
        tokens, end = finished(request)
        assert end.status is RequestStatus.FAILED and "device lost" in str(end.error)
        assert tokens == answer[:len(tokens)] == request.output_tokens
    [late] = engine.submit(PROMPTS[2])
    assert finished(late)[1].status is RequestStatus.FAILED
    engine.close()
    assert log.index("commit ended") < log.index("drained") < log.index("released"), log


class Ledger:
    def __init__(self, limit):
        self.limit, self.used, self.most = limit, 0, 0

    def allocate(self, size):
        if self.used + size > self.limit:
            raise MemoryError(f"{size} bytes do not fit beside {self.used} of {self.limit}")
        self.used += size
        self.most = max(self.most, self.used)
        return SimpleNamespace(free=lambda: setattr(self, "used", self.used - size))


@pytest.mark.parametrize("ending", ["served", "cancelled", "failed"])
def test_host_score_rows_stay_within_their_charge_until_their_writers_end(ending, answers, monkeypatch):
    """The live rows are counted by following each array, independently of what the engine charged."""
    engine, live, most = Engine(answers=known(answers), device_scores=False), {}, []
    ledger, rows_of = Ledger(1 << 20), StagedVerification._score_rows
    engine.backend.reserve_host_scores(ledger, DEPTH + 1)
    charge = ledger.used

    def counted(self, count, address):
        host, *rest = rows_of(self, count, address)
        if host is not None:
            live[id(host)] = host.nbytes
            weakref.finalize(host, live.pop, id(host))
            most.append(sum(live.values()))
        return (host, *rest)
    monkeypatch.setattr(StagedVerification, "_score_rows", counted)
    reached, go_on = hold(engine.kernels[-1], "verify", error=OSError("device lost") if ending == "failed" else None)
    requests = engine.submit(*PROMPTS[:4])
    assert reached.wait(PATIENCE)
    if ending == "cancelled":
        engine.scheduler.cancel(requests[0])
    assert ledger.used == charge and live
    go_on.set()
    ends = [finished(request)[1].status for request in requests]
    assert {"served": RequestStatus.COMPLETED, "cancelled": RequestStatus.CANCELLED, "failed": RequestStatus.FAILED}[ending] in ends
    assert max(most) <= charge == ledger.used == ledger.most
    engine.close()
    engine.recipe.close()
    assert ledger.used == 0


def test_host_scores_that_do_not_fit_their_grant_are_refused_at_preparation(answers):
    engine, ledger = Engine(answers=known(answers), device_scores=False), Ledger(1000)
    with pytest.raises(MemoryError):
        engine.backend.reserve_host_scores(ledger, DEPTH + 1)
    engine.close()
    on_device = Engine(answers=known(answers))
    on_device.backend.reserve_host_scores(ledger, DEPTH + 1)       # rows on the device have their own budget
    assert ledger.used == 0
    on_device.close()


class TreeKernel(CapturingKernel):
    """Its windows may be draft trees: a row starts from its parent's state and has its place in the window, not in the text, until the commit."""

    takes_trees, trees_seen = True, 0

    def tree_side_depth(self, start, rows, longest):
        return -1

    def verify(self, slots, windows, positions, incoming, outgoing, scores, trees=None):
        width, out = len(windows[0]), []
        values = None if incoming is None else view(incoming, len(slots) * width).copy()
        self.saved = getattr(self, "saved", {})
        for i, (slot, window, start) in enumerate(zip(slots, windows, positions, strict=True)):
            shape = Window.of(window, trees[i] if trees else ())
            self.trees_seen += not shape.linear
            behind = []
            for row, (token, parent, depth) in enumerate(zip(window, shape.parents, shape.depths)):
                before = {key: ring.copy() for key, ring in self.rings.items() if key[0] == slot}
                if row:
                    self.state[slot] = behind[parent].copy()
                else:
                    self.saved[slot] = [start, self.state[slot].copy(), behind]
                source = SimpleNamespace(handle=bytearray(values[i * width + row].tobytes())) if values is not None else None
                sink = SimpleNamespace(handle=bytearray(WIDTH * 4)) if outgoing is not None else None
                result = self.run(slot, [token], start + depth, source, sink, [0])
                out.append(view(sink, 1)[0].copy() if sink is not None else result[0])
                for key, old in before.items():
                    written = self.rings[key][(start + depth) % RING].copy()
                    self.rings[key][:] = old
                    self.rings[key][(start + row) % RING] = written
                behind.append(self.state[slot].copy())
        if outgoing is not None:
            view(outgoing, len(out))[:] = out
        elif isinstance(scores, int):
            rows = np.asarray(out, np.float32)
            memmove(scores, rows.ctypes.data, rows.nbytes)
        else:
            scores.put(out)

    def commit(self, slots, counts, paths=None):
        for slot, count, path in zip(slots, counts, paths or [None] * len(slots), strict=True):
            start, first, behind = self.saved.pop(slot)
            path = path or range(count)
            assert len(path) == count
            self.state[slot] = behind[path[-1]] if count else first
            for (owner, _), ring in self.rings.items():
                if owner == slot:
                    for n, row in enumerate(path):
                        ring[(start + n) % RING] = ring[(start + row) % RING]


class TreeDrafter(Drafter):
    """Its likeliest path goes wrong at some row; another branch there goes on with the answer, often. It keeps every feature row it reads."""

    verifier = None

    def __init__(self, features, answers):
        super().__init__(features, answers)
        self.seen, self.draws = {}, np.random.default_rng(3)

    def draft_batch(self, slots, pending, count, overlapped=False):
        assert self.verifier.takes_trees
        self.before_draft(slots)
        if not count:
            return [[] for _ in slots]
        drafts = []
        for slot, token in zip(slots, pending):
            text = [*self.history[slot], token]
            for at, rows in self.features.rows(slot, self.read[slot], len(text) - 1):
                for n in range(rows.shape[1]):
                    self.seen[tuple(text[:at + n + 1])] = rows[:, n].copy()
                self.read[slot] += rows.shape[1]
            rest = next(a[len(text):] for a in self.answers if a[:len(text)] == text)
            right, line = int(self.draws.integers(0, count)), int(self.draws.integers(1, count + 1))
            tokens, parents = [token], [-1]
            for n in range(line):
                tokens.append(rest[n] if n < min(right, len(rest)) else (text[-1] + n + 1) % VOCAB)
                parents.append(n)
            row = min(right, line)
            for n in range(row, len(rest)):
                if len(tokens) > count or tokens[row + 1:row + 2] == [rest[n]] and row < line:
                    break
                tokens.append(rest[n])
                parents.append(row)
                row = len(tokens) - 1
            while len(tokens) <= count:
                tokens.append((max(tokens) + 1) % VOCAB if (max(tokens) + 1) % VOCAB not in tokens else next(t for t in range(VOCAB) if t not in tokens))
                parents.append(0)
            window = Window(tuple(tokens), tuple(parents))
            drafts.append(Draft(window.tokens[1:], window.tree))
        return drafts


@pytest.mark.parametrize("cuts,devices", [((), "a"), ((3,), "ab"), ((2, 5), "abc"), ((2, 5), "aba")])
@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("copies", [False, True])
def test_draft_trees_on_a_split_give_the_same_text_and_features(cuts, devices, count, copies, answers, monkeypatch):
    """Windows, commits and the drafter's feature rows of draft trees on every stage, in rounds that overlap where the split allows it."""
    rows = {}
    for drafter, kernel in ((Drafter, CapturingKernel), (TreeDrafter, TreeKernel)):
        monkeypatch.setitem(globals(), "Drafter", drafter)
        monkeypatch.setitem(globals(), "CapturingKernel", kernel)
        monkeypatch.setattr(kernel, "copies_windows", copies, raising=False)
        engine = Engine(cuts, devices, known(answers))
        requests = engine.submit(*PROMPTS[:count])
        got = [finished(request) for request in requests]
        assert [end.error for _, end in got] == [None] * count
        assert [tokens for tokens, _ in got] == [answer[:24] for answer in answers[:count]]
        if kernel is TreeKernel:
            assert all(k.trees_seen > 4 for k in engine.kernels)
            rows = engine.backend.program.drafter.seen
        engine.close()
    alone_, _ = build(list(cuts), devices)
    for stage in alone_.stages:
        stage.kernel.__class__ = TreeKernel
        stage.kernel.capture_features(SPEC, SPEC.layers, 4)
    checked = 0
    for text in {text for text in rows if not any(len(other) > len(text) and other[:len(text)] == text for other in rows)}:
        for stage in alone_.stages:
            stage.reset(0)
        for i, token in enumerate(text):
            alone_.bridge.decode_slots([0], [token], positions=[i], greedy=False)
        for i in range(max(0, len(text) - RING), len(text)):
            if (seen := rows.get(text[:i + 1])) is None:
                continue
            for at, layer in enumerate(SPEC.layers):
                kernel = next(stage.kernel for stage in alone_.stages if (0, layer) in stage.kernel.rings)
                np.testing.assert_array_equal(seen[at], kernel.rings[0, layer][i % RING])
                checked += 1
    alone_.bridge.close()
    assert checked > 20 * count
