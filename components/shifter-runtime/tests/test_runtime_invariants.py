"""What every recipe inherits from the shared runtime (Review 013): leases, checkpoints and rollback on a synthetic model with failures injected.

The model ("Echo") brings a state, a step, checkpoints and a drafter. It holds no policy: admission, eviction, triggers, acceptance, parking and
isolation are the scheduler's. Its state is the text itself, so a state at the wrong text or position gives another answer or fails at once.
"""
import itertools
import threading
import time
from types import SimpleNamespace as Fake

import numpy as np
import pytest

from shifter.processing import resolve_generation
from shifter.recipes.contracts import (BatchFailureScope, DrafterState, ExternalVerification, SequenceCheckpoint, SpeculativeProposal,
                                       SpeculativeVerification, StepResult)
from shifter.runtime.arbitration import Arbiter
from shifter.runtime.memory import Claim, MemoryLimitError, MemoryManager
from shifter.runtime.regions import Offer
from shifter.runtime import ContinuousBatchScheduler, ModelDeployment
from shifter.runtime.requests import RequestStatus, Terminal, Token
from shifter.runtime.state import CheckpointRef, PrefixIndex, SequenceStatePool

VOCAB, MIB = 61, 1 << 20


def following(text):
    """Texts soon repeat, so that copies are found, and two texts that differ go on differently."""
    return (text[-1] * 5 + (text[-2] if len(text) > 1 else 0) % 3 * 7 + 1) % VOCAB


def answer(prompt, count):
    text = list(prompt)
    for _ in range(count):
        text.append(following(text))
    return text[len(prompt):]


def scores_of(text):
    row = np.zeros(VOCAB, np.float32)
    row[following(text)] = 10
    return row


class Kept:
    """A checkpoint: pages of four tokens, which later ones of the same text share, and the rest."""

    def __init__(self, text, page_bytes, own_bytes, pages):
        self.text, self.position = tuple(text), len(text)
        self.pages = [pages.setdefault(self.text[:end], object()) for end in range(4, len(text) + 1, 4)]
        self.page_bytes, self.own_bytes = page_bytes, own_bytes
        self.size_bytes = own_bytes + page_bytes * len(self.pages)

    def follows(self, tokens):
        return self.text == tuple(tokens)

    def storage(self):
        return [(id(self), self.own_bytes), *((id(page), self.page_bytes) for page in self.pages)]


class EchoState:
    """The recipe's side: slots, their text, checkpoints. ``fail``: name of an operation -> how many more calls succeed before one fails."""

    def __init__(self, capacity=2, budget=None, page_bytes=0, own_bytes=MIB):
        self.capacity, self.batch_size, self.live = capacity, 64, set()
        self.texts, self.fail, self.released, self.media = [[] for _ in range(capacity)], {}, [], {}
        self.checkpoint_byte_budget, self.page_bytes, self.own_bytes = budget, page_bytes, own_bytes
        self.gate = threading.Event()       # closed only by a test that needs a step to wait
        self.gate.set()
        self.hold = None                    # (first token, length): the step that finds a text so closes the gate itself
        self.pages, self.saves, self.restores, self.parks, self.most = {}, 0, [], False, 0

    def due(self, name):
        if name in self.fail:
            self.fail[name] -= 1
            if self.fail[name] < 0:
                del self.fail[name]
                raise OSError(f"{name} failed")

    def reserve(self, count):
        free = [slot for slot in range(self.capacity) if slot not in self.live][:count]
        self.live.update(free)
        for slot in free:
            self.texts[slot] = []
        self.due("behind the reserve")
        return free

    def release(self, slots):
        self.due("release")
        self.live.difference_update(slots)
        self.released.extend(slots)

    def statistics(self):
        return {"capacity": self.capacity, "leased": len(self.live)}

    def frontiers(self):
        return [len(text) for text in self.texts]

    def attach_media(self, slot, media):
        self.media[slot] = media

    def checkpoint_bytes(self, slot):
        kept = Kept(self.texts[slot], self.page_bytes, self.own_bytes, dict(self.pages))
        return kept.size_bytes, self.own_bytes + self.page_bytes * sum(
            tuple(self.texts[slot][:end]) not in self.pages for end in range(4, kept.position + 1, 4))

    def snapshot(self, slot):
        self.due("snapshot")
        self.saves += 1
        return Kept(self.texts[slot], self.page_bytes, self.own_bytes, self.pages)

    def restore(self, slot, kept):
        assert self.texts[slot] == []
        self.due("restore")
        self.texts[slot] = list(kept.text)
        self.restores.append((slot, kept.position))

    def can_park_for(self, slot, _tokens):
        return self.parks and slot in self.live


class EchoSession:
    vocabulary = VOCAB

    def __init__(self, drafting, slot):
        self.drafting, self.depth, self.state, self.slot, self.window = drafting, drafting.depth, drafting.state, slot, None

    @property
    def text(self):
        return self.state.texts[self.slot]

    def prefill_chunk(self, tokens, start, final):
        assert start == len(self.text)
        self.text.extend(tokens)
        return scores_of(self.text) if final else None

    def accept_initial(self, _token):
        pass

    def propose(self, pending, count, _sampler):
        """Right up to a depth that changes from round to round, then wrong. A tree also holds the right token beside each wrong one."""
        text, tokens, parents, parent = [*self.text, pending], [], [0], 0
        self.pending, self.drafting.rounds = pending, self.drafting.rounds + 1
        right = self.drafting.rounds % (count + 1)
        for depth in range(count):
            true = following(text)
            if depth < right:
                tokens.append(true); parents.append(parent)
            elif self.drafting.tree and depth == right:
                tokens += [(true + 1) % VOCAB, true]; parents += [parent, parent]
            else:
                tokens.append((true + 1) % VOCAB); parents.append(parent)
            parent = len(tokens)
            text.append(tokens[-1])
        return SpeculativeProposal(tuple(tokens), tree=tuple(parents) if self.drafting.tree else ())

    def draft(self, pending, count, sampler):
        return self.propose(pending, count, sampler).tokens

    def verify(self, proposal):
        assert self.window is None
        self.window = proposal
        rows, tree = [[*self.text, self.pending]], proposal.tree or tuple([0, *range(len(proposal.tokens))])
        for row, token in enumerate(proposal.tokens, 1):
            rows.append([*rows[tree[row]], token])
        return SpeculativeVerification(proposal, None, greedy_tokens=[following(row) for row in rows])

    def verify_given(self, pending, tokens, _sampler):
        self.pending = pending
        proposal = SpeculativeProposal(tuple(tokens))
        return proposal, self.verify(proposal)

    def commit(self, _verification, tokens, accepted, _continuing):
        self.window.path(tokens[:accepted])             # raises where the kept rows are not the accepted ones
        self.window = None
        self.text.extend((self.pending, *tokens[:-1]))

    def close(self):
        self.window = None


class EchoDrafting:
    checkpoint_support, method = True, "echo"

    def __init__(self, state, depth=4, tree=False, together=False, external=None):
        self.state, self.depth, self.tree, self.rounds, self.capacity, self.external = state, depth, tree, 0, state.capacity, external
        self.supports_batch_verification = self.supports_batch_commit = together
        self.shared = 0

    def admit(self, slot):
        return EchoSession(self, slot)

    def verify_batch(self, sessions, proposals):
        self.shared += 1
        return tuple(session.verify(proposal) for session, proposal in zip(sessions, proposals))

    def commit_batch(self, sessions, verifications, decisions):
        for session, verification, decision in zip(sessions, verifications, decisions):
            if decision is not None:
                session.commit(verification, *decision)


class Echo:
    failure_scope = BatchFailureScope.REQUEST

    def __init__(self, state, drafting=None, verifier=None):
        self.resources, self.drafting, self.supplied, self.broken, self.recorded = state, drafting, verifier, None, []

    def speculation(self):
        return self.drafting

    def verifier(self):
        return self.supplied

    def check_usable(self):
        if self.broken:
            raise RuntimeError("quarantined") from self.broken

    def record_failure(self, error):
        self.recorded.append(error)
        if self.failure_scope is BatchFailureScope.PREPARATION:
            self.broken = error

    def execute_batch(self, batch):
        rows = []
        for token, position, slot, output in zip(batch.tokens, batch.positions, batch.sequences, batch.outputs):
            text = self.resources.texts[int(slot)]
            assert len(text) == position
            if self.resources.hold == (text[0] if text else None, len(text)):
                self.resources.hold = None
                self.resources.gate.clear()
            assert self.resources.gate.wait(5)
            self.resources.due("step")          # between two rows: part of the batch has run
            text.append(int(token))
            if output:
                rows.append(scores_of(text))
        return StepResult(np.flatnonzero(batch.outputs), None, .001, np.asarray(rows) if rows else None, completion=self.completion())

    def completion(self):
        return Fake(wait=lambda: self.resources.due("completion"))


def serve(execution, *, name="echo", checkpoints=None, **scheduling):
    return ModelDeployment(name, name, "mode", execution, 256, processor=Fake(is_eos=lambda _: False), recurrent_checkpoints=checkpoints or {},
                           scheduling={"max_sequences": execution.resources.capacity, "max_batch_tokens": 64, "prefill_chunk_size": 32, **scheduling})


def policy(count):
    return resolve_generation({"max_tokens": count, "temperature": 0}, {}, set(), 200)


def ended(request):
    """Its tokens and its one end."""
    tokens = []
    while True:
        event = request.events.get(timeout=10)
        if isinstance(event, Token):
            tokens.append(event.value)
        elif isinstance(event, Terminal):
            return tokens, event


def until(holds):
    for _ in range(5000):
        if holds():
            return
        time.sleep(.001)
    raise AssertionError("it never happened")


def one_end(*requests):
    """Nothing follows the end of a request."""
    assert all(request.events.empty() for request in requests)


# ---- R05: one trigger policy -----------------------------------------------------------------------------------------------

METHODS = {"ordinary": {}, "line": {"depth": 4}, "tree": {"depth": 4, "tree": True}, "one at a time": {"depth": 1},
           "together": {"depth": 4, "together": True}, "trees together": {"depth": 4, "tree": True, "together": True}}


@pytest.mark.parametrize("method", [*METHODS, "copies", "copies and drafts"])
def test_a_trigger_keeps_the_state_right_behind_its_token(method):
    """Wherever the token falls in a round (accepted, beside a rejected branch, the target's own, pending), the state behind it is kept at its
    position, and a later prompt goes on from there with the uncached text."""
    prompt = [3, 9, 27]
    if method.startswith("copies"):         # a text that has begun to repeat
        while len(prompt) < 100 and prompt[-3:] not in [prompt[at:at + 3] for at in range(len(prompt) - 3)]:
            prompt += answer(prompt, 1)
    accepted = 0
    for trigger in sorted(set(answer(prompt, 23))):
        state = EchoState(capacity=1 if method == "copies" else 2)        # without a drafter only a sole request takes copies
        external = ExternalVerification(greedy_rows=tuple(range(2, 9)))
        drafting = EchoDrafting(state, **METHODS.get(method, {"depth": 4, "external": external})) if method not in ("ordinary", "copies") else None
        execution = Echo(state, drafting, EchoDrafting(state, depth=0, external=external) if method == "copies" else drafting)
        model = serve(execution, checkpoints={"token_ids": [trigger]}, prompt_lookup=method.startswith("copies"))
        scheduler = ContinuousBatchScheduler([model])
        both = [prompt, [*prompt[:-1], prompt[-1] + 1]]
        with scheduler._condition:
            requests = [scheduler.submit(model, text, policy(24)) for text in both]
        for text, request in zip(both, requests):
            assert ended(request)[0] == answer(text, 24)
        expected = {(*text, *answer(text, at + 1)) for text in both for at, token in enumerate(answer(text, 23)) if token == trigger}
        kept = {tokens: entry for (_, tokens), entry in scheduler.prefixes._entries.items()}
        latest = [key for key in expected if key in kept]
        assert latest and set(kept) <= expected                         # nothing at a position where no trigger was consumed
        assert state.saves == len(expected)
        assert all(entry.position == len(tokens) and entry.payload.text == tokens for tokens, entry in kept.items())
        longer = [*max(kept, key=len), 7, 8]
        again = scheduler.submit(model, longer, policy(6))
        assert ended(again)[0] == answer(longer, 6) and again.cached_prompt_tokens == len(longer) - 2
        scheduler.close()
        if method.endswith("together"):
            assert drafting.shared
        accepted += sum(request.speculative_accepted for request in requests)
    assert accepted or method == "ordinary"


# ---- R04: a kept state belongs to one text ---------------------------------------------------------------------------------

def test_state_drafter_and_key_have_to_be_of_the_same_text():
    ours, other = (1, 2, 3, 4), (1, 2, 9, 4)
    target = Kept(ours, 0, 10, {})
    assert SequenceCheckpoint.joined(target, DrafterState(ours)).follows(ours)
    assert not SequenceCheckpoint.joined(target, DrafterState(other)).follows(ours)         # as long, another text
    assert not SequenceCheckpoint.joined(target, None).follows(other)
    assert SequenceCheckpoint.joined(Fake(position=4, size_bytes=1), None).follows(ours)    # nothing recorded: the pool's digest decides

    state = EchoState()
    pool = SequenceStatePool(state)
    slot = pool.allocate(8)
    state.texts[slot] = list(ours)
    kept = pool.checkpoint(slot, 4, [*ours, 5])                     # the pending token is not part of it
    with pytest.raises(RuntimeError, match="does not follow"):
        pool.checkpoint(slot, 4, other)
    with pytest.raises(RuntimeError, match="ahead of the committed"):
        pool.checkpoint(slot, 4, ours[:3])
    fresh = pool.allocate(8)
    with pytest.raises(RuntimeError, match="another text"):
        pool.restore(fresh, kept, [*other, 6])
    assert state.texts[fresh] == []                                 # refused before anything was copied
    pool.restore(fresh, kept, [*ours, 6])
    assert state.texts[fresh] == list(ours)


def test_a_restore_that_fails_ends_one_request_and_is_not_tried_again():
    state = EchoState(capacity=1)
    model = serve(Echo(state), checkpoints={"boundaries": ["prefill_end"]})
    scheduler = ContinuousBatchScheduler([model])
    ended(scheduler.submit(model, [1, 2, 3], policy(2)))
    state.fail["restore"] = 0
    broken = scheduler.submit(model, [1, 2, 3, 4], policy(2))
    assert ended(broken)[1].status is RequestStatus.FAILED
    late = scheduler.submit(model, [1, 2, 3, 4], policy(2))
    assert ended(late)[0] == answer([1, 2, 3, 4], 2) and late.cached_prompt_tokens == 0
    scheduler.close()
    one_end(broken, late)
    assert not state.live


@pytest.mark.parametrize("method", ["ordinary", "line", "tree"])
def test_a_parked_request_goes_on_with_its_pending_token_once(method):
    state = EchoState(capacity=2, budget=64 * MIB)
    state.parks = True
    state.reserve_request = lambda tokens: state.reserve(1) if not state.live else []
    execution = Echo(state, EchoDrafting(state, **METHODS[method]) if METHODS[method] else None)
    model = serve(execution)
    scheduler = ContinuousBatchScheduler([model])
    with scheduler._condition:
        requests = [scheduler.submit(model, [first, 5, 6], policy(20)) for first in range(1, 5)]
    for first, request in enumerate(requests, 1):
        assert ended(request)[0] == answer([first, 5, 6], 20)
    scheduler.close()
    assert sum(request.preemptions for request in requests) >= 2 and state.restores and not state.live


# ---- R02: one allowance an owner -------------------------------------------------------------------------------------------

def checkpoint(name, size, parts=()):
    return CheckpointRef(name, 3, size, parts)


def test_all_inputs_of_an_owner_share_its_allowance():
    index, budget = PrefixIndex(8), 256 * MIB
    index.publish("another owner's text", [1, 2, 3], checkpoint("other", 200 * MIB), budget, owner="B")
    for number, identity in enumerate(("text", "image 1", "image 2")):
        index.publish(identity, [1, 2, 3], checkpoint(identity, 100 * MIB), budget, owner="A")
        assert index.retained_bytes("A") <= budget
    assert index.lookup("text", [1, 2, 3, 4]) is None               # the least recently used one gave way
    assert index.lookup("image 1", [1, 2, 3, 4]).payload == "image 1" and index.lookup("image 2", [1, 2, 3, 4]).payload == "image 2"
    assert index.lookup("another owner's text", [1, 2, 3, 4]).payload == "other"
    parked = checkpoint("parked", 100 * MIB)
    index.publish("text", [1, 2, 3], checkpoint("text", 100 * MIB), budget, owner="A", held=[parked])
    assert index.retained_bytes("A", [parked]) == 200 * MIB
    index.publish("text", [7, 8, 9], checkpoint("whole", 200 * MIB), budget, owner="A", held=[parked])
    assert index.lookup("text", [7, 8, 9]) is None and index.lookup("text", [1, 2, 3, 4])      # it never fits beside what is parked: nothing left for it


def test_memory_that_checkpoints_share_counts_once():
    index, page = PrefixIndex(8), ("page", 90)
    index.publish("text", [1, 2, 3], checkpoint("a", 100, (("a", 10), page)), 200)
    index.publish("text", [1, 2, 3, 4], checkpoint("b", 110, (("b", 20), page)), 200)
    index.publish("text", [1, 2, 3, 4, 5], checkpoint("c", 110, (("c", 20), page)), 200)
    assert index.statistics()["entries"] == 3 and index.retained_bytes() == 140


def test_images_parking_and_cancellation_stay_within_the_allowance(monkeypatch):
    """Through the scheduler: whatever is kept, parked or being copied, the owner never holds more than its limit, and all of it comes back."""
    state = EchoState(capacity=2, budget=256 * MIB, page_bytes=0, own_bytes=100 * MIB)
    model = serve(Echo(state), checkpoints={"boundaries": ["prefill_end"]})
    scheduler = ContinuousBatchScheduler([model])
    pool, save = scheduler._lanes[id(model.execution)].state_pool, state.snapshot
    seen = []

    def snapshot(slot):         # the copy that begins now counts as well
        seen.append(scheduler.prefixes.retained_bytes(id(pool), scheduler._parked(pool)) + state.own_bytes)
        return save(slot)

    monkeypatch.setattr(state, "snapshot", snapshot)
    pictures = [None, *(Fake(input_identity=f"shift {n}", cache_tokens=lambda tokens: tokens) for n in (1, 2))]
    for media in pictures:
        request = scheduler.submit(model, [1, 2, 3], policy(2), media=media)
        assert ended(request)[0] == answer([1, 2, 3], 2) and not request.cached_prompt_tokens       # nobody else's state
    # A second request takes the slot of the first, which waits with its state.
    state.parks, state.reserve_request = True, lambda tokens: state.reserve(1) if not state.live else []
    state.hold = 4, 6
    first = scheduler.submit(model, [4, 5, 6], policy(190))
    until(lambda: not state.gate.is_set())
    state.hold = 7, 6                   # the second one waits in a step, with the state of the first beside it
    second = scheduler.submit(model, [7, 8, 9], policy(150))
    state.gate.set()
    until(lambda: first.preemptions and not state.gate.is_set())
    scheduler.cancel(first)
    state.gate.set()
    assert ended(first)[1].status is RequestStatus.CANCELLED
    assert ended(second)[0] == answer([7, 8, 9], 150)
    scheduler.close()
    assert len(seen) >= 5 and max(seen) <= 256 * MIB
    assert not scheduler._parked(pool) and scheduler.prefixes.retained_bytes(id(pool)) <= 200 * MIB and not state.live
    one_end(first, second)


def test_a_save_that_fails_leaves_no_charge():
    state = EchoState(capacity=1, budget=2 * MIB)
    model = serve(Echo(state), checkpoints={"boundaries": ["prefill_end"]})
    scheduler = ContinuousBatchScheduler([model])
    state.fail["snapshot"] = 0
    failed = scheduler.submit(model, [1, 2, 3], policy(3))
    assert ended(failed)[1].status is RequestStatus.FAILED
    assert scheduler.prefixes.retained_bytes() == 0 and not scheduler.prefixes._entries
    good = scheduler.submit(model, [1, 2, 3], policy(3))
    assert ended(good)[0] == answer([1, 2, 3], 3)
    scheduler.close()
    one_end(failed, good)


# ---- R03: admission --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("scope", [BatchFailureScope.REQUEST, BatchFailureScope.PREPARATION])
def test_a_lease_that_fails_part_way_ends_its_request_and_never_hangs(scope):
    """The recipe leaks the slot, as Qwen4 did. The pool counts it as lost; with every slot lost, requests are refused and nobody waits for ever."""
    state = EchoState(capacity=1)
    execution = Echo(state)
    execution.failure_scope = scope
    model = serve(execution)
    scheduler = ContinuousBatchScheduler([model])
    state.fail["behind the reserve"] = 0
    first = scheduler.submit(model, [1, 2], policy(3))
    end = ended(first)[1]
    assert end.status is RequestStatus.FAILED and "behind the reserve" in str(end.error)
    assert scheduler._lanes[id(execution)].state_pool.lost == 1 and "behind the reserve" in str(execution.recorded[0])
    later = [scheduler.submit(model, [1, 2], policy(3)) for _ in range(2)]
    assert all(ended(request)[1].status is RequestStatus.FAILED for request in later)
    scheduler.close()
    one_end(first, *later)


def _qwen4(arbitration=None):
    from shifter.recipes.shifter.qwen4_moe.cuda import Qwen4SequenceResources

    class Program:
        mtp_depth, preempt, fail_release = 0, False, False

        def __init__(self):
            self.taken = set()
            self.arbitration = arbitration
            self.program = Fake(kv_pages=16, free_kv_pages=16, kv_pages_needed=lambda tokens: (tokens + 63) // 64, slot_kv_pages=lambda slot: (0, 0),
                                index_bytes_needed=lambda tokens: tokens, index_shortfall=lambda demand, lanes: 0)

        def reserve(self):
            slot = next(slot for slot in range(3) if slot not in self.taken)
            self.taken.add(slot)
            return slot

        def release(self, slot):
            if self.fail_release:
                raise OSError("the device is gone")
            self.taken.remove(slot)

    program = Program()
    return program, Qwen4SequenceResources(program, 2, 1024, 128)


def test_an_admission_whose_arbitration_fails_gives_everything_back():
    refuse = [True]

    def admitted(_length):
        if refuse:
            raise RuntimeError("no room for the caches")

    program, resources = _qwen4(Fake(admitted=admitted))
    for _ in range(3):                                      # more often than there are slots
        with pytest.raises(RuntimeError, match="no room for the caches"):
            resources.reserve_request(512)
    assert (program.taken, resources._page_limits, resources._index_limits, resources.statistics()["leased"]) == (set(), {}, {}, 0)
    refuse.clear()
    assert [resources.reserve_request(512), resources.reserve_request(512)] == [[0], [1]]       # the whole capacity


def test_a_slot_that_cannot_be_returned_is_never_given_again():
    program, resources = _qwen4(Fake(admitted=lambda _length: (_ for _ in ()).throw(RuntimeError("no room for the caches"))))
    pool, program.fail_release = SequenceStatePool(resources), True
    with pytest.raises(RuntimeError, match="no room for the caches") as caught:       # the first error, with what followed
        pool.allocate(512)
    assert "the device is gone" in " ".join(caught.value.__notes__)
    assert pool.lost == 1 and resources._page_limits == {0: 8}                        # its pages may still be in use
    program.fail_release, program.arbitration = False, None
    assert resources.reserve_request(512) == [1] and resources.reserve_request(64) == []


def test_the_execution_of_a_failed_release_keeps_its_slot():
    from shifter.recipes.shifter.qwen4_moe.cuda import Qwen4Execution

    def broken(slot):
        raise OSError("the device is gone")

    made = Fake(leased={0}, capacity=2, dflash2=None, program=Fake(release=broken, set_media=lambda *_: None, reset=lambda slot: None))
    with pytest.raises(OSError):
        Qwen4Execution.release(made, 0)
    assert Qwen4Execution.reserve(made) == 1 and Qwen4Execution.reserve(made) == -1


# ---- R06: interrupted exports ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("where", ["export_attention", "export_gdn", "export_ple", "export_index", "finish_export"])
def test_an_interrupted_export_leaves_the_next_one_whole(where):
    from shifter.recipes.shifter.qwen4_moe import sycl_checkpoint

    class Store:
        """As weights.cpp: between begin and finish the parts are only named, and an export that is under way refuses another."""
        open, named, fail = False, 0, None

        def begin_export(self):
            assert not self.open
            self.open = True

        def part(self, name, size):
            if self.fail == name:
                raise RuntimeError(f"{name} failed")
            self.named += 1
            return bytes(size)

        def finish_export(self):
            self.open = False
            self.part("finish_export", 0)
            self.named = 0

        def abort_export(self):
            self.open, self.named = False, 0

        export_attention = lambda self, state, first, last: self.part("export_attention", last - first)
        export_gdn = lambda self, state, slot: self.part("export_gdn", 8)
        export_ple = lambda self, state, slot: self.part("export_ple", 4)
        export_index = lambda self, index, last: self.part("export_index", last)

    store = Store()
    program = Fake(positions=[5], weights=Fake(device=store), config={"num_key_value_heads": 2}, _kept_prefix={}, _ple="ple", _history=[(4, 5)],
                   _gdn_layers={0: (Fake(sequence_bytes=8), None)}, _attn_states={(1, 0): ("kv", "index")})
    store.fail = where
    with pytest.raises(RuntimeError, match=where):
        sycl_checkpoint.save(program, 0, MIB * 64)
    assert not store.open and not store.named and not program._kept_prefix          # nothing partial is remembered
    store.fail = None
    kept = sycl_checkpoint.save(program, 0, MIB * 64)
    assert kept.position == 5 and kept.follows((1, 2, 3, 4, 5)) and not kept.follows((1, 2, 3, 5, 5))
    assert sum(size for _, size in kept.storage()) == kept.size_bytes
    whole, fresh = sycl_checkpoint.measured_bytes(program, 0)
    assert whole - fresh == 5                                                       # its keys are shared by the next one
    # The recurrent states above have nothing but a size: measuring happens while the rollback of the last round may still be due, and must not apply it.


# ---- R08: rollback and isolation -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("where", ["step", "completion"])
@pytest.mark.parametrize("truncates", [False, True, "fails"])
def test_a_failed_step_ends_its_batch_alone_and_its_slots_are_clean(where, truncates):
    """After part of the work ran. A resource that cannot truncate is safe as well: its sequences end and the next lease starts afresh."""
    state, other = EchoState(capacity=2), EchoState(capacity=1)
    if truncates:
        def truncate(slot, start):
            if truncates == "fails":
                raise OSError("no such row")
            del state.texts[slot][start:]
        state.truncate = truncate
    broken, sound = serve(Echo(state)), serve(Echo(other), name="sound")
    scheduler = ContinuousBatchScheduler([broken, sound])
    state.fail[where] = 9
    with scheduler._condition:
        requests = [scheduler.submit(broken, [first, 2, 3], policy(12)) for first in (1, 4)]
        neighbour = scheduler.submit(sound, [5, 6], policy(30))
    ends = [ended(request)[1] for request in requests]
    assert any(end.status is RequestStatus.FAILED for end in ends)
    assert all(f"{where} failed" in str(end.error) for end in ends if end.error)
    assert ended(neighbour)[0] == answer([5, 6], 30)
    again = [scheduler.submit(broken, [first, 2, 3], policy(12)) for first in (7, 8)]
    for first, request in zip((7, 8), again):
        assert ended(request)[0] == answer([first, 2, 3], 12)
    scheduler.close()
    one_end(*requests, neighbour, *again)
    assert not state.live and not other.live


@pytest.mark.parametrize("method", ["ordinary", "tree"])
def test_a_slot_whose_release_fails_is_lost_and_everybody_gets_an_end(method):
    state = EchoState(capacity=2)
    execution = Echo(state, EchoDrafting(state, **METHODS[method]) if METHODS[method] else None)
    model = serve(execution)
    scheduler = ContinuousBatchScheduler([model])
    state.fail["release"] = 0
    first = scheduler.submit(model, [1, 2], policy(3))
    assert ended(first)[0] == answer([1, 2], 3)
    requests = [scheduler.submit(model, [first, 2], policy(5)) for first in range(3, 8)]      # one slot serves them all
    for number, request in enumerate(requests, 3):
        assert ended(request)[0] == answer([number, 2], 5)
    assert scheduler._lanes[id(execution)].state_pool.lost == 1 and len(set(state.released)) == 1
    state.fail["release"] = 0
    assert ended(scheduler.submit(model, [1, 2], policy(3)))[1].status is RequestStatus.COMPLETED
    refused = scheduler.submit(model, [1, 2], policy(3))
    assert ended(refused)[1].status is RequestStatus.FAILED
    scheduler.close()
    one_end(first, *requests, refused)


def test_a_request_cancelled_in_its_verification_leaves_a_clean_slot():
    state = EchoState(capacity=1)
    drafting = EchoDrafting(state, depth=4, tree=True)
    model = serve(Echo(state, drafting), checkpoints={"boundaries": ["prefill_end"]})
    scheduler = ContinuousBatchScheduler([model])
    entered, resume, verify = threading.Event(), threading.Event(), EchoSession.verify

    def slow(session, proposal):
        found = verify(session, proposal)
        if not entered.is_set():
            entered.set()
            assert resume.wait(5)
        return found

    drafting.admit = lambda slot: Slow(drafting, slot)
    Slow = type("Slow", (EchoSession,), {"verify": slow})
    first = scheduler.submit(model, [1, 2, 3], policy(20))
    assert entered.wait(5)
    scheduler.cancel(first)
    resume.set()
    assert ended(first)[1].status is RequestStatus.CANCELLED
    second = scheduler.submit(model, [1, 2, 3, 4], policy(20))
    assert ended(second)[0] == answer([1, 2, 3, 4], 20) and second.cached_prompt_tokens == 3
    scheduler.close()
    one_end(first, second)
    assert not state.live


# ---- R01: mandatory memory whatever comes first ----------------------------------------------------------------------------

MANDATORY = {"target head": 3, "index": 2, "drafter and its rings": 4, "workspace": 2, "vision": 5}


class Cache:
    """An elastic region (experts, the window of a streamed KV): it takes all it is offered and knows nothing of what loads next."""

    def __init__(self, account, value):
        self.account, self.value, self.held = account, value, account.minimum
        account.bind(lambda: self.held)

    def offer(self, _pool):
        return Offer(current=self.account.reserved, minimum=self.account.minimum, wanted=100, gain_per_byte=self.value, loss_per_byte=self.value)

    def release(self, _pool, size):
        self.held -= size
        return size

    def granted(self, _pool):
        self.held = self.account.reserved


@pytest.mark.parametrize("tiered", [True, False], ids=["experts give way", "resident experts"])
@pytest.mark.parametrize("missing", [0, 1])
def test_promised_memory_does_not_depend_on_what_loads_first(tiered, missing):
    """Every order of the mandatory parts, with the caches filling the card after each. A plan that fits holds all of them; one that is a unit short
    refuses one part, and what was there before is as it was."""
    fixed = 0 if tiered else 6
    limit = sum(MANDATORY.values()) + 2 + (3 if tiered else 0) + fixed - missing
    for order in itertools.permutations(MANDATORY):
        memory = MemoryManager(0, {"card": limit})
        [weights, window, experts] = memory.reserve([Claim("m", "weights", "card", fixed), Claim("m", "KV window", "card", 2),
                                                     Claim("m", "experts", "card", 3 if tiered else 0)])
        arbiter, pool = Arbiter(memory), memory.pool("card")
        caches = [Cache(window, 1), *([Cache(experts, 2)] if tiered else [])]
        for name, cache in zip(("KV window", "experts"), caches):
            arbiter.register(name, cache, cache.account)
        granted, refused = {}, []
        for name in order:
            arbiter.balance("card")
            assert pool.free == 0                       # the caches hold everything that nobody asked for yet
            before = pool.free, [cache.held for cache in caches]
            try:
                arbiter.require("card", MANDATORY[name])
                [granted[name]] = memory.reserve([Claim("m", name, "card", MANDATORY[name])])
            except MemoryLimitError:
                refused.append(name)
                assert (pool.free, [cache.held for cache in caches]) == before          # nothing moved for a part that cannot fit
        assert refused == list(order[len(order) - len(refused):]) and len(refused) == missing
        assert {name: account.reserved for name, account in granted.items()} == {name: MANDATORY[name] for name in order if name not in refused}
        assert all(cache.held >= cache.account.minimum for cache in caches) and memory.reconcile() == []
        for cache in caches:
            cache.account.bind(None)
        for account in (*granted.values(), weights, window, experts):
            account.close()
        assert pool.reserved == 0 and pool.free == limit


@pytest.mark.parametrize("free", [0, 1, 2, 5])
def test_a_region_below_its_minimum_comes_before_every_wish(free):
    """Four cards of 8 GB: the experts had less than their staging needs, and the arbiter took that as their minimum."""
    memory = MemoryManager(0, {"card": 20 + free})
    accounts = memory.reserve([Claim("m", name, "card", size) for name, size in (("weights", 10), ("experts", 1), ("window", 9))])
    arbiter = Arbiter(memory)

    class Region(Cache):
        def __init__(self, account, least, wanted, value):
            super().__init__(account, least)
            account.minimum, self.least, self.wanted, self.value = 0, least, wanted, value

        def offer(self, _pool):
            return Offer(current=self.account.reserved, minimum=self.least, wanted=self.wanted, gain_per_byte=self.value, loss_per_byte=self.value)

    experts, window = Region(accounts[1], 4, 4, 0.0), Region(accounts[2], 2, 30, 100.0)
    arbiter.register("experts", experts, accounts[1])
    arbiter.register("window", window, accounts[2])
    # Three units are owed to the experts, so a new claim gets what is free or can be given beyond them, and no more.
    with pytest.raises(MemoryLimitError):
        arbiter.require("card", 7 - 3 + free + 1)
    assert (experts.account.reserved, window.account.reserved) == (1, 9)
    arbiter.balance("card")
    assert experts.held == 4 and window.held == 9 + free - 3 and memory.pool("card").free == 0
    arbiter.require("card", window.held - 2)
    assert (experts.held, window.held) == (4, 2) and memory.reconcile() == []


def test_a_placement_that_cannot_keep_its_promises_makes_way_for_a_smaller_one():
    """RTX 5090, SQ6, 30 GiB: the placement was accepted 133 MiB short, with nothing left that could give way, and the first long prompt failed.
    The check is in the loop of every recipe, not in one of them."""
    from shifter.recipes.types.memory.planner import (Backing, Bytes, CapacityError, Limits, MovableResource, PlacementOption, ResourceDeclaration,
                                                      prepare_first_fitting)

    options = PlacementOption("device", Backing.DEVICE, Bytes(8, 0)), PlacementOption("slots", Backing.HOST, Bytes(0, 8), True)
    declared = ResourceDeclaration(Bytes(1, 0), (MovableResource("experts", 8, 0, True, options, False),))
    closed, short = [], {"device": 133 * MIB, "slots": 0}

    def attempt(candidate):
        budget.region_shortfall = lambda: (short[candidate.binding("experts")], "index 0 MiB held of 133 MiB needed")
        return Fake(close=lambda: closed.append(candidate.binding("experts")))
    budget = Fake()
    _, placed = prepare_first_fitting(declared, Limits(Bytes(100, 100), True, False), attempt, budget=budget)
    assert placed.plan.binding("experts") == "slots" and closed == ["device"]
    assert "133 MiB of GPU memory are missing" in placed.refused[0] and "index" in placed.refused[0]
    short["slots"] = 1
    with pytest.raises(CapacityError, match="1 MiB of GPU memory"):
        prepare_first_fitting(declared, Limits(Bytes(100, 100), True, False), attempt, budget=budget)
    assert closed == ["device", "device", "slots"]


# ---- The same through the wrapper of every shipped recipe, where an unknown error in a step quarantines the preparation (third independent review) ----

class Prepared:
    """Echo as a recipe hands it over: `SharedPreparedRecipe` decides what a failure reaches."""

    context_size = 256

    def __init__(self, state):
        self.inner, self.resources = Echo(state), state

    def capabilities(self, mode):
        return {}

    def execute_batch(self, batch, mode):
        return self.inner.execute_batch(batch)

    def close(self):
        pass


def prepared(state, checkpoints=None):
    from shifter.recipes.prepared import prepare_execution

    owner = prepare_execution(Prepared(state), {"mode": None})
    model = serve(owner.bind("mode"), checkpoints=checkpoints)
    return owner, model, ContinuousBatchScheduler([model])


@pytest.mark.parametrize("where", ["snapshot", "step"])
def test_a_whole_answer_stays_whole_when_its_state_cannot_be_kept(where):
    state = EchoState(capacity=1)
    owner, model, scheduler = prepared(state, {"boundaries": ["turn_end"]})
    state.fail[where] = 0 if where == "snapshot" else 5         # the prompt's three tokens, two of the answer; the last one is read for the state alone
    request = scheduler.submit(model, [1, 2, 3], policy(3))
    tokens, end = ended(request)
    assert tokens == answer([1, 2, 3], 3) and end.status is RequestStatus.COMPLETED
    until(lambda: owner.quarantined)                            # an unknown error of the device: refused from here on, not hung
    scheduler.close()
    assert scheduler.prefixes.retained_bytes() == 0 and not state.live
    one_end(request)


def test_an_admission_that_gave_everything_back_disturbs_nobody():
    state = EchoState(capacity=2)
    owner, model, scheduler = prepared(state)
    state.hold = 5, 8
    good = scheduler.submit(model, [5, 6, 7], policy(150))
    until(lambda: not state.gate.is_set())
    reserve = state.reserve

    def refuse(count):
        state.reserve = reserve
        raise MemoryLimitError("no room for the caches")

    state.reserve = refuse
    bad = scheduler.submit(model, [1, 2], policy(3))
    state.gate.set()
    assert "no room for the caches" in str(ended(bad)[1].error)
    assert ended(good)[0] == answer([5, 6, 7], 150) and owner.health()["status"] == "ready"
    assert ended(scheduler.submit(model, [1, 2], policy(3)))[0] == answer([1, 2], 3)
    scheduler.close()


def test_a_failed_restore_leaves_the_other_sequences_of_an_intel_program_alone():
    from shifter.recipes.shifter.qwen4_moe import sycl_checkpoint

    def broken(*_args):
        raise RuntimeError("the copy failed")

    program = Fake(positions=[9, 0], _history=[(8, 9), ()], _failed=False, _kept_prefix={}, weights=Fake(device=Fake(_import_prefill=broken)),
                   _gdn_entry=lambda layer: (Fake(_prefill_buffers=lambda slot: [(0, 0, 0, 6)]), None))
    kept = sycl_checkpoint.Checkpoint(5, 8, {0: b"S" * 8}, b"", (), {}, (4, 5))
    with pytest.raises(RuntimeError, match="the copy failed"):
        sycl_checkpoint.restore(program, 1, kept)
    assert not program._failed and program.positions == [9, 0] and program._history[1] == () and not program._kept_prefix


def test_an_intel_state_that_ram_cannot_hold_is_not_kept(monkeypatch):
    import threading as threads

    from shifter.recipes.shifter.qwen4_moe import sycl_checkpoint
    from shifter.recipes.shifter.qwen4_moe.sycl import SyclExecution

    def full(*_args):
        raise MemoryError

    monkeypatch.setattr(sycl_checkpoint, "save", full)
    nothing = lambda *_args: None
    execution = Fake(_lock=threads.RLock(), _follower=nothing, checkpoint_byte_budget=MIB,
                     program=Fake(_lock=threads.RLock(), cancel_ahead=nothing, settle_drafter=nothing, flush_restores=nothing))
    assert SyclExecution.snapshot(execution, 0) is None


# ---- R11: whatever ends the worker, everybody gets an answer ----------------------------------------------------------------

class Boom(BaseException):
    """Outside every handler of a step."""


@pytest.mark.parametrize("where", ["at start", "while serving"])
def test_a_round_log_that_cannot_be_written_is_only_a_lost_log(where, tmp_path, monkeypatch, caplog):
    path = tmp_path / "missing" / "log" if where == "at start" else tmp_path / "log"
    monkeypatch.setenv("SHIFTER_ROUND_LOG", str(path))
    scheduler = ContinuousBatchScheduler([row := serve(Echo(EchoState()))])
    try:
        if where == "while serving":
            assert ended(scheduler.submit(row, [1, 2], policy(3)))[0] == answer([1, 2], 3)
            until(lambda: path.read_text())
            path.unlink(); path.mkdir()                 # the next write fails
        for prompt in ([3, 4], [5, 6]):
            assert ended(scheduler.submit(row, prompt, policy(5)))[0] == answer(prompt, 5)
        until(lambda: scheduler._rounds.failure is not None)
        assert scheduler.health() == {"status": "ready"} and not scheduler._rounds.events
        assert sum("serving goes on" in record.message for record in caplog.records) == 1
    finally:
        scheduler.close()


def test_a_round_log_that_is_never_written_stays_bounded(tmp_path, monkeypatch):
    from shifter.runtime import round_log
    monkeypatch.setattr(round_log, "MOST_EVENTS", 3)
    log = round_log.RoundLog(tmp_path / "log")
    for _ in range(10):
        log.commit(0, None, 0, 1)
    assert len(log.events) == 3
    log.flush()
    assert (tmp_path / "log").read_text().splitlines()[-1] == '["dropped", 7]'


def test_a_worker_that_dies_answers_everybody_and_the_service_says_so(monkeypatch):
    from shifter.runtime.scheduler import SchedulerUnavailable
    from shifter.runtime.service import InferenceService
    from shifter.server.http import _execution_error

    state = EchoState(capacity=1)
    state.hold = (1, 2)
    execution = Echo(state)
    service = InferenceService([row := serve(execution)])
    scheduler = service.scheduler
    done = scheduler.submit(row, [9, 9], policy(2))
    assert ended(done)[1].status is RequestStatus.COMPLETED
    active = scheduler.submit(row, [1, 2], policy(20))
    until(lambda: not state.gate.is_set())
    queued = [scheduler.submit(row, [n], policy(4)) for n in range(3, 6)]
    task = scheduler.between_steps(lambda: None)
    reader = []
    thread = threading.Thread(target=lambda: reader.append(pytest.raises(SchedulerUnavailable, list, scheduler.generate(queued[0]))))
    thread.start()
    monkeypatch.setattr(scheduler, "_release_terminal", lambda lane: (_ for _ in ()).throw(Boom("lost")))
    # Requests that race with the end are refused, or get their end like the others.
    raced, stop = [], threading.Event()

    def race():
        while not stop.is_set():
            try:
                raced.append(scheduler.submit(row, [7], policy(1)))
            except SchedulerUnavailable:
                return
            time.sleep(0)
    racer = threading.Thread(target=race)
    racer.start()
    state.gate.set()
    until(lambda: scheduler.health()["status"] == "failed")
    racer.join(5); stop.set(); thread.join(5)
    assert not racer.is_alive() and not thread.is_alive() and "lost" in str(reader[0].value)
    ends = [ended(request) for request in (active, *queued[1:], *raced)]
    assert all(end.status is RequestStatus.FAILED and isinstance(end.error, SchedulerUnavailable) for _, end in ends)
    one_end(done, active, *queued, *raced)
    assert isinstance(task.exception(timeout=5), SchedulerUnavailable)
    with pytest.raises(SchedulerUnavailable) as refused:
        scheduler.submit(row, [1], policy(1))
    assert _execution_error(refused.value).status == 503
    with pytest.raises(SchedulerUnavailable):
        scheduler.between_steps(lambda: None)
    assert service.status == "unavailable" and "lost" in service.scheduler.snapshot()["health"]["error"]
    assert state.live == {0} and any(isinstance(error, Boom) for error in execution.recorded)     # what the card may still use stays taken
    execution.close = lambda: None
    scheduler.close()


def test_work_between_steps_whose_caller_gave_up_disturbs_nobody():
    scheduler = ContinuousBatchScheduler([row := serve(Echo(EchoState()))])
    entered, go = threading.Event(), threading.Event()

    def slow():
        entered.set()
        assert go.wait(5)
        return 1
    try:
        first, second = scheduler.between_steps(slow), scheduler.between_steps(lambda: 2)
        assert entered.wait(5)
        assert first.cancel() and second.cancel()       # one while it runs, one before
        go.set()
        assert scheduler.between_steps(lambda: 3).result(5) == 3
        assert ended(scheduler.submit(row, [1, 2], policy(3)))[0] == answer([1, 2], 3)
    finally:
        go.set()
        scheduler.close()


def test_a_step_that_never_returns_is_reported_and_nothing_is_released():
    from shifter.runtime.scheduler import SchedulerStalled
    state = EchoState()
    state.hold = (1, 2)
    scheduler = ContinuousBatchScheduler([row := serve(Echo(state))], stall_seconds=.2)
    request = scheduler.submit(row, [1, 2], policy(3))
    until(lambda: scheduler.health()["status"] == "stalled")
    with pytest.raises(SchedulerStalled, match="end the process"):
        scheduler.close()
    assert len(state.live) == 1 and not request.terminal
    state.gate.set()                                    # it did return: the answer is whole, and closing works
    assert ended(request)[0] == answer([1, 2], 3)
    scheduler.close()
    assert not state.live


def test_a_service_whose_every_model_is_quarantined_is_not_healthy():
    from shifter.runtime.service import InferenceService
    first, second = Echo(EchoState()), Echo(EchoState())
    for execution in (first, second):
        execution.health = lambda e=execution: {"status": "quarantined" if e.broken else "ready"}
        execution.close = lambda: None
    service = InferenceService([serve(first, name="a"), serve(second, name="b")])
    first.broken = OSError("lost")
    assert service.status == "ok"
    second.broken = OSError("lost")
    assert service.status == "unavailable"
    service.close()


def test_overlapped_rounds_are_progress_and_a_round_that_hangs_is_not(monkeypatch):
    """One call of the scheduler's loop keeps two groups of sequences in flight for as long as nothing else comes in: minutes."""
    from collections import deque
    from shifter.runtime.scheduler import SchedulerStalled

    scheduler = ContinuousBatchScheduler([row := serve(Echo(EchoState()))], stall_seconds=.25)
    hang, hanging, statuses, rounds = threading.Event(), threading.Event(), [], []
    groups = [Fake(requests=[n], handle=Fake(future=Fake(result=lambda: None))) for n in range(2)]
    waiting = deque(groups)
    lane = Fake(speculation=Fake(overlap_cohorts=2, flush_rounds=lambda: None, abandon_rounds=lambda: None))
    work = Fake(requests=[0, 1])

    def finish(_lane, _round, _uncommitted):
        if len(rounds) == 12:
            hanging.set()
            assert hang.wait(10)
        time.sleep(.05)                 # twelve of them take more than twice the limit
        statuses.append(scheduler.health()["status"])
        rounds.append(1)
    monkeypatch.setattr(scheduler, "_begin_round", lambda _lane, _requests: waiting.popleft() if waiting else groups[0])
    monkeypatch.setattr(scheduler, "_finish_round", finish)
    monkeypatch.setattr(scheduler, "_overlap_continues", lambda *_: len(rounds) < 14)
    task = scheduler.between_steps(lambda: scheduler._execute_overlapped(lane, work))       # on the scheduler's own thread
    assert hanging.wait(10)
    assert statuses == ["ready"] * 12
    until(lambda: scheduler.health()["status"] == "stalled")
    with pytest.raises(SchedulerStalled):
        scheduler.check_progress()
    hang.set()
    assert task.result(10) is True
    until(lambda: scheduler.health()["status"] == "ready")
    assert ended(scheduler.submit(row, [1, 2], policy(3)))[0] == answer([1, 2], 3)
    scheduler.close()
