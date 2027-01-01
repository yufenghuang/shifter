from types import SimpleNamespace

import pytest

from shifter.recipes.contracts import (
    ExecutionQuarantinedError,
    LoadedExecution,
    PreparedRecipe,
    StepResult,
)
from shifter.recipes.contracts import OperationRefused
from shifter.recipes.prepared import SharedPreparedRecipe


class BackendExecution:
    context_size = 128

    def __init__(self):
        self.closed = 0
        self.calls = []
        self.resources = object()

    def execute_batch(self, batch, *, mode):
        self.calls.append(("batch", mode, batch))
        return StepResult([0], [1], 0.5)

    def capabilities(self, mode):
        return {"mode_independent": True, "selected": mode}

    def memory_statistics(self):
        return {"resident_bytes": 12}

    def tokenize(self, text):
        return [len(text)]

    def detokenize(self, tokens):
        return ",".join(map(str, tokens))

    def format_chat(self, messages, options):
        return str((messages, options))

    def is_eos(self, token):
        return token == 2

    def close(self):
        self.closed += 1


def test_prepared_recipe_binds_one_execution_per_mode_and_shares_resources():
    backend = BackendExecution()
    prepared = SharedPreparedRecipe(backend, {"int3": 3, "int6": 6})
    fast = prepared.bind("int3")
    quality = prepared.bind("int6")

    assert isinstance(prepared, PreparedRecipe)
    assert isinstance(fast, LoadedExecution)
    assert prepared.bind("int3") is fast
    assert fast is not quality
    assert fast.resources is quality.resources is backend.resources
    assert fast.mode == "int3"
    assert quality.mode == "int6"


def test_bound_execution_fixes_mode_for_batch():
    backend = BackendExecution()
    prepared = SharedPreparedRecipe(backend, {"int3": 3, "int6": 6})
    loaded = prepared.bind("int3")
    batch = object()

    assert loaded.execute_batch(batch).tokens == [1]
    assert backend.calls == [
        ("batch", "int3", batch),
    ]


def test_prepared_recipe_rejects_unknown_modes_and_owns_cleanup_once():
    backend = BackendExecution()
    prepared = SharedPreparedRecipe(backend, {"default": None})
    with pytest.raises(ValueError, match="unknown prepared recipe mode"):
        prepared.bind("other")

    loaded = prepared.bind("default")
    loaded.close()
    assert backend.closed == 0
    prepared.close()
    prepared.close()
    assert backend.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        prepared.bind("default")


def test_bound_execution_reports_preparation_memory_and_capabilities():
    backend = BackendExecution()
    prepared = SharedPreparedRecipe(backend, {"int3": 3})
    loaded = prepared.bind("int3")

    assert prepared.memory_statistics() == {"resident_bytes": 12}
    assert loaded.memory_statistics() == {"resident_bytes": 12}
    assert loaded.capabilities() == {"mode_independent": True, "selected": "int3"}
    assert loaded.preparation_identity == id(prepared)


class Marked(BackendExecution):
    """Refuses its first ``refusals`` steps, before or after the step began."""

    def __init__(self, error, begins=False, refusals=1, spare=()):
        super().__init__()
        self.error, self.begins, self.refusals, self.spare = error, begins, refusals, list(spare)
        self.begun = self.calls = 0
        self.work_mark = lambda: self.begun

    def execute_batch(self, batch, *, mode):
        self.calls += 1
        if self.refusals:
            self.refusals -= 1
            self.begun += self.begins
            raise self.error
        self.begun += 1
        return "ran"

    def reclaim_memory(self):
        return bool(self.spare and self.spare.pop())


@pytest.mark.parametrize("error", [OperationRefused("too many rows"), ValueError("no such row"), TypeError("no number"), NotImplementedError("no kernel"),
                                   MemoryError("no room")])
@pytest.mark.parametrize("begins", [False, True])
def test_the_same_refusal_is_harmless_before_a_step_began_and_not_after(error, begins):
    prepared = SharedPreparedRecipe(Marked(type(error)(*error.args), begins), {"int3": 3, "int6": 6})
    execution = prepared.bind("int3")
    with pytest.raises(type(error)) as caught:
        execution.execute_batch(object())
    report = execution.failure_report(caught.value)
    assert (report.submitted, report.changed, report.harmless) == (begins, begins, not begins)
    assert report.refused == (not begins and isinstance(error, (OperationRefused, MemoryError)))        # the rest are defects: no other way hides them
    assert prepared.health()["status"] == prepared.bind("int6").health()["status"] == ("quarantined" if begins else "ready")


def test_a_refusal_proves_nothing_without_a_mark_and_a_defect_is_no_refusal():
    silent = Marked(ValueError("no such row"))
    silent.work_mark = None
    for backend in (silent, Marked(RuntimeError("the device failed"))):
        prepared = SharedPreparedRecipe(backend, {"int3": 3})
        with pytest.raises((ValueError, RuntimeError)):
            prepared.bind("int3").execute_batch(object())
        assert prepared.health()["status"] == "quarantined"


@pytest.mark.parametrize("refusals,spare,begins,calls,outcome", [
    (1, [True], False, 2, "memory retry"),              # something was released: the step runs
    (2, [True, True], False, 2, "memory retry failed"), # still no room: never a third time
    (1, [False], False, 1, None),                       # nothing to release
    (1, [True], True, 1, None)])                        # the step had begun
def test_a_step_short_of_memory_runs_once_more_at_most(refusals, spare, begins, calls, outcome):
    backend = Marked(MemoryError("no room"), begins, refusals, spare)
    prepared = SharedPreparedRecipe(backend, {"int3": 3})
    execution = prepared.bind("int3")
    if outcome == "memory retry":
        assert execution.execute_batch(object()) == "ran"
    else:
        with pytest.raises(MemoryError):
            execution.execute_batch(object())
    assert backend.calls == calls and dict(prepared.recoveries) == ({outcome: 1} if outcome else {})
    assert prepared.health()["status"] == ("quarantined" if begins else "ready")


def test_backend_failure_quarantines_only_its_shared_preparation():
    failed = BackendExecution()

    def crash(_batch, *, mode):
        raise RuntimeError(f"backend failed in {mode}")

    failed.execute_batch = crash
    prepared = SharedPreparedRecipe(failed, {"int3": 3, "int6": 6})
    other = SharedPreparedRecipe(BackendExecution(), {"default": None})

    with pytest.raises(RuntimeError, match="backend failed"):
        prepared.bind("int3").execute_batch(object())

    assert prepared.health()["status"] == "quarantined"
    assert "backend failed" in prepared.health()["reason"]
    with pytest.raises(ExecutionQuarantinedError, match="quarantined"):
        prepared.bind("int6").execute_batch(object())
    assert other.health()["status"] == "ready"
    assert other.bind("default").execute_batch(object()).tokens == [1]


def test_speculative_backend_failure_uses_the_same_quarantine_boundary():
    class Session:
        depth = 1
        vocabulary = 8

        def prefill(self, tokens):
            raise RuntimeError(f"draft failed for {tokens}")

        def close(self):
            pass

    class Speculation:
        depth = 1

        def admit(self, slot, mode):
            assert (slot, mode) == (2, "int3")
            return Session()

    backend = BackendExecution()
    backend.mtp = Speculation()
    prepared = SharedPreparedRecipe(backend, {"int3": 3})
    session = prepared.bind("int3").speculation().admit(2)

    with pytest.raises(RuntimeError, match="draft failed"):
        session.prefill([1])

    assert prepared.health()["status"] == "quarantined"


@pytest.mark.parametrize('combined',[False,True])
def test_prepared_session_preserves_combined_completion_or_composes_primitives(combined):
    calls=[];sampler=object();proposal=object();verification=object()
    class Session:
        depth=3;vocabulary=8
        def propose(self,pending,count,policy):
            calls.append(('propose',pending,count,policy));return proposal
        def verify(self,value):
            assert value is proposal;calls.append(('verify',));return verification
    class Combined(Session):
        def propose_verify(self,pending,count,policy):
            calls.append(('combined',pending,count,policy));return proposal,verification
    implementation=Combined() if combined else Session()
    class Speculation:
        depth=3
        def admit(self,slot,mode):return implementation
    backend=BackendExecution();backend.mtp=Speculation()
    prepared=SharedPreparedRecipe(backend,{'int3':3})
    bound=prepared.bind('int3').speculation().admit(2)
    assert bound.propose_verify(1,3,sampler)==(proposal,verification)
    assert calls==([('combined',1,3,sampler)] if combined else [('propose',1,3,sampler),('verify',)])


def test_combined_speculation_failure_preserves_preparation_quarantine():
    class Session:
        depth=3;vocabulary=8
        def propose_verify(self,*args):raise RuntimeError('combined execution failed')
    class Speculation:
        depth=3
        def admit(self,slot,mode):return Session()
    backend=BackendExecution();backend.mtp=Speculation()
    prepared=SharedPreparedRecipe(backend,{'int3':3})
    bound=prepared.bind('int3').speculation().admit(2)
    with pytest.raises(RuntimeError,match='combined execution failed'):
        bound.propose_verify(1,3,object())
    assert prepared.health()['status']=='quarantined'


@pytest.mark.parametrize('combined', [False, True])
def test_prepared_batch_preserves_native_sessions_and_optional_commit(combined):
    from shifter.recipes.prepared import BoundSpeculation
    calls = []
    proposal, verification = object(), object()
    class NativeSession:
        depth, vocabulary = 3, 8
        def propose(self, token, count, sampler):
            calls.append(('propose', token, count))
            return proposal
    class Speculation:
        depth, capacity = 3, 2
        def admit(self, slot, mode):
            return NativeSession()
        def verify_batch(self, sessions, proposals):
            assert all(isinstance(s, NativeSession) for s in sessions)
            calls.append(('verify',))
            return (verification,) * len(sessions)
        def commit_batch(self, sessions, checks, decisions):
            assert all(isinstance(s, NativeSession) for s in sessions)
            calls.append(('commit', decisions))
    implementation = Speculation()
    if combined:
        def operation(sessions, pending, counts, samplers):
            assert all(isinstance(s, NativeSession) for s in sessions)
            calls.append(('combined',))
            return (proposal,) * len(sessions), (verification,) * len(sessions)
        implementation.propose_verify_batch = operation
    backend = BackendExecution()
    prepared = SharedPreparedRecipe(backend, {'default': None})
    wrapped = BoundSpeculation(prepared.bind('default'), implementation)
    sessions = (wrapped.admit(0), wrapped.admit(1))
    proposals, checks = wrapped.propose_verify_batch(sessions, (1, 2), (3, 3), (None, None))
    assert proposals == (proposal, proposal) and checks == (verification, verification)
    assert [c[0] for c in calls] == (['combined'] if combined else ['propose', 'propose', 'verify'])
    assert wrapped.supports_batch_commit
    wrapped.commit_batch(sessions, checks, (([2], 0, True), None))
    assert calls[-1] == ('commit', (([2], 0, True), None))


def test_an_error_in_the_choice_of_a_token_is_not_the_execution_s():
    from shifter.recipes.contracts import BatchFailureScope
    from shifter.runtime.scheduler import _choosing

    backend = Marked(None, refusals=0)
    prepared = SharedPreparedRecipe(backend, {"int3": 3})
    execution = prepared.bind("int3")
    mark = execution.work_mark()
    execution.execute_batch(object())
    with pytest.raises(TypeError) as caught, _choosing:
        raise TypeError("no such policy")
    report = execution.failure_report(caught.value, mark)       # the step before it did run
    assert report.scope is BatchFailureScope.REQUEST and not report.harmless and not report.refused
    assert prepared.health()["status"] == "ready"
