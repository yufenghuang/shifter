"""Whatever fails while something is built or closed: every part is released once or kept, and the first error is told."""
import gc
from types import SimpleNamespace
import weakref

import pytest

from shifter.recipes.prepared import SharedPreparedRecipe
from shifter.recipes.split import prepare as staged
from shifter.runtime.budgets import BudgetEngine, Instance
from shifter.runtime.cleanup import Resources, abandoned
from test_budget_engine import G, Owner, Plan, Recipe, declaration
from test_memory_ledger import FakeNative
from test_stage_chain import build
from test_synthetic_engine import PROMPTS, Engine, finished, known, answers  # noqa: F401


class Part:
    def __init__(self, log, name, fails=0):
        self.log, self.name, self.fails = log, name, fails

    def close(self):
        self.log.append(self.name)
        if self.fails:
            self.fails -= 1
            raise OSError(f"{self.name} is still in use")


def test_a_failed_construction_releases_the_rest_and_keeps_what_it_cannot():
    log = []
    with pytest.raises(ValueError, match="third stage") as failure:
        with Resources() as built:
            for name, fails in (("a", 0), ("b", 1), ("c", 0)):
                built.callback(Part(log, name, fails).close)
            raise ValueError("the third stage does not load")
    assert log == ["c", "b", "a"] and "b is still in use" in failure.value.__notes__[0]
    [kept] = abandoned()
    kept.close()
    assert log == ["c", "b", "a", "b"] and not abandoned()
    kept.close()
    assert len(log) == 4


def test_what_was_built_owns_its_parts():
    log = []
    with Resources() as built:
        built.callback(Part(log, "a").close)
        built.callback(Part(log, "b", 1).close)
        built.keep()
    assert not log
    with pytest.raises(OSError):
        built.close()
    built.close()
    built.close()
    assert log == ["b", "a", "b"]


@pytest.mark.parametrize("broken_close", [False, True])
def test_a_stage_that_does_not_prepare_releases_the_earlier_ones_with_their_grants(broken_close):
    owners = []

    class Staged(Recipe):
        def prepare(self, plan, budget):
            owner = super().prepare(plan, budget)
            owners.append(owner)
            closing = owner.close

            def close():
                closing()
                if broken_close and owner is owners[1]:
                    raise OSError("a copy is still running")
            owner.closes, owner.close = [], lambda: (owner.closes.append(1), close())
            return owner
    engine = BudgetEngine({"cuda": FakeNative()})
    plans = [Plan(Staged(declaration(device=2 * G), use=G)) for _ in range(2)] + [Plan(Recipe(declaration(device=2 * G), fail=True))]
    with pytest.raises(RuntimeError, match="broken") as failure:
        engine.prepare(plans, lambda plan, index, budget: plan.recipe.prepare(plan, budget))
    assert [owner.closes for owner in owners] == [[1], [1]]
    charged = [account for pool in engine.memory.pools.values() for account in pool.accounts
               if account.region == "recipe" and account.measure is not None]
    if broken_close:
        assert any("still running" in text for text in failure.value.__notes__)
        assert len(charged) == 1 and charged[0].reserved >= G     # the uncertain one stays charged
        abandoned()[0]._closers.clear(), abandoned()[0].close()
    else:
        assert not charged and not abandoned()


def test_an_instance_that_cannot_be_settled_is_closed(monkeypatch):
    prepared = []
    monkeypatch.setattr(BudgetEngine, "_settle", lambda *args: (_ for _ in ()).throw(RuntimeError("no usage")))
    recipe = Recipe(declaration())

    def prepare(plan, index, budget):
        prepared.append(plan.recipe.prepare(plan, budget))
        return prepared[-1]
    with pytest.raises(RuntimeError, match="no usage"):
        BudgetEngine({"cuda": FakeNative()}).prepare([Plan(recipe)], prepare)
    assert prepared[0].closed


@pytest.mark.parametrize("breaks", ["bridge", "speculation", "execution", "wrapper", None])
@pytest.mark.parametrize("stuck", [False, True])
def test_a_staged_recipe_owns_its_stages_until_the_execution_exists(breaks, stuck, monkeypatch):
    """Everything between the first prepared stage and the finished execution may fail."""
    log = []
    fail = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError(f"no {breaks}"))     # noqa: E731
    instances = [Instance(SimpleNamespace(configuration={"batch_size": 8}), Part(log, name, int(stuck and name == "second")))
                 for name in ("first", "second")]
    for instance in instances:
        instance.owner.processor = None
    monkeypatch.setattr("shifter.runtime.budgets.BudgetEngine", lambda *a, **k: SimpleNamespace(prepare=lambda *a: instances, memory=None))

    def bridge(config, stages, elements, width, account, stack):
        stack.callback(Part(log, "bridge").close)
        return fail() if breaks == "bridge" else SimpleNamespace(max_rows=8, drain=lambda: None)
    monkeypatch.setattr(staged, "generic_bridge", bridge)
    monkeypatch.setattr(staged, "SpeculativeStages", fail)

    class Stage:
        def __init__(self, placement, owner, width):
            self.placement, self.program = placement, SimpleNamespace(weights=SimpleNamespace(cpu_expert_layers=()))
            self.diagnostics = SimpleNamespace(capabilities=lambda mode: {"kv_cache_dtype": "int8-protected"})
    monkeypatch.setattr(staged, "SyclStage", Stage)
    if breaks == "execution":
        monkeypatch.setattr(staged, "PackedStagedExecution", fail)
    if breaks == "wrapper":
        monkeypatch.setattr("shifter.recipes.prepared.SharedPreparedRecipe", fail)
    placement = SimpleNamespace(first_layer=0, stop_layer=1, host_bytes=0, device_uuid="a", backend="sycl")
    last = SimpleNamespace(configuration={"artifact_path": "", "batch_size": 8}, recipe=None)
    config = {"model": SimpleNamespace(set_media=None, head="head", drafting=None), "stages": [placement, placement], "stage_plans": [last, last],
              "resident_experts": True, "partial": False, "capacity": 2, "row_elements": 4, "context_size": 32, "batch_size": 8,
              "prefill_edge_width": None, "vocabulary": 16, "profile": {"layer_split": {}},
              "host_ledger": SimpleNamespace(limit=0, subgrant=lambda size: None),
              "speculation": {"declaration": SimpleNamespace(method="dflash2", beside_layer=None), "bytes": 1,
                              "card": SimpleNamespace(backend="sycl")} if breaks == "speculation" else None}
    plan = SimpleNamespace(configuration=config, modes={"default": None})
    if breaks is None:
        recipe = staged.prepare_split(plan)
        assert not log
        if stuck:
            with pytest.raises(OSError, match="second"):
                recipe.close()
            assert log == ["bridge", "second", "first"] and not recipe.closed
        recipe.close()
        recipe.close()
        assert log == ["bridge", "second", "first"] + ["second"] * stuck and recipe.closed
        return
    with pytest.raises(RuntimeError, match=f"no {breaks}") as failure:
        staged.prepare_split(plan)
    assert log[:3] == ["bridge", "second", "first"] and log.count("first") == log.count("bridge") == 1
    if stuck:
        assert "second is still in use" in failure.value.__notes__[0]
        for kept in abandoned():            # the wrapper closes the execution first, and leaving the block tried again
            kept.close()
    assert not abandoned() and log.count("second") == 1 + stuck


def test_a_chain_keeps_only_the_buffers_of_a_copy_that_may_still_run():
    execution, _ = build([2, 4], "abc")
    bridge = execution.bridge
    first, second = bridge.edges
    close, second.handoff.close = second.handoff.close, lambda: (_ for _ in ()).throw(OSError("still running"))
    with pytest.raises(OSError, match="still running"):
        execution.close()
    assert bridge.edges == [second] and bridge._buffers == [second.send_buffer, second.receive_buffer]
    assert first.send_buffer.handle is None and second.send_buffer.handle is not None
    second.handoff.close = close
    execution.close()
    assert not bridge.edges and not bridge._buffers


@pytest.mark.parametrize("where", ["verify", "commit", "draft_batch", "read_features"])
@pytest.mark.parametrize("count", [1, 2, 4])
def test_an_error_that_a_client_keeps_does_not_keep_the_closed_model(where, count, answers):  # noqa: F811
    engine = Engine(answers=known(answers))
    program, kernel = engine.backend.program, engine.kernels[0]
    owner = program.drafter if where == "draft_batch" else kernel
    kind, calls = type(owner), []

    def broken(self, *args, **options):
        calls.append(1)
        if len(calls) > 4:
            raise RuntimeError("injected")
        return getattr(kind, where)(self, *args, **options)
    owner.__class__ = type("Broken", (kind,), {where: broken})
    errors = [finished(request)[1].error for request in engine.submit(*PROMPTS[:count])]
    errors += [finished(request)[1].error for request in engine.submit(PROMPTS[0])]
    assert "injected" in str(errors[0]) and all(errors)
    engine.close()
    engine.recipe.close()
    parts = [weakref.ref(part) for part in (engine.backend, kernel, program, program.drafter)]
    del engine, program, kernel, owner
    gc.collect()
    assert [part() for part in parts] == [None] * 4
    assert any("Raised at" in text for text in errors[0].__notes__)         # still possible to debug


def test_closing_a_service_tries_every_owner():
    from shifter.runtime.service import InferenceService

    log = []
    service = InferenceService.__new__(InferenceService)
    service.__dict__.update(_lock=__import__("threading").RLock(), _closed=False, _draining=False, drained=lambda: True,
                            scheduler=SimpleNamespace(close=lambda: None), deployments={},
                            owners=[Part(log, "a", 1), Part(log, "b")])
    with pytest.raises(OSError, match="a is still in use"):
        service.close()
    assert log == ["a", "b"] and not service._closed
    service.close()
    assert service._closed


class OldError(OSError):
    """An error as Python 3.10 has it."""

    def __getattribute__(self, name):
        if name == "add_note":
            raise AttributeError(name)
        return super().__getattribute__(name)


@pytest.mark.parametrize("kind", [OSError, OldError])
def test_the_first_error_and_every_later_one_are_told_with_or_without_add_note(kind, caplog):
    log = []
    with pytest.raises(kind, match="does not load") as failure:
        with Resources() as built:
            for name in "ab":
                built.callback(Part(log, name, 1).close)
            raise kind("does not load")
    notes = failure.value.__notes__
    assert ["b is still" in notes[0], "a is still" in notes[1]] == [True, True] and len(notes) == 2
    assert kind is OSError or "a is still in use" in caplog.text        # Python 3.10 prints no notes
    for part in abandoned():
        part.close()
    assert log == ["b", "a", "b", "a"] and not abandoned()


@pytest.mark.parametrize("kind", [OSError, OldError])
def test_a_quarantined_model_closes_while_the_caller_keeps_the_error(kind, answers):    # noqa: F811
    engine = Engine(answers=known(answers))
    engine.kernels[0].run = lambda *args: (_ for _ in ()).throw(kind("device lost"))
    [request] = engine.submit(PROMPTS[0])
    kept = finished(request)[1].error
    engine.close()
    backend = weakref.ref(engine.backend)
    engine.recipe.close()
    assert engine.recipe.closed and "device lost" in str(kept)
    del engine, request
    gc.collect()
    assert backend() is None                    # the error the caller keeps holds no frame of the model
