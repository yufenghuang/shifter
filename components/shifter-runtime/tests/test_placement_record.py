from types import SimpleNamespace

from shifter.recipes.types.memory.planner import (
    Backing, Bytes, Placed, Placement, PlacementOption, Plan, Reason, Requirements,
)
from shifter.runtime.budgets import Instance
from shifter.runtime.service import InferenceService
from test_memory_ledger import FakeNative

G = 1 << 30


def test_placement_record_lists_budget_usage_requirements_and_bindings():
    option = PlacementOption("slots", Backing.HOST, Bytes(0, 18 * G), True)
    plan = Plan((Placement("trunk experts", option, "device", Reason.DEVICE_LIMIT),), Bytes(3 * G, 18 * G))
    budget = FakeNative.MemoryBudget(10 * G, 60 * G, True, False, None, None)
    owner = SimpleNamespace(cache_sizes=lambda: {"expert cache": 6 * G})
    reqs = Requirements(Bytes(3 * G, 18 * G), Bytes(24 * G, 18 * G), Bytes(2 * G, 0), True, False)
    record = Instance(object(), owner, 0, budget, reqs, Placed(plan, ["trunk experts=device: no room"])).record()
    assert record["placements"] == [{"resource": "trunk experts", "binding": "slots", "backing": "host",
                                     "preferred": "device", "reason": "VRAM budget"}]
    assert record["budget"]["device_limit"] == 10 * G
    assert record["requirements"]["floor"] == {"device": 3 * G, "host": 18 * G}
    assert record["caches"] == {"expert cache": 6 * G}
    assert record["refused"] == ["trunk experts=device: no room"]


def test_models_endpoint_carries_the_placement_and_binding_records():
    row = SimpleNamespace(id="m", logical_model="m", physical_model="p", recipe_id="r", context_size=8,
                          defaults={}, locks=set(), processor=object(), execution=SimpleNamespace())
    service = InferenceService.__new__(InferenceService)
    service.deployments, service.placements, service.created = {"m": row}, {"m": {"device": 0}}, 0
    service.bindings = {"m": {"kernels": {"linear": "native"}}}
    service._draining = service._closed = False
    (model,) = service.models()
    assert model["pquant"]["placement"] == {"device": 0}
    assert model["pquant"]["bindings"] == {"kernels": {"linear": "native"}}
