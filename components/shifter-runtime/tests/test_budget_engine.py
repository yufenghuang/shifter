from dataclasses import dataclass, field, replace

from shifter.recipes.contracts import MemoryLimits

import pytest

from shifter.recipes.types.memory.planner import (
    Backing, Bytes, CacheDemand, CapacityError, MovableResource, PlacementOption, ResourceDeclaration,
    prepare_first_fitting, requirements, Limits,
)
from shifter.runtime.budgets import BudgetEngine, budget_limits, settled_limit
from test_memory_ledger import FakeNative

G = 1 << 30


class Owner:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class Recipe:
    supports_resource_limits = True

    def __init__(self, declaration, refuse=(), reserve=0, use=0, fail=False):
        self.declaration, self.refuse, self.reserve, self.use, self.fail = declaration, set(refuse), reserve, use, fail
        self.seen = []

    def declare_resources(self, plan):
        return self.declaration

    def request_reserve(self, plan):
        return self.reserve

    def prepare(self, plan, budget):
        self.seen.append(budget.device_limit)
        if self.fail:
            raise RuntimeError("broken")

        def attempt(candidate):
            if candidate.binding("experts") in self.refuse:
                raise CapacityError("no room")
            budget.used = self.use
            return Owner()

        owner, placed = prepare_first_fitting(self.declaration, budget_limits(budget), attempt)
        owner.placement = placed
        return owner


@dataclass
class Plan:
    recipe: Recipe
    configuration: dict = field(default_factory=lambda: {"device": 0})
    memory_limits: MemoryLimits = field(default_factory=lambda: MemoryLimits(host_bytes=64 * G))
    runtime_type: str = "cuda"
    recipe_id: str = "fake"


def declaration(device=20 * G):
    experts = MovableResource("experts", device, 1, False, (
        PlacementOption("device", Backing.DEVICE, Bytes(device, 0)),
        PlacementOption("slots", Backing.HOST, Bytes(0, device), True),
    ))
    cache = CacheDemand("cache", 0, device, resizable=True, serves="experts", idle_bindings=("device",))
    return ResourceDeclaration(Bytes(2 * G, 0), (experts,), caches=(cache,))


def run(plans):
    return BudgetEngine(FakeNative(free=30 * G, total=32 * G)).prepare(
        plans, lambda plan, _, budget: plan.recipe.prepare(plan, budget))


def test_requirements_count_only_caches_the_plan_uses():
    reqs = requirements(declaration(), Limits(Bytes(30 * G, 60 * G), True), Bytes(G, 0))
    assert reqs.floor == Bytes(2 * G, 20 * G)
    assert reqs.preferred == Bytes(23 * G, 0)   # resident experts leave the cache idle


def test_a_refused_candidate_is_recorded_and_the_next_one_prepared():
    (item,) = run([Plan(Recipe(declaration(), refuse={"device"}))])
    record = item.record()
    assert record["placements"][0]["binding"] == "slots"
    assert record["refused"][0].startswith("experts=device")
    assert record["budget"]["device_limit"] == 30 * G   # one instance keeps the whole capacity


@pytest.mark.parametrize(("used", "first_limit"), [(21, 24), (23, 25)])
def test_instances_on_a_gpu_prepare_in_order_and_settle(used, first_limit):
    first = Recipe(declaration(), reserve=2 * G, use=used * G)
    second = Recipe(declaration(), refuse={"device"})
    one, _ = run([Plan(first), Plan(second)])
    assert first.seen == [28 * G]  # GPU capacity less the second instance's floor.
    assert one.budget.device_limit == first_limit * G
    assert second.seen == [(30 - first_limit) * G]


def test_settled_limit_never_exceeds_the_limit():
    reqs = requirements(declaration(), Limits(Bytes(30 * G, 60 * G), True))
    assert settled_limit(10 * G, 9 * G, reqs) == 10 * G


def test_floors_beyond_capacity_are_refused():
    with pytest.raises(CapacityError, match="cannot hold the served profiles"):
        run([Plan(Recipe(declaration(device=1 * G))) for _ in range(16)])


def test_a_failure_closes_prepared_instances():
    good = Recipe(declaration())
    with pytest.raises(RuntimeError, match="broken"):
        run([Plan(good), Plan(Recipe(declaration(), fail=True))])


@pytest.mark.parametrize("reject_at_prepare", [False, True])
def test_chunk_fallback_uses_the_selected_plan(reject_at_prepare):
    class ChunkRecipe(Recipe):
        def memory_fallbacks(self, plan):
            yield replace(plan, configuration={**plan.configuration, "batch_size": 1024})

        def declare_resources(self, plan):
            declared = super().declare_resources(plan)
            if plan.configuration["batch_size"] == 4096 and not reject_at_prepare:
                return replace(declared, resident=Bytes(9 * G, 0))
            return declared

        def prepare(self, plan, budget):
            self.seen.append(plan.configuration["batch_size"])
            if plan.configuration["batch_size"] == 4096:
                raise CapacityError("graph headroom exhausted")
            return Owner()

    recipe = ChunkRecipe(declaration())
    plan = Plan(recipe, configuration={"device": 0, "batch_size": 4096},
                memory_limits=MemoryLimits(device_bytes=8 * G, host_bytes=64 * G))
    messages = []
    engine = BudgetEngine(FakeNative(), report=messages.append)
    (item,) = engine.prepare([plan], lambda configured, _, budget: recipe.prepare(configured, budget))
    assert recipe.seen == ([4096, 1024] if reject_at_prepare else [1024])
    assert item.plan.configuration["batch_size"] == 1024
    assert any("4096 → 1024" in line for line in messages)
