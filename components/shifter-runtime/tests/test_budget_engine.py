from dataclasses import dataclass, field, replace

from shifter.recipes.contracts import MemoryLimits

import pytest

from shifter.recipes.types.memory.planner import (
    Backing, Bytes, CacheDemand, CapacityError, MovableResource, PlacementOption, ResourceDeclaration,
    candidate_plans, prepare_first_fitting, requirements, Limits,
)
from shifter.runtime.memory import MemoryLimitError
from shifter.runtime.budgets import BudgetEngine, budget_limits, settled_limit
from test_memory_ledger import FakeNative


@pytest.fixture(autouse=True)
def host_memory(monkeypatch):
    """The plans here count on 64 GiB of RAM, whatever else runs on this machine."""
    monkeypatch.setattr("shifter.runtime.memory_ledger.model_memory", lambda: 64 << 30)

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
    return BudgetEngine({"cuda": FakeNative(free=30 * G, total=32 * G)}).prepare(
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


def test_a_limit_below_every_placement_is_refused_before_anything_is_prepared():
    recipe = Recipe(replace(declaration(), preparation=lambda bindings: 3 * G))
    with pytest.raises(CapacityError, match="needs at least 5.0 GiB of GPU memory, 4.0 GiB is usable"):
        BudgetEngine({"cuda": FakeNative(free=4 * G)}).prepare([Plan(recipe)], lambda plan, _, budget: recipe.prepare(plan, budget))
    assert recipe.seen == []


def test_a_failure_closes_prepared_instances():
    good = Recipe(declaration())
    with pytest.raises(RuntimeError, match="broken"):
        run([Plan(good), Plan(Recipe(declaration(), fail=True))])


@pytest.mark.parametrize("reject_at_prepare", [False, True])
def test_chunk_fallback_uses_the_selected_plan(reject_at_prepare):
    class ChunkRecipe(Recipe):
        def memory_candidates(self, plan):
            yield plan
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
    engine = BudgetEngine({"cuda": FakeNative()}, report=messages.append)
    (item,) = engine.prepare([plan], lambda configured, _, budget: recipe.prepare(configured, budget))
    assert recipe.seen == ([4096, 1024] if reject_at_prepare else [1024])
    assert item.plan.configuration["batch_size"] == 1024
    assert any("4096 → 1024" in line for line in messages)


def test_an_automatic_chunk_narrows_before_the_experts_leave_the_gpu():
    from shifter.recipes.shifter.qwen4_moe.cuda import RECIPE

    def order(**changes):
        config = {"batch_size": 4096, "auto_prefill": True, "expert_placement": "auto", "replay_placements": {}, **changes}
        return [(p.configuration["batch_size"], p.configuration["replay_placements"].get("trunk experts"))
                for p in RECIPE.memory_candidates(Plan(RECIPE, configuration=config))]

    widths = (4096, 2048, 1024, 128)
    anywhere = [(w, None) for w in widths]
    assert order() == [*((w, "device") for w in widths[:3]), *anywhere]
    assert order(expert_placement="slots") == anywhere
    # the launch still has a shorter context to try: that comes before slower prompts
    assert order(least_prompt_chunk=2048) == [*((w, "device") for w in widths[:2]), *anywhere[:2]]
    assert order(auto_prefill=False) == [(4096, None), (1024, None)]
    assert order(auto_prefill=False, batch_size=1024) == [(1024, None)]
    assert order(batch_size=8192) == [*((w, "device") for w in (8192, *widths[:3])), *((w, None) for w in (8192, *widths))]


@pytest.mark.parametrize("drafter", [0, 300])
def test_experts_in_ram_need_their_staging_pools_on_the_card(monkeypatch, drafter):
    """The engine once refused such a plan only after it had read every weight, and then tried the next prompt chunk the same way."""
    from shifter.recipes.shifter.qwen4_moe import cuda, cuda_block_drafter

    M = 1 << 20
    size = {name: value * M for name, value in dict(
        fixed_host=300, engram=11000, experts=15000, resident=18000, workspace=900, file_staging=400, expert_staging=800, ingress=1,
        staging_chunk=2, kv_tables=1, kv_page=1, kv_context=160, request_reserve=2048, linear_state=60, draft_state=80, headroom=16,
        graph_budget=128).items()}
    monkeypatch.setattr(cuda.Qwen4MoeRecipe, "_sizes", lambda self, plan: size)
    monkeypatch.setattr(cuda_block_drafter, "block_drafter_bytes", lambda *args, **options: drafter * M)
    config = dict(expert_placement="slots", kv_placement="", capacity=1, mtp_depth=0, file_engram=False, host_engram_required=True,
                  elastic_workspace=False, tier_mtp_experts=False, vram_headroom_mib=0, cuda_graphs=False, expert_ram_mib=0,
                  replay_placements={}, dflash2=drafter and {"draft_model": "drafter.gguf", "overrides": {}})
    declared = cuda.RECIPE.declare_resources(Plan(cuda.RECIPE, configuration=config))

    def kv(device):
        return [p.binding("sparse KV") for p in candidate_plans(declared, Limits(Bytes(device * M, 64 * G), True))]

    loaded = 3000 + 900 + 1 + 60 + 80 + 800         # fixed weights, workspace, tables, state and pools
    automatic, resident = loaded + 2048, loaded + 160 + max(16, drafter and drafter + 80)       # and the drafter's feature ring
    assert kv(automatic) == ["", "device"] and kv(automatic - 1) == ["device"] == kv(resident) and kv(resident - 1) == []
    size.pop("expert_staging")                      # a backend that does not name the pools: planned as before
    assert declared.preparation({"trunk experts": "slots", "sparse KV": "", "Engram": "host"}) == 0


def test_only_the_whole_narrow_pass_on_hip_takes_prompts_of_8192_tokens_at_once():
    from shifter.recipes.shifter.qwen4_moe import cuda, hip

    assert [hip.RECIPE.prompt_chunk({"narrow_pass": n} if n else {}) for n in (0, 1, 2)] == [4096, 4096, 8192]
    assert cuda.RECIPE.prompt_chunk({"narrow_pass": 2}) == 4096


def test_sycl_and_cuda_use_the_same_physical_device_and_host_accounts(monkeypatch):
    uuid = "0123456789abcdef0123456789abcdef"
    monkeypatch.setattr("shifter.recipes.types.cuda.devices.cuda_device_uuids", lambda: (uuid,))
    native = FakeNative()
    native.device_memory_room = lambda requested: 28 * G

    class SyclRecipe:
        @staticmethod
        def sycl_memory_backend():
            return native

    limits = MemoryLimits(device_bytes=16 * G, host_bytes=8 * G)
    sycl = Plan(SyclRecipe(), {"device_uuid": uuid}, limits, "sycl")
    cuda = Plan(Recipe(declaration(device=10 * G)), memory_limits=limits)
    first, middle, last = BudgetEngine({"cuda": native}).prepare([sycl, cuda, sycl], lambda *_: Owner())
    assert first.plan.configuration["host_ledger"] is middle.budget.host_ledger
    assert first.plan.configuration["host_ledger"] is last.plan.configuration["host_ledger"]
    assert first.plan.configuration["device_ledger"] is middle.budget.device_ledger.shared_account
    assert first.plan.configuration["device_ledger"] is last.plan.configuration["device_ledger"]
    assert first.plan.configuration["device_ledger"].limit == 16 * G


@pytest.mark.parametrize("copies", [2, 3])
def test_stages_of_one_execution_divide_the_surplus(copies):
    """Each stage wants more than its share, so none may leave a later one at its floor."""
    stages = [Recipe(declaration(), refuse={"device"}, use=40 * G) for _ in range(copies)]
    items = BudgetEngine({"cuda": FakeNative(free=30 * G, total=32 * G)}, divide_surplus=True).prepare(
        [Plan(stage) for stage in stages], lambda plan, _, budget: plan.recipe.prepare(plan, budget))
    limits = [item.budget.device_limit for item in items]
    assert sum(limits) <= 30 * G
    assert min(limits) >= 30 * G // copies - 2


def test_stages_that_fit_are_not_limited():
    small = declaration(device=4 * G)
    first = Recipe(small, use=6 * G)
    BudgetEngine({"cuda": FakeNative(free=30 * G, total=32 * G)}, divide_surplus=True).prepare(
        [Plan(first), Plan(Recipe(small, use=6 * G))], lambda plan, _, budget: plan.recipe.prepare(plan, budget))
    assert first.seen == [28 * G]


def test_native_budgets_are_sized_from_one_account_each():
    first, second = Recipe(declaration(), reserve=2 * G, use=21 * G), Recipe(declaration(), refuse={"device"}, use=G)
    engine = BudgetEngine({"cuda": FakeNative(free=30 * G, total=32 * G)})
    items = engine.prepare([Plan(first), Plan(second)], lambda plan, _, budget: plan.recipe.prepare(plan, budget))
    pool = engine.memory.pools["cuda:0"]
    assert [account.reserved for account in pool.accounts] == [item.budget.device_limit for item in items]
    assert [account.allocated for account in pool.accounts] == [21 * G, G]
    assert pool.reserved == pool.limit == 30 * G
    assert engine.memory.reconcile() == []

    items[1].budget.used = 7 * G       # native code past its grant is reported, not hidden
    assert "holds" in engine.memory.reconcile()[0]
    with pytest.raises(RuntimeError, match="native owner"):
        pool.accounts[0].allocate(1)

    items[0].release()
    assert pool.free == 30 * G - items[1].budget.device_limit


def test_every_plan_is_told_the_account_that_counts_its_memory(monkeypatch):
    """Two models on one card share its account, another card has its own, and a card that CUDA plans use keeps CUDA's."""
    cuda_card, first, second = ("%032x" % n for n in range(3))
    monkeypatch.setattr("shifter.recipes.types.cuda.devices.cuda_device_uuids", lambda: (cuda_card,))
    native = FakeNative()
    native.device_memory_room = lambda requested: 28 * G

    class Native:
        @staticmethod
        def sycl_memory_backend():
            return native

    limits = MemoryLimits(device_bytes=16 * G, host_bytes=8 * G)
    plans = [Plan(Native(), {"device_uuid": uuid}, limits, "sycl") for uuid in (first, second, first, cuda_card)]
    plans.append(Plan(Recipe(declaration(device=10 * G)), memory_limits=limits))
    seen = []
    engine = BudgetEngine({"cuda": native})
    items = engine.prepare(plans, lambda plan, *_: seen.append(plan.configuration["device_account"]) or Owner())
    a, b, again, shared, cuda = seen
    assert a is again and a is not b and shared is None and cuda is items[-1].account
    assert {account.pool.key for account in (a, b, cuda)} == {first, second, cuda_card}
    assert a.allocated == items[0].plan.configuration["device_ledger"].used


def test_borrowers_are_found_by_physical_gpu_whatever_the_backend():
    from types import SimpleNamespace

    from shifter.runtime.budgets import cache_borrowers

    dashed, plain = "00000000-0000-0000-0000-00000000000a", "0" * 31 + "a"
    one, two, three = object(), object(), object()
    owner = lambda *caches: SimpleNamespace(execution=SimpleNamespace(loan_caches=lambda: list(caches)))  # noqa: E731
    owners = [owner((dashed, one, ""), (plain, two, ""), ("0" * 31 + "b", object(), "")), owner((plain, three, ""), (plain, None, "why")),
              SimpleNamespace(execution=object())]
    assert cache_borrowers(owners, {plain}) == ([one, two, three], ["why"])


def books(engine):
    """Every limit a reservation may move, for comparisons before and after."""
    pool = engine.memory.pool("cuda:0")
    return (pool.limit, pool.free, next(iter(engine.ledger.gpus.values())).ledger.ceiling, [(a.name, a.reserved) for a in pool.accounts],
            [a.reserved for a in pool.accounts])


def split_with_reserve(size=4 * G, native=None):
    """Two stages on one card, prepared without ``size`` bytes of it."""
    engine = BudgetEngine({"cuda": native or FakeNative(free=30 * G - size, total=32 * G)}, divide_surplus=True)
    stages = engine.prepare([Plan(Recipe(declaration(), refuse={"device"}, use=G)) for _ in range(2)],
                            lambda plan, _, budget: plan.recipe.prepare(plan, budget))
    return engine, stages


def test_a_reservation_has_its_own_account_and_moves_no_stage():
    engine, stages = split_with_reserve()
    before, limits = books(engine), [stage.budget.device_limit for stage in stages]
    drafter = engine.reserve("drafter", "cuda:0", 4 * G)
    drafter.budget.used = 3 * G
    assert [stage.budget.device_limit for stage in stages] == limits
    pool = engine.memory.statistics()["cuda:0"]
    assert pool["accounts"]["drafter/reserve"] | {"reserved": 4 * G, "allocated": 3 * G} == pool["accounts"]["drafter/reserve"]
    assert pool["limit"] == before[0] + 4 * G and pool["allocated"] == 5 * G        # each byte once
    assert engine.memory.reconcile() == []
    assert engine.memory.pool("cuda:0").free == before[1]                           # nobody else can take it
    drafter.budget.used = 0
    drafter.close()
    drafter.close()
    assert books(engine) == before


def test_memory_that_was_not_released_stays_charged():
    engine, _ = split_with_reserve()
    before, drafter = books(engine), engine.reserve("drafter", "cuda:0", 4 * G)
    drafter.budget.used = G
    held = books(engine)
    with pytest.raises(MemoryLimitError, match="still holds"):
        drafter.close()
    assert books(engine) == held and engine.memory.pool("cuda:0").allocated == 3 * G
    drafter.budget.used = 0
    drafter.close()
    assert books(engine) == before


@pytest.mark.parametrize("broken", ["open", "reserve"])
def test_a_reservation_that_fails_leaves_the_books_as_they_were(broken, monkeypatch):
    engine, _ = split_with_reserve()
    before = books(engine)

    def fail(*_, **__):
        raise RuntimeError("broken")

    monkeypatch.setattr(*((engine.ledger, "open") if broken == "open" else (FakeNative.MemoryBudget, "reserve")), fail)
    with pytest.raises(RuntimeError, match="broken"):
        engine.reserve("drafter", "cuda:0", 4 * G)
    assert books(engine) == before
    monkeypatch.undo()
    engine.reserve("drafter", "cuda:0", 4 * G).close()


def test_a_loan_to_a_stage_and_a_reservation_do_not_mix():
    engine, stages = split_with_reserve()
    before, account = books(engine), stages[0].account
    account.extend(2 * G)                   # an idle encoder's memory, lent to the stage's caches
    drafter = engine.reserve("drafter", "cuda:0", 4 * G)
    account.extend(-2 * G)
    assert drafter.account.reserved == 4 * G and account.reserved == before[4][0]
    drafter.close()
    assert books(engine) == before


def test_concurrent_reservations_keep_the_sum():
    from concurrent.futures import ThreadPoolExecutor

    engine, _ = split_with_reserve()
    before = books(engine)
    with ThreadPoolExecutor(8) as pool:
        held = list(pool.map(lambda i: engine.reserve(f"drafter {i}", "cuda:0", G // 8), range(32)))
        assert engine.memory.pool("cuda:0").limit == before[0] + 4 * G
        list(pool.map(lambda item: item.close(), held))
    assert books(engine)[0] == before[0] and books(engine)[3] == before[3]


def test_a_refused_load_spares_the_plans_that_cannot_fit_either():
    """On a 24 GB card with images a launch read the weights eight times: the declaration left 200 MiB out, and each shorter context found out anew."""
    class Sized(Recipe):
        def memory_candidates(self, plan):
            for size in plan.configuration["sizes"]:
                yield replace(plan, configuration={**plan.configuration, "size": size})

        def declare_resources(self, plan):
            size = int(plan.configuration.get("size", plan.configuration["sizes"][0]) * G)
            tables = MovableResource("tables", G, 1, False, (PlacementOption("host", Backing.HOST, Bytes(0, G), True),
                                                             PlacementOption("file", Backing.FILE, Bytes(0, 0), requires_file_permission=False)))
            return ResourceDeclaration(Bytes(size, 0), (tables,))

        def prepare(self, plan, budget):
            def attempt(candidate):
                self.seen.append(plan.configuration["size"])
                if (missing := int(plan.configuration["size"] * G) + 2 * G - budget.device_limit) > 0:
                    raise RuntimeError(f"weights needs {missing >> 20} MiB more device memory")
                return Owner()
            return prepare_first_fitting(self.declare_resources(plan), budget_limits(budget), attempt, (RuntimeError,))[0]

    recipe, learned = Sized(None), {}

    def launch(*sizes):
        engine = BudgetEngine({"cuda": FakeNative(free=30 * G, total=32 * G)}, undeclared=learned)
        plan = Plan(recipe, configuration={"device": 0, "sizes": sizes})
        return engine.prepare([plan], lambda plan, _, budget: recipe.prepare(plan, budget))

    (item,) = launch(29.5, 29, 28.5, 27)
    assert recipe.seen == [29.5, 27] and item.plan.configuration["size"] == 27      # once, whatever else could move to the file
    with pytest.raises(CapacityError, match="needs at least 31.0 GiB of GPU memory, 30.0 GiB is usable"):
        launch(29)
    assert recipe.seen == [29.5, 27]
