"""The shared placement policy (C++) and its reference (Python) must produce identical transitions."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from residency_traces import SCENARIOS, play, random_seed, write
from shifter.recipes.types.memory.residency import (
    DEMOTE, HEAT_ONE, NOT_RESIDENT, PROMOTE, Geometry, Grants, Parameters, Residency, Route,
)

COMPILER = shutil.which("c++") or shutil.which("g++")


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    if built := shutil.which("shifter_residency_policy_test"):
        return built
    if COMPILER is None:
        pytest.skip("needs shifter_residency_policy_test or a C++ compiler")
    tests = Path(__file__).resolve().parent
    path = tmp_path_factory.mktemp("policy") / "residency_policy"
    subprocess.run([COMPILER, "-std=c++20", "-O1", f"-I{tests.parent / 'src'}", tests / "native" / "residency_policy.cpp",
                    "-o", path], check=True)
    return path


def trace(rng, layers, experts, steps, skew):
    """A skewed routing trace: layer l prefers a few experts, and the preference drifts."""
    favourites = [[rng.randrange(experts) for _ in range(12)] for _ in range(layers)]
    for t in range(steps):
        if t % 40 == 39:
            for f in favourites:
                f[rng.randrange(len(f))] = rng.randrange(experts)
        rows = []
        for layer in range(layers):
            chosen = {rng.choice(favourites[layer]) if rng.random() < skew else rng.randrange(experts) for _ in range(4)}
            rows += [Route(layer, e, rng.choice((1, 1, 2))) for e in chosen]
        yield rows


def replay(binary, path, geometry, grants, parameters, seed, steps, ram_bytes=0, ram_block=0, staging=0):
    """The transitions of the C++ policy, checked against the reference's."""
    played, expected, _ = play(geometry, grants, parameters, seed, steps, ram_bytes, ram_block, staging)
    write(path, geometry, grants, parameters, seed, played, ram_bytes, ram_block)
    native = subprocess.run([binary, str(path)], check=True, capture_output=True, text=True).stdout.splitlines()
    assert native == expected
    return native


@pytest.mark.parametrize("seed_value,lag,budget_mib,ram_experts", [
    (1, 2, 8, 0), (2, 1, 2, 0), (3, 3, 32, 0), (4, 2, 1, 0), (5, 2, 8, 0), (6, 2, 8, 56),
    (7, 2, 8, 42), (8, 1, 32, 42), (9, 3, 8, 46)])      # the last three exchange: RAM has almost no duplicates
def test_cpp_policy_matches_reference(binary, tmp_path, seed_value, lag, budget_mib, ram_experts):
    rng = random.Random(seed_value)
    layers, experts = 6, 64
    layer_bytes = tuple(rng.choice((1_500_000, 1_700_000)) for _ in range(layers))
    geometry = Geometry(layers, experts, layer_bytes)
    grants = Grants(device_bytes=sum(layer_bytes) * 24, max_slots=40, spares=1)
    ram_block = max(layer_bytes) if ram_experts else 0
    ram_bytes = ram_block * ram_experts * layers     # partial regime: RAM keeps what VRAM lacks, then duplicates
    parameters = Parameters(budget_bytes=budget_mib << 20, lag=lag, hysteresis=2 * HEAT_ONE,
                            ram_victims=bool(ram_experts), exchange=seed_value > 6)
    seed = (200, [Route(rng.randrange(layers), rng.randrange(experts), rng.randrange(1, 40)) for _ in range(300)])
    if seed_value == 5:   # a layer the prompt never routed through takes the flat prior
        seed = (seed[0], [r for r in seed[1] if r.layer != 2])
    steps = list(trace(rng, layers, experts, 400, 0.8))
    expected = replay(binary, tmp_path / "trace.txt", geometry, grants, parameters, seed, steps, ram_bytes, ram_block)
    assert sum(1 for line in expected if line.startswith("iss")) > 10          # the trace must exercise swaps
    if parameters.exchange:
        assert sum(1 for line in expected if line.startswith("pub") and line.endswith(f" {PROMOTE}")) > 10


@pytest.mark.parametrize("ram_experts", [0, 46, 56])
def test_grants_change_while_serving(binary, tmp_path, ram_experts):
    rng = random.Random(ram_experts)
    layers, experts = 6, 64
    layer_bytes = tuple(rng.choice((1_500_000, 1_700_000)) for _ in range(layers))
    geometry, block = Geometry(layers, experts, layer_bytes), max(layer_bytes) if ram_experts else 0
    grants = Grants(device_bytes=sum(layer_bytes) * 24, max_slots=40, spares=1)
    parameters = Parameters(hysteresis=2 * HEAT_ONE, ram_victims=bool(ram_experts),
                            exchange=bool(ram_experts))
    seed = (200, [Route(rng.randrange(layers), rng.randrange(experts), rng.randrange(1, 40)) for _ in range(300)])
    steps = list(trace(rng, layers, experts, 400, 0.8))
    for at in range(380, 0, -20):                       # every 20 steps, from almost nothing to more than the slots hold
        steps.insert(at, sum(layer_bytes) * rng.choice((1, 6, 12, 24, 30, 60)))
    native = replay(binary, tmp_path / "trace.txt", geometry, grants, parameters, seed, steps,
                    block * ram_experts * layers, block, staging=4)
    assert sum(line.startswith("move") for line in native) > 100


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("ram_experts,staging", [(0, 16), (0, 3), (56, 16), (42, 5)])    # of 64: complete RAM, some and few duplicates
def test_staged_misses_are_admitted_alike(binary, tmp_path, scenario, ram_experts, staging):
    rng = random.Random(f"{scenario}{ram_experts}{staging}")
    layers, experts, width = 5, 64, 4
    layer_bytes = tuple(rng.choice((1_500_000, 1_700_000)) for _ in range(layers))
    block = max(layer_bytes) if ram_experts else 0
    parameters = Parameters(hysteresis=HEAT_ONE, ram_victims=bool(ram_experts), exchange=bool(ram_experts))
    steps = SCENARIOS[scenario](rng, layers, experts, 200, width)
    for at in (150, 100, 50):                          # a shrinking and a growing grant between steps
        steps.insert(at, sum(layer_bytes) * rng.choice((6, 12, 30)))
    lines = replay(binary, tmp_path / "trace.txt", Geometry(layers, experts, layer_bytes), Grants(sum(layer_bytes) * 24, 60),
                   parameters, random_seed(rng, layers, experts), steps, block * ram_experts * layers, block, staging)
    assert sum(line.startswith("adm") for line in lines) > 50


def test_a_wrong_victim_is_caught():
    """The comparison sees one different victim, even where the hit counts stay the same."""
    class Rotation(Residency):
        def score(self, i):
            return super().score(i) if self.slot[i] == NOT_RESIDENT else i * 7 % 13       # any order but the coldest

    rng = random.Random(3)
    steps = SCENARIOS["windows"](rng, 3, 32, 60, 4)
    arguments = (Geometry(3, 32, (1,) * 3), Grants(3 * 17, 20), Parameters(), random_seed(rng, 3, 32), steps)
    right, wrong = (play(*arguments, staging=8, policy=p)[1] for p in (Residency, Rotation))
    assert [l for l in right if l.startswith("adm")] != [l for l in wrong if l.startswith("adm")]


def test_without_heat_the_expert_unused_for_longest_leaves():
    """Numbers say nothing about use: the order of the last visits decides once all heat has decayed."""
    policy = Residency(Geometry(1, 32, (1,)), Grants(9, 8), Parameters())
    policy.fill()
    used = [7, 2, 5, 0, 6, 1, 4, 3]                     # the residents, in the order of their last use
    for expert in used:
        policy.step([Route(0, expert)])
    for _ in range(300):
        policy.step([Route(0, 3)])
    assert [policy.score(e) for e in used[:-1]] == [0] * 7
    left = [policy.step([Route(0, 20 + k, staged=9 + k)]).admitted[0].victim for k in range(4)]
    assert left == used[:4]


def test_a_short_prompt_leaves_no_layer_without_slots():
    """Most experts have no heat after a short prompt: the rest of the grant goes to all layers alike."""
    policy = Residency(Geometry(8, 64, (1,) * 8), Grants(8 * 33, 63))
    policy.seed([Route(layer, e) for layer in range(8) for e in range(6)], 1)
    policy.fill()
    assert policy.capacity == [32] * 8


@pytest.mark.parametrize("duplicates", [0, 5, 60])
@pytest.mark.parametrize("lag", [1, 2, 4])
def test_exchange_keeps_every_expert_readable(duplicates, lag):
    """Move tokens the way a backend moves bytes, with each copy landing at the last moment it may."""
    rng = random.Random(duplicates * 10 + lag)
    layers, experts = 4, 32
    policy = Residency(Geometry(layers, experts, (1 << 20,) * layers), Grants(layers * 13 << 20, 20),
                       Parameters(budget_bytes=4 << 20, hysteresis=HEAT_ONE, lag=lag, ram_victims=True, exchange=True))
    policy.seed([Route(rng.randrange(layers), rng.randrange(experts), 9) for _ in range(200)], 100)
    slots = {(p.layer, p.slot): p.expert for p in policy.fill()}
    absent = sum(s == NOT_RESIDENT for s in policy.slot)
    kept = policy.plan_ram(absent + duplicates, 1)
    blocks = {(layer, e): e for layer, row in enumerate(kept) for e in row}        # owner -> the bytes in its block
    uploads, downloads, exchanges = [], [], 0
    for rows in trace(rng, layers, experts, 300, 0.8):
        for p in policy.begin_step():
            if p.kind != DEMOTE:
                key = (p.layer, p.expert)
                assert key in uploads
                uploads.remove(key)
                slots[p.layer, p.slot] = blocks[key]
            if p.kind == PROMOTE:
                blocks[p.layer, p.expert] = None                    # being overwritten: nobody may read it now
                downloads.append((p.layer, p.victim, p.expert, p.victim_slot))
                exchanges += 1
            elif p.kind == DEMOTE:
                downloads.remove((p.layer, p.victim, p.expert, p.victim_slot))
                del blocks[p.layer, p.expert]
                blocks[p.layer, p.victim] = slots[p.layer, p.victim_slot]
            if p.kind != PROMOTE:
                slots[p.layer, p.victim_slot] = None
        for layer in range(layers):
            for e in range(experts):
                slot = policy.slot[policy.index(layer, e)]
                assert (blocks[layer, e] if slot == NOT_RESIDENT else slots[layer, slot]) == e
        assert len(blocks) == sum(map(len, kept))                   # the pool never grows
        result = policy.end_step(rows)
        for s in result.issued:
            assert blocks[s.layer, s.expert] == s.expert and slots.get((s.layer, s.slot)) is None
            uploads.append((s.layer, s.expert))
    assert exchanges > 10 or duplicates == 60
