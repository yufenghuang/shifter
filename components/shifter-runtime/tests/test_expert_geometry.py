"""The shared expert mechanisms take any layer geometry: expert count, active experts, tensor size and budget."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from shifter.recipes.types.memory.residency import Geometry, Grants, Parameters, Residency, Route
from test_residency_reference import binary, replay, trace  # noqa: F401  (binary is a fixture)

ROOT = Path(__file__).resolve().parents[1]
COMPILER = shutil.which("c++") or shutil.which("g++")
EXPERTS = (64, 128, 256, 288, 512)


@pytest.fixture(scope="module")
def lifecycle(tmp_path_factory):
    if COMPILER is None:
        pytest.skip("needs a C++ compiler")
    path = tmp_path_factory.mktemp("geometry") / "expert_geometry"
    subprocess.run([COMPILER, "-std=c++20", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    f"-I{ROOT / 'src'}", ROOT / "tests/native/expert_geometry.cpp", ROOT / "src/shifter/native/host/file.cpp",
                    "-pthread", "-o", path], check=True)
    return path


@pytest.mark.parametrize("experts", EXPERTS)
@pytest.mark.parametrize("paths,size,resident,blocks", [
    (8, 1536, 0.25, 0.80),      # RAM holds what the card lacks and a little more: swaps
    (10, 4096, 0.30, 0.71),     # RAM holds just what the card lacks: exchanges
    (4, 700, 0.10, 0.50),       # not everything fits: the rest stays in the file
    (16, 512, 0.60, 1.00),      # RAM holds everything
])
def test_every_expert_stays_readable_with_its_own_bytes(lifecycle, tmp_path, experts, paths, size, resident, blocks):
    import os
    run = subprocess.run([lifecycle, tmp_path / "experts.bin", *map(str, (
        3, experts, paths, size, max(2, round(experts * resident)), round(experts * blocks) + 1))],
        capture_output=True, text=True, env={**os.environ, "LD_PRELOAD": ""})
    assert run.returncode == 0, run.stderr[-2000:]
    swaps, _, moved = map(int, run.stdout.split()[1:])
    assert swaps > 10 and moved > 10


@pytest.mark.parametrize("experts", EXPERTS)
@pytest.mark.parametrize("ram_share", [0, 0.72])
def test_policy_and_reference_agree_for_every_expert_count(binary, tmp_path, experts, ram_share):  # noqa: F811
    rng = random.Random(experts)
    layers = 4
    layer_bytes = tuple(rng.choice((1_500_000, 3_300_000, 12_600_000)) for _ in range(layers))
    block = max(layer_bytes) if ram_share else 0
    geometry = Geometry(layers, experts, layer_bytes)
    grants = Grants(sum(layer_bytes) * (experts * 3 // 8), experts - 1)
    parameters = Parameters(hysteresis=4096, ram_victims=bool(ram_share), exchange=bool(ram_share))
    seed = (200, [Route(rng.randrange(layers), rng.randrange(experts), rng.randrange(1, 40)) for _ in range(300)]
            + [Route(layer, experts - 1, 60) for layer in range(layers)])
    steps = list(trace(rng, layers, experts, 160, 0.8))
    for at in (120, 80, 40):
        steps.insert(at, sum(layer_bytes) * rng.choice((2, experts // 4, experts // 2)))
    ram = block * round(experts * ram_share) * layers
    native = replay(binary, tmp_path / "trace.txt", geometry, grants, parameters, seed, steps, ram, block)
    assert any(line.startswith("iss") for line in native) and any(line.startswith("move") for line in native)


@pytest.mark.parametrize("route", [Route(0, 288), Route(0, -1), Route(2, 0), Route(-1, 0)])
def test_the_reference_refuses_a_route_outside_the_geometry(route):
    policy = Residency(Geometry(2, 288, (1, 1)), Grants(100, 40))
    policy.fill()
    before = list(policy.heat)
    with pytest.raises(ValueError, match="invalid expert route"):
        policy.end_step([Route(0, 0), route])
    assert policy.heat == before
    with pytest.raises(ValueError, match="invalid expert route"):
        policy.seed([route], 1)


@pytest.mark.parametrize("geometry,grants", [
    (Geometry(0, 8, ()), Grants(1, 1)), (Geometry(1, 0, (1,)), Grants(1, 1)), (Geometry(2, 8, (1,)), Grants(1, 1)),
    (Geometry(1, 8, (1,)), Grants(1, 1, spares=0)), (Geometry(2, 8, (1, 1)), Grants(1, 1, layer_limits=(1,)))])
def test_the_reference_refuses_an_invalid_geometry(geometry, grants):
    with pytest.raises(ValueError, match="geometry"):
        Residency(geometry, grants)
