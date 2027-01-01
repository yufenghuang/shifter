"""The CUDA slot kernels on a real GPU for the expert counts of present and prospective models."""
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from residency_traces import SCENARIOS, play, write
from shifter.recipes.types.memory.residency import Geometry, Grants, Parameters, Residency, Route

ROOT = Path(__file__).resolve().parents[1]
NVCC = os.environ.get("SHIFTER_TEST_NVCC") or shutil.which("nvcc")


def build(directory, name):
    if NVCC is None:
        pytest.skip("needs nvcc (SHIFTER_TEST_NVCC)")
    subprocess.run([NVCC, "-O2", "-std=c++20", "-arch=native", f"-I{ROOT / 'src'}",
                    ROOT / f"tests/native/{name}.cu", "-o", directory / name], check=True, capture_output=True, text=True)
    return directory / name


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    return build(tmp_path_factory.mktemp("slots"), "expert_slots_probe")


@pytest.fixture(scope="module")
def policy_probe(tmp_path_factory):
    return build(tmp_path_factory.mktemp("slots"), "expert_policy_probe")


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("experts", [64, 288])
def test_the_device_planner_follows_the_shared_policy(policy_probe, tmp_path, scenario, experts):
    """Every victim the kernel chooses is the reference's. The device keeps a miss in its victim's slot at once, the host at the
    end of the step, so slot numbers differ while the experts must not."""
    rng = random.Random(f"{scenario}{experts}")
    layers = 3
    geometry = Geometry(layers, experts, (1,) * layers)
    steps = SCENARIOS[scenario](rng, layers, experts, 120, 4)
    seed = 1, [Route(layer, e) for layer in range(layers) for e in range(5)]
    parameters = Parameters(hysteresis=1 << 40)                       # the device has no lagged swaps
    grants = Grants(layers * (experts * 3 // 8), experts)
    # The device starts decode without heat; the prompt only ranks its first placement.
    class Cold(Residency):
        def fill(self):
            out = super().fill()
            self.heat = [0] * len(self.heat)
            return out
    played, lines, _ = play(geometry, grants, parameters, seed, steps, staging=experts, policy=Cold)
    write(path := tmp_path / "trace.txt", geometry, grants, parameters, seed, played)
    with path.open("a") as file:
        file.writelines(f"at {line[5:]}\n" for line in lines if line.startswith("fill"))
    run = subprocess.run([policy_probe, str(path)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    device = [tuple(line.split()) for line in run.stdout.splitlines() if line.startswith("adm")]
    reference = [(tag, layer, expert, victim) for tag, layer, expert, _, victim, _ in
                 (line.split() for line in lines if line.startswith("adm"))]
    assert device == reference and len(device) > 100


@pytest.mark.parametrize("experts", [16, 64, 128, 256, 257, 288, 512, 1024])
@pytest.mark.parametrize("paths,stride", [(8, 4096), (10, 20480), (4, 304)])
def test_slot_kernels_serve_every_expert_count(probe, experts, paths, stride):
    run = subprocess.run([probe, str(experts), str(paths), str(stride)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
