"""Defects that rented machines found (2x RTX 3060 Ti, 4x RTX 3060), kept from coming back.

These are the parts that need no GPU. tools/simulate_gpus.py runs the native cases, and the tracker maps every defect to them.
Each test here says which defect it guards; where the defect can be put back, a control shows that the test sees it.
"""
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess

import pytest

from shifter.recipes import placement
from shifter.recipes.placement import GIB, MIB, automatic_split
from shifter.runtime.devices import ApiView, build_inventory, discover
from simulated_gpus import SimulatedGPU, SimulatedMachine
from test_placement import demand

HERE = Path(__file__).resolve().parent
FAKE_DEVICE_H = """#pragma once
#define CUDA_CHECK(call) do { if (call) throw 1; } while (0)
inline constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize = 0;
int cudaGetDevice(int* device);
int cudaFuncSetAttribute(const void* kernel, int attribute, int value);
template <class R, class... A> int cudaFuncSetAttribute(R (*kernel)(A...), int attribute, int value) {
    return cudaFuncSetAttribute((const void*)kernel, attribute, value);
}
"""


@pytest.fixture(scope="module")
def settings_program(tmp_path_factory):
    """The production cache compiled against a fake CUDA driver, and the same program with the old process-wide cache."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    folder = tmp_path_factory.mktemp("per_device")
    header = folder / "shifter/recipes/types/cuda/native/core/device.h"
    header.parent.mkdir(parents=True)
    header.write_text(FAKE_DEVICE_H)
    programs = {}
    running = []
    for name, flags in (("fixed", []), ("process-wide", ["-DPROCESS_WIDE"])):
        programs[name] = folder / name
        running.append(subprocess.Popen([compiler, "-std=c++20", "-O1", "-pthread", *flags, f"-I{folder}", f"-I{HERE.parent / 'src'}",
                                         str(HERE / "native/per_device_cache.cpp"), "-o", str(programs[name])]))
    assert [process.wait() for process in running] == [0, 0]
    return programs


@pytest.mark.parametrize("order", ["forward", "reversed"])
def test_each_gpu_has_its_own_kernel_settings_in_either_order(settings_program, order):
    """2x 3060 Ti: attributes, occupancy and SM count were set once for the process, so the second GPU's launches were invalid."""
    fixed = subprocess.run([settings_program["fixed"], order], capture_output=True, text=True)
    assert (fixed.returncode, fixed.stdout) == (0, "ok\n")
    broken = subprocess.run([settings_program["process-wide"], order], capture_output=True, text=True)
    assert broken.returncode == 1 and "device" in broken.stdout


def cards(totals, free=None):
    """Test GPUs of the given GiB on one large card."""
    host = build_inventory([ApiView("cuda", 0, "NVIDIA RTX A6000", "0000:01:00.0", "%032x" % 1, 0x10DE, total_bytes=48 * GIB,
                                    free_bytes=48 * GIB)])
    return SimulatedMachine([SimulatedGPU("cuda:0", int(total * GIB), free and free[i] * MIB) for i, total in enumerate(totals)], host, live=False)


def split(machine, need, ram, limits=None):
    entries = [{"device_uuid": next(iter(device.uuids)), "vram_limit_gib": limit}
               for device, limit in zip(machine.devices, limits or [gpu.total // GIB for gpu in machine.gpus])]
    return automatic_split(need, {"memory": {"ram_limit_gib": ram}, "layer_split": {"stages": "auto", "devices": entries}}, discover())


def test_whole_gib_grants_cover_every_pool_on_two_8_gib_cards():
    """2x 3060 Ti: the planner approved pools that preparation refused, because each stage's RAM grant is whole GiB, and it
    planned with the limit of 8 GiB where 7,830 MiB were free."""
    need = demand(layers=40, fixed=0.09, experts=0.38, host_per_stage=GIB, every=GIB)
    with cards((8, 8), (7830, 7830)) as machine:
        profile, choice = split(machine, need, 11)
        assert choice.experts == "pools" and len(choice.stages) == 2
        grants = [stage["ram_limit_gib"] for stage in profile["layer_split"]["stages"]]
        assert sum(grants) <= 11
        for stage, grant in zip(choice.stages, grants):
            assert type(grant) is int and placement.stage_ram(stage, need, "pools") <= grant
            assert stage.card.bytes - stage.card.reserved == 7830 * MIB
        with pytest.raises(ValueError, match="RAM"):            # refused by the planner, before anything is loaded or granted
            split(machine, need, 3)
    with cards((8, 8)) as roomier:
        assert [s.card.bytes for s in split(roomier, need, 11)[1].stages] == [8 * GIB] * 2


STAGING = {"cuda": GIB // 2}


def short_stages(choice, need):
    """The planned stages whose card is too small for what the engine asks for before it accepts resident slots."""
    return [stage for stage in choice.stages
            if stage.card.bytes - stage.card.reserved < need.every + sum(need.fixed[stage.first_layer:stage.stop_layer])
            + (0 if choice.experts == "device" else STAGING["cuda"] + need.cache)]


@pytest.mark.parametrize("totals,ram,experts", [((7, 6, 5, 4), 16, 0.5), ((6, 8, 10, 11), 20, 0.76)])
def test_automatic_placement_charges_staging_on_unequal_cards(totals, ram, experts):
    """4x 3060: staging room for experts in RAM was left out of the plan, so 7/6/5/4 GiB was planned and refused at load."""
    need = demand(layers=40, fixed=0.09, experts=experts, host_per_stage=GIB // 2, every=GIB, cache=GIB, staging=STAGING)
    with cards(totals) as machine:
        _, choice = split(machine, need, ram)
        assert choice.experts == "pools" and choice.stages[-1].stop_layer == 40
        assert not short_stages(choice, need)


def test_a_plan_without_staging_is_what_the_engine_would_refuse():
    """The control: ten layers fit four cards of 3 GiB only if the staging room is forgotten. That plan was made and then
    refused at load. Now the planner refuses it."""
    need = demand(layers=10, fixed=0.25, experts=1.0, every=GIB, cache=GIB, host_per_stage=GIB // 2, staging=STAGING)
    with cards((3, 3, 3, 3)) as machine:
        assert short_stages(split(machine, replace(need, staging={}), 24)[1], need)
        with pytest.raises(ValueError, match="no split fits the cards"):
            split(machine, need, 24)
