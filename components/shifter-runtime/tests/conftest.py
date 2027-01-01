"""Shared include paths for native CUDA compiler probes."""

from importlib.util import find_spec
import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def no_real_gpu_power_state(monkeypatch, tmp_path_factory):
    """The power state of this machine's GPUs decides no host test."""
    from shifter.host import gpu_power

    monkeypatch.setattr(gpu_power, "PCI_DEVICES", tmp_path_factory.getbasetemp() / "no-gpus")


@pytest.fixture(autouse=True)
def cards_without_a_driver(request, monkeypatch):
    """A made-up card is known by its runtime and ordinal, whatever cards this machine has."""
    if "FakeNative" in vars(request.module):
        monkeypatch.setattr("shifter.recipes.types.cuda.devices.cuda_device_uuids", lambda: ())


@pytest.fixture(scope="session")
def quant_cuda_sdk():
    override = os.environ.get("SHIFTER_QUANT_CUDA_INCLUDE_DIR")
    sibling = Path(__file__).resolve().parents[2] / "shifter-quant" / "include"
    package = find_spec("shifter_quant")
    installed = Path(package.origin).parent / "include" if package and package.origin else None
    candidates = (Path(override),) if override else (sibling, installed)
    for candidate in candidates:
        if candidate and (candidate / "shifter_quant/cuda/packed_blas.cuh").is_file():
            return candidate
    pytest.fail("Set SHIFTER_QUANT_CUDA_INCLUDE_DIR to the matching Shifter Quant SDK")


@pytest.fixture(scope="session")
def quant_cuda_include(quant_cuda_sdk):
    return "-I" + str(quant_cuda_sdk)


@pytest.fixture(scope="session")
def native_platform_include():
    configured = os.environ.get("SHIFTER_NATIVE_BUILD_DIR")
    if configured:
        build = Path(configured)
    else:
        native = find_spec("shifter._cuda")
        if not native or not native.origin:
            pytest.skip("CUDA build required for source-level probes")
        build = Path(native.origin).parent
    for component in (build, build / "components/shifter-runtime"):
        generated = component / "cuda/generated"
        if (generated / "shifter/recipes/types/cuda/native/core/platform.h").is_file():
            return "-I" + str(generated)
    if configured:
        pytest.fail("SHIFTER_NATIVE_BUILD_DIR does not contain the CUDA platform header")
    pytest.skip("Set SHIFTER_NATIVE_BUILD_DIR to the CUDA build used by the installed extension")
