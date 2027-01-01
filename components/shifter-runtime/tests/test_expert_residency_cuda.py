"""The shared CUDA expert cache without a model or a recipe: synthetic weights on a real GPU.

Needs a CUDA build tree (SHIFTER_TEST_CUDA_BUILD, the directory with cuda/lib and cuda/models) and nvcc
(SHIFTER_TEST_NVCC). The program is compiled and linked against that build's libraries.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NVCC = os.environ.get("SHIFTER_TEST_NVCC") or shutil.which("nvcc")
BUILD = os.environ.get("SHIFTER_TEST_CUDA_BUILD")
ARCHIVES = ("models/libshifter_native_model_execution.a", "models/libshifter_native_model_loading.a",
            "deployment/libshifter_native_deployment.a", "artifact/libshifter_native_artifact.a",
            "text/libshifter_native_text.a", "runtime/libshifter_native_runtime_support.a")


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    if NVCC is None or not BUILD:
        pytest.skip("needs nvcc and a CUDA build (SHIFTER_TEST_NVCC, SHIFTER_TEST_CUDA_BUILD)")
    build = Path(BUILD) / "cuda"
    path = tmp_path_factory.mktemp("residency") / "cuda_expert_residency"
    # The include paths of a file that uses the same headers, as the build compiled it.
    rules = (Path(BUILD) / "build.ninja").read_text().split("experts/residency.cpp.o:", 1)[1]
    includes = [flag for flag in re.search(r"INCLUDES = (.*)", rules)[1].replace("-isystem ", "-I").split() if flag.startswith("-I")]
    done = subprocess.run(
        [NVCC, "-O3", "-std=c++20", f"-I{ROOT / 'src'}", *includes, ROOT / "tests/native/cuda_expert_residency.cpp",
         "-Xlinker", "--start-group", *(build / name for name in ARCHIVES), "-Xlinker", "--end-group",
         f"-L{build / 'lib'}", "-lshifter_native_ops", "-lshifter_native_core", "-lshifter_native_cpu",
         "-Xlinker", f"-rpath,{build / 'lib'}", "-lcuda", "-ldl", "-lpthread", "-o", path],
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
    return path


# Planes are mapped in pages of 2 MiB, so much smaller experts would only test the rounding.
@pytest.mark.parametrize("ram", [0, 1, 2], ids=["all-in-ram", "bounded-ram", "too-little-ram"])
@pytest.mark.parametrize("experts,paths,kib", [(64, 8, 512), (128, 4, 256), (256, 8, 128), (288, 8, 128), (512, 8, 64), (512, 10, 64)])
def test_the_cache_keeps_every_expert_whole(program, tmp_path, experts, paths, kib, ram):
    run = subprocess.run([program, tmp_path / "experts.bin", str(experts), str(paths), str(kib), str(ram)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
