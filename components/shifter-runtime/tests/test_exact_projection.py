"""One-row steps and verification windows select the same dense kernel in exact execution."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_one_column_takes_the_window_kernel(tmp_path):
    nvcc, compiler = shutil.which("nvcc"), shutil.which("c++")
    cuda = Path(os.environ.get("CUDA_HOME") or (Path(nvcc).resolve().parents[1] if nvcc else "/usr/local/cuda"))
    if not compiler or not (cuda / "include/cuda_bf16.h").is_file():
        pytest.skip("C++ compiler and CUDA headers required")
    root = Path(__file__).resolve().parents[1]
    program = tmp_path / "exact_projection"
    includes = (root / "src", root.parent / "shifter-quant/include", cuda / "include")
    subprocess.run([compiler, "-std=c++20", "-O1", "-DSHIFTER_NATIVE_HAS_TMA=0", *(f"-I{path}" for path in includes),
                    root / "tests/native/exact_projection.cpp", f"-L{cuda / 'lib'}", f"-L{cuda / 'lib64'}", "-lcudart",
                    f"-Wl,-rpath,{cuda / 'lib'}", "-o", program], check=True, timeout=120)
    run = subprocess.run([program], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout
