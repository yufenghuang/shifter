"""Run the native shape-flexible kernels against independent CPU references."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_shape_flexible_cuda(tmp_path):
    native = pytest.importorskip("shifter._cuda")
    if not native.device_capabilities(0)["compatible"]:
        pytest.skip("compatible CUDA device required")
    compiler = shutil.which("c++")
    nvcc = shutil.which("nvcc")
    cuda = Path(os.environ.get("CUDA_HOME") or (Path(nvcc).resolve().parents[1] if nvcc else "/usr/local/cuda"))
    if not compiler or not (cuda / "include/cuda_bf16.h").is_file():
        pytest.skip("native C++ compiler and CUDA toolkit required")
    root = Path(__file__).resolve().parents[1]
    module = Path(native.__file__).resolve().parent
    libraries = next((p for p in (module, module / "cuda/lib")
                      if (p / "libshifter_native_ops.so").is_file()), None)
    if libraries is None:
        pytest.skip("native Ops libraries required")
    output = tmp_path / "shape_flexible_cuda"
    subprocess.run([
        compiler, "-O2", "-std=c++20", "-I", str(root / "src"),
        "-I", str(cuda / "include"), str(root / "tests/native/shape_flexible_cuda.cpp"),
        "-L", str(libraries), "-Wl,-rpath," + str(libraries),
        "-L", str(cuda / "lib64"), "-Wl,-rpath," + str(cuda / "lib64"),
        "-lshifter_native_ops", "-lshifter_native_core", "-lcudart", "-o", str(output),
    ], check=True, timeout=60)
    subprocess.run([str(output)], check=True, timeout=30)
