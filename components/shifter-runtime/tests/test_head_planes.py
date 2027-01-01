"""The output head's layout in bit planes, which the target and the block drafter share, on the CPU."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = """#pragma once
#include <cmath>
#include <cstring>
#define __device__
#define __forceinline__ inline
inline float __uint_as_float(unsigned bits) { float value; std::memcpy(&value, &bits, 4); return value; }
"""


def test_the_planes_hold_every_code_and_its_value(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    (tmp_path / "hip").mkdir()
    (tmp_path / "hip/hip_runtime.h").write_text(RUNTIME)
    subprocess.run([compiler, "-std=c++20", "-O1", f"-I{tmp_path}", f"-I{ROOT / 'src'}", ROOT / "tests/native/head_planes.cpp", "-o", tmp_path / "planes"], check=True)
    assert subprocess.run([tmp_path / "planes"], check=True, capture_output=True, text=True).stdout.splitlines() == ["6 bits: 32 rows", "8 bits: 32 rows"]
