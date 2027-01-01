"""The order of two streams in one queue under direct AQL, on the CPU."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_launch_runs_before_or_beside_one_it_needs(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    subprocess.run([compiler, "-std=c++20", "-O1", f"-I{ROOT / 'src'}", ROOT / "tests/native/weave.cpp", "-o", tmp_path / "weave"], check=True)
    result = subprocess.run([tmp_path / "weave"], capture_output=True, text=True)
    assert (result.returncode, result.stdout.strip()) == (0, "every launch behind what it needs")
