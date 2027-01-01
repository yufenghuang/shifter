import shutil
import subprocess
from pathlib import Path

import pytest


def test_rounds_run_in_order_beside_the_caller(tmp_path):
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    tests = Path(__file__).resolve().parent
    program = tmp_path / "round_worker"
    subprocess.run([compiler, "-std=c++20", "-O1", "-pthread", f"-I{tests.parent / 'src'}", tests / "native" / "round_worker.cpp", "-o", program], check=True)
    assert subprocess.run([program], check=True, capture_output=True, text=True, timeout=60).stdout.split() == ["2000", "2000"]
