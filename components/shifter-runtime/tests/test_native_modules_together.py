"""One process may load the CUDA and the HIP module, as a layer split over both vendors' cards does."""
import subprocess
import sys

import pytest

PROGRAM = """
from importlib import import_module
import numpy as np

first, second = (import_module(name) for name in {order})
for name in ("HostLedger", "PreparedExpertStore"):          # what both take from each other
    assert getattr(first, name) is getattr(second, name)
for name in ("DeviceLedger", "MemoryBudget", "Qwen4Program", "CapacityError", "VisionShape", "VisionEncoder"):
    assert getattr(first, name) is not getattr(second, name)
rows, out = np.array([1.5, -2.25, 3e-3], np.float32), [np.empty(3, np.uint16) for _ in range(2)]
for module, result in zip((first, second), out):
    module.rows_to_bf16(rows, result)
assert np.array_equal(*out)
"""


@pytest.mark.parametrize("order", [("shifter._cuda", "shifter._hip"), ("shifter._hip", "shifter._cuda")])
def test_the_native_modules_share_a_process_in_either_order(order):
    for name in order:
        if subprocess.run([sys.executable, "-c", f"import {name}"], capture_output=True).returncode:
            pytest.skip(f"{name} is not built here")
    done = subprocess.run([sys.executable, "-c", PROGRAM.format(order=order)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
