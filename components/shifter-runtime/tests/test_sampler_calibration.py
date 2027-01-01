"""The calibration probe's own test: it accepts the real sampler and finds planted faults."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.processing.sampling import GenerationSampler

folder = Path(__file__).resolve().parents[3] / "tools/probes"
sys.path.insert(0, str(folder))
spec = importlib.util.spec_from_file_location("sampler_calibration_probe", folder / "sampler_calibration_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
sys.path.remove(str(folder))

POLICIES = {
    "temperature": {}, "top_p": {"top_p": 0.8}, "top_k and min_p": {"top_k": 9, "min_p": 0.05, "temperature": 0.7},
    "penalties": {"presence_penalty": 0.8, "frequency_penalty": 0.4, "repeat_penalty": 1.2, "repeat_last_n": 5},
}


def windows(options, *, fault=None, rounds=1500):
    """Windows of three proposals with a drafter that is often right, as the served sampler decides them."""
    policy = SimpleNamespace(**{**dict(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repeat_last_n=-1, repeat_penalty=1.0,
                                       presence_penalty=0.0, frequency_penalty=0.0, seed=5), **options})
    sampler, world, calibration = GenerationSampler(policy), np.random.default_rng(3), probe.Calibration()
    for _ in range(rounds):
        history = world.integers(0, 40, 12).tolist()
        rows = world.normal(scale=1.5, size=(4, 40)).astype(np.float32)
        proposals = [int(row.argmax()) for row in rows[:3]]
        committed, accepted = sampler.verify(rows, history, proposals)
        if fault == "keeps too much" and accepted < 3 and world.random() < 0.1:
            committed = [*committed[:accepted], proposals[accepted]]
        if fault == "wrong row":
            rows = np.roll(rows, 1, axis=0)
        for i, token in enumerate(committed):
            p = probe.probabilities(rows[i], [*history, *committed[:i]], policy)
            calibration.add("case", i, p, token, proposals[i] if i < 3 else None)
    return calibration


@pytest.mark.parametrize("policy", POLICIES)
def test_the_real_sampler_is_calibrated(policy):
    calibration = windows(POLICIES[policy])
    rows = calibration.report(1e-4)
    assert calibration.outside == 0
    assert all(row["passed"] is not False for row in rows) and any(row["passed"] for row in rows)


@pytest.mark.parametrize("fault", ["keeps too much", "wrong row"])
def test_a_planted_fault_is_found(fault):
    assert any(row["passed"] is False for row in windows({}, fault=fault).report(1e-4))


def test_a_token_outside_the_policy_is_found():
    calibration = probe.Calibration()
    p = probe.probabilities([3.0, 2.0, 1.0], [], SimpleNamespace(temperature=1.0, top_k=1, top_p=1.0, min_p=0.0, repeat_last_n=0))
    calibration.add("case", 0, p, 2)
    assert calibration.outside == 1
