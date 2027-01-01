"""The rule that tells a numerical difference between two answers from a fault (tools/probes/pass_shapes.py)."""
import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[3] / "tools/probes/pass_shapes.py"
spec = importlib.util.spec_from_file_location("pass_shapes", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

ALONE = {100: {100 + i: ("decode", 1, 1, 0) for i in range(5)}}
SHARED = {100: {**ALONE[100], 102: ("decode", 1, 3, 0), 103: ("decode", 1, 3, 0)}}     # row 2 makes token 3


@pytest.mark.parametrize("answer, shapes, fine", [
    ([1, 2, 3, 4, 5, 6], ALONE, True),
    ([1, 2, 3, 4, 5, 6], SHARED, True),
    ([1, 2, 3, 9, 5, 6], SHARED, True),
    ([1, 2, 3, 4, 9, 6], SHARED, True),
    ([1, 2, 9, 4, 5, 6], SHARED, False),        # before its passes differed
    ([9, 2, 3, 4, 5, 6], SHARED, False),        # the first token comes from the prompt
    ([1, 2, 3, 9, 5, 6], ALONE, False),         # the passes never differed
    ([1, 2, 3, 9, 5, 6], {}, False),            # the passes were not seen
    ([1, 2, 3, 4, 5, 6], {}, True),
    ([1, 2, 3, 4], ALONE, False),               # cut short
])
def test_only_a_difference_after_the_passes_is_explained(answer, shapes, fine):
    assert module.explained(100, answer, [1, 2, 3, 4, 5, 6], shapes, ALONE)[2] is fine


class Bridge:
    def _limit(self, name):
        return 8

    def verify_slots(self, slots, windows, *, positions):
        return "verified"

    verify_async = verify_slots

    def decode_slots(self, slots, ids, *, positions):
        return "decoded"


def test_passes_are_recorded_per_request_and_the_bridge_is_restored():
    bridge = Bridge()
    passes = module.Passes(bridge)
    assert bridge.decode_slots([0, 1], [5, 6], positions=[100, 87]) == "decoded"
    assert bridge.verify_slots([0], [[1, 2]], positions=[101]) == "verified"
    shapes = passes.take()
    assert shapes[100] == {100: ("decode", 1, 2, 0), 101: ("window", 2, 1, 0), 102: ("window", 2, 1, 1)}
    assert shapes[87] == {87: ("decode", 1, 2, 0)}
    assert passes.take() == {}
    passes.close()
    assert not vars(bridge) and passes.bridge is None
