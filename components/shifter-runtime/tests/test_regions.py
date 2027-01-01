"""Admission and cleanup of regions sharing GPUs."""
import pytest

from shifter.runtime.memory import MemoryLimitError, MemoryManager
from shifter.runtime.regions import (Demand, FixedRegion, PreparationError, Region, Resizable, SequenceState,
                                     prepare_regions)


class Probe(FixedRegion):
    def __init__(self, name, sizes, log, fail=False):
        super().__init__(name, sizes)
        self.log, self.fail = log, fail

    def prepare(self, accounts):
        super().prepare(accounts)
        self.log.append(("prepare", self.name))
        if self.fail:
            raise RuntimeError("backend refused")

    def close(self):
        self.log.append(("close", self.name))
        super().close()


def used(memory):
    return {key: (pool.reserved, pool.allocated) for key, pool in memory.pools.items()}


def test_fixed_regions_prepare_in_order_and_close_in_reverse():
    memory, log = MemoryManager(100, {"a": 100}), []
    prepared = prepare_regions(memory, "m", [Probe("x", {"a": 40}, log), Probe("y", {"a": 60, "host": 10}, log)])
    assert memory.pool("a").allocated == 100
    prepared.close()
    prepared.close()
    assert log == [("prepare", "x"), ("prepare", "y"), ("close", "y"), ("close", "x")]
    assert used(memory) == {"host": (0, 0), "a": (0, 0)}


def test_a_failed_preparation_releases_only_its_own_memory():
    memory, log = MemoryManager(100, {"a": 100, "b": 100}), []
    survivor = prepare_regions(memory, "first", [FixedRegion("weights", {"a": 30})])
    before = used(memory)
    with pytest.raises(RuntimeError, match="refused"):
        prepare_regions(memory, "second", [Probe("x", {"a": 20}, log), Probe("y", {"b": 20}, log, fail=True),
                                           Probe("z", {"b": 20}, log)])
    assert used(memory) == before and ("close", "z") not in log
    assert [entry for entry in log if entry[0] == "close"] == [("close", "y"), ("close", "x")]
    survivor.close()


def test_minimums_that_do_not_fit_stop_before_any_preparation():
    memory, log = MemoryManager(100, {"a": 100, "b": 10}), []
    with pytest.raises(MemoryLimitError, match="b needs 11"):
        prepare_regions(memory, "m", [Probe("x", {"a": 50}, log), Probe("y", {"b": 11}, log)])
    assert not log and used(memory) == {"host": (0, 0), "a": (0, 0), "b": (0, 0)}


def test_optional_capabilities_are_opt_in():
    region = FixedRegion("weights", {"a": 1})
    assert isinstance(region, Region) and region.declare() == [Demand("a", 1, 1)]
    assert not isinstance(region, Resizable) and not isinstance(region, SequenceState)
    with pytest.raises(ValueError, match="unique"):
        prepare_regions(MemoryManager(1, {"a": 4}), "m", [region, FixedRegion("weights", {"a": 1})])


# --- faults at every step -----------------------------------------------------------------------------

class Stubborn(Probe):
    """Its close fails until ``ready``."""

    ready = False

    def close(self):
        if not self.ready:
            raise RuntimeError(f"{self.name} is busy")
        super().close()


@pytest.mark.parametrize("failing", [0, 1, 2])
@pytest.mark.parametrize("stubborn", [(), (0,), (1,), (0, 1)])
def test_cleanup_reaches_every_region_wherever_preparation_fails(failing, stubborn):
    memory, log = MemoryManager(100, {"a": 100, "b": 100}), []
    survivor = prepare_regions(memory, "first", [FixedRegion("weights", {"a": 30})])
    before = used(memory)
    kinds = [Stubborn if i in stubborn else Probe for i in range(3)]
    regions = [kind(name, {"a": 10, "b": 5}, log, fail=i == failing) for i, (kind, name) in enumerate(zip(kinds, "xyz"))]
    stuck = [i for i in stubborn if i <= failing]          # a region that was never prepared is not closed
    with pytest.raises(RuntimeError) as raised:
        prepare_regions(memory, "second", regions)
    if stuck:
        error = raised.value
        assert isinstance(error, PreparationError) and "backend refused" in repr(error.__cause__)
        assert len(error.__notes__) == len(stuck)
        assert memory.pool("a").allocated == memory.pool("a").reserved == 30 + 10 * len(stuck)
        with pytest.raises(RuntimeError, match="busy"):
            error.remains.close()
        for i in stuck:
            regions[i].ready = True
        error.remains.close()
    else:
        assert "backend refused" in str(raised.value)
    assert used(memory) == before
    prepare_regions(memory, "second", [Probe("x", {"a": 70}, log)]).close()       # and it can be tried again
    survivor.close()


def test_a_teardown_with_one_failure_closes_the_rest_and_can_be_repeated():
    memory, log = MemoryManager(100, {"a": 100}), []
    regions = [Probe("x", {"a": 10}, log), Stubborn("y", {"a": 20}, log), Probe("z", {"a": 30}, log)]
    prepared = prepare_regions(memory, "m", regions)
    with pytest.raises(RuntimeError, match="busy"):
        prepared.close()
    assert [entry for entry in log if entry[0] == "close"] == [("close", "z"), ("close", "x")]
    assert used(memory)["a"] == (20, 20) and not prepared.closed
    regions[1].ready = True
    prepared.close()
    assert used(memory)["a"] == (0, 0) and prepared.closed
