"""memory.backing.engram: where the token tables are, and that a copy in RAM is charged before the rest is planned."""
from types import SimpleNamespace

import pytest

from shifter.recipes.shifter.qwen4_moe import sycl_engine
from shifter.recipes.shifter.qwen4_moe.sycl_engine import SharedPreparedWeights

GIB = 1 << 30


class Ledger:
    def __init__(self, limit=64 * GIB):
        self.limit, self.used = limit, 0

    def allocate(self, size):
        self.used += size
        return SimpleNamespace(free=lambda: self.__setattr__("used", self.used - size))


@pytest.fixture
def weights(monkeypatch):
    monkeypatch.setattr(sycl_engine, "token_table_bytes", lambda reader: 11 * GIB)
    result = SharedPreparedWeights()
    result.reader = None
    return result


def engram(backing, **limits):
    return {**limits, "backing": {"engram": backing}}


def place(weights, memory, ledger, others=0):
    """RAM charged for the tables; ``others``: GiB that the plan for the rest wants under a RAM limit."""
    limit = (memory or {}).get("ram_limit_gib")

    def plan(held):
        return "all" if limit is None or others * GIB + held <= limit * GIB else "less"
    weights._place_token_tables(memory, ledger, plan)
    assert (ledger.used > 0) == (weights._table_charge is not None)
    return ledger.used // GIB


@pytest.mark.parametrize("memory", [None, {}, engram("auto"), {"ram_limit_gib": 24, "vram_limit_gib": 12}, engram("ram", ram_limit_gib=16)])
def test_ram_that_is_granted_holds_the_tables(weights, memory):
    assert place(weights, memory, Ledger()) == 11


@pytest.mark.parametrize("memory, ledger, others", [
    (engram("file"), Ledger(), 0), ({"vram_limit_gib": 12}, Ledger(), 0), ({}, Ledger(8 * GIB), 0),         # chosen; no RAM granted; none free
    ({"ram_limit_gib": 8}, Ledger(), 0), ({"ram_limit_gib": 24}, Ledger(), 14)])                            # too small; the experts need it
def test_tables_stay_in_the_file_where_ram_does_not_hold_them_too(weights, memory, ledger, others):
    assert place(weights, memory, ledger, others) == 0


def test_tables_beyond_the_ram_limit_are_refused(weights):
    with pytest.raises(ValueError, match="RAM limit allows 8"):
        place(weights, engram("ram", ram_limit_gib=8), Ledger())
