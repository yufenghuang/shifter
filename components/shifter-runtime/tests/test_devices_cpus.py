"""The CPUs beside the cards an engine drives (`devices.cpus_beside`)."""
import os
from types import SimpleNamespace

import pytest

from shifter.runtime.devices import cpus_beside

pytestmark = pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="needs CPU affinity")


def machine(path, sockets):
    for index, cpus in enumerate(sockets):
        (path / f"node{index}").mkdir()
        (path / f"node{index}" / "cpulist").write_text(cpus + "\n")
    return path


def cards(**homes):
    return lambda name: SimpleNamespace(link=None if homes[name] is None else SimpleNamespace(numa_node=homes[name]))


def test_the_cards_socket(tmp_path):
    mine = sorted(os.sched_getaffinity(0))
    nodes = machine(tmp_path, [str(mine[0]), "100000"])
    assert cpus_beside(["a", "b"], nodes=nodes, find=cards(a=0, b=0)) == {mine[0]}
    assert cpus_beside(["a"], nodes=nodes, find=cards(a=1)) is None              # none of its CPUs is ours


def test_nothing_to_choose(tmp_path):
    nodes = machine(tmp_path, ["0", "1"])
    assert cpus_beside([], nodes=nodes, find=cards()) is None
    assert cpus_beside(["a", "b"], nodes=nodes, find=cards(a=0, b=1)) is None    # cards on two sockets
    assert cpus_beside(["a", "b"], nodes=nodes, find=cards(a=0, b=None)) is None # one unknown
    single = tmp_path / "single"
    single.mkdir()
    assert cpus_beside(["a"], nodes=machine(single, ["0-3"]), find=cards(a=0)) is None
