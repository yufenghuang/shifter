"""Preparation runs on the CPU socket its card hangs on."""
import os
import threading
from types import SimpleNamespace

import pytest

from shifter.runtime import devices

pytestmark = pytest.mark.skipif(not hasattr(os, "sched_setaffinity") or len(os.sched_getaffinity(0)) < 2,
                                reason="needs two CPUs and thread affinity")


@pytest.fixture
def machine(tmp_path):
    cpus = sorted(os.sched_getaffinity(0))
    half = len(cpus) // 2
    sockets = [set(cpus[:half]), set(cpus[half:])]
    for index, owned in enumerate(sockets):
        (tmp_path / f"node{index}").mkdir()
        (tmp_path / f"node{index}" / "cpulist").write_text(",".join(map(str, sorted(owned))) + "\n")
    return tmp_path, sockets, set(cpus)


def card(node):
    return lambda selector: SimpleNamespace(link=SimpleNamespace(numa_node=node))


def test_narrows_and_restores(machine):
    nodes, sockets, everything = machine
    with devices.near_host_memory("cuda:0", nodes=nodes, find=card(1)):
        assert os.sched_getaffinity(0) == sockets[1]
        with devices.near_host_memory("cuda:1", nodes=nodes, find=card(0)):      # a stage on the other socket's card
            assert os.sched_getaffinity(0) == sockets[0]
        assert os.sched_getaffinity(0) == sockets[1]
    assert os.sched_getaffinity(0) == everything


def test_restores_after_a_failed_preparation(machine):
    nodes, _, everything = machine
    with pytest.raises(MemoryError), devices.near_host_memory("cuda:0", nodes=nodes, find=card(0)):
        raise MemoryError
    assert os.sched_getaffinity(0) == everything


def test_leaves_unknown_topology_alone(machine, tmp_path_factory):
    nodes, _, everything = machine
    def missing(selector):
        raise ValueError("no GPU matches")
    for find in (card(None), missing, lambda selector: SimpleNamespace(link=None)):
        with devices.near_host_memory("x", nodes=nodes, find=find):
            assert os.sched_getaffinity(0) == everything
    single = tmp_path_factory.mktemp("one")
    (single / "node0").mkdir()
    with devices.near_host_memory("x", nodes=single, find=missing):
        assert os.sched_getaffinity(0) == everything


def test_reads_ranges():
    assert devices._cpu_list("0-2,8,10-11\n") == {0, 1, 2, 8, 10, 11}


def run_threads(*bodies):
    errors = []
    def guarded(body):
        try:
            body()
        except BaseException as error:
            errors.append(error)
    threads = [threading.Thread(target=guarded, args=(body,)) for body in bodies]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not errors and not any(thread.is_alive() for thread in threads), errors


@pytest.mark.parametrize("order", [(0, 1), (1, 0), "together"])
def test_workers_keep_their_own_limits(machine, order):
    """Neither worker gains a CPU of the other, whichever prepares first, also when they overlap or fail."""
    nodes, sockets, everything = machine
    allowed = [{min(sockets[0]), min(sockets[1])}, {max(sockets[0]), max(sockets[1])}]
    inside = threading.Barrier(2 if order == "together" else 1, timeout=10)

    def worker(index):
        os.sched_setaffinity(0, allowed[index])
        for node in (0, 1):
            with devices.near_host_memory("a", nodes=nodes, find=card(node)):
                inside.wait()
                assert os.sched_getaffinity(0) == allowed[index] & sockets[node]
                inside.wait()
            assert os.sched_getaffinity(0) == allowed[index]
        with pytest.raises(MemoryError), devices.near_host_memory("a", nodes=nodes, find=card(1)):
            raise MemoryError
        assert os.sched_getaffinity(0) == allowed[index]

    if order == "together":
        run_threads(lambda: worker(0), lambda: worker(1))
    else:
        for index in order:
            run_threads(lambda: worker(index))
    assert os.sched_getaffinity(0) == everything


def test_a_thread_started_inside_keeps_what_it_inherits(machine):
    nodes, sockets, _ = machine
    def child():
        assert os.sched_getaffinity(0) == sockets[0]
        with devices.near_host_memory("b", nodes=nodes, find=card(1)):          # not among the CPUs it was given
            assert os.sched_getaffinity(0) == sockets[0]
    with devices.near_host_memory("a", nodes=nodes, find=card(0)):
        run_threads(child)


def test_works_without_an_affinity_api(machine, monkeypatch):
    nodes, _, _ = machine
    monkeypatch.delattr(os, "sched_setaffinity")
    monkeypatch.delattr(os, "sched_getaffinity")
    with devices.near_host_memory("a", nodes=nodes, find=card(0)):
        pass
