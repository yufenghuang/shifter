"""The test-GPU harness itself: it must keep test GPUs apart, keep the real card's limits, and notice broken rules."""
import sys
import threading
from collections import Counter
from types import ModuleType

import numpy as np
import pytest

import shifter
from shifter.recipes.chain import ChainBridge, ChainStage, StageSpec
from shifter.recipes.stages import StagedExecution
from shifter.recipes.types.cuda import devices as named
from shifter.recipes.types.sycl import turn
from shifter.runtime import transfer
from shifter.runtime.budgets import BudgetEngine
from shifter.runtime.devices import ApiView, build_inventory, discover
from simulated_gpus import GIB, SimulatedGPU, SimulatedMachine
from test_budget_engine import Plan, Recipe, declaration
from test_memory_ledger import FakeNative
from test_stage_chain import HIDDEN, LAYERS, MAX_ROWS, VOCAB, Kernel, generate
from test_transfer import FakeEndpoint

NV, AMD, INTEL = ("%032x" % n for n in (0xA6000, 0x9700, 0xB70))


def real_machine():
    return build_inventory([
        ApiView("cuda", 0, "NVIDIA RTX A6000", "0000:01:00.0", NV, 0x10DE, total_bytes=48 * GIB, free_bytes=47 * GIB),
        ApiView("hip", 0, "AMD Radeon R9700", "0000:03:00.0", AMD, 0x1002, total_bytes=32 * GIB, free_bytes=31 * GIB),
        ApiView("level_zero", 0, "Intel Arc Pro B70", "0000:06:00.0", INTEL, 0x8086, total_bytes=32 * GIB, free_bytes=30 * GIB)])


@pytest.fixture
def native(monkeypatch):
    """Fake native modules that note which device they were given."""
    seen = []
    cuda, hip, sycl = (ModuleType(f"shifter.{name}") for name in ("_cuda", "_hip", "_sycl_intel"))

    class DeviceLedger:
        def __init__(self, device, ceiling):
            seen.append(("ledger", device))
            self.device, self.ceiling = device, ceiling

    class Program:
        def __init__(self, artifact, device, context=0):
            seen.append(("program", device))

    class WeightStore:
        def __init__(self, path, device_uuid, verify=False):
            seen.append(("weights", device_uuid))

    cuda.DeviceLedger, cuda.Program = DeviceLedger, Program
    cuda.device_memory = lambda device: {"free": 47 * GIB, "total": 48 * GIB, "system_available": 64 * GIB}
    cuda.rows_to_bf16 = lambda rows, out: None
    hip.Program, sycl.WeightStore = Program, WeightStore
    sycl.device_memory_room = lambda uuid: seen.append(("room", uuid)) or 31 * GIB
    for module in (cuda, hip, sycl):
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(shifter, module.__name__.rpartition(".")[2], module, raising=False)
    monkeypatch.setattr("shifter.installation.native_components.activate_cuda_backend", lambda ordinals: None)
    monkeypatch.setattr("shifter.installation.devices.cuda_devices", lambda: ({"device": 0, "name": "A6000"},))
    cuda.seen = seen
    from shifter.installation import gpu_probes
    for api in list(gpu_probes.PROBES):         # no test here may load a real driver
        monkeypatch.setitem(gpu_probes.PROBES, api, lambda api=api: [v for d in real_machine() for v in d.views if v.api == api])
    return cuda, hip, sycl


def test_test_gpus_are_different_cards_above_the_native_modules_and_the_real_one_below(native):
    cuda, hip, sycl = native
    with SimulatedMachine([SimulatedGPU("cuda:0", 8 * GIB, 7 * GIB), SimulatedGPU("cuda:0", 12 * GIB), SimulatedGPU(INTEL, 10 * GIB),
                           SimulatedGPU(INTEL, 14 * GIB), SimulatedGPU(AMD, 9 * GIB), SimulatedGPU(AMD, 9 * GIB)], real_machine()):
        found = discover()
        assert len({d.key for d in found}) == len({u for d in found for u in d.uuids}) == 6
        assert [v.free_bytes // GIB for d in found for v in d.views if v.api == "cuda"] == [7, 12]
        first, second = named.cuda_device_uuids()
        assert first != second and NV not in (first, second)
        assert cuda.device_memory(0)["free"] == 7 * GIB and cuda.device_memory(1)["free"] == 12 * GIB
        cuda.DeviceLedger(1, 5), cuda.DeviceLedger(device=0, ceiling=5), cuda.Program("model", 1)
        intel = [d.view("level_zero").uuid for d in found if d.vendor == "intel"]
        sycl.WeightStore("model", intel[1])
        assert sycl.device_memory_room(intel[0]) == 10 * GIB
        assert cuda.seen == [("ledger", 0), ("ledger", 0), ("program", 0), ("weights", INTEL), ("room", INTEL)]
        hip.Program("model", 1)
        assert cuda.seen[-1] == ("program", 0)              # the second test GPU of the one AMD card
        assert isinstance(cuda.DeviceLedger(1, 5), cuda.DeviceLedger)
        with pytest.raises(ValueError, match="ordinal 2"):
            cuda.Program("model", 2)


def test_memory_that_stays_behind_on_the_card_shows_on_its_test_gpus(native, monkeypatch):
    from dataclasses import replace
    from shifter.installation import gpu_probes

    left = [0]
    cards = real_machine()
    monkeypatch.setitem(gpu_probes.PROBES, "cuda", lambda: [
        replace(v, free_bytes=v.free_bytes - left[0]) for d in cards for v in d.views if v.api == "cuda"])
    with SimulatedMachine([SimulatedGPU("cuda:0", 8 * GIB), SimulatedGPU("cuda:0", 12 * GIB)], cards):
        assert [d.free_bytes // GIB for d in discover(["cuda"])] == [8, 12]
        left[0] = 2 * GIB
        assert [d.free_bytes // GIB for d in discover(["cuda"])] == [6, 10]


def test_everything_is_put_back(native):
    from shifter.installation import gpu_probes
    from shifter.runtime import transfer_backends

    before = (dict(gpu_probes.PROBES), named.cuda_device_uuids, turn.turn_of, transfer_backends.open_endpoint,
              transfer.Handoff.send, StagedExecution.close, *map(dict, map(vars, native)))
    with pytest.raises(KeyError), SimulatedMachine([SimulatedGPU("cuda:0", GIB)] * 2, real_machine()):
        raise KeyError
    assert before == (dict(gpu_probes.PROBES), named.cuda_device_uuids, turn.turn_of, transfer_backends.open_endpoint,
                      transfer.Handoff.send, StagedExecution.close, *map(dict, map(vars, native)))


def test_test_gpus_cannot_have_more_than_their_card():
    with pytest.raises(ValueError, match="want 48.0 GiB, and it has 47.0 GiB free"):
        SimulatedMachine([SimulatedGPU("cuda:0", 24 * GIB)] * 2, real_machine())
    SimulatedMachine([SimulatedGPU("cuda:0", 24 * GIB, 23 * GIB)] * 2, real_machine())
    with pytest.raises(ValueError, match="same UUID"):
        SimulatedMachine([SimulatedGPU("cuda:0", GIB, uuid=AMD)] * 2, real_machine())


def test_test_gpus_on_one_card_have_grants_of_their_own(monkeypatch):
    """The ledger holds one limit for each CUDA card. Two cards of different size must not meet in it."""
    module = ModuleType("shifter._cuda")
    fake = FakeNative()
    module.DeviceLedger = fake.DeviceLedger
    module.device_memory = lambda device: {"free": 40 * GIB, "total": 48 * GIB, "system_available": 64 * GIB}
    module.HostLedger, module.MemoryBudget = fake.HostLedger, fake.MemoryBudget
    monkeypatch.setitem(sys.modules, "shifter._cuda", module)
    monkeypatch.setattr(shifter, "_cuda", module, raising=False)
    monkeypatch.setattr("shifter.installation.native_components.activate_cuda_backend", lambda ordinals: None)
    monkeypatch.setattr("shifter.installation.devices.cuda_devices", lambda: ({"device": 0, "name": "A6000"},))
    from shifter.recipes.contracts import MemoryLimits

    def plans(devices):
        return [Plan(Recipe(declaration(4 * GIB)), {"device": device}, MemoryLimits(device_bytes=gib * GIB, host_bytes=64 * GIB))
                for device, gib in zip(devices, (6, 14))]

    with pytest.raises(ValueError, match="same memory.vram_limit_gib"):
        BudgetEngine({"cuda": module}).entries(plans((0, 0)))
    with SimulatedMachine([SimulatedGPU("cuda:0", 6 * GIB), SimulatedGPU("cuda:0", 14 * GIB)], real_machine()):
        engine = BudgetEngine({"cuda": module})
        assert len(engine.entries(plans((0, 1)))) == 2
        assert [gpu.capacity // GIB for gpu in engine.ledger.gpus.values()] == [6, 14]


def test_test_gpus_on_one_intel_card_share_its_submission_turn():
    """Two native contexts on one B70 are still one B70. Two B70s are not."""
    other = "%032x" % 0xB71
    cards = build_inventory([ApiView("level_zero", 0, "Intel B70", "0000:06:00.0", INTEL, 0x8086, total_bytes=32 * GIB),
                             ApiView("level_zero", 1, "Intel B70", "0000:07:00.0", other, 0x8086, total_bytes=32 * GIB)])
    with SimulatedMachine([SimulatedGPU(INTEL, GIB), SimulatedGPU(INTEL, GIB), SimulatedGPU(other, GIB)], cards) as machine:
        first, second, elsewhere = (turn.turn_of(next(iter(d.uuids))) for d in machine.devices)
        assert first is second and first is not elsewhere
        entered = []
        with first:
            worker = threading.Thread(target=lambda: elsewhere.__enter__() and entered.append(True) or elsewhere.__exit__())
            worker.start(), worker.join(5)
            assert entered and not worker.is_alive()


def chain(machine, cuts, handoff=transfer.Handoff):
    names = [next(iter(d.uuids)) for d in machine.devices]
    bounds = [0, *cuts, LAYERS]
    stages = [ChainStage(StageSpec(name, first, stop), Kernel(first, stop, Counter()), HIDDEN, HIDDEN, FakeEndpoint(f"cuda:{name}:{first}"))
              for name, first, stop in zip(names, bounds, bounds[1:])]
    bridge = ChainBridge(stages, LAYERS, max_rows=MAX_ROWS, handoff=lambda a, b, size: handoff(a, b, size, pinned=True))
    execution = StagedExecution(stages, bridge, None, context_size=256, batch_size=64, vocabulary=VOCAB, min_prefill=4,
                                prefill_width=MAX_ROWS, close=bridge.close)
    execution.reserve(1)
    return execution


def machine_of(count):
    return SimulatedMachine([SimulatedGPU("cuda:0", GIB)] * count, real_machine())


def test_every_boundary_is_seen_in_ram(native):
    with machine_of(1) as machine:
        expected = generate(chain(machine, []))
    with machine_of(4) as machine:
        execution = chain(machine, [1, 3, 6])
        assert "an execution was not closed" in machine.problems()
        assert (generate(execution) == expected).all()
        execution.close()
        assert machine.problems() == []
        assert len(machine.summary()["through_ram"]) == 3
        assert all(leg.read == leg.written for leg in machine.legs)


def test_rows_that_do_not_go_through_ram_are_a_problem(native):
    class Shortcut(transfer.Handoff):
        """Passes the producer's buffer straight on. A second real card could not be reached like this."""

        def send(self, buffer, offset, size):
            self.buffer = bytes(buffer.handle)
            return 0

        def receive(self, sequence, buffer, offset):
            np.frombuffer(buffer.handle, np.uint8)[:] = np.frombuffer(self.buffer, np.uint8)
            return self.consumer.submitted

    with machine_of(2) as machine:
        execution = chain(machine, [3], Shortcut)
        generate(execution)
        execution.close()
        assert "no boundary rows went through system RAM" in machine.problems()


def test_a_changed_row_in_ram_changes_the_answer_and_is_reported(native):
    with machine_of(2) as machine:
        first = chain(machine, [3])
        expected = generate(first)
        first.close()

        def corrupt(rows):
            rows[3] ^= 0x40
            machine.corrupt = None

        machine.corrupt = corrupt
        second = chain(machine, [3])
        assert not np.array_equal(generate(second), expected)
        second.close()
        assert any("changed in RAM" in problem for problem in machine.problems())


def test_a_stage_on_an_unknown_gpu_and_a_wrong_kernel_report_are_problems(native):
    with machine_of(2) as machine:
        execution = chain(machine, [3])
        generate(execution)
        execution.close()
        record = machine.executions[0]
        record["kernels"][0]["device"] = "AMD Radeon R9700"
        assert any("stands for NVIDIA RTX A6000" in problem for problem in machine.problems())
        record["kernels"] = record["kernels"][1:]
        assert any("missing in the kernel report" in problem for problem in machine.problems())
