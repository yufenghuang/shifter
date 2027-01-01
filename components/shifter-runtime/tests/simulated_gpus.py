"""Several test GPUs on one real card, for tests and tools only. Production code has no notion of them.

A machine lists test GPUs. Discovery then reports those instead of the real ones: each has its own UUID, PCI address, ordinal of its vendor's API and memory. Everything above the native modules (planning, scheduling, stages, transport, reports) therefore treats
them as different cards. A test identity becomes the real card only where native code opens a device, so each one gets its own
native context, queue or stream, allocator, caches and state, on real hardware with its real capabilities.

What stays physical: the grants of all test GPUs on a card must fit its free memory together, the native budgets still measure
the card, and test GPUs on one Intel card share that card's submission turn.

Nothing here knows a model. Native calls are recognised by their parameter names (``device``, ``device_uuid``).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import wraps
import inspect
import re
import sys
from uuid import UUID, uuid5
import zlib

GIB = 1 << 30
_NAMES = UUID("7d1f3c52-5a0e-4c0c-9a51-3f1d6c0f9e15")
NATIVE = {"_cuda": "cuda", "_hip": "hip", "_sycl_intel": "level_zero", "_sycl_intel_prefill": "level_zero"}     # and its API
DEVICE_NAMES = ("device", "device_uuid")
UNNAMED = ("ScoreStorage", "NativeSampler")          # their bindings name no argument; the first is the CUDA ordinal


@dataclass(frozen=True)
class SimulatedGPU:
    """One test GPU. ``card`` names the real one as ``Inventory.resolve`` does. ``free`` is what other programs left of ``total``."""

    card: str
    total: int
    free: int | None = None
    uuid: str | None = None             # a recorded identity, so that a profile of that machine runs as it is

    @property
    def room(self):
        return self.total if self.free is None else self.free


@dataclass
class Leg:
    """One payload through system RAM: what the producer wrote there, and what the consumer was given."""

    producer: str
    consumer: str
    bytes: int
    written: int                        # checksum of the host slot after the producer's download
    read: int | None = None             # and when the consumer's upload was submitted


def _parameters(function):
    """Parameter names of a Python or pybind11 callable, one list for each overload."""
    target = function.__init__ if isinstance(function, type) else function
    lines = [line for line in (getattr(target, "__doc__", None) or "").splitlines() if re.match(r"^(\d+\. )?\w+\(.*\)( ->|$)", line)]
    if lines:
        found = [re.findall(r"(?:^|[(,] ?)\*{0,2}(\w+): ", line[line.index("("):]) for line in lines]
        return [names[1:] if names[:1] == ["self"] else names for names in found]
    try:
        names = list(inspect.signature(target).parameters)
    except (TypeError, ValueError):
        return []
    return [names[1:] if isinstance(function, type) else names]


class SimulatedMachine:
    """``with SimulatedMachine([...], discover()) as machine:`` installs the test GPUs, and removes them again."""

    def __init__(self, gpus, inventory, live=True):
        self.gpus, self.legs, self.executions = tuple(gpus), [], []
        self.live = live                        # ask the drivers again for free memory; False for a made-up inventory
        self.corrupt = None             # a function of a host slot's bytes, called between the two legs of a payload
        self._undo, self._ordinals = [], {"cuda": {}, "hip": {}}       # test ordinal -> the real card's
        self.cards = [inventory.resolve(gpu.card) for gpu in self.gpus]
        self.devices, counts = [], {}
        for index, (gpu, card) in enumerate(zip(self.gpus, self.cards)):
            if card.free_bytes is not None:
                wanted = sum(g.room for g, c in zip(self.gpus, self.cards) if c is card)
                if wanted > card.free_bytes:
                    raise ValueError(f"the test GPUs on {card.name} want {wanted / GIB:.1f} GiB, and it has "
                                     f"{card.free_bytes / GIB:.1f} GiB free")
            uuid = UUID(gpu.uuid).hex if gpu.uuid else uuid5(_NAMES, f"{card.key}/{index}").hex
            pci = f"fff0:{index + 1:02x}:00.0"
            views = []
            for view in card.views:
                ordinal = counts.get(view.api, 0)
                counts[view.api] = ordinal + 1
                if view.api in self._ordinals:
                    self._ordinals[view.api][ordinal] = view.ordinal
                views.append(replace(view, ordinal=ordinal, uuid=uuid, pci=pci, total_bytes=gpu.total,
                                     free_bytes=None if view.free_bytes is None and card.free_bytes is not None else gpu.room))
            self.devices.append(replace(card, key=f"pci-{pci}", views=tuple(views), link=None))
        if len({device.view(device.views[0].api).uuid for device in self.devices}) != len(self.devices):
            raise ValueError("two test GPUs have the same UUID")

    # --- identities -----------------------------------------------------------------------------------------------------

    def _index(self, value):
        """The test GPU a UUID or PCI address names, or None."""
        text = str(value).strip().lower()
        try:
            text = UUID(text.removeprefix("gpu-")).hex
        except ValueError:
            pass
        return next((i for i, d in enumerate(self.devices) if text in d.uuids or text == d.pci), None)

    def physical(self, value, api=None):
        """The real card's identifier in place of a test one. Anything else is returned as it is."""
        index = self._index(value) if isinstance(value, (str, UUID)) else None
        if index is None:
            return value
        card = self.cards[index]
        if str(value).strip().lower() == self.devices[index].pci:
            return card.pci
        view = card.view(api) if api else None
        return (view or next(view for view in card.views if view.uuid)).uuid

    def cuda_uuids(self):
        views = [view for device in self.devices for view in device.views if view.api == "cuda"]
        return tuple(view.uuid for view in sorted(views, key=lambda view: view.ordinal))

    def mapping(self):
        """What each test GPU is, for the record of a run."""
        return [{"uuid": next(iter(d.uuids)), "card": c.name, "total_gib": round(g.total / GIB, 2), "free_gib": round(g.room / GIB, 2)}
                for g, c, d in zip(self.gpus, self.cards, self.devices)]

    # --- installation ---------------------------------------------------------------------------------------------------

    def _set(self, owner, name, value):
        old = getattr(owner, name)
        self._undo.append(lambda: setattr(owner, name, old))
        setattr(owner, name, value)

    def _everywhere(self, original, replacement):
        """Replace a function in every module that imported it by name."""
        for module in list(sys.modules.values()):
            for name, value in list(getattr(module, "__dict__", {}).items()):
                if value is original:
                    self._set(module, name, replacement)

    def __enter__(self):
        try:
            self._install()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        while self._undo:
            self._undo.pop()()

    def _install(self):
        from shifter.installation import devices as installed, gpu_probes, native_components
        from shifter.recipes import stages
        from shifter.recipes.types.cuda import devices as named
        from shifter.recipes.types.sycl import turn
        from shifter.runtime import transfer, transfer_backends
        import shifter

        for api in list(gpu_probes.PROBES):
            views = [view for device in self.devices for view in device.views if view.api == api]
            old = gpu_probes.PROBES[api]
            self._undo.append(lambda api=api, old=old: gpu_probes.PROBES.__setitem__(api, old))
            gpu_probes.PROBES[api] = lambda views=views, probe=old: self._seen_now(views, probe)
        if self._ordinals["cuda"]:
            facts = {row["device"]: row for row in installed.cuda_devices()}
            rows = tuple({**facts[real], "device": test} for test, real in sorted(self._ordinals["cuda"].items()) if real in facts)
            native_components.activate_cuda_backend(sorted(set(self._ordinals["cuda"].values())))
            self._everywhere(installed.cuda_devices, lambda: rows)
            self._everywhere(named.cuda_device_uuids, self.cuda_uuids)
        real_turn, real_open = turn.turn_of, transfer_backends.open_endpoint
        self._everywhere(real_turn, lambda uuid: real_turn(self.physical(uuid, "level_zero")))
        self._everywhere(real_open, lambda device, api: real_open(self._real(device), api))
        present = {view.api for device in self.devices for view in device.views}
        for name, api in NATIVE.items():
            if api not in present:
                continue                # importing it for nothing can crash: a failed import may leave an exit handler behind
            module = sys.modules.get(f"shifter.{name}")
            if module is None:
                try:
                    module = __import__(f"shifter.{name}", fromlist=["shifter"])
                except ImportError:
                    continue            # this machine or build has no such backend
            if getattr(shifter, name, None) is None:
                shifter.__dict__[name] = module
            self.translate(module)
        self._record(transfer.Handoff, stages.StagedExecution)

    def _seen_now(self, views, probe):
        """The test GPUs as an API sees them now. What the card has lost since the start is missing on each of its test GPUs,
        since nobody can tell whose it is; so memory that stays behind shows."""
        if not self.live or not any(view.free_bytes is not None for view in views):
            return list(views)
        try:
            now = {view.pci: view.free_bytes for view in probe()}
        except (OSError, AttributeError, RuntimeError):
            now = {}                    # no such driver here: a made-up inventory
        seen = []
        for view in views:
            card = self.cards[self._index(view.uuid)]
            start, free = next((v.free_bytes for v in card.views if v.api == view.api), None), now.get(card.pci)
            lost = max(0, start - free) if start is not None and free is not None else 0
            seen.append(view if view.free_bytes is None else replace(view, free_bytes=max(0, view.free_bytes - lost)))
        return seen

    def _real(self, device):
        return self.cards[self.devices.index(device)] if device in self.devices else device

    def translate(self, module):
        """Give the real device to every callable of a native module that names one."""
        api = NATIVE[module.__name__.rpartition(".")[2]]
        for name, function in list(vars(module).items()):
            if name.startswith("__") or not callable(function):
                continue
            if name in ("device_memory", "device_memory_room"):
                self._set(module, name, self._memory(function, api))
                continue
            overloads = [["device"]] if name in UNNAMED else _parameters(function)
            if not any(set(names) & set(DEVICE_NAMES) for names in overloads):
                continue
            positions = {names.index(device) for names in overloads for device in DEVICE_NAMES if device in names}
            if isinstance(function, type):
                self._set(module, name, self._opened(function, positions, api))
            else:
                @wraps(function)
                def call(*args, _function=function, _positions=positions, **options):
                    return _function(*self._arguments(args, _positions, api), **self._options(options, api))
                self._set(module, name, call)

    def _device(self, value, api):
        if type(value) is int and api in self._ordinals:
            if value not in self._ordinals[api]:
                raise ValueError(f"no test GPU has {api.upper()} ordinal {value}")
            return self._ordinals[api][value]
        return self.physical(value, api)

    def _arguments(self, args, positions, api):
        return [self._device(value, api) if i in positions else value for i, value in enumerate(args)]

    def _options(self, options, api):
        return {name: self._device(value, api) if name in DEVICE_NAMES else value for name, value in options.items()}

    def _opened(self, native, positions, api):
        machine = self

        class Opened(native):
            def __init__(self, *args, **options):
                super().__init__(*machine._arguments(args, positions, api), **machine._options(options, api))

        Opened.__name__ = Opened.__qualname__ = native.__name__
        return Opened

    def _memory(self, function, api):
        """Free memory as the test GPU's owner may see it: never more than its own room, nor than the card has."""
        def memory(device):
            if type(device) is int:
                index = next(i for i, d in enumerate(self.devices) if d.view(api) and d.view(api).ordinal == device)
                real = function(self._ordinals[api][device])
                free = min(real["free"], self.gpus[index].room)
                return {**real, "free": free, "total": real["total"] - real["free"] + free}     # what others hold stays theirs
            index = self._index(device)
            real = function(self.physical(device, api))
            return real if index is None else min(real, self.gpus[index].room)
        return memory

    # --- evidence -------------------------------------------------------------------------------------------------------

    def _record(self, handoff, staged):
        send, receive, start, close = handoff.send, handoff.receive, staged.__init__, staged.close
        machine = self

        def slot_bytes(self, slot, size):
            first = slot * self.slot_bytes
            return self.host.array[first:first + size]

        def recorded_send(self, buffer, offset, size):
            sequence = send(self, buffer, offset, size)
            slot = sequence % self.slots
            self.producer.wait(self._download[slot], self.timeout)
            leg = Leg(self.producer.name, self.consumer.name, size, zlib.crc32(slot_bytes(self, slot, size)))
            self.__dict__.setdefault("_legs", {})[sequence] = leg
            machine.legs.append(leg)
            if machine.corrupt is not None:
                machine.corrupt(slot_bytes(self, slot, size))
            return sequence

        def recorded_receive(self, sequence, buffer, offset):
            leg = self.__dict__.get("_legs", {}).pop(sequence, None)
            if leg is not None:
                leg.read = zlib.crc32(slot_bytes(self, sequence % self.slots, leg.bytes))
            return receive(self, sequence, buffer, offset)

        def recorded_start(self, *args, **options):
            start(self, *args, **options)
            machine.executions.append({"open": True, "placements": [stage.placement for stage in self.stages]})
            self.__dict__["_simulated"] = machine.executions[-1]

        def recorded_close(self, *args, **options):
            record = self.__dict__.get("_simulated")
            if record and record["open"]:
                record["open"] = False
                record["kernels"] = self.kernel_report()
                record["memory"] = self.memory_statistics()
            return close(self, *args, **options)

        for owner, name, value in ((handoff, "send", recorded_send), (handoff, "receive", recorded_receive),
                                   (staged, "__init__", recorded_start), (staged, "close", recorded_close)):
            self._set(owner, name, value)

    def problems(self):
        """What a finished run shows against the shared rules; empty if all hold."""
        found = []
        if any(record["open"] for record in self.executions):
            found.append("an execution was not closed")
        if self.executions and max(len(record["placements"]) for record in self.executions) > 1 and not self.legs:
            found.append("no boundary rows went through system RAM")
        edges = {}
        for leg in self.legs:
            edge = edges.setdefault((leg.producer, leg.consumer), [0, 0])
            edge[0] += leg.read is not None and leg.read == leg.written
            edge[1] += leg.read is not None and leg.read != leg.written
        for (producer, consumer), (_, changed) in edges.items():
            if changed:
                found.append(f"{changed} payloads from {producer} to {consumer} changed in RAM")
        for record in self.executions:
            for before, after in zip(record["placements"], record["placements"][1:]):
                if not any(before.device_uuid in a and after.device_uuid in b and good for (a, b), (good, _) in edges.items()):
                    found.append(f"no payload went from layers {before.first_layer}-{before.stop_layer - 1} to the next stage")
            reported = {device["device_uuid"]: device["device"] for device in record.get("kernels") or ()}
            for placement in record["placements"]:
                index, uuid = self._index(placement.device_uuid), placement.device_uuid
                if index is None:
                    found.append(f"a stage runs on {uuid}, which is not a test GPU")
                elif reported.get(uuid) and not self._same_card(reported[uuid], self.cards[index]):
                    found.append(f"the kernel report of {uuid} names {reported[uuid]}, and it stands for {self.cards[index].name}")
                elif record.get("kernels") is not None and uuid not in reported:
                    found.append(f"{uuid} is missing in the kernel report")
        return list(dict.fromkeys(found))

    @staticmethod
    def _same_card(name, card):
        words = set(re.findall(r"\w+", name.lower()))
        return any(len(words & set(re.findall(r"\w+", view.name.lower()))) >= 2 for view in card.views)

    def summary(self):
        moved = {}
        for leg in self.legs:
            entry = moved.setdefault(f"{leg.producer} -> {leg.consumer}", {"payloads": 0, "bytes": 0, "largest": 0})
            entry["payloads"] += 1
            entry["bytes"] += leg.bytes
            entry["largest"] = max(entry["largest"], leg.bytes)
        return {"test_gpus": self.mapping(), "through_ram": moved, "problems": self.problems()}
