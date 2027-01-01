"""Physical GPUs: one record and one resource owner per card, however many APIs expose it.

Each backend probe reports an :class:`ApiView`, a device as one API sees it. ``build_inventory``
joins the views by PCI address, the only identity every API reports the same way; a view without
one joins by UUID. Two cards of one model have different addresses and stay distinct.

Discovery reports facts and capabilities. It does not decide whether hardware is qualified: a
recipe's execution paths state the features they require, and a device either has them or not.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
import threading
from pathlib import Path
import re
from uuid import UUID

VENDORS = {0x10DE: "nvidia", 0x1002: "amd", 0x8086: "intel"}
_PCI = re.compile(r"^(?:([0-9a-f]{4,8}):)?([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])$")


def pci_address(value) -> str | None:
    """``dddd:bb:dd.f`` in lower case, from any API's spelling; None if there is no address."""
    if value is None:
        return None
    match = _PCI.match(str(value).strip().lower())
    if match is None:
        raise ValueError(f"not a PCI address: {value!r}")
    domain, bus, device, function = (int(part or "0", 16) for part in match.groups())
    return f"{domain:04x}:{bus:02x}:{device:02x}.{function:x}"


def device_uuid(value) -> str | None:
    """The 32-digit lowercase form APIs can be compared in."""
    return None if value is None else UUID(str(value)).hex


@dataclass(frozen=True)
class ApiView:
    """One GPU as one API sees it. ``ordinal`` is that API's index in this process."""

    api: str                          # cuda, hip or level_zero
    ordinal: int
    name: str
    pci: str | None = None
    uuid: str | None = None
    vendor_id: int | None = None
    device_id: int | None = None
    kind: str = "discrete"            # discrete, integrated, virtual or cpu
    total_bytes: int | None = None
    free_bytes: int | None = None     # None if the API cannot say without creating a context
    driver: str | None = None
    features: frozenset = frozenset()
    limits: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "pci", pci_address(self.pci))
        object.__setattr__(self, "uuid", device_uuid(self.uuid))
        object.__setattr__(self, "features", frozenset(self.features))


@dataclass(frozen=True)
class Link:
    """The slowest PCIe link between a device and its root port, and that root port."""

    root_port: str
    gigatransfers: float
    width: int
    numa_node: int | None = None

    @property
    def bytes_per_second(self) -> float:
        """Raw one-direction payload limit; calibration measures what transfers reach."""
        encoding = 0.8 if self.gigatransfers <= 5 else 128 / 130
        return self.gigatransfers * 1e9 * self.width * encoding / 8


@dataclass(frozen=True)
class PhysicalDevice:
    """One card. ``key`` names its ledger account and lasts for this process."""

    key: str
    name: str
    vendor: str
    views: tuple[ApiView, ...]
    link: Link | None = None

    @property
    def pci(self) -> str | None:
        return next((view.pci for view in self.views if view.pci), None)

    @property
    def kind(self) -> str:
        return self.views[0].kind

    @property
    def total_bytes(self) -> int:
        """The smallest total any API reports, so a budget fits every backend's view."""
        totals = [view.total_bytes for view in self.views if view.total_bytes]
        if not totals:
            raise ValueError(f"{self.key}: no API reports the device's memory size")
        return min(totals)

    @property
    def free_bytes(self) -> int | None:
        free = [view.free_bytes for view in self.views if view.free_bytes is not None]
        return min(free) if free else None

    @property
    def apis(self) -> tuple[str, ...]:
        return tuple(sorted({view.api for view in self.views}))

    @property
    def uuids(self) -> frozenset:
        return frozenset(view.uuid for view in self.views if view.uuid)

    def view(self, api: str) -> ApiView | None:
        return next((view for view in self.views if view.api == api), None)

    def supports(self, api: str, features=()) -> bool:
        view = self.view(api)
        return view is not None and set(features) <= view.features


@dataclass(frozen=True)
class Inventory:
    devices: tuple[PhysicalDevice, ...]
    unavailable: dict = field(default_factory=dict)   # api -> why its probe reported nothing

    def __iter__(self):
        return iter(self.devices)

    def __len__(self):
        return len(self.devices)

    def resolve(self, selector) -> PhysicalDevice:
        """The one device named by a UUID, a PCI address, ``api:ordinal`` or its key."""
        text = str(selector).strip().lower()
        api, _, ordinal = text.partition(":")
        if api in ("cuda", "hip", "level_zero") and ordinal.isdigit():
            found = [d for d in self.devices
                     if any(v.api == api and v.ordinal == int(ordinal) for v in d.views)]
        elif _PCI.match(text):
            found = [d for d in self.devices if d.pci == pci_address(text)]
        else:
            try:
                wanted = device_uuid(text.removeprefix("gpu-"))
            except ValueError:
                wanted = None
            found = [d for d in self.devices if d.key == text or (wanted and wanted in d.uuids)]
        if not found:
            raise ValueError(f"no GPU matches {selector!r}; present: {', '.join(d.key for d in self.devices) or 'none'}"
                             + "".join(f"; {api}: {why}" for api, why in self.unavailable.items()))
        if len(found) > 1:
            raise ValueError(f"{selector!r} names several GPUs ({', '.join(d.key for d in found)}); "
                             "use a PCI address")
        return found[0]


def build_inventory(views, *, links=None, unavailable=None) -> Inventory:
    """Join API views into physical devices. ``links(pci)`` supplies topology."""
    groups: list[list[ApiView]] = []
    by_pci: dict[str, list[ApiView]] = {}
    pending = []
    for view in views:
        if view.pci is None:
            pending.append(view)
            continue
        group = by_pci.get(view.pci)
        if group is None:
            group = by_pci[view.pci] = []
            groups.append(group)
        group.append(view)
    for view in pending:
        matches = [group for group in groups if view.uuid and any(v.uuid == view.uuid for v in group)]
        if len(matches) > 1:
            raise ValueError(f"{view.api} device {view.ordinal} has no PCI address and its UUID names several GPUs")
        if matches:
            matches[0].append(view)
        else:
            groups.append([view])
    devices = []
    for group in groups:
        seen = set()
        for view in group:
            if view.api in seen:
                raise ValueError(f"{view.api} reports two devices at {view.pci or view.uuid}")
            seen.add(view.api)
        for attribute in ("vendor_id", "device_id"):
            values = {getattr(view, attribute) for view in group} - {None}
            if len(values) > 1:
                raise ValueError(f"APIs disagree about the {attribute} of the GPU at {group[0].pci}: {sorted(values)}")
        ordered = tuple(sorted(group, key=lambda view: view.api))
        first = ordered[0]
        pci = next((view.pci for view in ordered if view.pci), None)
        vendor_id = next((view.vendor_id for view in ordered if view.vendor_id is not None), None)
        key = f"pci-{pci}" if pci else f"uuid-{first.uuid}" if first.uuid else f"{first.api}-{first.ordinal}"
        devices.append(PhysicalDevice(key, first.name, VENDORS.get(vendor_id, "other"), ordered,
                                      links(pci) if links and pci else None))
    devices.sort(key=lambda device: device.key)
    return Inventory(tuple(devices), dict(unavailable or {}))


def pcie_link(pci: str, sysfs: Path = Path("/sys/bus/pci/devices")) -> Link | None:
    """Linux topology: the narrowest hop's capability (current speed drops when idle).

    Cards with an internal switch can report placeholder speeds behind it, so the path starts at
    the card's upstream port: the highest hop below the root port with the device's vendor.
    """
    node = sysfs / pci
    if not node.exists():
        return None
    node = node.resolve()
    chain = []
    while _PCI.match(node.name):
        chain.append(node)
        node = node.parent
    if not chain:
        return None
    def vendor(hop):
        try:
            return (hop / "vendor").read_text().strip()
        except OSError:
            return None

    upstream = max((index for index, hop in enumerate(chain[:-1]) if vendor(hop) == vendor(chain[0])), default=0)
    hops = []
    for hop in chain[upstream:]:
        try:
            speed = float((hop / "max_link_speed").read_text().split()[0])
            width = int((hop / "max_link_width").read_text())
        except (OSError, ValueError, IndexError):
            continue
        if speed > 0 and 0 < width <= 32:
            hops.append((speed * width, speed, width))
    if not hops:
        return None
    _, speed, width = min(hops)
    try:
        numa = int((chain[0] / "numa_node").read_text())
    except (OSError, ValueError):
        numa = -1
    return Link(chain[-1].name, speed, width, numa if numa >= 0 else None)


def discover(apis=None) -> Inventory:
    """Probe this machine. A missing driver leaves its API out and records why."""
    from shifter.host import gpu_power
    from shifter.installation.gpu_probes import PROBES

    gpu_power.check_gpus_respond()

    views, unavailable = [], {}
    for api in apis or PROBES:
        try:
            views.extend(PROBES[api]())
        except (OSError, AttributeError, RuntimeError) as error:
            unavailable[api] = str(error)
    return build_inventory(views, links=pcie_link, unavailable=unavailable)


def _cpu_list(text) -> set[int]:
    cpus = set()
    for part in filter(None, text.strip().split(",")):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def cpus_beside(selectors, *, nodes=Path("/sys/devices/system/node"), find=None) -> set[int] | None:
    """The CPUs of the one socket that every card in ``selectors`` hangs on, among those this process may use. None where
    that says nothing: one socket, cards on several, or an unknown topology."""
    if not selectors or not hasattr(os, "sched_getaffinity") or len(list(nodes.glob("node[0-9]*"))) < 2:
        return None
    try:
        find = find or discover().resolve
        links = [find(name).link for name in dict.fromkeys(selectors)]
        homes = {link.numa_node if link is not None else None for link in links}
        if len(homes) != 1 or None in homes:
            return None
        return _cpu_list((nodes / f"node{homes.pop()}" / "cpulist").read_text()) & os.sched_getaffinity(0) or None
    except (OSError, ValueError, LookupError):
        return None                         # as in near_host_memory: placement is an optimization


_preparing = threading.local()       # .cpus: what this thread could use before its outermost preparation narrowed it


@contextmanager
def near_host_memory(selector, *, nodes=Path("/sys/devices/system/node"), find=None):
    """Prepare on the CPU socket that the card ``selector`` hangs on. Host memory lands on the socket of the thread
    that touches it first, and a card copies experts from the other socket much more slowly (RTX 4090 beside two
    EPYC 7B13: 263 instead of 326 tok/s with SQ5_K_XL). The thread never leaves the CPUs it was allowed
    when its outermost preparation began, and gets them back afterwards, also after a failure. A thread started inside
    keeps the CPUs it inherits. A machine with one socket, or without this topology, is left alone."""
    before, outermost = None, False
    if hasattr(os, "sched_setaffinity") and len(list(nodes.glob("node[0-9]*"))) > 1:
        try:
            link = (find or (lambda name: discover().resolve(name)))(selector).link
            if link is not None and link.numa_node is not None:
                current = os.sched_getaffinity(0)
                if outermost := not hasattr(_preparing, "cpus"):
                    _preparing.cpus = current
                near = _cpu_list((nodes / f"node{link.numa_node}" / "cpulist").read_text()) & _preparing.cpus
                if near and near != current:
                    os.sched_setaffinity(0, near)
                    before = current
        except (OSError, ValueError):
            pass                            # placement is an optimization: an unknown card or a refused call changes nothing
    try:
        yield
    finally:
        if outermost:
            del _preparing.cpus
        if before is not None:
            try:
                os.sched_setaffinity(0, before)
            except OSError:                 # the CPUs were taken from the process meanwhile; the kernel chose others
                pass
