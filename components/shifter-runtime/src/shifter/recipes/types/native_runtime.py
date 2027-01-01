"""The native program compiled for a vendor's runtime: CUDA on NVIDIA GPUs and HIP on AMD GPUs.

Both modules have one interface, so a recipe is written once and names the runtime it uses."""
from dataclasses import dataclass
from functools import cache
import logging

from shifter.installation.native_components import compiled_module

logger = logging.getLogger(__name__)
VENDORS = {"cuda": "nvidia", "hip": "amd"}
NATIVE = tuple(VENDORS)             # the backends that run this program
# What a driver holds on a card beside an engine's buffers: kernels, queues and libraries. A limit on the card counts it, so a planned stage
# leaves room for it. Most that models served under a limit have shown: 145 MiB with CUDA and 1,053 MiB with ROCm, both with DFlash2.
# On Intel it is the room that a VRAM limit keeps free of the engine's own buffers.
DRIVER_BYTES = {"cuda": 152 << 20, "hip": 1088 << 20, "sycl": 384 << 20}


@dataclass(frozen=True)
class EngineTraits:
    """What a backend's engine can do for a stage of a layer split. The shared split code asks this and never the backend's name; another engine
    declares its own line in `TRAITS`."""

    device_sampling: bool       # the final scores stay on the card and are sampled there; else whole rows cross to the host
    cpu_experts: bool           # computes experts that are not on the card on the CPU; else they are copied over the bus
    built_windows: bool         # a stage is built for the drafter's own windows; else its fixed widths hold
    budgeted: bool              # planned, tried and narrowed by the budget engine, which arbitrates its caches from the start; else once connected
    pools_at_load: bool         # sets up bounded expert pools while it loads


TRAITS = {
    "cuda": EngineTraits(device_sampling=True, cpu_experts=True, built_windows=True, budgeted=True, pools_at_load=False),
    "hip": EngineTraits(device_sampling=True, cpu_experts=True, built_windows=True, budgeted=True, pools_at_load=False),
    "sycl": EngineTraits(device_sampling=False, cpu_experts=False, built_windows=False, budgeted=False, pools_at_load=True),
}


def native_module(runtime):
    """`shifter._cuda` or `shifter._hip`."""
    if runtime not in VENDORS:
        raise ValueError(f"no native program for {runtime}")
    if runtime == "hip":
        from shifter.installation.hip import configure_runtime

        configure_runtime()
    return compiled_module(f"_{runtime}")


def clock_keeper(runtime, ordinal):
    """Keeps a card's clocks up while it waits for other cards, if its engine offers that: ``wait()`` behind the card's work,
    ``work()`` in front of its next. None on engines whose cards do not need it."""
    keeper = getattr(native_module(runtime), "ClockKeeper", None)
    return None if keeper is None else keeper(ordinal)


def producer_stream(program, runtime):
    return getattr(program, f"{runtime}_stream")


def split_engines_here(profile):
    """The engines that can run stages of this profile's layer split on this machine: a card has one, and it is installed."""
    from shifter.installation.native_components import activate_cuda_backend
    from shifter.recipes.placement import split_engines
    from shifter.runtime.devices import discover

    found = []
    for engine in split_engines(profile, discover()):
        if engine in VENDORS:
            try:
                if engine == "cuda":            # the build is chosen once, for every card the split may use
                    activate_cuda_backend(range(len(device_uuids(engine))))
                native_module(engine)
            except ImportError as error:
                logger.debug("no stage runs on the %s cards: %s", VENDORS[engine], error)
                continue
        found.append(engine)
    return tuple(found)


def device_key(runtime, ordinal):
    """The physical identity of a runtime's device: its UUID. A device whose driver reports none is known by its ordinal."""
    try:
        uuids = device_uuids(runtime)
    except (OSError, RuntimeError):
        uuids = ()
    return (uuids[ordinal] if ordinal < len(uuids) else None) or f"{runtime}:{ordinal}"


def device_uuids(runtime):
    """UUIDs of a runtime's devices in its own order."""
    if runtime == "cuda":
        from shifter.recipes.types.cuda.devices import cuda_device_uuids

        return cuda_device_uuids()
    return _reported_uuids(runtime)


@cache
def _reported_uuids(runtime):
    from shifter.runtime.devices import discover

    views = sorted((device.view(runtime) for device in discover((runtime,)) if device.view(runtime)), key=lambda view: view.ordinal)
    return tuple(view.uuid for view in views)
