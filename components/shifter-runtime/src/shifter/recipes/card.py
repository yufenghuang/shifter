"""The one card of a model that is not split: the GPU its profile names, or the largest that an installed backend supports. One rule for every
vendor. Recipes receive its result and never look for a card themselves."""
from contextlib import suppress
from dataclasses import dataclass, replace
from importlib.util import find_spec
import logging
from pathlib import Path

from .placement import BACKENDS

logger = logging.getLogger(__name__)
GIB = 2**30
APIS = dict(BACKENDS.values())                                                      # backend -> the API that lists its cards
MODULES = {"cuda": "_cuda", "hip": "_hip", "sycl": "_sycl_intel"}
CUDA_LEAST = (8, 0)
CUDA_DRIVER = 13000             # cuDriverGetVersion of the first driver that runs CUDA 13, 580
AOT_DEVICES = {"bmg-g31": range(0xE220, 0xE224)}        # what the Intel kernels were compiled for -> PCI device numbers


class NoCard(ValueError):
    """No GPU of this machine runs the model with what is installed."""


@dataclass(frozen=True)
class Card:
    backend: str
    view: object            # the ApiView of that backend
    device: object
    unusable: str = ""      # why this installation does not run on it


def installed(backend):
    return find_spec(f"shifter.{MODULES[backend]}") is not None


def compiled_for():
    """The Intel GPU whose machine code this installation holds (cmake/sycl writes it down); "" if its kernels are compiled for the card they find."""
    record = Path(__file__).parents[1] / "_sycl_intel_device.txt"
    return record.read_text().strip() if record.is_file() else ""


def unusable(backend, view):
    """Why this installation does not run on a card; "" if it does."""
    if not installed(backend):
        return f"this installation has no {backend} backend"
    if backend == "cuda":           # an integrated NVIDIA GPU has the same kernels and its memory is the machine's
        if tuple(view.limits.get("compute_capability", CUDA_LEAST)) < CUDA_LEAST:
            return "needs compute capability 8.0 or newer"
        version = (view.driver or "").rpartition(" ")[2]
        return "needs the NVIDIA driver 580 or newer" if version.isdigit() and int(version) < CUDA_DRIVER else ""
    if view.kind != "discrete":
        return "not a discrete GPU"
    if backend == "sycl" and (numbers := AOT_DEVICES.get(compiled_for())) and view.device_id not in (None, *numbers):
        return "this installation has kernels for the Arc Pro B70 only"
    if backend == "hip":
        from .types.native_runtime import native_module

        try:
            if not native_module("hip").device_capabilities(view.ordinal)["compatible"]:
                return "this installation has no kernels for its architecture"
        except (ImportError, RuntimeError) as error:
            return str(error)
    return ""


def cards(inventory):
    """Every GPU with the backend that runs it, in the order of `BACKENDS` and then of its driver."""
    found = []
    for backend, api in BACKENDS.values():
        views = [(device.view(api), device) for device in inventory if BACKENDS.get(device.vendor) == (backend, api) and device.view(api)]
        found += [Card(backend, view, device, unusable(backend, view)) for view, device in sorted(views, key=lambda pair: pair[0].ordinal)]
    return found


def selector(card):
    """Its name in `--device`."""
    return f"{card.view.api}:{card.view.ordinal}"


def describe(card):
    return f"{card.view.name} ({selector(card)}, {card.device.pci or card.device.key}, {(card.view.total_bytes or 0) / GIB:.0f} GiB)"


def choose_card(context, recipes, find=None):
    """The context with the recipe and the card named, unless the profile splits the model or names a recipe that has no card."""
    from shifter.runtime.devices import discover

    profile = context.profile
    asked, selector = profile.get("recipe", "auto"), profile.get("device_uuid")
    able = {recipe.runtime_type: recipe for recipe in recipes
            if recipe.runtime_type in APIS and asked in ("auto", recipe.id) and recipe.supports(context)}
    if profile.get("layer_split") is not None or not able:
        return context
    if "device" in profile and not selector:            # an index in the order of one driver: CUDA's, unless the recipe is another's
        backend = "cuda" if "cuda" in able else next(iter(able))
        return replace(context, profile={**profile, "recipe": able[backend].id})
    if not selector and set(able) == {"sycl"}:
        from shifter.configuration import sycl

        with suppress(KeyError):
            selector = sycl.device_uuid()
    apis = tuple(APIS[backend] for backend in able if installed(backend)) or tuple(APIS[backend] for backend in able)
    inventory = (find or discover)(None if selector else apis)
    offered = cards(inventory)
    if selector:
        device = inventory.resolve(selector)
        offered = [card for card in offered if card.device is device]
        if offered and offered[0].backend not in able:
            raise ValueError(f"{asked} does not run on {describe(offered[0])}")
    offered = [card for card in offered if card.backend in able]
    usable = [card for card in offered if not card.unusable]
    if not usable:
        reasons = [f"{describe(card)}: {card.unusable}" for card in offered] + [f"{api}: {why}" for api, why in inventory.unavailable.items()]
        raise NoCard("no GPU here can run this model" + (": " + "; ".join(reasons) if reasons else
                                                              ". `shifter devices` lists what the drivers report"))
    card = max(usable, key=lambda card: card.view.total_bytes or 0)         # the first of equal ones
    chosen = {"device_uuid": card.view.uuid} if card.backend == "sycl" else {"device": card.view.ordinal}
    logger.debug("GPU: %s", describe(card))
    return replace(context, profile={**{key: value for key, value in profile.items() if key != "device_uuid"},
                                     "recipe": able[card.backend].id, **chosen})
