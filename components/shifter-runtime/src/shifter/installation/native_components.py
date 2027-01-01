"""Inspect installed compiled-component declarations without importing binaries."""
from __future__ import annotations
from importlib import import_module
import json
import logging
import re
import sys
from pathlib import Path
from threading import Lock

from shifter.host.platform import matches_host


_package = Path(__file__).parents[1]
_general_metadata = _package / "recipes/types/cuda/component.json"
_backend_lock = Lock()
_active_metadata = None
logger = logging.getLogger(__name__)


_BUILD_SWITCH = {"_cuda": "SHIFTER_BUILD_CUDA", "_hip": "SHIFTER_BUILD_HIP",
                 "_sycl_intel": "SHIFTER_BUILD_SYCL", "_sycl_intel_prefill": "SHIFTER_BUILD_SYCL", "_transfer_sycl": "SHIFTER_BUILD_SYCL"}


def compiled_module(name):
    """`shifter.<name>`, a compiled backend of this installation. One that was not built is an error that names its build switch."""
    package = sys.modules["shifter"]
    if (module := getattr(package, name, None)) is not None:
        return module
    try:
        return import_module(f"shifter.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"shifter.{name}":
            raise
        switch = _BUILD_SWITCH[name]
        raise RuntimeError(f"this installation has no {switch.rpartition('_')[2]} backend (shifter.{name}): "
                           f"install a build made with {switch}=ON, see docs/install.md") from error
    except ImportError as error:                # built, but a library of the vendor's runtime is not on this machine
        hint = (". This Python brings an older C++ library than the backend was built with: install Shifter into an environment "
                "of the system's Python, or update the environment's libstdc++") if "GLIBCXX_" in str(error) else ""
        raise RuntimeError(f"the {_BUILD_SWITCH[name].rpartition('_')[2]} backend cannot be loaded: {error}{hint}") from error


def architecture_supports(architecture, capability):
    """Match an installed CMake CUDA target, including its forward-compatible PTX.

    Architecture-specific a/f targets remain exact matches. This is binary
    compatibility only; operation/profile support is checked by preparation.
    """
    if not isinstance(architecture, str):
        raise ValueError('CUDA architecture declaration must be a string')
    match = re.fullmatch(r'([1-9][0-9]+)([af]?)(?:-(real|virtual))?', architecture)
    if match is None:
        raise ValueError('unsupported CUDA architecture declaration: ' + architecture)
    if (not isinstance(capability, (list, tuple)) or len(capability) != 2 or
            any(type(v) is not int or v < 0 for v in capability)):
        raise ValueError('invalid CUDA compute capability')
    target, specific, code = match.groups()
    target = int(target)
    device = capability[0] * 10 + capability[1]
    if specific:
        return device == target
    has_real = code != 'virtual'
    has_ptx = code != 'real'
    return ((has_real and device // 10 == target // 10 and device >= target) or
            (has_ptx and device >= target))


def _specialized_components():
    """Discover build-isolated implementations shipped alongside the general library."""
    components = []
    for path in _package.glob("_cuda_*/component.json"):
        data = json.loads(path.read_text())
        priority = data.get("selection_priority", 0)
        if type(priority) is not int:
            raise ValueError("native component selection_priority must be an integer")
        components.append((priority, path))
    return [path for _, path in sorted(components, key=lambda entry: (-entry[0], entry[1]))]


def component_availability(device=0, *, metadata=None, devices=None, host=None):
    """Check the bundled CUDA binary's host and device requirements."""
    if metadata is None:
        candidates = _specialized_components()
        if candidates and devices is None:
            from .devices import cuda_devices
            devices = cuda_devices()
        for path in candidates:
            assessment = component_availability(device, metadata=path, devices=devices, host=host)
            if assessment["status"] == "compatible":
                return assessment
    path = Path(metadata) if metadata is not None else _general_metadata
    pending = ['model numerical profile', 'geometry and workspace', 'state/features']
    if not path.is_file():
        return {'status': 'pending', 'reason': 'native component is not built',
                'preparation_checks': pending}
    data = json.loads(path.read_text())
    if data.get('schema') != 1 or data.get('backend') != 'cuda':
        raise ValueError('unsupported native component declaration')
    result = {'component': data['id'], 'preparation_checks': pending}
    if not matches_host(data.get('host', {}), host):
        return {**result, 'status': 'incompatible',
                'reason': 'installed native artifact is incompatible with this host'}

    if devices is None:
        from .devices import cuda_devices
        devices = cuda_devices()
    selected = next((row for row in devices if row['device'] == device
                     and row.get('backend', 'cuda') == 'cuda'), None)
    if selected is None:
        return {**result, 'status': 'unavailable', 'reason': 'selected CUDA device is unavailable'}

    architectures = data.get('cuda_architectures')
    capability = selected['compute_capability']
    if architectures is None:
        compatible = capability in data['compute_capabilities']
    else:
        if not isinstance(architectures, list) or not architectures:
            raise ValueError('cuda_architectures must be a nonempty list')
        matches = [architecture_supports(target, capability) for target in architectures]
        compatible = any(matches)

    features = data.get('features', {})
    if not isinstance(features, dict) or any(type(value) is not bool for value in features.values()):
        raise ValueError('native component features must be boolean flags')
    return {**result, 'status': 'compatible' if compatible else 'incompatible',
            'device': selected, 'cuda_architectures': architectures, 'compiled_features': features,
            'reason': 'installed binary matches device' if compatible else
                      'no compatible installed native implementation for this device'}


_warned = set()


def _warn_of_portable_code(ordinals):
    """A build for several architectures leaves out what its oldest one lacks. It runs on a newer card, correct and much slower: say so."""
    if not _general_metadata.is_file() or json.loads(_general_metadata.read_text()).get("features", {}).get("tma") is not False:
        return
    from .devices import cuda_devices
    if new := [row for row in cuda_devices() if row["device"] in ordinals - _warned and row.get("backend", "cuda") == "cuda" and row["compute_capability"][0] >= 12]:
        _warned.update(row["device"] for row in new)
        logger.warning("GPU %s runs the portable CUDA code, which decodes about a quarter slower there than the code for its architecture. Install "
                       "a wheel that holds the Blackwell backend, or build with CMAKE_CUDA_ARCHITECTURES=120a-real (docs/install.md).",
                       ", ".join(str(row["device"]) for row in new))


def activate_cuda_backend(ordinals):
    """Select one native CUDA backend for all devices used by this server."""
    global _active_metadata
    if _active_metadata is not None:
        return
    ordinals = frozenset(ordinals)
    if not ordinals:
        return
    with _backend_lock:
        if _active_metadata is not None:
            return
        candidates = _specialized_components()
        if not candidates:
            _warn_of_portable_code(ordinals)
            return
        from .devices import cuda_devices

        devices = cuda_devices()
        partially_compatible = False
        for path in candidates:
            compatible = {
                ordinal for ordinal in ordinals if component_availability(
                    ordinal, metadata=path, devices=devices,
                )["status"] == "compatible"
            }
            if compatible == ordinals and "shifter._cuda" not in sys.modules:
                module = import_module(f"shifter.{path.parent.name}._cuda")
                sys.modules["shifter._cuda"] = module
                setattr(sys.modules["shifter"], "_cuda", module)
                _active_metadata = path
                return
            partially_compatible |= bool(compatible)
        _active_metadata = _general_metadata
        if partially_compatible:
            logger.warning("Using the general CUDA backend for this process. Selecting an optimized "
                           "component requires compatibility with every serving device and a fresh CUDA import.")
        _warn_of_portable_code(ordinals)


def active_cuda_availability(device):
    if _active_metadata is None:
        return component_availability(device)
    return component_availability(device, metadata=_active_metadata)
