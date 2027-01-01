"""Images of requests, for any recipe: decode, encode on one GPU, keep the rows, and describe the prompt they make.

A recipe supplies a `VisionRecipe`: its image geometry, how an image expands in the prompt, and the prompt's positions. A
backend supplies a `VisionEncoder` for one physical GPU. `VisionService` opens it at start (an elastic one at the first image), runs one
image at a time, and returns the rows in host memory, from where every engine takes them: an
image row is small, so that hop costs next to nothing and works for any placement. With elastic residency the encoder is closed
when no image came for a while, and the language model's caches borrow its memory until the next one (runtime/ondemand.py).
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib import import_module
from importlib.util import find_spec
import io
import logging
import threading
import time
from typing import Any, Callable, Protocol

import numpy as np

from shifter.runtime.budgets import cache_borrowers
from shifter.runtime.ondemand import OnDemandComponent, OnDemandGrant
from shifter.runtime.requests import RequestCancelled
from shifter.weights.companion_banks import CompanionWeights
from shifter.processing.images import ImageGeometry, ImagePatches, decode_image, fit_size, image_bytes, image_size, patch_image

logger = logging.getLogger(__name__)
CACHE_BYTES = 64 << 20          # of encoded rows: a conversation sends its images again with every turn


class VisionEncoder(Protocol):
    bytes: int                                                  # device memory it holds
    device_seconds: float                                       # of the last image, first kernel to last

    def encode(self, image: ImagePatches) -> np.ndarray: ...    # BF16 bits, uint16 [image.rows, width]
    def close(self) -> None: ...                                # frees all of it, or raises and may be called again


@dataclass(frozen=True)
class VisionRecipe:
    geometry: ImageGeometry
    expand: Callable[[Any, Any], tuple[list[int], list[int]]]   # (tokens, images) -> tokens, first cell of each image
    media: Callable[..., Any]                                   # (tokens, starts, images, rows) -> PromptMedia
    row_bytes: int = 0                                          # of one encoded row

    @property
    def patch_bytes(self):
        """Of the pixels that make one row."""
        return 3 * self.geometry.cell ** 2


@dataclass(frozen=True)
class VisionTower:
    shape: Any                      # of the encoder, as the backends take it
    recipe: VisionRecipe

    @property
    def patches(self):
        """The most patches of one image."""
        return self.recipe.geometry.max_pixels // self.recipe.geometry.patch ** 2


# vendor -> (the API of the device view an encoder takes, module with `precisions`, `required_bytes` and `open_encoder`)
ENCODERS = {"nvidia": ("cuda", "shifter.recipes.types.native_vision"),
            "amd": ("hip", "shifter.recipes.types.native_vision"),
            "intel": ("level_zero", "shifter.recipes.types.sycl.vision")}
IDLE_TIMEOUT = 120              # seconds an elastic encoder stays loaded after its last image
OVERHEAD = 64 << 20             # libraries, pipelines and allocator slack beside what an encoder asks for


@dataclass(frozen=True)
class VisionPlacement:
    """Where a tower runs and what it may hold there. The language model's stages on that GPU get so much less, loaded or
    not: the first image must not find the memory gone."""
    tower: VisionTower
    projector: str
    device: Any                     # runtime.devices.PhysicalDevice
    bytes: int
    eager: bool = False
    precision: str = "bf16"
    codec: str = "BF16"             # of the projector file
    idle_timeout: float | None = None       # seconds until an unused encoder is closed; None keeps it loaded
    smaller: int = 0                # how many choices of less memory there are

    @property
    def view(self):
        return self.device.view(ENCODERS[self.device.vendor][0])

    @property
    def reserves(self):
        return {uuid: self.bytes for uuid in self.device.uuids}

    def record(self):
        return {"device": self.device.name, "device_uuid": self.view.uuid, "backend": ENCODERS[self.device.vendor][0],
                "precision": self.precision, "projector_quant": self.codec, "reserved_bytes": self.bytes, "load": "eager" if self.eager else "lazy",
                "residency": "resident" if self.idle_timeout is None else "elastic", "idle_timeout": self.idle_timeout,
                "max_image_tokens": self.tower.patches // self.tower.recipe.geometry.merge ** 2}

    def open(self):
        module = import_module(ENCODERS[self.device.vendor][1])
        elastic = {} if self.idle_timeout is None else {
            "grant": OnDemandGrant("vision encoder", self.bytes, OVERHEAD), "idle_timeout": self.idle_timeout}
        return VisionService(self.tower.recipe, lambda: module.open_encoder(
            self.tower.shape, self.projector, self.view, self.tower.patches, self.bytes, self.precision),
            eager=self.eager, placement=self.record(), uuids=self.device.uuids, **elastic)


def vision_placements(settings, tower, inventory, input_device):
    """The placements for a profile's resolved `vision` settings, on the named GPU or the one that takes the prompt: the default
    arithmetic, then those that need less memory. A named precision is the only one."""
    if find_spec("PIL") is None:        # said before a model is loaded, not after
        raise ValueError("images need the Pillow package (pip install pillow); --no-mmproj serves text only")
    device = inventory.resolve(settings.get("device_uuid") or input_device)
    api, module = ENCODERS.get(device.vendor, (None, None))
    if api is None or device.view(api) is None:
        raise ValueError(f"there is no vision encoder for {device.name}")
    precision = settings.get("precision", "auto")
    module = import_module(module)
    codec = CompanionWeights(settings["projector"]).codec
    offered = module.precisions(codec)
    if precision == "auto":
        choices = offered
    elif precision in offered:
        choices = (precision,)
    else:
        raise ValueError(f"the vision encoder on {device.name} runs a {codec} projector in {' or '.join(offered)}, not {precision}")
    idle = settings.get("idle_timeout", IDLE_TIMEOUT) if settings.get("residency") == "elastic" else None
    # Reserved memory helps nobody while the encoder is not loaded; lent memory does, until the first image.
    eager = settings.get("load", "eager" if idle is None else "lazy") == "eager"
    placements = []
    for choice in choices:
        needed = module.required_bytes(tower.shape, tower.patches, choice, device.view(api)) + OVERHEAD
        if not placements or needed < placements[-1].bytes and not choice.endswith("-blas"):    # a baseline for measurements
            placements.append(VisionPlacement(tower, settings["projector"], device, needed, eager, choice, codec, idle))
    return [replace(placement, smaller=len(placements) - 1 - i) for i, placement in enumerate(placements)]


@dataclass(frozen=True)
class PreparedPrompt:
    """A prompt whose images are read but not encoded yet."""
    tokens: list[int]
    starts: list[int]
    images: tuple[ImagePatches, ...]


def warm_up(encoder, geometry):
    """Decode and encode one small blank image, so that loading kernels and the image library is not left to the first request."""
    from PIL import Image

    png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(png, "PNG")
    encoder.encode(patch_image(decode_image(png.getvalue()), geometry))


@contextmanager
def _turn(lock, check):
    """The lock, unless the request ends while it waits for it."""
    while not lock.acquire(timeout=.05):
        check()
    try:
        yield
    finally:
        lock.release()


class VisionService:
    def __init__(self, recipe: VisionRecipe, open_encoder: Callable[[], VisionEncoder], *, eager=False, placement=None,
                 grant=None, idle_timeout=None, uuids=()):
        self._recipe, self._uuids = recipe, frozenset(uuids)
        self._encoding, self._cache_lock = threading.Lock(), threading.Lock()
        self._decoding = threading.Lock()       # a file may have a hundred times the pixels that are kept of it
        self.beat = None                        # when the image now being encoded began
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.placement = dict(placement or {})
        self._counts = {"images_encoded": 0, "images_reused": 0, "rows_encoded": 0, "device_seconds": 0.0,
                        "encode_seconds": 0.0}

        what = " ".join(filter(None, (self.placement.get("projector_quant"), "vision tower")))
        level = logging.DEBUG if eager else logging.INFO        # at the start it is part of a step

        def opened():
            logger.log(level, "Loading %s on %s.", what, self.placement.get("device", "the GPU"))
            began = time.perf_counter()
            encoder = open_encoder()
            if eager:
                try:
                    warm_up(encoder, recipe.geometry)
                except BaseException:
                    encoder.close()
                    raise
            logger.log(level, "Vision ready in %.0f ms (%.0f MiB).", 1000 * (time.perf_counter() - began), encoder.bytes / 2 ** 20)
            return encoder
        self._tower = OnDemandComponent(opened, grant=grant, idle_timeout=idle_timeout, eager=eager)

    def connect(self, owners, between_steps):
        """The prepared models are ready: those on the encoder's GPU may borrow its memory while it is closed."""
        borrowers, limits = cache_borrowers(owners, self._uuids) if self._tower.grant is not None else ((), ())
        for limit in limits:
            logger.warning("The vision encoder's memory stays reserved while it is closed: %s", limit)
        self._tower.connect(borrowers, between_steps, limits)

    @property
    def _encoder(self):
        return self._tower.current

    # ---- before a request is queued ----

    def read(self, urls, max_rows=None, admit=lambda size: None, check=lambda: None):
        """Decode and cut the images of a request. Everything that can be wrong with them is found here. ``admit`` is asked once for the
        host bytes that all of them will hold, from their headers, before any pixel is decoded; ``check`` raises for a request that ended."""
        geometry, rows = self._recipe.geometry, 0

        def each(step, items):
            for index, item in enumerate(items):
                check()
                try:
                    yield step(item)
                except ValueError as error:
                    raise ValueError(f"image {index + 1}: {error}") from None

        def header(url):
            nonlocal rows
            data = image_bytes(url)
            height, width = fit_size(*image_size(data), geometry)
            rows += height * width // geometry.cell ** 2
            if max_rows is not None and rows > max_rows:
                raise OverflowError(f"the images need more than the {max_rows} tokens of the context")
            return data

        def pixels(data):
            with _turn(self._decoding, check):
                return patch_image(decode_image(data), geometry)
        files = list(each(header, urls))
        # First the pixels beside the encoded rows, then the rows and the copy that an engine makes of them for its slot.
        encoded = self._recipe.row_bytes
        admit(rows * max(self._recipe.patch_bytes + encoded, 2 * encoded))
        return tuple(each(pixels, files))

    def expand(self, tokens, images):
        tokens, starts = self._recipe.expand(tokens, images)
        return PreparedPrompt(tokens, starts, tuple(images))

    # ---- rows ----

    def encode(self, prompt: PreparedPrompt, cancel=None, spent=lambda seconds: None):
        """The `PromptMedia` of a prompt. Images whose rows are kept are not encoded again. ``spent`` is told the seconds of each other one in
        the encoder, without those of loading it."""
        def check():
            if cancel is not None and cancel.is_set():
                raise RequestCancelled("the request was cancelled")
        rows = []
        with self._tower.interest():        # one encoder for all images of the prompt
            for image in prompt.images:
                check()
                rows.append(self._rows(image, check, spent))
        return self._recipe.media(prompt.tokens, prompt.starts, prompt.images, rows)

    def _kept(self, digest):
        with self._cache_lock:
            if (rows := self._cache.get(digest)) is not None:
                self._cache.move_to_end(digest)
                self._counts["images_reused"] += 1
            return rows

    @contextmanager
    def _timed(self):
        self.beat = time.monotonic()
        try:
            yield
        finally:
            self.beat = None

    def _rows(self, image, check=lambda: None, spent=lambda seconds: None):
        if (rows := self._kept(image.digest)) is not None:
            return rows
        with _turn(self._encoding, check), self._timed():
            if (rows := self._kept(image.digest)) is not None:          # another request encoded it meanwhile
                return rows
            # After a failure the next image starts from a new encoder.
            with self._tower.use(check) as encoder:
                began = time.perf_counter()
                rows = encoder.encode(image)
                seconds, device_seconds = time.perf_counter() - began, encoder.device_seconds
            spent(seconds)
            if rows.dtype != np.uint16 or rows.shape[0] != image.rows:
                raise RuntimeError("the vision encoder returned the wrong rows")
            if not np.all(rows & 0x7F80 != 0x7F80):
                raise RuntimeError("the vision encoder returned values that are not finite")
            rows.setflags(write=False)
            with self._cache_lock:
                self._counts["images_encoded"] += 1
                self._counts["rows_encoded"] += image.rows
                self._counts["encode_seconds"] += seconds
                self._counts["device_seconds"] += device_seconds
                self._cache[image.digest] = rows
                while sum(kept.nbytes for kept in self._cache.values()) > CACHE_BYTES:
                    self._cache.popitem(last=False)
        return rows

    def statistics(self):
        encoder = self._encoder
        with self._cache_lock:
            return {"kind": "vision_encoder", **self.placement, "loaded": encoder is not None,
                    "device_bytes": encoder.bytes if encoder is not None else 0,
                    "cached_row_bytes": sum(rows.nbytes for rows in self._cache.values()), **self._counts,
                    **self._tower.statistics, **({"grant": grant.record()} if (grant := self._tower.grant) is not None else {})}

    def close(self):
        self._tower.close()
        with self._cache_lock:
            self._cache.clear()
