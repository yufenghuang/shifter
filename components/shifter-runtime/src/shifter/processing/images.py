"""Turn an image file into the patch rows a vision encoder reads.

Nothing here knows a model: the caller supplies an `ImageGeometry` from the encoder's own metadata. Limits are checked on
the file's header, before its pixels are decoded.
"""
from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
import hashlib
import io
import math
import re
import warnings

import numpy as np

MAX_ENCODED_BYTES = 32 * 1024 * 1024
MAX_DECODED_PIXELS = 64 * 1024 * 1024
MAX_ASPECT_RATIO = 200
FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
_DATA_URL = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,", re.ASCII)


@dataclass(frozen=True)
class ImageGeometry:
    patch: int = 16
    merge: int = 2
    min_pixels: int = 65_536
    max_pixels: int = 16_777_216

    @property
    def cell(self):
        """Pixels of a side of one merged row."""
        return self.patch * self.merge

    def limited(self, max_rows):
        """The same geometry with images scaled down to `max_rows` merged rows."""
        pixels = min(self.max_pixels, max_rows * self.cell ** 2) if max_rows else self.max_pixels
        if pixels < self.min_pixels:
            raise ValueError(f"max_image_tokens must be at least {self.min_pixels // self.cell ** 2}")
        return ImageGeometry(self.patch, self.merge, self.min_pixels, pixels)


@dataclass(frozen=True)
class ImagePatches:
    """One image as the encoder reads it: RGB bytes, one row a patch, the patches of a merged cell next to each other."""
    pixels: np.ndarray              # uint8 [grid_h * grid_w, 3 * patch * patch], channel then row then column
    grid: tuple[int, int]           # patches: rows, columns
    merge: int
    digest: str                     # of the pixels and the grid: equal digests give equal rows

    @property
    def rows(self):
        return self.pixels.shape[0] // self.merge ** 2


def image_bytes(url):
    """The file of an inline `data:` URL. Other addresses are refused: the server fetches nothing for a client."""
    if not isinstance(url, str):
        raise ValueError("an image URL must be a string")
    match = _DATA_URL.match(url)
    if match is None:
        raise ValueError("images must be inline data URLs: data:image/png;base64,...")
    text = url[match.end():]
    if len(text) > (MAX_ENCODED_BYTES + 2) // 3 * 4:
        raise ValueError(f"an image file may have at most {MAX_ENCODED_BYTES >> 20} MiB")
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("the image's base64 data is invalid") from None


def _open_image(data):
    """The file with its header read and every limit checked; its pixels are not decoded."""
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("image input needs Pillow (pip install pillow)") from error
    if not data or len(data) > MAX_ENCODED_BYTES:
        raise ValueError(f"an image file must have 1 byte to {MAX_ENCODED_BYTES >> 20} MiB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)     # our own limit follows
            image = Image.open(io.BytesIO(data), formats=FORMATS)
    except Exception:
        raise ValueError(f"the image is not a readable {', '.join(FORMATS)} file") from None
    width, height = image.size
    problem = None
    if width * height > MAX_DECODED_PIXELS:
        problem = f"the image has {width}x{height} pixels; the limit is {MAX_DECODED_PIXELS >> 20} megapixels"
    elif max(width, height) > MAX_ASPECT_RATIO * min(width, height):
        problem = f"the image's sides differ by more than {MAX_ASPECT_RATIO} times"
    if problem:
        image.close()
        raise ValueError(problem)
    return image


def image_size(data):
    """Height and width in the file's own orientation, from its header."""
    with _open_image(data) as image:
        return image.size[::-1]


def decode_image(data):
    """RGB pixels of an image file, upright, transparent parts over white."""
    with _open_image(data) as image:
        from PIL import Image, ImageOps
        try:
            image = ImageOps.exif_transpose(image)
            if image.has_transparency_data:
                image = image.convert("RGBA")
                over = Image.new("RGBA", image.size, (255, 255, 255, 255))
                over.alpha_composite(image)
                image = over
            return np.asarray(image.convert("RGB"))
        except Exception:
            raise ValueError("the image's data is damaged") from None


def fit_size(height, width, geometry):
    """The reference `smart_resize`: whole cells, near the aspect ratio, within the pixel limits. Returns height, width."""
    cell = geometry.cell
    if max(height, width) > MAX_ASPECT_RATIO * min(height, width):
        raise ValueError(f"the image's sides differ by more than {MAX_ASPECT_RATIO} times")
    high, wide = round(height / cell) * cell, round(width / cell) * cell
    if high * wide > geometry.max_pixels:
        scale = math.sqrt(height * width / geometry.max_pixels)
        high, wide = (max(cell, math.floor(side / scale / cell) * cell) for side in (height, width))
        # A side held at one cell can leave the other too long for a small limit.
        most = geometry.max_pixels // cell ** 2 * cell
        high, wide = (min(high, most), wide) if wide == cell else (high, min(wide, most)) if high == cell else (high, wide)
    elif high * wide < geometry.min_pixels:
        scale = math.sqrt(geometry.min_pixels / (height * width))
        high, wide = (math.ceil(side * scale / cell) * cell for side in (height, width))
    return high, wide


def patch_image(rgb, geometry) -> ImagePatches:
    """Resize (bicubic, as the reference processor) and cut into patches in merge order."""
    from PIL import Image

    height, width = fit_size(*rgb.shape[:2], geometry)
    if rgb.shape[:2] != (height, width):
        rgb = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BICUBIC))
    patch, merge = geometry.patch, geometry.merge
    rows, columns = height // patch, width // patch
    cut = rgb.reshape(rows // merge, merge, patch, columns // merge, merge, patch, 3)
    pixels = np.ascontiguousarray(cut.transpose(0, 3, 1, 4, 6, 2, 5)).reshape(rows * columns, 3 * patch * patch)
    digest = hashlib.sha256(np.array([patch, merge, rows, columns], np.int64).tobytes())
    digest.update(pixels)
    return ImagePatches(pixels, (rows, columns), merge, digest.hexdigest())
