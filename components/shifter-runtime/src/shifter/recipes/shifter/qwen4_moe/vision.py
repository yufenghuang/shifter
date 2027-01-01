"""Qwen4's vision projector file, image prompt and positions. The encoders are in the backend modules."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shifter.processing.images import ImageGeometry
from shifter.processing.media import MediaSpan, PromptMedia
from shifter.recipes.vision import VisionRecipe, VisionTower
from shifter.weights.companion_banks import quantized_banks

START, END, PAD, VIDEO = 248053, 248054, 248056, 248057
IMAGE_TEXT = "<|vision_start|><|image_pad|><|vision_end|>"
_TOKENS = {START: "<|vision_start|>", END: "<|vision_end|>", PAD: "<|image_pad|>"}
F32, BF16 = 0, 30
DEFAULT_ROWS = 4096         # of one image, 4.2 megapixels: the encoder's workspace grows with it (36 KiB a patch on CUDA)
TAIL = 4        # text cells a prompt has after its last image: the template's closing tokens, checked all the same


@dataclass(frozen=True)
class EncoderShape:
    layers: int = 27
    width: int = 1152
    heads: int = 16
    hidden: int = 4304
    patch: int = 16
    merge: int = 2
    table: int = 48                 # side of the learned position table
    output: int = 2048
    exact: tuple = ()               # projection families that run in FP16 in a quantized tower, to measure their share of its error
    int8_scores: bool = True        # attention scores from INT8 queries and keys, where the backend offers them
    eps: float = 1e-6
    theta: float = 10000.0

    @property
    def head(self):
        return self.width // self.heads

    def quantizes(self, matrix):
        """Whether a matrix (`v.blk.3.ffn_up`, `mm.0`) runs in INT8 in a quantized tower."""
        return ("merger" if matrix.startswith("mm.") else matrix.split(".")[-1]) not in self.exact

    @property
    def padded(self):
        """Columns of a quantized `ffn_down`: whole blocks of its Hadamard basis, the last of them for zeros."""
        return -(-self.hidden // 128) * 128

    def columns(self, name):
        """The input columns of a matrix that a quantized file pads, or None."""
        return self.hidden if name.endswith(".ffn_down.weight") else None

    @property
    def merged(self):
        return self.width * self.merge ** 2


SHAPE = EncoderShape()


def projector_tensors(shape=SHAPE):
    """name -> (shape, GGUF type) of every tensor the encoders read."""
    width, hidden, merged = shape.width, shape.hidden, shape.merged
    patch = (width, 3, shape.patch, shape.patch)
    tensors = {"v.patch_embd.weight": (patch, F32), "v.patch_embd.weight.1": (patch, F32), "v.patch_embd.bias": ((width,), F32),
               "v.position_embd.weight": ((shape.table ** 2, width), F32),
               "v.post_ln.weight": ((width,), F32), "v.post_ln.bias": ((width,), F32),
               "mm.0.weight": ((merged, merged), BF16), "mm.0.bias": ((merged,), F32),
               "mm.2.weight": ((shape.output, merged), BF16), "mm.2.bias": ((shape.output,), F32)}
    for layer in range(shape.layers):
        for name, rows, columns in (("attn_qkv", 3 * width, width), ("attn_out", width, width),
                                    ("ffn_up", hidden, width), ("ffn_down", width, hidden)):
            tensors[f"v.blk.{layer}.{name}.weight"] = ((rows, columns), BF16)
            tensors[f"v.blk.{layer}.{name}.bias"] = ((rows,), F32)
        for name in ("ln1", "ln2"):
            tensors[f"v.blk.{layer}.{name}.weight"] = tensors[f"v.blk.{layer}.{name}.bias"] = ((width,), F32)
    return tensors


def check_projector(artifact, companion):
    from shifter.weights.adapters.ggml_qwen4 import reader_for

    metadata, name = companion.metadata, companion.path.name
    expected = {"clip.has_vision_encoder": True, "clip.projector_type": "qwen3vl_merger", "clip.use_gelu": True,
                "clip.vision.projection_dim": SHAPE.output, "clip.vision.patch_size": SHAPE.patch,
                "clip.vision.embedding_length": SHAPE.width, "clip.vision.feed_forward_length": SHAPE.hidden,
                "clip.vision.block_count": SHAPE.layers, "clip.vision.attention.head_count": SHAPE.heads,
                "clip.vision.spatial_merge_size": SHAPE.merge, "clip.vision.image_mean": [0.5] * 3,
                "clip.vision.image_std": [0.5] * 3}
    for key, value in expected.items():
        actual = metadata.get(key)
        if (list(actual) if isinstance(actual, tuple) else actual) != value:
            raise ValueError(f"{name} has {key} {actual}, and this recipe needs {value}")
    if abs(metadata.get("clip.vision.attention.layer_norm_epsilon", 0) - SHAPE.eps) > 1e-9:
        raise ValueError(f"{name} has another layer norm epsilon than {SHAPE.eps}")
    if any(metadata.get("clip.vision.is_deepstack_layers", ())):
        raise ValueError(f"{name} feeds deeper target layers (deepstack), which this recipe does not support")
    if artifact.metadata["config"]["hidden_size"] != SHAPE.output:
        raise ValueError(f"{name} was made for a target of width {SHAPE.output}, "
                         f"not {artifact.metadata['config']['hidden_size']}")
    tokens = reader_for(artifact.path).kv["tokenizer.ggml.tokens"]
    if any(index >= len(tokens) or tokens[index] != text for index, text in _TOKENS.items()):
        raise ValueError(f"{artifact.path.name} lacks the image tokens that {name} needs")
    actual = {key: (tuple(tensor.shape), tensor.type) for key, tensor in companion.tensors.items() if ".shifter." not in key}
    wanted = projector_tensors()
    # A quantized projector stores every matrix quantized, `ffn_down` in padded rows.
    banks = quantized_banks(companion)
    if banks:
        wanted = {key: value for key, value in wanted.items() if value[1] != BF16}
        wanted |= {key: ((shape[0], SHAPE.padded if SHAPE.columns(key) else shape[1]), "quantized")
                   for key, (shape, kind) in projector_tensors().items() if kind == BF16}
        actual |= {key: (bank.shape, "quantized") for key, bank in banks.items() if key not in actual}
    if actual != wanted:
        wrong = sorted(key for key in actual.keys() | wanted.keys() if actual.get(key) != wanted.get(key))
        raise ValueError(f"{name} has missing, unknown or misshapen tensors: {', '.join(wrong[:4])}")


def image_geometry(max_rows=None):
    return ImageGeometry(SHAPE.patch, SHAPE.merge).limited(max_rows)


def expand_prompt(tokens, images):
    """Repeat each image's pad token once a row. Returns the tokens and the first cell of each image."""
    tokens, images = list(tokens), list(images)
    if VIDEO in tokens:
        raise ValueError("video input is not supported")
    if tokens.count(PAD) != len(images):
        raise ValueError(f"the prompt has {tokens.count(PAD)} image positions for {len(images)} images")
    result, starts, remaining = [], [], iter(images)
    for token in tokens:
        if token == PAD:
            starts.append(len(result))
            result.extend([PAD] * next(remaining).rows)
        else:
            result.append(token)
    return result, starts


def prompt_positions(count, starts, images):
    """Rotary (t, h, w) of every cell, shifted so that text after the last image has its own cell index.

    The reference counts from zero: a text cell takes the next position on all axes, an image starting at p takes
    t = p, h = p + row, w = p + column, and text goes on at p + max(rows, columns).
    """
    positions = np.empty((count, 3), np.int32)
    cell = following = 0
    for start, image in zip(starts, images):
        high, wide = (side // image.merge for side in image.grid)
        positions[cell:start] = np.arange(following, following + start - cell)[:, None]
        following += start - cell
        end = start + high * wide
        positions[start:end, 0] = following
        positions[start:end, 1] = following + np.repeat(np.arange(high), wide)
        positions[start:end, 2] = following + np.tile(np.arange(wide), high)
        following += max(high, wide)
        cell = end
    positions[cell:] = np.arange(following, following + count - cell)[:, None]
    shift = cell - following
    return positions + shift, shift


def prompt_media(tokens, starts, images, rows) -> PromptMedia:
    if starts and len(tokens) - (starts[-1] + images[-1].rows) < TAIL:
        raise ValueError(f"a prompt needs at least {TAIL} text tokens after its last image")
    positions, shift = prompt_positions(len(tokens), starts, images)
    return PromptMedia(tuple(MediaSpan(start, row, image.digest) for start, image, row in zip(starts, images, rows)),
                       positions, shift)


def tower(max_rows=None):
    return VisionTower(SHAPE, VisionRecipe(image_geometry(max_rows or DEFAULT_ROWS), expand_prompt, prompt_media, 2 * SHAPE.output))
