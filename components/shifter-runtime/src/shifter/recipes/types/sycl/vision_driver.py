"""A vision tower on an Intel GPU, driven as a recorded list of dispatches.

The driver knows the tower and the memory; the kernels are named by role and lie in
types/sycl/intel/kernels/vision.cpp.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from uuid import UUID

import numpy as np

HEAD, PAD, KEYS = 72, 80, 128   # as in kernels/vision.cpp
SMALL = 768                     # patches from which the attention takes 256 queries a group instead of 128
INT8_ATTENTION = 1500           # patches from which INT8 attention gains more than converting its operands costs
NARROW = 1500                   # rows below which INT8 products run in tiles of 128 rows instead of 256
LAYERS_PER_SUBMISSION = 7       # others may use the GPU in between


# Hadamard block of the rows a quantized matrix reads.
_BASIS = {"attn_qkv": 128, "attn_out": 128, "ffn_up": 128, "ffn_down": 128, "mm.0": 512, "mm.2": 512}
QUERY_WORDS = PAD // 16 + 1  # of a packed query: its codes and its scale
CODE_ROW = 128                  # columns that share an activation scale; a row of codes is padded to whole parts


def sq4_tiles(bases, states, shape):
    """The two planes of an SQ4 matrix in the order the native kernel unpacks fastest (`four_codes` of vision.cpp), of the same size:
    nothing is expanded. Rows are padded with zeros to whole CODE_ROWs, and the outputs of the states to 16."""
    rows, wide = shape[0], _up(shape[1], CODE_ROW)

    def padded(plane, count, columns):
        plane = np.asarray(plane).view(np.uint8).reshape(rows, -1)
        out = np.zeros((count, columns), np.uint8)
        out[:rows, :plane.shape[1]] = plane
        return out

    q = padded(bases, rows, wide // 2).reshape(rows, -1, 4)         # eight columns: two bases a byte
    first = np.stack([q[..., 0] & 15, q[..., 0] >> 4, q[..., 1] & 15, q[..., 1] >> 4], -1)
    then = np.stack([q[..., 2] & 15, q[..., 2] >> 4, q[..., 3] & 15, q[..., 3] >> 4], -1)
    r = padded(states, _up(rows, 16), wide // 16)
    bits = np.stack([r >> 2 * i & 3 for i in range(4)], -1).reshape(-1, 16, wide // 32, 8)        # [outputs / 16][16][steps][four columns]
    lanes = (1 << np.arange(16, dtype=np.uint32))[None, :, None, None]
    masks = np.concatenate([((bits & 1) * lanes).sum(1), ((bits >> 1 ^ 1) * lanes).sum(1)], -1).astype("<u2")
    return (first | then << 4).astype(np.uint8).reshape(-1), masks.view(np.uint8).reshape(-1)


def precisions(codec):
    """The arithmetic a file of this codec may run in, the default first."""
    return {"BF16": ("bf16",), "SQ4": ("packed", "int8", "bf16")}.get(codec, ("int8", "bf16"))


def _up(n, step):
    return -(-n // step) * step


def _check(shape):
    if (shape.width != 1152 or shape.heads * HEAD != shape.width or shape.merge != 2 or shape.hidden % 8 or shape.output % 8
            or shape.patch != 16):
        raise ValueError("this vision encoder runs towers of width 1152 with 16 heads, patches of 16 and 2x2 merging")


class _Places:
    """Consecutive ranges of a buffer. Offsets are in 16-byte words, as the kernels take them."""

    def __init__(self, align=256):
        self.at, self.bytes, self._align = {}, 0, align

    def add(self, name, nbytes):
        self.at[name] = self.bytes // 16
        self.bytes += _up(nbytes, self._align)


def weight_places(shape, precision="bf16"):
    """Matrices as FP16 [to][from] or INT8 codes with their row scales and input signs, everything else as FP32."""
    places, e, f, m = _Places(4096), shape.width, shape.hidden, shape.width * shape.merge ** 2

    def matrix(name, to, source):
        if precision != "bf16" and shape.quantizes(name):
            if precision == "packed":           # bases, two a byte, and two bits of state for four weights
                places.add(name + ".weight", to * _up(source, CODE_ROW) // 2)
                places.add(name + ".states", to * _up(source, CODE_ROW) // 16)
            else:
                places.add(name + ".weight", to * _up(source, CODE_ROW))
            places.add(name + ".scale", to * 4)
            places.add(name + ".signs", _up(source, CODE_ROW) * 4)
        else:
            places.add(name + ".weight", to * source * 2)
        places.add(name + ".bias", to * 4)

    places.add("v.patch_embd.weight", e * 3 * shape.patch ** 2 * 2)
    places.add("v.patch_embd.bias", e * 4)
    places.add("v.position_embd.weight", shape.table ** 2 * e * 4)
    for layer in range(shape.layers):
        base = f"v.blk.{layer}."
        for name in ("ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"):
            places.add(base + name, e * 4)
        matrix(base + "attn_qkv", 3 * e, e)
        matrix(base + "attn_out", e, e)
        matrix(base + "ffn_up", f, e)
        matrix(base + "ffn_down", e, f)
    places.add("v.post_ln.weight", e * 4)
    places.add("v.post_ln.bias", e * 4)
    matrix("mm.0", m, m)
    matrix("mm.2", shape.output, m)
    return places


def scratch_places(shape, patches, precision="bf16"):
    places, e = _Places(), shape.width
    padded = _up(patches, KEYS)
    places.add("x", patches * e * (4 if precision == "bf16" else 2))
    places.add("a", patches * max(e, 3 * shape.patch ** 2) * 2)
    places.add("b", patches * max(3 * e, shape.hidden) * 2)     # also the bytes of the image, until its first product
    for name in "qkv":
        places.add(name, shape.heads * padded * PAD * 2)
    if precision != "bf16":                                     # codes lie in "a", or over "q" to "v"
        places.add("act", patches * 16)
    places.add("turn", patches // 2 * HEAD // 4 * 8)
    places.add("out", patches // shape.merge ** 2 * shape.output * 2)
    return places


def required_bytes(shape, patches, precision="bf16", view=None):
    _check(shape)
    return weight_places(shape, precision).bytes + scratch_places(shape, patches, precision).bytes


@dataclass(frozen=True)
class _Matrix:
    """One product: names of the weight, of the input and output, and what its last step does."""
    weight: str
    source: str
    target: str
    out: str = "half"


class TowerEncoder:
    KERNELS = {"pixels": "vision_pixels", "positions": "vision_positions", "norm": "vision_norm", "pack": "vision_pack_heads",
               "attention": "vision_attention", "attention_small": "vision_attention_small", "convert": "vision_halves",
               "half": "vision_gemm", "add": "vision_gemm_add", "gelu_tanh": "vision_gemm_gelu_tanh", "gelu": "vision_gemm_gelu",
               "bf16": "vision_gemm_bf16"}
    INT8 = {"int8_" + role: "vision_gemm_i8" + tail for role, tail in (
        ("half", ""), ("add", "_add_half"), ("gelu_tanh", "_gelu_tanh"), ("gelu", "_gelu"), ("bf16", "_bf16"))} | {
        "codes_norm": "vision_quantize_norm", "codes_1152": "vision_quantize_1152", "codes_4304": "vision_quantize_4304",
        "codes_4608": "vision_quantize_4608"}
    NARROW = {role + "_narrow": name + "_narrow" for role, name in INT8.items() if role.startswith("int8_")}
    # The residual is FP16 beside INT8 products, whose rounding is far coarser, and FP32 otherwise.
    HALF_RESIDUAL = {"positions": "vision_positions_half", "norm": "vision_norm_half", "add": "vision_gemm_add_half"}
    ATTENTION_INT8 = {"query_codes": "vision_head_codes_0", "key_codes": "vision_head_codes_1", "attention_i8": "vision_attention_i8"}

    @staticmethod
    def _entry(name):
        """The entry point of a kernel: variants share one."""
        name = name.replace("vision_gemm_sq4", "vision_gemm_i8")
        return next((entry for entry in ("vision_gemm_i8", "vision_gemm", "vision_quantize", "vision_attention", "vision_head_codes",
                                         "vision_positions", "vision_norm")
                     if name.startswith(entry)), name)

    def __init__(self, native, shape, path, uuid, patches, limit, precision="bf16"):
        from shifter.weights.companion_banks import CompanionWeights

        _check(shape)
        self.shape, self.patches, self.device_seconds, self.bytes = shape, patches, 0.0, 0
        self.int8, self.packed = precision != "bf16", precision == "packed"
        self._weights, self._scratch = weight_places(shape, precision), scratch_places(shape, patches, precision)
        self._products = {at: name.split(".")[3] for name, at in self._weights.at.items()
                          if name.startswith("v.blk.0.") and name.endswith(".weight") and ".ln" not in name}
        weights = CompanionWeights(path)
        if precision not in precisions(weights.codec):
            raise ValueError(f"a {weights.codec} projector runs in {' or '.join(precisions(weights.codec))}, not {precision}")
        if self.int8 and (shape.hidden != 4304 or not weights.banks):
            raise ValueError("INT8 vision arithmetic needs a quantized projector with 4304 hidden units")
        # The store reads one small tensor itself (it wants a file); the rest goes into one buffer here.
        first = weights.plain["v.post_ln.bias"]
        self._device = native.WeightStore(str(path), [(first.offset, first.nbytes)], UUID(uuid).hex,
                                          device_ledger=native.HostLedger(limit))
        try:
            kernels = self.KERNELS | (self.INT8 | self.NARROW | self.HALF_RESIDUAL if self.int8 else {}) | (self.ATTENTION_INT8 if self.int8 and shape.int8_scores else {})
            if self.packed:
                kernels = {role: name.replace("vision_gemm_i8", "vision_gemm_sq4") for role, name in kernels.items()}
            self._pipes = {role: self._device.d2_kernel(name, self._entry(name)) for role, name in kernels.items()}
            self._w = self._device.create_rows(self._weights.bytes // 4)
            self._ws = self._device.create_rows(self._scratch.bytes // 4)
            self.bytes = self._weights.bytes + self._scratch.bytes
            self._load(weights)
        except BaseException:
            self.close()
            raise

    # ---- weights ----

    def _load(self, weights):
        places = self._weights.at
        left, convert = set(places), []
        patch = np.zeros(0, np.float32)
        for name in weights:
            if name in weights.banks and name.removesuffix("weight") + "scale" in places:
                left -= self._load_codes(weights, name)
                continue
            raw = weights.original(name, self.shape.columns(name))
            if name.startswith("v.patch_embd.weight"):          # two frames; a still image fills both. Pixels come as 2p - 255.
                part = np.frombuffer(raw, np.float32)
                patch = patch + part if patch.size else part.copy()
                continue
            if name not in left:
                raise ValueError(f"vision weight {name} is unknown or repeated")
            left.discard(name)
            if self.int8 and ".ln" in name:                     # a coded product after it reads signed rows
                target = name.split(".ln")[0] + (".attn_qkv" if ".ln1." in name else ".ffn_up")
                if target + ".scale" in places:
                    raw = (np.frombuffer(raw, np.float32) * weights.codes(target + ".weight")[2]).view(np.uint8)
            self._upload(places[name], raw)
            if name.endswith(".weight") and raw.size == self._matrix_bytes(name):
                convert.append((places[name], _up(raw.size, 16) // 16))
        if patch.size * 2 != self._matrix_bytes("v.patch_embd.weight") or left != {"v.patch_embd.weight"}:
            raise ValueError(f"the projector lacks {', '.join(sorted(left)) or 'a patch weight'}")
        self._upload(places["v.patch_embd.weight"], (patch / 255).astype(np.float16).view(np.uint8))
        for at, words in convert:                               # BF16 -> FP16, in place
            self._run([self._step("convert", (min(_up(words, 256) // 256, 65535), -(-words // (65535 * 256))), at, words)],
                      weights=True)

    def _load_codes(self, weights, name):
        """Codes, row scales and signs of one matrix; the places it filled."""
        from shifter.weights.ggml_codecs import bf16_values

        places, base = self._weights.at, name.removesuffix(".weight")
        block = _BASIS.get(base if base.startswith("mm.") else base.split(".")[-1])
        bank = weights.banks[name]
        filled = {name, base + ".scale", base + ".signs"}
        if block != bank.block or base + ".scale" not in places:
            raise ValueError(f"vision weight {name} is unknown, or stored in another basis than the encoder's")

        def upload(target, rows, per_byte):     # rows of a plane, padded with zeros to whole CODE_ROWs
            rows = np.asarray(rows).view(np.uint8).reshape(bank.shape[0], -1)
            padded = np.zeros((len(rows), _up(bank.shape[1], CODE_ROW) // per_byte), np.uint8)
            padded[:, :rows.shape[1]] = rows
            self._upload(places[target], padded.reshape(-1))

        if self.packed:
            planes = weights.planes(name)
            scales, signs = bf16_values(planes["co"].view("<u2")), planes["signs"].view(np.int8) if block > 1 else None
            for target, plane in zip((name, base + ".states"), sq4_tiles(planes["q"], planes["r"], bank.shape)):
                self._upload(places[target], plane)
            filled.add(base + ".states")
        else:
            codes, scales, signs = weights.codes(name)
            upload(name, codes, 1)
        self._upload(places[base + ".scale"], (scales / np.sqrt(np.float32(block))).astype(np.float32).view(np.uint8))
        signs = np.ones(bank.shape[1], np.float32) if signs is None else signs.astype(np.float32)
        self._upload(places[base + ".signs"], signs.view(np.uint8))
        return filled

    def _matrix_bytes(self, name):
        s, e, m = self.shape, self.shape.width, self.shape.width * self.shape.merge ** 2
        kind = name.split(".")[-2] if name.startswith("v.blk.") else name
        return 2 * {"attn_qkv": 3 * e * e, "attn_out": e * e, "ffn_up": e * s.hidden, "ffn_down": e * s.hidden, "mm.0.weight": m * m,
                    "mm.2.weight": m * s.output, "v.patch_embd.weight": e * 3 * s.patch ** 2}.get(kind, 0)

    def _upload(self, at, raw):
        for first in range(0, raw.size, 32 << 20):
            self._device.write_bytes(self._w, at * 16 + first, np.frombuffer(raw[first:first + (32 << 20)], np.float32))

    # ---- one image ----

    def _step(self, role, grid, *words, barrier=True):
        row = np.zeros(21, np.uint32)
        row[:5] = self._pipes[role], grid[0], grid[1] if len(grid) > 1 else 1, 1, barrier
        for i, word in enumerate(words):
            row[5 + i] = np.float32(word).view(np.uint32) if isinstance(word, float) else word
        return row

    def _run(self, steps, weights=False):
        target = self._w if weights else self._ws
        self._device.d2_run([self._w, target, target, target, target, target, target, target],
                            np.concatenate(steps).view(np.float32))

    def _product(self, item, rows, to, source):
        """rows x source -> rows x to."""
        w, ws = self._weights.at, self._scratch.at
        wide = item.out == "add" and not self.int8
        if item.weight + ".scale" in w:
            narrow = rows < NARROW and bool(self.NARROW)
            return self._step(f"int8_{item.out}{'_narrow' * narrow}", (-(-rows // (128 if narrow else 256)) * -(-to // 128),), ws[item.source], w[item.weight + ".weight"], w[item.weight + ".bias"], ws[item.target], rows, _up(source, CODE_ROW), to,
                              to // (4 if wide else 8), ws["act"], w[item.weight + ".scale"], w.get(item.weight + ".states", 0))
        return self._step(item.out, (-(-rows // 128) * -(-to // 128),), ws[item.source], w[item.weight + ".weight"], w[item.weight + ".bias"], ws[item.target], rows, source, to, source // 8, to // (4 if wide else 8))

    def _norm(self, name, n):
        w, ws = self._weights.at, self._scratch.at
        return self._step("norm", (-(-n // 8),), ws["x"], ws["a"], w[name + ".weight"], w[name + ".bias"], n, 0, self.shape.width, 0,
                          float(self.shape.eps))

    def _codes(self, weight, source, target, rows, columns):
        """FP16 rows -> the INT8 rows `weight` reads."""
        w, ws = self._weights.at, self._scratch.at
        return self._step(f"codes_{columns}", (-(-rows // 8),), ws[source], ws[target], ws["act"], w[weight + ".signs"], 0,
                          rows, columns)

    def _norm_codes(self, name, n):
        w, ws = self._weights.at, self._scratch.at
        return self._step("codes_norm", (-(-n // 8),), ws["x"], ws["a"], ws["act"], w[name + ".weight"], w[name + ".bias"], n,
                          self.shape.width, float(self.shape.eps))

    def _embed_steps(self, n, columns):
        s, w, ws = self.shape, self._weights.at, self._scratch.at
        size = 3 * s.patch ** 2
        words = _up(n * size, 16) // 16
        return [self._step("pixels", (min(-(-words // 256), 65535), -(-words // (65535 * 256))), ws["b"], ws["a"], 0, 0, words,
                           barrier=False),
                self._step("positions", (n,), w["v.position_embd.weight"], ws["x"], 0, 0, n, columns, s.width, s.table),
                self._product(_Matrix("v.patch_embd", "a", "x", "add"), n, s.width, size)]

    def _layer_steps(self, layer, n, columns):
        s, ws, name = self.shape, self._scratch.at, f"v.blk.{layer}."

        def coded(weight):
            return self.int8 and s.quantizes(name + weight)

        def norm(which, reader):
            return (self._norm_codes if coded(reader) else self._norm)(name + which, n)

        def out(weight, source, columns):       # the FP16 rows a product reads -> its steps
            item = _Matrix(name + weight, "q" if coded(weight) else source, "x", "add")
            steps = [self._codes(item.weight, source, "q", n, columns)] if coded(weight) else []
            return [*steps, self._product(item, n, s.width, columns)]

        return [norm("ln1", "attn_qkv"),
                self._product(_Matrix(name + "attn_qkv", "a", "b"), n, 3 * s.width, s.width),
                *self._attention_steps(n, columns, coded("attn_qkv")),
                *out("attn_out", "a", s.width),
                norm("ln2", "ffn_up"),
                self._product(_Matrix(name + "ffn_up", "a", "b", "gelu_tanh"), n, s.hidden, s.width),
                *out("ffn_down", "b", s.hidden)]

    def _attention_steps(self, n, columns, coded):
        """The products of QKV at "b" -> the attended rows at "a"."""
        s, ws, padded = self.shape, self._scratch.at, _up(n, KEYS)
        coarse = coded and n >= INT8_ATTENTION and "attention_i8" in self._pipes
        scale = float(np.log2(np.e) / np.sqrt(HEAD))
        if not coarse:
            small = n < SMALL
            return [self._step("pack", (padded // 32, s.heads), ws["b"], ws["turn"], 0, 0, n, columns, s.width, 0, 0.0, scale, s.heads,
                               padded, ws["q"], ws["k"], ws["v"]),
                    self._step("attention_small" if small else "attention", (-(-n // (128 if small else 256)), s.heads),
                               ws["q"], ws["k"], ws["v"], ws["a"], n, padded, s.heads)]
        tiles = padded // KEYS
        peaks = ws["q"] + s.heads * padded * QUERY_WORDS        # the rest of the place of Q's FP16 rows
        scales = peaks + s.heads * tiles
        words = (ws["b"], ws["turn"], ws["q"], ws["k"], ws["v"], peaks, scales, n, columns, s.heads, tiles, scale)
        return [self._step("query_codes", (tiles, s.heads), *words), self._step("key_codes", (tiles, s.heads), *words),
                self._step("attention_i8", (-(-n // 256), s.heads), ws["q"], ws["k"], ws["v"], ws["a"], n, padded, s.heads, scales,
                           min(4 * n, 32768))]             # the average weight is four units, or fewer from 8,192 patches on

    def _merge_steps(self, n):
        s, wide = self.shape, self.shape.width * self.shape.merge ** 2
        merged = n // s.merge ** 2
        if self.int8 and s.quantizes("mm.0"):
            return [self._norm("v.post_ln", n),
                    self._codes("mm.0", "a", "q", merged, wide),
                    self._product(_Matrix("mm.0", "q", "b", "gelu"), merged, wide, wide),
                    self._codes("mm.2", "b", "q", merged, wide),
                    self._product(_Matrix("mm.2", "q", "out", "bf16"), merged, s.output, wide)]
        return [self._norm("v.post_ln", n),
                self._product(_Matrix("mm.0", "a", "b", "gelu"), merged, wide, wide),
                self._product(_Matrix("mm.2", "b", "out", "bf16"), merged, s.output, wide)]

    def encode(self, image, tap=None):
        """BF16 rows of one image. `tap(layer, rows)` sees the residual after the embedding (-1) and every block (tests)."""
        s, ws = self.shape, self._scratch.at
        rows, columns = image.grid
        n = rows * columns
        if rows < 2 or columns < 2 or rows % 2 or columns % 2 or n > self.patches:
            raise ValueError("the image is outside the vision encoder's size")
        pixels = np.ascontiguousarray(image.pixels)
        if pixels.dtype != np.uint8 or pixels.shape != (n, 3 * s.patch ** 2):
            raise ValueError("the image's patches do not match the vision encoder")
        pairs = HEAD // 4                       # of an axis
        turn = np.arange(max(rows, columns))[:, None] * s.theta ** (-np.arange(pairs) / pairs)
        self._device.write_bytes(self._ws, ws["turn"] * 16,
                                 np.stack([np.cos(turn), np.sin(turn)], -1).astype(np.float32).reshape(-1), True)
        self._device.write_bytes(self._ws, ws["b"] * 16, pixels.reshape(-1).view(np.float32), True)
        began, steps = perf_counter(), self._embed_steps(n, columns)
        if tap:
            self._run(steps)
            steps = []
            tap(-1, self._residual(n))
        for layer in range(s.layers):
            steps += self._layer_steps(layer, n, columns)
            if tap or (layer + 1) % LAYERS_PER_SUBMISSION == 0:
                self._run(steps)
                steps = []
                if tap:
                    tap(layer, self._residual(n))
        self._run(steps + self._merge_steps(n))
        self.device_seconds = perf_counter() - began
        out = self._device.read_bytes(self._ws, ws["out"] * 16, n // s.merge ** 2 * s.output * 2)
        return np.array(out, np.float32, copy=False).view(np.uint16).reshape(-1, s.output)

    def profile(self, image, repeat=20):
        """Milliseconds by step: of one layer, each step repeated in one submission, times the layers. Leaves no valid rows."""
        self.encode(image)
        rows, columns = image.grid
        n = rows * columns
        embed, layer, merge = self._embed_steps(n, columns), self._layer_steps(0, n, columns), self._merge_steps(n)
        names, costs = {value: role for role, value in self._pipes.items()}, {}
        for steps, times in ((embed, 1), (layer, self.shape.layers), (merge, 1)):
            for step in steps:
                role = names[int(step[0])]
                if steps is layer and role.removeprefix("int8_").removesuffix("_narrow") in ("half", "add", "gelu_tanh"):
                    role = self._products[int(step[6])]
                elif steps is not layer:
                    role = "patches" if steps is embed else "merger"
                step = step.copy()
                step[4] = 1                                     # a barrier after every repetition
                self._run([step])
                began = perf_counter()
                self._run([step] * repeat)
                costs[role] = costs.get(role, 0.0) + (perf_counter() - began) / repeat * times * 1e3
        return costs

    def _residual(self, n):
        kind = np.float16 if self.int8 else np.float32
        values = self._device.read_bytes(self._ws, self._scratch.at["x"] * 16, n * self.shape.width * kind().nbytes)
        return np.frombuffer(np.array(values).tobytes(), kind).astype(np.float32).reshape(n, -1)

    def close(self):
        self._w = self._ws = None
        self._device = None
