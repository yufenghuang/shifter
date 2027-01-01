"""File-backed token and Engram rows for the Qwen4 model program."""

from itertools import accumulate
from operator import index

import numpy as np

from shifter.weights.ggml_codecs import Arithmetic, Codec, decode_packed


_EMBEDDING = "model.language_model.embed_tokens.weight"
_BITS = {"SQ4-G4A1S1": 4, "SQ5-G4A1S1": 5, "SQ6-G4A1S1": 6, "SQ8": 8, "SQ9": 9}
_ARITHMETIC = Arithmetic(signed=False, drop_lsb_bits=0, clamp=None)


def _bf16_bits(values):
    words = values.astype(np.float32, copy=False).view(np.uint32)
    return ((words + np.uint32(0x7FFF) + ((words >> 16) & 1)) >> 16).astype(np.uint16)


class _RowBank:
    def __init__(self, descriptor):
        codec = _BITS.get(descriptor.get("codec"))
        fields = descriptor["fields"]
        if not codec or descriptor["residency"] != "host" or "signs" in fields or len(descriptor["shape"]) != 2:
            raise ValueError("unsupported Qwen4 host row bank")
        self.rows, self.width = descriptor["shape"]
        self.codec = Codec(codec, grouped=False) if codec >= 8 else Codec(codec, 4, 1, 1)
        (self.base, weight_rows, self.stride), = fields["q"]["segments"]
        (self.scale_base, scale_rows, scale_stride), = fields["co"]["segments"]
        block, size = self.codec.layout
        if (weight_rows != self.rows or scale_rows != self.rows or scale_stride != 2
                or self.width % block or self.stride != self.width // block * size):
            raise ValueError("invalid Qwen4 host row layout")

    def read_rows(self, backing, rows):
        if not rows.size:
            return np.empty((0, self.width), dtype=np.uint16)
        if np.any(rows < 0) or np.any(rows >= self.rows):
            raise ValueError("Qwen4 host row outside table")
        packed = np.ndarray((self.rows, self.stride), np.uint8, backing, offset=self.base)
        scales = np.ndarray((self.rows,), "<u2", backing, offset=self.scale_base)
        gains = (scales[rows].astype(np.uint32) << 16).view(np.float32)
        codes = decode_packed(self.codec, _ARITHMETIC, packed[rows].ravel(), columns=self.width)
        return _bf16_bits(codes.astype(np.float32) * gains[:, None])


def token_table_bytes(reader):
    """RAM that a copy of the embedding and Engram rows takes."""
    inputs = HostInputs(reader, None)
    return sum(bank.rows * (bank.stride + 2) for bank in (inputs.embedding, *inputs.shards))


class HostInputs:
    def __init__(self, reader, backing):
        self.backing = backing
        config = reader.config
        self.eos = config["eos_token_id"]
        self.vocab_size = config["vocab_size"]
        self.order = config["ngram_size"]
        self.heads = config["heads_per_ngram"]
        self.embedding = _RowBank(reader.banks[_EMBEDDING])
        layer = config["ple_layer_ids"][0] - 1
        ple = f"model.language_model.layers.{layer}.ple.ple_embedding."
        prefix = ple + "ngram_embedding.shard_"
        self.shards = tuple(_RowBank(reader.banks[f"{prefix}{i}.weight"])
                            for i in range(config["split_ngram_parts"]))
        self.starts = tuple(accumulate((bank.rows for bank in self.shards), initial=0))
        self.multipliers = self._control(reader, ple + "layer_multipliers")
        self.offsets = self._control(reader, ple + "ngram_heads_offsets")
        self.sizes = self._control(reader, ple + "ngram_heads_vocab_sizes")
        self.engram_width = self.shards[0].width
        head_count = (self.order - 1) * self.heads
        if (not 2 <= self.order <= 3 or len(self.multipliers) != self.order
                or len(self.offsets) != head_count or len(self.sizes) != head_count
                or self.embedding.rows != self.vocab_size
                or any(bank.width != self.engram_width for bank in self.shards)
                or config["ple_embed_dim"] != self.engram_width * head_count
                or any(size <= 0 or start < 0 or start + size > self.starts[-1]
                       for start, size in zip(self.offsets, self.sizes, strict=True))):
            raise ValueError("invalid Qwen4 Engram table geometry")

    @staticmethod
    def _control(reader, name):
        return tuple(reader.banks[name]["fields"]["weight"]["values"])

    def engram_ids(self, token_ids, history=()):
        """Produce logical row IDs and provisional token history for a chunk."""
        token_ids = tuple(map(index, token_ids))
        history = tuple(map(index, history))[-(self.order - 1):]
        sequence = history + token_ids
        if any(token < 0 or token >= self.vocab_size for token in sequence):
            raise ValueError("Qwen4 token outside embedding vocabulary")
        result = np.empty((len(token_ids), len(self.offsets)), dtype=np.int64)
        mask = (1 << 64) - 1
        for row, pos in enumerate(range(len(history), len(sequence))):
            hashed = sequence[pos] * self.multipliers[0] & mask
            stopped = False
            for order in range(1, self.order):
                previous = sequence[pos - order] if pos >= order and not stopped else self.eos
                stopped = previous == self.eos
                hashed ^= previous * self.multipliers[order] & mask
                signed = hashed if hashed < (1 << 63) else hashed - (1 << 64)
                for head in range(self.heads):
                    slot = (order - 1) * self.heads + head
                    result[row, slot] = self.offsets[slot] + signed % self.sizes[slot]
        return result, sequence[-(self.order - 1):]

    def gather(self, token_ids, history=()):
        """Return BF16 bit arrays and provisional history without mutating sequence state."""
        tokens = tuple(map(index, token_ids))
        table_ids, continuation = self.engram_ids(tokens, history)
        token_rows, token_order = np.unique(np.asarray(tokens, dtype=np.int64), return_inverse=True)
        engram_rows, engram_order = np.unique(table_ids.ravel(), return_inverse=True)
        # Visit each file-backed row once per chunk. The sorted IDs keep the
        # reads in table order, while the inverse mapping restores token order.
        embedding = self.embedding.read_rows(self.backing, token_rows)
        engram = np.empty((len(engram_rows), self.engram_width), dtype=np.uint16)
        boundaries = np.searchsorted(engram_rows, self.starts)
        for shard, bank in enumerate(self.shards):
            lo, hi = boundaries[shard:shard + 2]
            rows = engram_rows[lo:hi] - self.starts[shard]
            engram[lo:hi] = bank.read_rows(self.backing, rows)
        return (embedding[token_order],
                engram[engram_order].reshape(len(tokens), len(self.offsets) * self.engram_width),
                continuation)
