"""Read GGUF v3 directories and typed metadata without allocating weight payloads."""

from dataclasses import dataclass
from math import prod
import os
import struct


_SCALARS = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
    10: "Q", 11: "q", 12: "d",
}
_STRING = 8
_ARRAY = 9


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    type: int
    offset: int
    nbytes: int


class Directory:
    def __init__(self, file):
        self.file = file
        self.size = os.fstat(file.fileno()).st_size
        magic, version, self.tensor_count, self.field_count = self.unpack("4sIQQ")
        if magic != b"GGUF" or version != 3 or max(self.tensor_count, self.field_count) > 100_000:
            raise ValueError("unsupported GGUF envelope")

    def take(self, size, *, skip=False):
        if not 0 <= size <= self.size - self.file.tell():
            raise ValueError("truncated GGUF")
        if skip:
            self.file.seek(size, os.SEEK_CUR)
            return None
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF")
        return data

    def unpack(self, fmt):
        fmt = "<" + fmt
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def string(self, *, limit=None, skip=False):
        size, = self.unpack("Q")
        if limit is not None and size > limit:
            raise ValueError("GGUF string exceeds supported length")
        raw = self.take(size, skip=skip)
        if not skip:
            return raw.decode("utf-8")

    def strings(self, count, *, limit):
        """`count` strings, as `string` reads each.  A tokenizer holds hundreds of thousands: this asks the file for its
        position once a string too few times to matter."""
        read, values = self.file.read, []
        for _ in range(count):
            length = read(8)
            if len(length) != 8:
                raise ValueError("truncated GGUF")
            size = int.from_bytes(length, "little")
            if size > limit:
                raise ValueError("GGUF string exceeds supported length")
            data = read(size)
            if len(data) != size:
                raise ValueError("truncated GGUF")
            values.append(data.decode("utf-8"))
        return values

    def array_subtype(self):
        position = self.file.tell()
        subtype, = self.unpack("I")
        self.file.seek(position)
        return subtype

    def value(self, kind, *, skip=False):
        if kind == _STRING:
            return self.string(limit=None if skip else 32 * 1024 * 1024, skip=skip)
        if kind in _SCALARS:
            fmt = "<" + _SCALARS[kind]
            payload = self.take(struct.calcsize(fmt), skip=skip)
            if not skip:
                return struct.unpack(fmt, payload)[0]
            return None
        if kind != _ARRAY:
            raise ValueError(f"unknown GGUF metadata type {kind}")
        subtype, count = self.unpack("IQ")
        if count > 1_000_000:
            raise ValueError("GGUF metadata array exceeds supported length")
        if subtype == _STRING:
            if not skip:
                return self.strings(count, limit=32 * 1024 * 1024)
            for _ in range(count):
                self.string(skip=True)
            return None
        if subtype not in _SCALARS:
            raise ValueError(f"unsupported GGUF array type {subtype}")
        fmt = f"<{count}{_SCALARS[subtype]}"
        payload = self.take(struct.calcsize(fmt), skip=skip)
        if not skip:
            return list(struct.unpack(fmt, payload))
        return None

    def fields(self):
        names = set()
        for _ in range(self.field_count):
            name = self.string(limit=4096)
            if name in names:
                raise ValueError(f"duplicate GGUF metadata key {name}")
            names.add(name)
            kind, = self.unpack("I")
            yield name, kind

    def tensors(self, types, alignment, *, codec_layout=None):
        if type(alignment) is not int or alignment < 1 or alignment > 4096 or alignment & (alignment - 1):
            raise ValueError("invalid GGUF alignment")
        records = {}
        for _ in range(self.tensor_count):
            name = self.string(limit=4096)
            rank, = self.unpack("I")
            if name in records or not 1 <= rank <= 4:
                raise ValueError(f"invalid or duplicate GGUF tensor {name}")
            shape = self.unpack(f"{rank}Q")
            dtype, offset = self.unpack("IQ")
            layout = types.get(dtype)
            if layout is None and codec_layout is not None:
                layout = codec_layout(dtype)
            if layout is None:
                raise ValueError(f"unsupported GGUF tensor type {dtype} for {name}")
            block, nbytes = layout
            if any(d == 0 for d in shape) or shape[0] % block or offset % alignment:
                raise ValueError(f"invalid GGUF tensor geometry for {name}")
            records[name] = Tensor(tuple(reversed(shape)), dtype, offset, prod(shape) // block * nbytes)
        start = (self.file.tell() + alignment - 1) // alignment * alignment
        result = {}
        end = start
        for name, tensor in sorted(records.items(), key=lambda item: item[1].offset):
            offset = start + tensor.offset
            if offset < end or offset + tensor.nbytes > self.size:
                raise ValueError(f"overlapping or truncated GGUF tensor {name}")
            result[name] = Tensor(tensor.shape, tensor.type, offset, tensor.nbytes)
            end = offset + tensor.nbytes
        return result


def artifact_schema(path, *, key="shifter.schema"):
    with path.open("rb") as source:
        directory = Directory(source)
        for name, kind in directory.fields():
            if name == key:
                if kind != _STRING:
                    raise ValueError("model schema must be a string")
                return directory.string(limit=128)
            directory.value(kind, skip=True)
    if key == "shifter.schema":
        raise ValueError("missing Shifter artifact schema")
    raise ValueError(f"missing Shifter GGUF metadata key: {key}")
