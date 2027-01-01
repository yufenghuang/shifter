"""Prepare portable additive SHI4 and its companion components."""

from dataclasses import dataclass
import errno
import hashlib
import json
from math import prod
import mmap
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from shifter.startup import startup_progress
from shifter.weights.ggml_codecs import Codec
from shifter.weights.gguf import Directory
from shifter.weights.shifter_gguf import GROUPED_CODECS, groupwise_conversion_error, read_metadata
from .ggml_mapped import FEATURES, Plane, codec_layout, read_map, validate_planes
from .native_artifact.cache import CACHE_NAME
from .native_artifact.layouts import pquant_geometry
from .native_artifact.schema import ResourceSpec, TensorSpec, plan_objects
from .native_artifact.writer import ArtifactWriter, layout_directory
from .shi4.clipping import STATIC_3P, clipping_table
from .sq.deferred_cache import fingerprint_file

PROFILE = "qwen35-mapped-shi4"
VERSION = "ggml-qwen35-mapped-shi4-0.1"
FEATURES = (*FEATURES, "shi4-balanced-scales-v1", "static-3p-clipping-v1")
SHI4 = Codec(4, 8, 4)
INT8 = Codec(8, grouped=False)
_TYPES = {0: (1, 4), 24: (1, 1), 30: (1, 2)}


@dataclass(frozen=True)
class Bank:
    spec: ResourceSpec | TensorSpec
    kind: str
    domains: int
    planes: tuple[Plane, ...]
    digest: str


def bank_for(record):
    if set(record) != {"id", "kind", "shape", "domains", "sha256"}:
        raise ValueError("invalid SHI4 bank fields")
    oid, kind, shape, domains, digest = (record[key] for key in ("id", "kind", "shape", "domains", "sha256"))
    if (not isinstance(oid, str) or not oid or not isinstance(kind, str)
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            or not isinstance(shape, list)
            or any(type(n) is not int or n <= 0 for n in shape)
            or type(domains) is not int):
        raise ValueError("invalid SHI4 bank geometry or digest")
    shape = tuple(shape)
    name = oid.replace("/", ".")
    if kind + "-v1" in GROUPED_CODECS:
        raise groupwise_conversion_error(oid, kind)
    if kind == "resource":
        if len(shape) != 1 or domains:
            raise ValueError("invalid resource extent")
        return Bank(ResourceSpec(oid, shape[0]), kind, domains, (Plane(name + ".resource", shape, 24, shape[0]),), digest)
    if kind in ("bf16", "fp32"):
        if domains:
            raise ValueError("floating tensors do not carry scale domains")
        dtype, size = (30, 2) if kind == "bf16" else (0, 4)
        return Bank(TensorSpec(oid, shape, kind, "contiguous_le_v1"), kind, domains,
                    (Plane(name + ".values", shape or (1,), dtype, size * prod(shape)),), digest)
    n, k = shape
    if kind == "shi4-g8-a4s0":
        if domains not in (1, 2):
            raise ValueError("SHI4 needs one or two balanced scale domains")
        planes = (Plane(name + ".weight", shape, SHI4.file_type, n*k*18//32),
                  Plane(name + ".scale_out", (n,), 30, 2*n),
                  Plane(name + ".hadamard_signs", (k,), 30, 2*k),
                  Plane(name + ".scale_in", (domains, k), 30, 2*domains*k),
                  Plane(name + ".scale_pre", (domains, k), 30, 2*domains*k))
        spec = TensorSpec(oid, shape, "pq_int4_g8_int4_bf16", f"shi4_balanced_h512_d{domains}_v1")
    elif kind in ("int8-channel", "int8-channel-h512"):
        if n % 128 or domains != n//128:
            raise ValueError("invalid channel scale domains")
        rotated = kind.endswith("h512")
        planes = (Plane(name + ".weight", shape, INT8.file_type, n*k),
                  Plane(name + ".scale_out", (n,), 30, 2*n),
                  Plane(name + ".scale_in", (domains, k), 30, 2*domains*k))
        if rotated:
            planes += (Plane(name + ".hadamard_signs", (k,), 30, 2*k),)
        spec = TensorSpec(oid, shape, "pq_int8_channel_bf16",
                          "pq_channel_m128_h512_v1" if rotated else "pq_channel_m128_v1")
    else:
        raise ValueError(f"unsupported SHI4 bank kind: {kind}")
    return Bank(spec, kind, domains, planes, digest)


def canonical_planes(bank, native):
    """Convert canonical native row planes to typed portable tensors."""
    kind, spec = bank.kind, bank.spec
    if kind in ("bf16", "fp32", "resource"):
        return (native,)
    n, k = spec.shape
    data = np.frombuffer(native, np.uint8)
    if kind == "shi4-g8-a4s0":
        g = pquant_geometry(spec.format, spec.shape)
        end = g["scale_offset"]
        packed = np.empty((n, k//32, 18), np.uint8)
        packed[..., :16] = data[:g["high_offset"]].reshape(n, k//32, 16)
        packed[..., 16:] = data[g["high_offset"]:end].reshape(n, k//32, 2)
        tail = data[end+2*n+2*k:].reshape(bank.domains, 2, 2*k)
        return (packed, data[end:end+2*n], data[end+2*n:end+2*n+2*k],
                tail[:, 0].copy(), tail[:, 1].copy())
    if kind in ("int8-channel", "int8-channel-h512"):
        g = pquant_geometry(spec.format, spec.shape)
        scale = data[g["scale_offset"]:g["sign_offset"]].reshape(bank.domains, 2*(128+k))
        parts = (data[:g["code_bytes"]], scale[:, :256].copy(), scale[:, 256:].copy())
        return parts + ((data[g["sign_offset"]:],) if kind.endswith("h512") else ())
    raise ValueError(f"unsupported SHI4 bank kind: {kind}")


def native_chunks(bank, planes):
    kind, spec = bank.kind, bank.spec
    if kind in ("bf16", "fp32", "resource"):
        return planes
    n, k = spec.shape
    if kind == "shi4-g8-a4s0":
        weights, out, signs, scales, pre = planes
        blocks = np.frombuffer(weights, np.uint8).reshape(n, k//32, 18)
        ci = np.frombuffer(scales, "<u2").reshape(bank.domains, k)
        cpre = np.frombuffer(pre, "<u2").reshape(bank.domains, k)
        tail = np.stack((ci, cpre), axis=1).tobytes()
        return blocks[..., :16].tobytes(), blocks[..., 16:].tobytes(), out, signs, tail
    if kind in ("int8-channel", "int8-channel-h512"):
        weights, out, scales, *signs = planes
        co = np.frombuffer(out, "<u2").reshape(bank.domains, 128)
        ci = np.frombuffer(scales, "<u2").reshape(bank.domains, k)
        return weights, np.concatenate((co, ci), axis=1).tobytes(), *signs
    raise ValueError(f"unsupported SHI4 bank kind: {kind}")


class Reader:
    """Validate SHI4 numerical banks and expose the native recipe's projection map."""

    def __init__(self, path):
        self.f = Path(path).open("rb")
        self.mm = None
        try:
            directory = Directory(self.f)
            self.kv = read_metadata(directory, PROFILE, required=FEATURES)
            if self.kv["general.architecture"] != "qwen35":
                raise ValueError("invalid SHI4 model profile")
            manifest = read_map(self.kv)
            self.banks = tuple(bank_for(r) for r in manifest["weights"])
            objects = plan_objects([bank.spec for bank in self.banks])
            description = dict(components=manifest["components"], bindings=manifest["bindings"],
                               uses=manifest["uses"], metadata={}, provenance={},
                               objects=[obj.to_json() for obj in objects])
            self.directory, _, _ = layout_directory(CACHE_NAME, description, objects[-1].offset + objects[-1].bytes)
            self.three_product_clipping = clipping_table(self.directory, manifest["clipping"],
                                                         manifest["clipping"]["source_sha256"])
            self.physical = directory.tensors(_TYPES, 32, codec_layout=codec_layout)
            validate_planes(self.physical, (bank.planes for bank in self.banks))
            self.tensors = {bank.spec.id: {"bytes": sum(self.physical[plane.name].nbytes for plane in bank.planes)}
                            for bank in self.banks if bank.kind != "resource"}
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
            weights = []
            for bank in self.banks:
                spec = bank.spec
                if bank.kind == "resource":
                    weights.append(dict(name=spec.id, codec="resource", core=bank.planes[0].name, shape=[]))
                else:
                    codec = "balanced-shi4-g8-v1" if bank.kind == "shi4-g8-a4s0" else spec.format
                    weights.append(dict(name=spec.id, codec=codec, shape=list(spec.shape),
                                        native_layout=spec.layout))
            self.meta = dict(name=manifest["name"], preset="SHI4-balanced-A8",
                             model_components=self.directory.components, parameters=self.directory.bindings,
                             projection_uses=self.directory.uses, weights=weights,
                             contract=dict(format_version=VERSION, execution_profile=STATIC_3P,
                                           required_features=["balanced-h512-pre-scale", "static-3p-clipping"]))
            if "mtp_proposal" in manifest:
                self.meta["mtp_proposal"] = manifest["mtp_proposal"]
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        self.f.close()

    def read(self, name):
        tensor = self.physical[name]
        return self.mm[tensor.offset:tensor.offset+tensor.nbytes]

    def chunks(self, bank):
        data = native_chunks(bank, tuple(self.read(p.name) for p in bank.planes))
        digest = hashlib.sha256()
        for chunk in data:
            digest.update(chunk)
        if digest.hexdigest() != bank.digest:
            raise ValueError(f"SHI4 bank payload checksum differs: {bank.spec.id}")
        return data


def prepare(path, cache, *, on_cache=None):
    reader = Reader(path)
    stage = None
    try:
        fingerprint = fingerprint_file(reader.f)
        identity = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        dest = Path(cache) / ("ggml-shi4-v01-" + identity)
        if dest.exists():
            if on_cache is not None:
                on_cache(True)
            receipt = json.loads((dest / "receipt.json").read_text())
            if receipt["input_stat"] != fingerprint or receipt["native_stat"] != fingerprint_file(dest / CACHE_NAME):
                raise ValueError("prepared SHI4 cache differs from receipt")
            return dest
        if on_cache is not None:
            on_cache(False)
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix="ggml-shi4-stage-"))
        d = reader.directory
        label = "Preparing GGUF tensors"
        startup_progress(label, 0, len(reader.banks))
        with ArtifactWriter(stage / CACHE_NAME, [bank.spec for bank in reader.banks],
                            components=d.components, bindings=d.bindings, uses=d.uses,
                            metadata={"name": reader.meta["name"]}) as writer:
            for i, bank in enumerate(reader.banks, 1):
                writer.write_object(bank.spec.id, reader.chunks(bank))
                startup_progress(label, i, len(reader.banks))
        if fingerprint != fingerprint_file(reader.f):
            raise ValueError("SHI4 GGUF changed during preparation")
        (stage / "receipt.json").write_text(json.dumps(dict(
            input_stat=fingerprint, native_stat=fingerprint_file(stage / CACHE_NAME))))
        try:
            os.rename(stage, dest)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            receipt = json.loads((dest / "receipt.json").read_text())
            if receipt["input_stat"] != fingerprint or receipt["native_stat"] != fingerprint_file(dest / CACHE_NAME):
                raise ValueError("concurrent SHI4 cache differs from receipt") from error
        else:
            stage = None
        return dest
    finally:
        reader.close()
        if stage is not None:
            shutil.rmtree(stage)
