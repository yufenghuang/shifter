"""Verify canonical model maps preserve packed and routed numerical bindings."""

import hashlib

import pytest

from shifter.weights.adapters.ggml_mapped import planes_for
from shifter.weights.adapters.ggml_shi4 import bank_for, canonical_planes, native_chunks
from shifter.weights.ggml_codecs import Codec


def test_paired_expert_bank_declares_router_axis():
    columns, rows = 512, 128
    stride = rows * columns
    name = "expert-bank"
    parameters = {}
    for expert in range(2):
        for part, op in enumerate(("gate", "up")):
            start = (2 * expert + part) * stride
            parameters[f"text/layers/0/moe/experts/{expert}/{op}"] = {
                "parts": [{"tensor": name, "range": [start, start + stride]}],
            }
    shape = [4 * rows, columns]
    meta = {
        "weights": [{"name": name, "core": name + ".weight", "shape": shape, "codec": "sq4-g8-a1s1-v1"}],
        "storage": [{"name": name + ".weight", "shape": shape, "type": 0x7F020004,
                     "bytes": 4 * stride // 32 * 17}],
        "parameters": parameters,
        "model_components": {"text": {"config": {"num_experts": 2}}},
    }
    plane, = planes_for(meta)[name + ".weight"]
    assert plane.name == "blk.0.ffn_gate_up_exps.weight"
    assert plane.shape == (2, 2 * rows, columns)
    assert plane.type == Codec(4, 8, 1, 1).file_type


def test_shi4_keeps_independent_base_correction_and_scale_domains():
    sample = dict(id="weight/000000", kind="shi4-g8-a4s0", shape=[256, 512], domains=2,
                  sha256="0" * 64)
    bank = bank_for(sample)
    payload_bytes = sum(p.nbytes for p in bank.planes)
    original = bytes(i % 251 for i in range(payload_bytes))
    parts = canonical_planes(bank, original)
    assert bank.planes[0].type == Codec(4, 8, 4).file_type
    assert len(parts) == 5
    restored = b"".join(native_chunks(bank, parts))
    assert hashlib.sha256(restored).digest() == hashlib.sha256(original).digest()


def test_groupwise_bank_requires_offline_conversion():
    sample = dict(id="weight/000001", kind="int5-g64-fp16", shape=[1, 4304], domains=0,
                  sha256="0" * 64)
    with pytest.raises(ValueError, match=r"groupwise integer weights.*weight/000001"):
        bank_for(sample)


def test_mapped_sq_round_trip_prepares_compact_weights(tmp_path, monkeypatch):
    import json
    import struct

    from shifter.weights.adapters.ggml_mapped import FEATURES, PROFILE, Reader, planes_for
    from shifter.weights.adapters.native_artifact.cache import prepared_artifact
    from shifter.weights.adapters.native_artifact.layouts import PACKED_BALANCED_H512
    from shifter.weights.adapters.native_artifact.reader import Artifact
    from shifter.weights.adapters.sq.contract import BALANCED_CODEC, ROTATION, release_contract
    from shifter.weights.adapters.sq.prepare import prepare
    from shifter.weights.shifter_gguf import SCHEMA

    rows, width = 128, 512
    raw = bytes([0xA5]) * (rows * width * 5 // 16)
    record = dict(name="fixture", shape=[rows, width], codec=BALANCED_CODEC, core="fixture.weight",
                  input_scale="fixture.scale_in", output_scale="fixture.scale_out",
                  signs="fixture.signs", pre_rotation_scale="fixture.scale_pre",
                  rotation={**ROTATION, "order": "pre_scale_then_signs_then_hadamard_then_input_scale"},
                  input_scale_segments=[dict(begin=0, end=rows, scale_index=0)],
                  packed_segments=[dict(begin=0, end=rows, encoding="sq2-g4-a1s1")])
    unit = b"\x80\x3f"
    payload = {
        "fixture.weight": (24, [len(raw)], raw),
        "fixture.scale_in": (30, [1, width], unit * width),
        "fixture.scale_out": (30, [rows], unit * rows),
        "fixture.signs": (30, [width], unit * width),
        "fixture.scale_pre": (30, [1, width], unit * width),
    }
    storage = [dict(name=name, type=dtype, shape=shape, bytes=len(data), offset=0,
                    sha256=hashlib.sha256(data).hexdigest())
               for name, (dtype, shape, data) in payload.items()]
    contract = release_contract("SQ2-calibrated")
    contract["required_features"].append("packed-balanced-a8")
    meta = dict(version=1, name="fixture", preset="SQ2-calibrated", contract=contract,
                model_metadata={}, scope=["text"], unsupported_components=[],
                model_components={"text": {"config": {"model_type": "qwen3_5"}}},
                parameters={"text/layers/0/projection": {"tensor": "fixture"}},
                projection_uses=[], weights=[record], storage=storage)

    def string(value):
        return struct.pack("<Q", len(value.encode())) + value.encode()

    fields = {"general.architecture": "qwen35", "shifter.schema": SCHEMA,
              "shifter.profile": PROFILE, "shifter.model_map": json.dumps(meta)}
    key_values = b"".join(string(key) + struct.pack("<I", 8) + string(value)
                          for key, value in fields.items())
    key_values += string("shifter.required_features") + struct.pack("<IIQ", 9, 8, len(FEATURES))
    key_values += b"".join(map(string, FEATURES))
    directory, banks = bytearray(), bytearray()
    for name, (plane,) in planes_for(meta).items():
        rank = len(plane.shape)
        directory.extend(string(plane.name))
        directory.extend(struct.pack(f"<I{rank}QIQ", rank, *reversed(plane.shape), plane.type, len(banks)))
        banks.extend(payload[name][2])
        banks.extend(bytes((-len(banks)) % 32))
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(payload), len(fields) + 1) + key_values + directory
    path = tmp_path / "fixture.gguf"
    path.write_bytes(header + bytes((-len(header)) % 32) + banks)

    cache_statuses = []
    options = {"reader_factory": Reader, "on_cache": cache_statuses.append}
    cache = prepare(path, tmp_path / "cache", **options)
    assert prepare(path, tmp_path / "cache", **options) == cache
    assert cache_statuses == [False, True]
    with Artifact(prepared_artifact(cache)) as artifact:
        obj, = artifact.objects
        assert obj.layout == PACKED_BALANCED_H512.name
        assert artifact.read_object(obj.id).startswith(raw)

    import importlib

    adapter = importlib.import_module("shifter.weights.adapters.sq.prepare")
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "ADAPTER_VERSION", 2)
        old = prepare(path, tmp_path / "cache", **options)
    assert old != cache
    assert prepare(path, tmp_path / "cache", **options) == cache
    assert cache_statuses == [False, True, False, True]
