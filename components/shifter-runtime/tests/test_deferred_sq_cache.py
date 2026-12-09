import hashlib
import json

import pytest

from shifter.server.console import Console
from shifter.startup import Startup
from shifter.weights.adapters.native_artifact.reader import Artifact
from shifter.weights.adapters.native_artifact.schema import ArtifactError, ResourceSpec
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter
from shifter.weights.adapters.sq.deferred_cache import DeferredSqCache, fingerprint_file


def test_deferred_sq_publishes_only_after_readback(tmp_path, capsys):
    import sys
    source = tmp_path / 'checkpoint'
    source.write_bytes(b'checkpoint')
    stage = tmp_path / 'stage'
    final = tmp_path / 'cache'
    data = b'codes+states+scales'
    prefix = 12
    writer = ArtifactWriter(stage / 'weights.cache', [ResourceSpec('test', len(data))],
                            components={'text': {'config': {}}}, bindings={})
    writer.write_region('test', prefix, data[prefix:])
    writer.preview_private()
    assert not final.exists()

    cache = DeferredSqCache(
        source, fingerprint_file(source), final, writer,
        [(0, 'test', ((34, 1), (17, 1)), 16, prefix, len(data) - prefix)], [{'tensor': 'test'}], 3, 0,
    )

    assert cache.direct_inputs == {'test': (16, ((34, 1), (17, 1)))}
    with Startup(Console(sys.stderr), 1).step("Build prepared cache"):
        with cache.capture() as write:
            write('test', 0, data[:4])
            write('test', 4, data[4:prefix])
            assert not final.exists()
        cache.publish()
    logs = capsys.readouterr().err
    assert 'Writing canonical weights' in logs
    assert '12 / 12 B' in logs
    with Artifact(final / 'weights.cache') as file:
        assert file.read_object('test') == data
    receipt = json.loads((final / 'receipt.json').read_text())
    assert receipt['objects'][0]['prepared_sha256'] == hashlib.sha256(data).hexdigest()
    assert not stage.exists()


@pytest.mark.parametrize("offset,error", [(0, 'incomplete canonical'), (1, 'unexpected canonical')])
def test_invalid_capture_cannot_publish(tmp_path, offset, error):
    source = tmp_path / 'checkpoint'
    source.write_bytes(b'checkpoint')
    stage = tmp_path / 'stage'
    final = tmp_path / 'cache'
    writer = ArtifactWriter(stage / 'weights.cache', [ResourceSpec('test', 9)],
                            components={'text': {'config': {}}}, bindings={})
    writer.write_region('test', 8, b's')
    writer.preview_private()
    cache = DeferredSqCache(
        source, fingerprint_file(source), final, writer,
        [(0, 'test', ((0, 1),), 16, 8, 1)], [{'tensor': 'test'}], 3, 0,
    )
    try:
        with pytest.raises(ValueError, match=error), cache.capture() as write:
            write('test', offset, b'abcd')
        assert not final.exists()
    finally:
        cache.abort()
    assert not stage.exists()


def test_incomplete_preview_is_removed(tmp_path):
    path = tmp_path / 'weights.cache'
    writer = ArtifactWriter(path, [ResourceSpec('test', 4)], components={'text': {'config': {}}}, bindings={})
    writer.write_region('test', 2, b'ok')
    writer.preview_private()
    with pytest.raises(ArtifactError, match='output coverage is incomplete'):
        writer.finish()
    assert not path.exists()


def test_prepared_cache_keeps_p0_receipt_out_of_the_current_namespace(tmp_path):
    from shifter.weights.adapters.sq.prepare import prepare

    source = tmp_path / "checkpoint"
    source.write_bytes(b"canonical weight")
    metadata = {
        "contract": {"required_features": [], "execution_profile": "test"},
        "weights": [{"name": "weight", "codec": "resource", "core": "weight"}],
        "model_components": {"text": {"config": {}}},
        "parameters": {},
        "projection_uses": [],
        "model_metadata": {},
    }

    class Reader:
        companions = ()
        tensors = {"weight": {"bytes": source.stat().st_size}}
        meta = metadata

        def __init__(self, path):
            self.f = path.open("rb")

        def read(self, name):
            assert name == "weight"
            self.f.seek(0)
            return self.f.read()

        def close(self):
            self.f.close()

    cache = tmp_path / "cache"
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    p0_identity = hashlib.sha256(b"shifter-cache-v2:" + encoded).hexdigest()
    p0 = cache / p0_identity
    p0.mkdir(parents=True)
    (p0 / "receipt.json").write_text(json.dumps({
        "adapter_version": 3, "complete": True, "identity": p0_identity,
    }))

    hits = []
    prepared = prepare(source, cache, reader_factory=Reader, on_cache=hits.append)
    assert prepared != p0
    assert hits == [False]
    with Artifact(prepared / "weights.cache") as artifact:
        assert artifact.read_object("tensor/000000") == source.read_bytes()
    assert prepare(source, cache, reader_factory=Reader, on_cache=hits.append) == prepared
    assert hits == [False, True]

    receipt = prepared / "receipt.json"
    fields = json.loads(receipt.read_text())
    assert fields["adapter_version"] == 4
    fields["adapter_version"] = 3
    receipt.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match="incomplete/mismatched cache"):
        prepare(source, cache, reader_factory=Reader)
