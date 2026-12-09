"""Release checks through the same Qwen4 recipe and HTTP server used by the CLI."""
import json
import logging
import os
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from shifter.configuration import PreparedDeployment, Profile, ServerSettings
from shifter.server.http import running_server
from shifter.server.launch import _replay_bindings_match, prepare_profiles
from test_serving_gpu import wait_until


def test_qwen4_chat_stream_and_binding_replay(caplog):
    if not (model := os.environ.get("SHIFTER_QWEN4_MODEL")):
        pytest.skip("Set SHIFTER_QWEN4_MODEL to a Qwen4 release GGUF")
    pytest.importorskip("shifter._cuda")

    ceiling = os.environ.get("SHIFTER_TEST_CAPABILITY_CEILING")
    overrides = {"memory_log": True}
    if ceiling:
        overrides["capability_ceiling"] = int(ceiling)
    caplog.set_level(logging.DEBUG, logger="shifter.recipes.shifter.qwen4_moe.cuda")
    profile = Profile(model=Path(model), memory={"ram_limit_gib": 64}, context_size=1024,
                      scheduling={"max_sequences": 2}, speculative={"method": "mtp"},
                      kv_cache={"dtype": "int8-protected"},
                      region_bindings={"qsa": "shape-flexible-paged"},
                      dev_overrides=overrides)
    service = prepare_profiles([profile])
    try:
        assert any(event.levelno == logging.DEBUG and "Qwen4 memory:" in event.message
                   for event in caplog.records)
        with running_server(service, ServerSettings(port=0)) as server:
            root = f"http://127.0.0.1:{server.server_port}"
            with urlopen(root + "/v1/models", timeout=10) as response:
                (record,) = json.load(response)["data"]
            assert record["pquant"]["placement"]["placements"]
            bindings = record["pquant"]["bindings"]
            assert bindings["engine"] == "native-cuda"
            assert bindings["dispatch"]["ceiling"] == (int(ceiling) if ceiling else None)
            assert bindings["dispatch"]["qsa_pin_refusal"] == {
                "requested": "shape-flexible-paged", "effective": "tuned-paged",
                "reason": "incompatible-kv-format",
            }
            assert any("to preserve int8-protected KV" in event.message for event in caplog.records)
            prepared = bindings["prepared"]
            assert prepared["version"] == 1
            assert prepared["qsa_schedules"]["dense"][0]["columns"][0] == 1
            recurrence = prepared["gdn_recurrence_schedule"]
            assert recurrence[0]["binding"] == "recurrent-128"
            assert recurrence[0]["columns"][0] == 1
            if ceiling:
                assert prepared["effective_cuda_capability"] == int(ceiling)
            head = prepared["projection_routes"]["lm_head.weight"]
            head_schedule = prepared["schedule_catalog"][head["schedule"]]
            assert head_schedule["decode"]["full_contiguous"][0]["columns"] == [1, 1]
            assert prepared["regions"]["hyperconnection"]["reason"] == "capability"
            assert prepared["regions"]["embedding"]["binding"]
            body = json.dumps({
                "model": record["id"],
                "messages": [{"role": "user", "content": "Write a long story about a lighthouse."}],
                "temperature": 0, "max_tokens": 500, "stream": True, "ignore_eos": True,
            }).encode()
            request = Request(root + "/v1/chat/completions", body,
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=30) as stream:
                for line in stream:
                    if line.startswith(b"data: {"):
                        assert json.loads(line[6:])["choices"]
                        break
                else:
                    pytest.fail("chat did not stream")
            def cancelled():
                with urlopen(root + "/v1/stats", timeout=5) as response:
                    return json.load(response)["server"]["cancelled_requests_total"]
            wait_until(cancelled, seconds=10)
    finally:
        service.close()

    from shifter.weights.identity import artifact_identity

    placement = record["pquant"]["placement"]
    replay_plan = PreparedDeployment(
        version=1, artifact_identity=artifact_identity(profile.model),
        placements={row["resource"]: row["binding"] for row in placement["placements"]
                    if row["binding"] != "automatic"},
        resolved_placements=placement["resolved_placements"], caches=placement["caches"],
        cache_targets=placement["cache_targets"],
    )
    replay = profile.model_copy(update={"expected_bindings": {record["id"]: bindings},
                                        "prepared_deployment": replay_plan})
    service = prepare_profiles([replay])
    try:
        assert service.models()[0]["pquant"]["bindings"] == bindings
    finally:
        service.close()

def test_additive_binding_catalog_keeps_legacy_profile_replay():
    legacy = {"engine": "native-cuda", "kv_placement": "device"}
    current = {**legacy, "prepared": {"version": 1, "regions": {"graphs": "cuda-graph"}}}
    assert _replay_bindings_match(legacy, current)
    assert _replay_bindings_match(current, current)
    assert not _replay_bindings_match({**legacy, "kv_placement": "streamed"}, current)
    archived = {**legacy, "prepared": {"version": 1, "regions": {"graphs": "cuda-graph"}}}
    upgraded = {**current, "mtp_verification": "batched-replay",
                "prepared": {"version": 1, "regions": {"graphs": "cuda-graph", "attention": "paged"}}}
    assert _replay_bindings_match(archived, upgraded)
    assert not _replay_bindings_match(archived, legacy)
    assert not _replay_bindings_match(archived, {**upgraded, "prepared": {"version": 2}})
    assert not _replay_bindings_match(archived, {**upgraded, "prepared": {
        "version": 1, "regions": {"graphs": "eager", "attention": "paged"}}})


def test_qwen4_resolves_kv_and_indexer_independently():
    native = pytest.importorskip("shifter._cuda")
    resolve = native.qwen4_attention_policy
    assert resolve("auto", "auto", 256, 16, 2, 4, 128) == ("int8-protected", "int8-protected")
    assert resolve("auto", "auto", 128, 32, 4, 4, 128) == ("bf16", "int8-protected")
    assert resolve("auto", "bf16", 256, 16, 2, 4, 128) == ("int8-protected", "bf16")
    with pytest.raises(ValueError, match="no QSA binding"):
        resolve("int8-protected", "auto", 128, 32, 4, 4, 128)


def test_qwen4_selects_generic_router_for_alternate_top_k(monkeypatch):
    if not (model := os.environ.get("SHIFTER_QWEN4_MODEL")):
        pytest.skip("Set SHIFTER_QWEN4_MODEL to a Qwen4 release GGUF")
    pytest.importorskip("shifter._cuda")

    from shifter.weights.adapters.ggml_qwen4 import reader_for

    path = Path(model).resolve()
    monkeypatch.setitem(reader_for(path).config, "num_experts_per_tok", 4)
    profile = Profile(model=path, memory={"ram_limit_gib": 64}, context_size=256,
                      scheduling={"max_sequences": 1},
                      kv_cache={"dtype": "bf16"},
                      region_bindings={"qsa": "shape-flexible-paged"},
                      kernel_bindings={"g4_sliced": "disabled"})
    service = prepare_profiles([profile])
    try:
        (record,) = service.models()
        regions = record["pquant"]["bindings"]["prepared"]["regions"]
        router = regions["model.language_model.layers.0."]["router"]
        assert router["binding"] == "generic-routed-expert-top-k"
        assert router["reason"] == "fallback"
        attention = regions["model.language_model.layers.3."]["attention_binding"]
        assert attention["binding"] == "shape-flexible-paged"
        assert attention["reason"] == "profile"
        assert record["pquant"]["bindings"]["dispatch"]["g4_sliced"]["columns"] == []
        assert record["pquant"]["placement"]["resolved_placements"]["sparse KV"]["backing"] == "device"
        result = service.complete(record["id"], "How do rainbows form?",
                                  {"temperature": 0, "max_tokens": 8, "ignore_eos": True})
        assert len(result.tokens) == 8
        observed = service.models()[0]["pquant"]["binding_observations"]
        assert "qsa/shape-flexible-paged" in observed
        assert any(path.startswith("hyperconnection/") for path in observed)
        assert any(path.startswith("moe/") for path in observed)
        assert set(observed) <= set(record["pquant"]["bindings"]["prepared"]["observation_catalog"])
    finally:
        service.close()
