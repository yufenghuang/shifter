import json
from types import SimpleNamespace

import pytest

from shifter.cli import _launch_configuration, main, parser
from shifter.configuration import validate_generation_defaults
from shifter.recipes.contracts import Artifact


def configuration(*args):
    return _launch_configuration(parser().parse_args(["serve", *args]))


@pytest.fixture
def model_bindings(monkeypatch):
    from shifter.server import launch

    monkeypatch.setattr(launch, "inspect_artifact", lambda path: Artifact(
        path, "qwen3_5", False, {"default": None}, {"serving_name": "artifact-name"},
    ))
    monkeypatch.setattr(launch, "resolve_recipe", lambda context: SimpleNamespace(configuration={}))

    def bindings(profiles):
        *_, resolved = next(launch._resolve_launches(profiles))
        return [(public, logical) for public, logical, *_ in resolved]

    return bindings


@pytest.mark.parametrize("engine_version", ["1.2.3", None])
def test_cli_version_uses_installed_distribution(engine_version, monkeypatch, capsys):
    from importlib.metadata import PackageNotFoundError
    from shifter import cli

    def version(package):
        assert package == "shifter-runtime"
        if engine_version is None:
            raise PackageNotFoundError(package)
        return engine_version

    monkeypatch.setattr(cli, "version", version)
    with pytest.raises(SystemExit) as error:
        main(["--version"])
    assert error.value.code == 0
    assert capsys.readouterr().out == f"shifter {engine_version or 'unknown'}\n"


def test_parallel_and_model_spellings_share_the_same_configuration():
    old, old_server = configuration("model.gguf", "--max-sequences", "2")
    new, new_server = configuration("-m", "model.gguf", "-np", "2")
    assert new == old
    assert new_server == old_server
    assert new[0].scheduling == {"max_sequences": 2}


@pytest.mark.parametrize("method,llama_method", [("mtp", "draft-mtp"), ("none", "none")])
def test_llama_spec_type_matches_existing_spelling(method, llama_method):
    old, old_server = configuration("model.gguf", "--speculative", method)
    new, new_server = configuration("model.gguf", "--spec-type", llama_method)
    assert new == old
    assert new_server == old_server


def test_llama_draft_depth_matches_existing_spelling():
    old, _ = configuration("model.gguf", "--speculative", "mtp", "--speculative-tokens", "3")
    new, _ = configuration("model.gguf", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3")
    assert new == old


@pytest.mark.parametrize("args", [
    ("--spec-type", "draft-mtp", "--speculative", "mtp"),
    ("--speculative-tokens", "3", "--spec-draft-n-max", "3"),
    ("--spec-type", "draft-simple"),
])
def test_invalid_or_duplicate_spec_aliases_are_rejected(args):
    with pytest.raises(SystemExit):
        configuration("model.gguf", *args)


def test_prepared_cache_requires_explicit_opt_in(tmp_path):
    default, _ = configuration("model.gguf", "--cache-dir", str(tmp_path))
    enabled, _ = configuration("model.gguf", "--prepared-cache", "--cache-dir", str(tmp_path))
    assert not default[0].prepared_cache
    assert enabled[0].prepared_cache
    assert enabled[0].cache_dir == default[0].cache_dir == tmp_path

    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"model": "model.gguf", "prepared_cache": True}))
    configured, _ = configuration("--profile", str(path))
    assert configured[0].prepared_cache


def test_cli_and_profile_resolve_the_same_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "chat.jinja").write_text("{{ messages[0].content }}")
    profile = {
        "model": "model.gguf",
        "context_size": 1024,
        "kv_cache": {"dtype": "int8-protected"},
        "scheduling": {"max_sequences": 2, "max_batch_tokens": 512, "prefill_chunk_size": 256},
        "defaults": {"max_output_tokens": 32, "chat_template_file": "chat.jinja",
                     "chat_template_kwargs": {"enable_thinking": False}, "stream": True},
        "server": {"port": 9999},
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    via_cli, cli_server = configuration("--model", "model.gguf", "--parallel", "2",
        "--context-size", "1024", "--kv-cache-dtype", "int8-protected", "--max-batch-tokens", "512", "--prefill-chunk-size", "256",
        "--max-output-tokens", "32", "--chat-template-file", "chat.jinja",
        "--chat-template-kwargs", '{"enable_thinking":false}', "--stream", "--port", "9999")
    via_profile, profile_server = configuration("--profile", str(path))
    direct, configured = via_cli[0], via_profile[0]
    assert direct.model.resolve() == configured.model
    assert direct.context_size == configured.context_size
    assert direct.scheduling == configured.scheduling
    assert direct.kv_cache == configured.kv_cache == {"dtype": "int8-protected"}
    assert validate_generation_defaults(direct.defaults) == validate_generation_defaults(configured.defaults)
    assert cli_server == profile_server


@pytest.mark.parametrize("option,value", [
    ("--parallel", "2"), ("--context-size", "1024"), ("--mtp-draft-head", "full"),
    ("--temperature", "0"), ("--model", "model.gguf"), ("--served-model-name", "custom"),
])
def test_profile_mode_rejects_direct_settings_before_opening_files(option, value):
    with pytest.raises(ValueError, match="accepts only server overrides"):
        configuration("--profile", "missing.yaml", option, value)


def test_repeated_aliases_and_double_model_selection_fail():
    with pytest.raises(SystemExit) as error:
        configuration("-m", "model.gguf", "-np", "1", "--max-sequences", "2")
    assert error.value.code == 2
    with pytest.raises(ValueError, match="mutually exclusive"):
        configuration("model.gguf", "--model", "other.gguf")


@pytest.mark.parametrize("option,value", [("--parallel", "-1"), ("--context-size", "0")])
def test_invalid_native_limits_do_not_fall_back_to_defaults(option, value):
    with pytest.raises(ValueError, match="positive integer"):
        configuration("-m", "model.gguf", option, value)


def test_server_overrides_can_resolve_disagreeing_profiles(tmp_path):
    paths = []
    for port in (9000, 9001):
        path = tmp_path / f"profile-{port}.json"
        path.write_text(json.dumps({"model": "model.gguf", "server": {"port": port}}))
        paths.append(str(path))
    with pytest.raises(ValueError, match=r"disagree on server\.port"):
        configuration("--profile", *paths)
    _, overrides = configuration("--profile", *paths, "--port", "9002")
    assert overrides.port == 9002


@pytest.mark.parametrize("settings,message", [
    ({"recurrent_checkpoints": {"boundaries": ["prefill_end"]}}, "recurrent state snapshots"),
    ({"speculative": {"method": "mtp", "draft_model": "external.gguf"}}, "draft_model"),
    ({"speculative": {"method": "none", "max_tokens": 3}}, "require an enabled method"),
])
def test_unsupported_native_state_controls_fail_before_preparation(monkeypatch, settings, message):
    from pathlib import Path
    from shifter.configuration import Profile
    from shifter.recipes.contracts import Artifact
    from shifter.recipes.shifter.cuda import ShifterCudaRecipe
    from shifter.server import launch

    artifact = Artifact(Path("model.gguf"), "qwen3_5", False, {"default": None}, {
        "artifact_format": "shifter", "contract": {"required_features": []},
    })
    monkeypatch.setattr(launch, "inspect_artifact", lambda path: artifact)
    monkeypatch.setattr(ShifterCudaRecipe, "prepare",
                        lambda *args: pytest.fail("unsupported configuration reached preparation"))
    with pytest.raises(ValueError, match=message):
        launch.prepare_profiles([Profile(model="model.gguf", **settings)])


@pytest.mark.parametrize("option, alias", [([], None), (["-m"], "custom/model")])
@pytest.mark.parametrize("hit", [False, True])
def test_serve_hub_repository_uses_revision_pinned_cache_file(
    tmp_path, monkeypatch, model_bindings, capsys, option, alias, hit,
):
    import huggingface_hub

    from shifter import server
    from shifter.server import launch

    repo = "owner/example-GGUF"
    revision = "a" * 40
    filename = "example.gguf"
    cached = tmp_path / filename
    cached.touch()

    def model_info(repo_id):
        assert repo_id == repo
        return SimpleNamespace(sha=revision, siblings=[
            SimpleNamespace(rfilename="README.md"), SimpleNamespace(rfilename=filename),
        ])

    pinned = dict(repo_id=repo, filename=filename, revision=revision)

    def from_cache(**kwargs):
        assert kwargs == pinned
        return str(cached) if hit else None

    def download(*, tqdm_class, **kwargs):
        assert not hit
        assert kwargs == pinned
        with tqdm_class(total=4096, initial=1024) as progress:
            progress.update(3072)
        return str(cached)

    prepared = object()

    def prepare(profiles, *, startup, acquire):
        with startup.step("Resolve model"):
            acquire()
        assert (startup.index, startup.total) == (1, 4)
        assert [profile.model for profile in profiles] == [cached]
        assert model_bindings(profiles) == [(alias or repo, "artifact-name")]
        return prepared

    def serve(service, settings, *, startup, console):
        assert service is prepared
        assert console is startup.console

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=model_info))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", from_cache)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(launch, "prepare_profiles", prepare)
    monkeypatch.setattr(server, "serve", serve)
    args = ["serve", *option, repo]
    if alias:
        args += ["--served-model-name", alias]
    assert main(args) == 0
    captured = capsys.readouterr()
    assert not captured.out
    assert "[1/4] Resolve model" in captured.err and "done" in captured.err and ("Model cached" in captured.err) == hit
    assert hit or "1.0 / 4.0 KiB" in captured.err and "4.0 / 4.0 KiB" in captured.err



def test_local_model_uses_the_supplied_path_or_explicit_name(model_bindings):
    path = "./models/example.gguf"
    direct, _ = configuration(path)
    renamed, _ = configuration(path, "--served-model-name", "my-model")
    assert model_bindings(direct) == [(path, "artifact-name")]
    assert model_bindings(renamed) == [("my-model", "artifact-name")]


def test_profile_keeps_logical_bindings_when_public_name_is_set(model_bindings):
    from shifter.configuration import Profile

    settings = dict(model="model.gguf", logical_model_prefix="bench")
    default = Profile(**settings)
    renamed = Profile(**settings, served_model_name="custom")
    virtual = Profile(**settings, virtual_models={"chat": {"logical_model": "bench/artifact-name"}})
    assert model_bindings([default]) == [("bench/artifact-name", "bench/artifact-name")]
    assert model_bindings([renamed]) == [("bench/custom", "bench/artifact-name")]
    assert model_bindings([virtual]) == [("chat", "bench/artifact-name")]


@pytest.mark.parametrize("files, message", [
    (["README.md"], "has no GGUF file"),
    (["a.gguf", "b.gguf"], "has multiple GGUF files"),
])
def test_ambiguous_hub_repository_does_not_download(monkeypatch, files, message):
    from types import SimpleNamespace
    import huggingface_hub

    from shifter.weights.hub import resolve_model_argument

    info = SimpleNamespace(sha="a" * 40, siblings=[SimpleNamespace(rfilename=f) for f in files])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=lambda _: info))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda **kwargs: pytest.fail("unexpected Hub download"))
    with pytest.raises(ValueError, match=message):
        resolve_model_argument("owner/example")


def test_local_paths_are_resolved_without_hub_lookup(tmp_path, monkeypatch):
    from pathlib import Path
    import huggingface_hub

    from shifter.weights.hub import resolve_model_argument

    monkeypatch.chdir(tmp_path)
    Path("local").mkdir()
    Path("local/model").touch()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: pytest.fail("unexpected Hub lookup"))
    assert resolve_model_argument("local/model") == Path("local/model")
    assert resolve_model_argument("./other/missing") == Path("other/missing")
    assert resolve_model_argument("other/missing.gguf") == Path("other/missing.gguf")


def test_serve_redacts_hub_transport_errors(monkeypatch, capsys):
    import huggingface_hub

    def model_info(_):
        raise RuntimeError("signed URL containing a credential")

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=model_info))
    assert main(["serve", "owner/example", "--log-level", "debug"]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "[1/4] Resolve model              FAILED" in captured.err
    assert "Could not resolve Hugging Face model owner/example" in captured.err
    assert "credential" not in captured.err


def test_dense_recipe_rejects_expert_offload_before_loading(monkeypatch):
    from pathlib import Path

    from shifter.configuration import Profile
    from shifter.recipes.contracts import Artifact
    from shifter.server import launch

    artifact = Artifact(Path("model.gguf"), "qwen3_5", False, {"default": None}, {
        "artifact_format": "shifter", "contract": {"required_features": []},
    })
    monkeypatch.setattr(launch, "inspect_artifact", lambda path: artifact)
    with pytest.raises(ValueError, match="has no compatible expert placement"):
        launch.prepare_profiles([Profile(model="model.gguf", memory={"backing": {"experts": "ram"}, "ram_limit_gib": 8})])


@pytest.mark.parametrize("value, expected", [
    ("0000:03:00.0", {"device_uuid": "0000:03:00.0"}),
    ("all", {"layer_split": {"stages": "auto"}}),
    ("cuda:0, hip:0", {"layer_split": {"stages": "auto", "device_order": "fixed", "devices": [{"device_uuid": "cuda:0"}, {"device_uuid": "hip:0"}]}}),
])
def test_device_names_one_gpu_or_a_split(value, expected):
    from shifter.cli import _launch_configuration, parser

    profiles, _ = _launch_configuration(parser().parse_args(["serve", "model.gguf", "--device", value]))
    chosen = profiles[0].model_dump(exclude_unset=True)
    assert {key: chosen[key] for key in ("device_uuid", "layer_split") if key in chosen} == expected


def test_serving_rejects_conflicting_vram_limits_before_loading(monkeypatch):
    from pathlib import Path

    from shifter.configuration import Profile
    from shifter.recipes.contracts import Artifact
    from shifter.server import launch

    def artifact(path):
        return Artifact(Path(path), "qwen4_moe", False, {"default": None}, {
            "artifact_format": "qwen4exp-mapped-sq",
            "config": {"max_position_embeddings": 8192},
        })

    monkeypatch.setattr(launch, "inspect_artifact", artifact)
    profiles = [
        Profile(model="first", device=0, memory={"vram_limit_gib": 8}),
        Profile(model="second", device=0, memory={"vram_limit_gib": 12}),
    ]
    with pytest.raises(ValueError, match=r"requires the same memory\.vram_limit_gib"):
        launch.prepare_profiles(profiles)


@pytest.mark.parametrize(("name", "value", "replacement"), [
    ("experts", "slots", "memory.backing.experts"),
    ("kv_placement", "streamed", "memory.backing.kv"),
    ("expert_cache_mib", 4, "dev_overrides.expert_cache_mib"),
])
def test_obsolete_memory_fields_point_to_replacements(tmp_path, name, value, replacement):
    from shifter.configuration import load_profile

    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"model": "model.gguf", "memory": {name: value}}))
    with pytest.raises(ValueError, match=replacement):
        load_profile(path)


def test_vision_residency_flags_become_vision_settings():
    (profile, *_), _ = configuration("model.gguf", "--vision-residency", "elastic", "--vision-idle-timeout", "0")
    assert profile.vision == {"residency": "elastic", "idle_timeout": 0}


def test_direct_cli_accepts_backing_and_capacity():
    from shifter.cli import _launch_configuration, parser

    args = parser().parse_args(["serve", "model.gguf", "--vram-limit-gib", "12",
                                "--ram-limit-gib", "64", "--experts-backing", "ram",
                                "--kv-backing", "ram"])
    (profile,), _ = _launch_configuration(args)
    assert profile.memory == {"vram_limit_gib": 12, "ram_limit_gib": 64,
                              "backing": {"experts": "ram", "kv": "ram"}}


def test_hub_quant_variant_selects_exact_file_and_passes_memory_options(monkeypatch):
    from types import SimpleNamespace
    import huggingface_hub
    from shifter.cli import _launch_configuration, parser
    from shifter.weights.hub import is_hub_model, resolve_model_argument

    files = ["Qwen4-35B-A3B-SQ2_K_XL.gguf", "Qwen4-35B-A3B-SQ3_K_XL.gguf",
             "Qwen4-35B-A3B-SQ4_K_S.gguf"]
    calls = []
    info = SimpleNamespace(sha="a" * 40, siblings=[SimpleNamespace(rfilename=f) for f in files])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(
        model_info=lambda repo: calls.append(repo) or info))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda **kwargs: None)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kwargs: calls.append(kwargs) or "/tmp/model.gguf")
    model = "hif1000/qwen4-35b-a3b-gguf:SQ3_K_XL"
    assert is_hub_model(model)
    assert str(resolve_model_argument(model)) == "/tmp/model.gguf"
    assert calls[0] == "hif1000/qwen4-35b-a3b-gguf"
    assert calls[1]["repo_id"] == calls[0]
    assert calls[1]["filename"] == files[1]
    args = parser().parse_args(["serve", model, "--ram-limit-gib", "24", "--engram-backing", "file"])
    (profile,), _ = _launch_configuration(args)
    assert profile.memory == {"ram_limit_gib": 24, "backing": {"engram": "file"}}
    with pytest.raises(ValueError, match="no GGUF matching variant"):
        resolve_model_argument("hif1000/qwen4-35b-a3b-gguf:SQ3")


def test_a_download_that_the_library_counts_twice_has_one_progress(monkeypatch, tmp_path):
    """Its newer versions count what arrives and what is written in a bar each: the console went back and forth between them."""
    import huggingface_hub

    from shifter.weights import hub

    told = []

    def download(*, tqdm_class, **_):
        written, arrived = tqdm_class(total=100), tqdm_class(total=100, name="x.transfer")
        for step in (40, 60):
            arrived.update(step)
            written.update(step // 2)
        written.update(50)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda **_: None)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(hub, "startup_byte_progress", lambda label, row: lambda *amounts: told.append(amounts))
    hub.acquire_hub_file("owner/repository", "model.gguf", "0" * 40)
    assert told == [(0, 100), (0, 100), (40, 100), (100, 100)]
