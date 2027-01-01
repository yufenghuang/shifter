import contextlib
import re
from io import StringIO
from types import SimpleNamespace

import pytest

from shifter.configuration import Profile
import shifter
from shifter.recipes.shifter.cuda import ShifterCudaRecipe
from shifter.installation import native_components
from shifter.weights import inspection
from shifter.server.console import Console, console_logging
from shifter.server.launch import _log_serving_settings
from shifter import startup as startup_module
from shifter.startup import Startup, startup_byte_progress, startup_cached, startup_progress, startup_reused


class Terminal(StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


@pytest.mark.parametrize("stream", [StringIO, Terminal])
def test_startup_progress_and_failure(stream, monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    output = stream()
    startup = Startup(Console(output), 4)
    with startup.step("Resolve model"):
        startup.update("Local artifact")
    with pytest.raises(ValueError):
        with startup.step("Prepare and load"):
            startup_progress("Preparing weights")
            startup_progress("Preparing tensors", 560, 787)
            startup_byte_progress("Writing canonical weights")(8000, None)
            raise ValueError("disk full")
    text = output.getvalue()
    assert re.search(r"\[1/4\] Resolve model +(done|✓) +\d+ ms", text)
    assert "560 / 787 tensors" in text
    assert "7.8 KiB" in text
    assert re.search(r"\[2/4\] Prepare and load +FAILED", text)
    if stream is Terminal:
        assert "\r" in text
        saved = [line.rsplit("\r", 1)[-1] for line in text.split("\n")]
        assert any("560 / 787 tensors" in line for line in saved)
        assert any("7.8 KiB" in line for line in saved)
        assert text.count("\n") == 4
    else:
        assert "[2/4] Prepare and load  Preparing tensors   71%" in text
        assert text.count("\n") > 2 and "\r" not in text
    assert "\x1b" not in text


def test_terminal_progress_shows_elapsed_rate_and_eta_for_a_resumed_download(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    now = [10.0]
    monkeypatch.setattr(startup_module, "monotonic", lambda: now[0])
    output = Terminal()
    console = Console(output)
    startup = Startup(console, 1)
    with startup.step("Resolve model"):
        startup.about("Example · SQ4")
        report = startup_byte_progress("Downloading the model", row="Model")
        report(2048, 8192)
        assert "ETA" not in output.getvalue()
        now[0] += 2
        report(4096, 8192)
        console.line("WARNING: retrying connection")
    text = output.getvalue()
    assert "      Model     ██████████░░░░░░░░░░  4.0 / 8.0 KiB  1.0 KiB/s  ETA 4s" in text
    assert text.startswith("[1/1] Resolve model") and "\r[1/1] Resolve model\n      Example · SQ4\n\n      Model " in text
    assert "WARNING: retrying connection\n" in text
    assert text.endswith("[1/1] Resolve model              ✓     2.0 s\n")


def test_completed_progress_remains_visible_after_next_activity(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    now = [10.0]
    monkeypatch.setattr(startup_module, "monotonic", lambda: now[0])
    output = Terminal()
    startup = Startup(Console(output), 2)
    with startup.step("Resolve model"):
        now[0] += 1
    with startup.step("Prepare and load"):
        startup_progress("Preparing tensors", 0, 100)
        now[0] += 2
        startup_progress("Preparing tensors", 100, 100)
        now[0] += 3
        startup_progress("Initializing GPU runtime")
    saved = [line.rsplit("\r", 1)[-1] for line in output.getvalue().split("\n")]
    assert any("█" * 20 in line and "100 / 100 tensors" in line
               for line in saved)
    assert saved[-2] == "[2/2] Prepare and load           ✓     5.0 s"
    assert startup.step_seconds["Prepare and load"] == 5
    assert startup.elapsed == 6


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("stream", [StringIO, Terminal])
def test_preparation_shows_cache_tip_once(cached, stream, monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    output = stream()
    console = Console(output)

    def open_checkpoint(path):
        startup_progress("Preparing tensors", 50, 100)
        lines = [line.rsplit("\r", 1)[-1] for line in output.getvalue().split("\n")]
        assert output.getvalue().count("--prepared-cache") == (0 if cached else 1)
        if not cached and stream is Terminal:
            assert "--prepared-cache" in "".join(lines[-4:-1])
            assert "50 / 100 tensors" in lines[-1]
        startup_progress("Preparing tensors", 100, 100)
        startup_byte_progress("Loading model weights")(8000, 8000)
        raise ValueError("stop after checking preparation output")

    monkeypatch.setattr(native_components, "component_availability", lambda _: {"status": "compatible"})
    monkeypatch.setattr(shifter, "_cuda", SimpleNamespace(device_capabilities=lambda _: {
        "name": "NVIDIA RTX A6000", "architecture": "sm_86",
        "compiled_architecture": "80", "compatible": True,
    }), raising=False)
    monkeypatch.setattr(inspection, "reader_for", open_checkpoint)
    plan = SimpleNamespace(configuration={"device": 0, "artifact": "checkpoint.gguf"})
    with pytest.raises(ValueError, match="stop after checking preparation output"), console_logging(console, "info"):
        with Startup(console, 1).step("Prepare and load"):
            ShifterCudaRecipe()._prepare(plan, None, persistent=cached)
    assert output.getvalue().count("--prepared-cache") == (0 if cached else 1)


def test_the_debug_log_has_the_effective_settings_and_deviations_warn(caplog):
    caplog.set_level("DEBUG")
    profile = Profile(model="checkpoint.gguf", scheduling={"max_batch_tokens": 4096})
    plan = SimpleNamespace(configuration={"kv_dtype": "int8", "mtp_depth": 3, "context_size": 8192,
                                          "cuda_graphs": True, "gguf_mtp_proposal_format": "SQ4-G8A1S1",
                                          "mtp_proposal_format": "SQ4-G8A1S1"})
    execution = SimpleNamespace(
        capabilities=lambda: {"kv_cache_dtype": "bf16", "cuda_graphs": False, "sampling_backend": "native"},
        speculation=lambda: SimpleNamespace(depth=2),
    )
    scheduler = SimpleNamespace(serving_settings=lambda _: dict(
        slots=1, batch_tokens=2048, prefill_chunk=None, mixed_prefill_chunk=512, chunked_prefill=True,
    ))
    deployment = SimpleNamespace(id="public-model", physical_model="checkpoint", execution=execution,
                                 context_size=8192, defaults={"temperature": .6, "stop": ["private"]}, locks=())
    _log_serving_settings(profile, plan, deployment, scheduler)
    assert "KV BF16 | MTP2 (SQ4-G8A1S1; GGUF) | CUDA graphs off" in caplog.text
    assert "Prefill chunks auto (2,048 alone, 512 with decode ready)" in caplog.text
    assert "temperature=0.6" in caplog.text
    assert "private" not in caplog.text
    assert {record.args[1] for record in caplog.records if record.levelname == "WARNING"} == {
        "batch token budget", "KV cache dtype", "MTP depth", "CUDA graphs",
    }
    plan.configuration["dflash2"] = {"draft_model": "drafter.gguf", "depth": 5}      # the CUDA recipe's record of a block drafter
    caplog.clear()
    _log_serving_settings(profile, plan, deployment, scheduler)
    assert "DFlash2 (up to 5 draft tokens)" in caplog.text and "MTP2" not in caplog.text


def test_an_attempt_that_did_not_fit_leaves_its_step_open():
    output = StringIO()
    startup = Startup(Console(output), 4)
    for attempt in range(3):
        with contextlib.suppress(MemoryError), startup.step("Resolve model"):
            startup.update("reading")
        with contextlib.suppress(MemoryError), startup.step("Prepare and load", holds=MemoryError):
            if attempt < 2:
                raise MemoryError
    with startup.step("Initialize runtime"):
        pass
    text = output.getvalue()
    assert text.count("done") == 3 and "FAILED" not in text
    assert [line[:5] for line in text.splitlines() if "done" in line] == ["[1/4]", "[2/4]", "[3/4]"]
    with contextlib.suppress(MemoryError), startup.step("Start API server", holds=MemoryError):
        raise MemoryError
    startup.failed()
    assert output.getvalue().splitlines()[-1].startswith("[4/4] Start API server") and "FAILED" in output.getvalue()


def test_a_download_of_unknown_size_and_cached_files(monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    now = [10.0]
    monkeypatch.setattr(startup_module, "monotonic", lambda: now[0])
    output = Terminal()
    startup = Startup(Console(output), 4)
    with startup.step("Resolve model"):
        startup_cached("model")
        report = startup_byte_progress("Downloading the drafter", row="Drafter")
        report(0, None)
        now[0] += 3
        report(3 << 20, None)
    text = output.getvalue()
    assert "      Drafter   3.0 MiB  1.0 MiB/s  elapsed 0:03" in text and "ETA" not in text and "Model cached" in text
    with startup.step("Prepare and load weights"):
        startup_reused("Prepared weights reused")
    with startup.step("Again"):
        startup_cached("model")
        startup_cached("drafter")
    assert "[2/4] Prepare and load weights   ✓  Prepared weights reused" in output.getvalue() and "✓  Model and drafter cached" in output.getvalue()
