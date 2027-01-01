"""The console of `shifter serve`: rates from counters and times made up here, and which records appear when (docs/serving.md)."""
from io import StringIO
import re
from types import SimpleNamespace

import pytest

from shifter.runtime.scheduler import RequestProgress, ServingSnapshot
from shifter.server.console import Console
from shifter.server.live import PlainRecords, Reporter, TerminalRecords, live_status, session_facts, speeds_table
from shifter.server.rates import Meter
from shifter.server.summary import connection, facts, model_name, offload_notice, plain, terminal


def shot(at, *, requests=(), **counts):
    values = dict(submitted=0, prefill=0, prefill_seconds=0.0, prefill_in_flight=False, reused=0, decode=0, proposed=0, accepted=0,
                  running=len(requests), waiting=0, slots=4)
    return ServingSnapshot(at=at, requests=tuple(requests), **{**values, **counts})


def progress(number=1, prompt=100, position=100, cached=0, output=1, limit=256, first_at=None, **times):
    return RequestProgress(number, prompt, position, cached, output, limit, first_at, **times)


def record(number=1, status="completed", **values):
    return {"number": number, "status": status, "finish": "stop" if status == "completed" else None, "prompt": 7691, "output": 256, "cached": 0,
            "queue": .0003, "ttft": .58, "prefill": .579, "decode": .577, "decode_rate": 441.6, "total": 1.16, "rounds": 0, "verified": 0, "reason": None,
            "requested": None, "limit": None, "images": 0, "vision": None, "serving": True, **values}


# --- rates

def test_a_burst_has_a_rate_of_the_server_and_an_active_one():
    meter = Meter(shot(0), 2)
    sample = meter.sample(shot(2, decode=300, decode_seconds=.5))
    assert sample["decode"]["rate"] == 150 and sample["decode"]["active"] == 600 and meter.peaks == {"decode": 600}
    later = shot(4, decode=380, decode_seconds=.6)
    meter.sample(later)         # too short to be a peak, but part of the average
    assert meter.peaks == {"decode": 600} and meter.averages(later)["decode"] == pytest.approx(380 / .6) and meter.averages(later)["prefill"] is None


def test_a_part_of_an_interval_sets_no_peak():
    meter = Meter(shot(0), 2)
    meter.sample(shot(1.5, prefill=9000, prefill_seconds=1))
    assert meter.peaks == {}
    meter.sample(shot(3.5, prefill=17000, prefill_seconds=2))
    assert meter.peaks == {"prefill": 8000}


def test_the_rate_of_a_request_begins_at_its_first_token_and_needs_half_a_second():
    meter = Meter(shot(0), 2)
    (_, speed), = meter.sample(shot(2, requests=[progress(7, output=101, first_at=1.0)]))["requests"]
    assert speed == 100                                             # 100 tokens after the first, in the second since then
    (_, speed), = meter.sample(shot(4, requests=[progress(8, output=50, first_at=3.8)]))["requests"]
    assert speed is None                                            # another request took the slot: its own sample, too short yet
    (_, speed), = meter.sample(shot(6, requests=[progress(8, output=250, first_at=3.8)]))["requests"]
    assert speed == 100


# --- when something is said

class Records:
    def __init__(self):
        self.said = []

    def __getattr__(self, kind):
        return lambda *values, **more: self.said.append((kind, *values))


NONE = {"completed": 0, "failed": 0, "refused": 0, "cancelled": 0}


class Scene:
    """A reporter whose clock and snapshots are set by hand."""

    def __init__(self, records=None):
        self.now, self.snapshot = 0.0, shot(0)
        self.records = records or Records()
        self.reporter = Reporter(self.records, lambda: self.snapshot, lambda: {**NONE, "completed": 1}, clock=lambda: self.now)

    def at(self, now, **values):
        self.now, self.snapshot = now, shot(now, **values)
        self.reporter.refresh()
        self.reporter.rest()
        return [entry[0] for entry in self.records.said]

    def ends(self, now, **values):
        self.now = now
        self.reporter.record(record(**values))


def test_a_conversation_keeps_its_last_answer_in_view_and_one_summary_follows_thirty_quiet_seconds():
    scene = Scene()
    scene.ends(1, number=1)                     # began and ended between two refreshes
    assert scene.at(2) == ["done"]
    scene.ends(30, number=2)                    # 29 seconds later
    assert scene.at(32) == scene.at(58) == ["done", "done"]
    assert scene.at(60) == scene.at(62) == scene.at(4000) == ["done", "done", "idle"]
    scene.ends(4001, number=3)
    assert scene.at(4031)[-2:] == ["done", "idle"]


def test_nothing_is_said_before_the_first_request():
    scene = Scene()
    assert scene.at(2) == scene.at(400) == []


def test_new_work_puts_the_summary_off():
    scene = Scene()
    scene.ends(1)
    assert "idle" not in scene.at(31.5, requests=[progress(2)]) and "idle" not in scene.at(60) and "idle" in scene.at(62)


def test_a_long_prompt_shows_progress_when_it_moves_and_its_end():
    scene = Scene()
    ask = lambda position, **more: dict(prefill=position, prefill_seconds=position / 13000, requests=[progress(1, 260107, position, output=0, started_at=0.0, **more)])
    assert scene.at(2, **ask(24576)) == scene.at(4, **ask(24576)) == ["prompt", "prefill"]
    assert scene.at(6, **ask(49152)) == ["prompt", "prefill", "prefill"]
    assert scene.at(22, **ask(260107, prefilled_at=20.0)) == ["prompt", "prefill", "prefill", "prefilled"]
    assert scene.records.said[-1][2] == 260107 / 20


def test_the_end_of_a_visible_prompt_is_told_once_also_when_the_request_ends_with_it():
    scene = Scene()
    scene.at(2, prefill=50000, prefill_seconds=2, requests=[progress(1, 60000, 50000, output=0)])
    scene.ends(2.5, number=1, prompt=60000, prefill=4.0)
    assert [entry[0] for entry in scene.records.said] == ["prompt", "prefill", "prefilled", "done"]


def test_several_requests_share_one_record():
    scene = Scene()
    two = [progress(1, output=200, first_at=0.0), progress(2, output=100, first_at=0.0)]
    assert scene.at(2, requests=two, decode=298, decode_seconds=2) == ["together"]


# --- how it looks

class Terminal(StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


class Ascii(Terminal):
    encoding = "ANSI_X3.4-1968"


def console_on(stream, monkeypatch, no_color=True, columns=80):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1") if no_color else monkeypatch.delenv("NO_COLOR", raising=False)
    if stream is not StringIO:
        monkeypatch.setattr(Console, "progress_width", columns - 1)
    return Console(stream())


def written(records, stream, monkeypatch, *calls, **options):
    console = console_on(stream, monkeypatch, **options)
    made = records(console)
    for kind, *values in calls:
        getattr(made, kind)(*values)
    return re.sub(r"\d\d:\d\d:\d\d", "10:32:35", console.stream.getvalue())


def test_a_finished_request_in_a_terminal_and_in_a_file(monkeypatch):
    assert written(TerminalRecords, Terminal, monkeypatch, ("done", record(44))) == (
        "10:32:35  ✓ #0044  7,691 prompt → 256 generated · 1.16 s\n"
        "            Prefill 13,283 tok/s · Decode 441.6 tok/s · First token 580 ms\n")
    assert written(TerminalRecords, Ascii, monkeypatch, ("done", record(44))).startswith("10:32:35  DONE  #0044  7,691 prompt -> 256 generated | 1.16 s\n")
    assert written(PlainRecords, StringIO, monkeypatch, ("done", record(44))) == (
        "10:32:35 INFO request=0044 status=completed finish=stop prompt=7691 cached=0 output=256 queue_ms=0.3 ttft_ms=580.0 prefill_ms=579.0 "
        "prefill_tok_s=13283 decode_ms=577.0 decode_tok_s=441.6 total_ms=1160.0\n")


def test_what_explains_a_request_stands_beside_it(monkeypatch):
    say = lambda **values: written(TerminalRecords, Terminal, monkeypatch, ("done", record(5, **values)))
    assert "8,256 prompt → 257 generated · 8,192 cached · 1.16 s" in say(prompt=8256, cached=8192, output=257)
    assert "Prefill cached · Decode" in say(prompt=8192, cached=8192, prefill=0.0)
    assert "1.16 s · output limit" in say(finish="length") and "stop" not in say()
    assert "820 ms of first-token time spent in queue" in say(queue=.82, ttft=.982) and "queue" not in say(queue=.82, ttft=9.0)
    image = say(images=1, vision=.184)
    assert "1 image · 7,691 prompt" in image and image.endswith("            Vision processing 184 ms\n") and "2 images" in say(images=2)
    assert "Decode — · First token" in say(output=1, decode=None, decode_rate=None)


def test_a_disconnect_a_refusal_and_a_failure_look_different(monkeypatch):
    never = dict(prompt=0, output=0, ttft=None, prefill=None, decode=None, decode_rate=None)
    say = lambda status, others=False, **values: written(TerminalRecords, Terminal, monkeypatch, ("done", record(21, status, **values), others))
    assert say("cancelled", output=384, reason="Client disconnected") == "10:32:35  CANCEL  #0021  Client disconnected after 384 generated tokens\n"
    assert say("refused", True, **never, reason="prompt fills the context", requested=262145, limit=131072) == (
        "10:32:35  REJECTED  #0021  Requested 262,145 tokens. Current limit 131,072.\n"
        "                           Shorten the prompt or reduce the output limit.\n"
        "                           Other requests are unaffected.\n")
    assert "Other requests" not in say("refused", **never, reason="invalid request")
    assert "ERROR  #0021  This request ended: RuntimeError.\n                        The server continues." in say("failed", reason="RuntimeError")
    assert "cannot serve any more" in say("failed", reason="RuntimeError", serving=False)
    assert 'status=refused reason="prompt fills the context" requested=9 limit=8' in written(
        PlainRecords, StringIO, monkeypatch, ("done", record(4, "refused", **never, reason="prompt fills the context", requested=9, limit=8)))


def test_speeds_have_their_colors_and_only_where_wanted(monkeypatch):
    text = written(TerminalRecords, Terminal, monkeypatch, ("done", record()), no_color=False)
    assert "\x1b[96m13,283 tok/s" in text and "\x1b[92m441.6 tok/s" in text and "First token 580 ms" in text
    table = written(TerminalRecords, Terminal, monkeypatch, ("idle", {**NONE, "completed": 1}, {"prefill": 12000.0, "decode": 400.0}, {}), no_color=False)
    assert "\x1b[96m12,000 tok/s" in table and "\x1b[92m 400.0 tok/s" in table
    assert "\x1b" not in written(TerminalRecords, Terminal, monkeypatch, ("done", record()))
    assert "\x1b" not in written(PlainRecords, StringIO, monkeypatch, ("done", record()), no_color=False)


def test_bars_are_full_and_empty_only_when_that_is_true(monkeypatch):
    bar = console_on(Terminal, monkeypatch).bar
    assert bar(0) == "░" * 20 and bar(.001) == "█" + "░" * 19 and bar(.999) == "█" * 19 + "░" and bar(1) == "█" * 20
    assert bar(.5, 16) == "█" * 8 + "░" * 8 and bar(15 / 16, 16).count("█") == 15


def test_progress_of_a_prompt_has_a_bar_and_decoding_has_none(monkeypatch):
    meter, half = Meter(shot(0), 2), progress(3, 65536, 26600, output=0)
    sample = meter.sample(shot(2, prefill=26600, prefill_seconds=2, requests=[half]))
    text = written(TerminalRecords, Terminal, monkeypatch, ("prompt", half), ("prefill", half, sample), ("decode", progress(3, output=885), 442.0, sample))
    assert text.splitlines() == ["10:32:35  PREFILL  #0003  Processing 65,536 tokens",
                                 "10:32:35  PREFILL  #0003  ████████░░░░░░░░░░░░   40.6%  13,300 tok/s  ETA 2.9s",
                                 "10:32:35  DECODE   #0003     885 tokens  442.0 tok/s"]
    ascii_text = written(TerminalRecords, Ascii, monkeypatch, ("prefill", half, sample))
    assert "########------------" in ascii_text and ascii_text.isascii()
    assert "█" not in written(TerminalRecords, Terminal, monkeypatch, ("prefill", half, sample), columns=60)
    assert "█" not in written(PlainRecords, StringIO, monkeypatch, ("prefill", half, sample))


def test_concurrent_requests_show_the_slots_and_the_speed_of_the_server(monkeypatch):
    meter = Meter(shot(0), 2)
    busy = [progress(n, output=300, first_at=0.0) for n in range(1, 5)]
    now = shot(2, requests=busy, waiting=2, decode=1196, decode_seconds=2, proposed=400, accepted=300, rounds=290, verified=1196)
    call = ("together", now, meter.sample(now), meter.averages(now), meter.peaks, {**NONE, "completed": 18})
    assert written(TerminalRecords, Terminal, monkeypatch, call) == (
        "10:32:35  LIVE  ████  4/4 slots · 2 waiting\n                Decode 598.0 tok/s total (2s) · Active peak 598.0 tok/s\n")
    assert written(PlainRecords, StringIO, monkeypatch, call).splitlines() == [
        "10:32:35 INFO serving window_s=2 running=4 waiting=2 slots=4/4 completed=18",
        "10:32:35 INFO rates decode_tok_s=598.0 decode_active_avg_tok_s=598.0 decode_active_peak_tok_s=598.0",
        "10:32:35 INFO usage draft_tok_per_round=4.12 accepted_pct=75.0"]


@pytest.mark.parametrize("columns", (44, 60, 80))
def test_records_fit_their_terminal(monkeypatch, columns):
    text = written(TerminalRecords, Terminal, monkeypatch, ("done", record(12, output=1200, decode_rate=1031.4)), columns=columns)
    assert columns < 60 or max(map(len, text.splitlines())) < columns
    assert "First token 580 ms" in text and "Decode 1,031.4 tok/s" in text


def test_the_table_of_averages_is_aligned_and_leaves_out_what_nobody_measured():
    same, both = lambda text, style: text, {"prefill": 12635.0, "decode": 441.6}
    assert speeds_table(same, both, {"prefill": 13617.0, "decode": 468.3}, ("", "Average", "Peak"), 9) == [
        "              Average           Peak", "Prefill  12,635 tok/s   13,617 tok/s", "Decode    441.6 tok/s    468.3 tok/s"]
    assert speeds_table(same, both, {"prefill": 13617.0}, ("", "Average", "Peak"), 9)[2] == "Decode    441.6 tok/s"
    assert speeds_table(same, both, {}, ("", "Average", "Peak"), 9)[0] == "              Average"
    assert "Peak (≥0.5 s active)" in speeds_table(same, both, {"decode": 430.0}, ("", "Average", "Peak"), 9)[0]
    assert speeds_table(same, {"prefill": None, "decode": None}, {}, ("", "Average", "Peak"), 9) == []


def session(**more):
    return {"counts": {"completed": 128, "failed": 0, "refused": 0, "cancelled": 2}, "uptime": 1422.4, "prompt": 1284608, "cached": 184320, "output": 65536, "complete": True,
            "speculation": "DFlash2 · DBlaze-V4 SQ4 · Tree", "peaks": [("GPU 0", int(26.4 * 2**30))], **more}


def test_the_last_words_of_a_server(monkeypatch):
    speeds = {"prefill": 12841.0, "decode": 441.6}, {"prefill": 13617.0, "decode": 487.8}
    text = written(TerminalRecords, Terminal, monkeypatch, ("session", session(), *speeds, (.723, 4.15)))
    for line in ("  Uptime          23m 42s", "  Requests        128 completed · 0 failed · 0 rejected · 2 cancelled", "  Prompt tokens   1,284,608", "  Cached tokens     184,320",
                 "  Output tokens      65,536", "  Peak GPU allocation  26.4 GiB", "  Prefill                12,841 tok/s   13,617 tok/s", "  DFlash2 · DBlaze-V4 SQ4 · Tree",
                 "  Draft acceptance     ██████████████░░░░░░  72.3%", "  Tokens per round     4.15"):
        assert line in text.splitlines(), line
    quiet = written(TerminalRecords, Terminal, monkeypatch, ("session", session(complete=False), {"prefill": None, "decode": None}, {}, (None, None)))
    assert "Speculative" not in quiet and "Throughput" not in quiet and "(incomplete)" in quiet
    line = written(PlainRecords, StringIO, monkeypatch, ("session", session(), *speeds, (.723, 4.15))).splitlines()[0]
    assert line.startswith("10:32:35 INFO session complete=true uptime_s=1422.4 completed=128 failed=0 refused=0 cancelled=2 prompt_tokens=1284608")


def test_the_reporter_records_what_ends_while_it_stops_and_no_idle_summary(monkeypatch):
    output = StringIO()
    service = SimpleNamespace(scheduler=SimpleNamespace(serving_snapshot=lambda: shot(0)), on_request=None, request_counts=lambda: {**NONE, "completed": 1})
    with live_status(Console(output), service):
        service.on_request(record(1))
    assert output.getvalue().count("request=0001") == 1 and "idle" not in output.getvalue() and service.on_request is None


# --- log records

def test_a_record_belongs_to_its_step_at_the_start_and_has_a_clock_later(monkeypatch):
    console = console_on(Terminal, monkeypatch)
    console.starting, console.heading = True, "[2/4] Prepare and load weights"
    console.record("INFO", "DFlash2 at 262,144 tokens needs 32.6 GiB. Available 31.3 GiB.\nChecking smaller contexts.")
    console.record("INFO", "Another.")
    assert console.stream.getvalue().splitlines() == ["[2/4] Prepare and load weights", "      INFO  DFlash2 at 262,144 tokens needs 32.6 GiB. Available 31.3 GiB.",
                                                      "            Checking smaller contexts.", "      INFO  Another."]
    console.starting = False
    console.record("WARN", "word " * 40)
    assert max(map(len, console.stream.getvalue().splitlines())) < 80 and re.search(r"\n\d\d:\d\d:\d\d  WARN  word", console.stream.getvalue())
    redirected = console_on(StringIO, monkeypatch)
    redirected.record("WARN", "one\ntwo")
    assert redirected.stream.getvalue().endswith(" WARN one two\n")


# --- the summary of a launch

def rows(*more, device="NVIDIA RTX A6000"):
    return [{"role": "target prefill", "device": device, "device_uuid": "A", "backend": "cuda", "layers": [0, 40], "kernels": {"experts": []}},
            {"role": "drafter", "device_uuid": "A", "method": "dflash2", "family": "dblaze-v4", "file_quant": "SQ4", "windows": "draft trees"},
            {"role": "memory", "device_uuid": "A", "layers": [0, 40], "used_bytes": 24 << 30}, *more]


def deployment(depth=7, **more):
    return SimpleNamespace(**{**dict(execution=SimpleNamespace(speculation=lambda: SimpleNamespace(depth=depth), capabilities=lambda: {"kv_cache_dtype": "int8-protected"}),
                                     context_size=262144, scheduling={}, vision=None, text_only=""), **more})


CONFIG = {"precision": {"prefill": ("a8", "automatic"), "decode": ("a16", "automatic")}}
CARDS = {"A": {"index": 0, "selector": "cuda:0", "total": 48 << 30}, "B": {"index": 1, "selector": "hip:0", "total": 32 << 30}}


def found(report=None, config=CONFIG, launched=None, slots=1, memory=None):
    return facts("/m/Qwen4-35B-A3B-SQ3_K_XL.gguf", config, launched or deployment(), {"slots": slots}, report or rows(), memory or {}, CARDS)


def test_the_summary_says_what_was_resolved_on_one_screen(monkeypatch):
    lines = terminal(console_on(Terminal, monkeypatch), found())
    assert lines == ["", "── Qwen4-35B-A3B · SQ3_K_XL " + "─" * 43,
                     "Context       262,144 tokens/request    Concurrent requests  1", "Precision     INT8 prefill · BF16 decode",
                     "KV cache      INT8 (protected) · GPU memory", "Speculation   DFlash2 · DBlaze-V4 SQ4 · Tree", "",
                     "── NVIDIA RTX A6000 · CUDA " + "─" * 44, "GPU memory    ██████████░░░░░░░░░░  24 / 48 GiB allocated by Shifter",
                     "Experts       ████████████████████  100% on GPU"]
    text = "\n".join(plain(found()))
    assert text.isascii() and 'gpu index=0 device=cuda:0 name="NVIDIA RTX A6000" backend=cuda layers=0-39' in text and "allocated_gib=24.0 total_gib=48.0" in text


def test_disabled_features_appear_only_when_somebody_chose(monkeypatch):
    off = deployment(depth=0)
    assert found(launched=off)["speculation"] == "" and found(launched=off, config={**CONFIG, "speculation_asked": True})["speculation"] == "Off"
    assert found()["lookup"] == "" and found(launched=deployment(scheduling={"prompt_lookup": True}))["lookup"] == "On"
    assert found()["vision"] == "" and found(config={**CONFIG, "vision_asked": False})["vision"] == "Off"
    tower = {"role": "vision", "device_uuid": "A", "quantization": "SQ4", "loaded": False}
    assert found(rows(tower), launched=deployment(vision=object()))["vision"] == "SQ4 · On demand"
    assert found(rows({**tower, "loaded": True, "bytes": 1 << 30}), launched=deployment(vision=object()))["gpus"][0]["used"] == 25 << 30


def split(used):
    return [{"role": "placement", "stage": 1, "device": "NVIDIA RTX A6000", "device_uuid": "A", "backend": "cuda", "layers": [0, 24], "head_rows": [0, 124160], "drafter": True},
            {"role": "placement", "stage": 2, "device": "AMD Radeon AI PRO R9700", "device_uuid": "B", "backend": "hip", "layers": [24, 40], "head_rows": [124160, 248320]},
            {"role": "head division", "used": used, "whole": [] if used else ["verification"]}, {"role": "communication", "rows": "host memory"},
            *rows(), {"role": "memory", "device_uuid": "B", "layers": [24, 40], "used_bytes": 9 << 30}]


def test_the_summary_of_a_split_has_each_card_once_and_who_does_what(monkeypatch):
    text = "\n".join(terminal(console_on(Terminal, monkeypatch), found(split(["prompts"]))))
    assert "GPU 1  AMD Radeon AI PRO R9  HIP   ██████░░░░░░░░░░░░░░      9 / 32 GiB" in text and "Total" in text and "33 / 80 GiB" in text
    assert "2 GPUs · Transfers via system RAM" in text and re.search(r"Layers +0–23 +24–39\nLM head +50% +50%\nDrafter +SQ4 +—", text)
    assert max(map(len, text.splitlines())) < 80
    narrow = "\n".join(terminal(console_on(Terminal, monkeypatch, columns=44), found(split(["prompts"]))))
    assert "GPU 0  Layers 0–23    Head 50%  Drafter SQ4\nGPU 1  Layers 24–39   Head 50%" in narrow and "█" not in narrow


def test_a_head_that_no_step_divides_is_shown_where_it_is():
    assert [gpu["share"] for gpu in found(split([]))["gpus"]] == [0, 1.0] and [gpu["share"] for gpu in found(split(["prompts"]))["gpus"]] == [.5, .5]


def test_experts_outside_the_gpu_are_a_warning_only_if_nobody_asked(monkeypatch):
    kept = {"expert_total_bytes": 8 << 30, "expert_device_bytes": 6 << 30}
    level, text = offload_notice(found(memory=kept))
    assert level == "warning" and text == "25.0% of expert weights will reside in system RAM.\nDecoding may slow down."
    level, text = offload_notice(found(memory=kept, config={**CONFIG, "memory": {"ram_limit_gib": 32}}))
    assert level == "info" and "Using system RAM for 25.0%" in text and offload_notice(found()) is None
    assert "Experts       ███████████████░░░░░  75.0% GPU · 25.0% RAM" in terminal(console_on(Terminal, monkeypatch), found(memory=kept))
    stages = [{"expert_bytes": {"on_card": 6 << 30, "elsewhere": 0}}, {"expert_bytes": {"on_card": 1 << 30, "elsewhere": 7 << 30}}]
    assert facts("m.gguf", CONFIG, deployment(), {"slots": 1}, split([]), {}, CARDS, stages)["experts"]["resident"] == .5


def test_unusual_file_names_are_kept():
    assert model_name("/x/custom.gguf") == "custom" and model_name("Qwen3.8-27B-SHI4.gguf") == "Qwen3.8-27B · SHI4"


def test_how_to_connect(monkeypatch):
    console = console_on(Terminal, monkeypatch)
    assert connection(console, "127.0.0.1", 8000, ["qwen4"], False, 21.84) == [
        "", "✓ Ready in 21.8 s · Connect your OpenAI-compatible client", "  Base URL    http://127.0.0.1:8000/v1", "  Model ID    qwen4", "  API key     Not required",
        "  Press Ctrl+C to stop the server.", ""]
    text = "\n".join(connection(console, "0.0.0.0", 8000, ["a", "b"], True, 1))
    assert "Listening   0.0.0.0:8000" in text and "http://127.0.0.1:8000/v1" in text and "a, b" in text and "API key     Required" in text
    assert "http://[::1]:8000/v1" in "\n".join(connection(console, "::", 8000, ["a"], True, 1))
    assert connection(console_on(StringIO, monkeypatch), "127.0.0.1", 8000, ["q"], True, 1)[0] == "ready base_url=http://127.0.0.1:8000/v1 listen=127.0.0.1:8000 auth=required startup_s=1.0"
