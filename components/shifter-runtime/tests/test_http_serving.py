import http.client
import json
import re
import socket
import signal
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import pytest
import numpy as np

from shifter.configuration import ServerSettings
from shifter.recipes.contracts import StepResult
from shifter.recipes.prepared import SharedPreparedRecipe
from shifter.runtime import InferenceService, ModelDeployment
from shifter.server import running_server
from shifter.server import http as serving_http
from shifter.server.console import Console
from shifter.startup import Startup


class Execution:
    context_size = 128

    def __init__(self):
        self.closed = False
        self.resources = Resources(self)

    def capabilities(self, mode):
        return {"input_modalities":["text"], "streaming":True, "sampling":True}

    def tokenize(self, text):
        return [int(value) for value in text.split()] if text else []

    def detokenize(self, tokens):
        return "".join(f"{value}," for value in tokens)

    def format_chat(self, messages, options):
        return " ".join(item["content"] for item in messages)

    def execute_batch(self, batch, *, mode):
        rows = np.flatnonzero(batch.outputs).astype(np.int32)
        increment = 1 if mode == "fast" else 2
        scores = []
        for row in rows:
            logits = np.full(256, -np.inf, np.float32)
            logits[int(batch.tokens[row]) + increment] = 10
            scores.append(logits)
        for slot in set(batch.sequences.tolist()):
            self.resources.frontiers[slot] += int((batch.sequences == slot).sum())
        return StepResult(rows, np.asarray([np.argmax(row) for row in scores], np.int32),
                          0.01, np.asarray(scores) if scores else None)

    def memory_statistics(self):
        return {}

    def clear(self, slots):
        for slot in slots:
            self.resources.frontiers[slot] = 0

    def close(self):
        self.closed = True


class Resources:
    capacity = 2
    batch_size = 8
    context_size = 128

    def __init__(self, owner):
        self.owner = owner
        self.live = set()
        self.frontiers = [0, 0]

    def reserve(self, count):
        free = [slot for slot in range(self.capacity) if slot not in self.live]
        result = free[:count]
        self.live.update(result)
        self.owner.clear(result)
        return result

    def release(self, slots):
        self.owner.clear(slots)
        self.live.difference_update(slots)


@pytest.fixture
def endpoint():
    execution = Execution()
    prepared = SharedPreparedRecipe(execution, {"fast": 3, "strong": 6})
    service = InferenceService([
        ModelDeployment("demo-int3","demo-INT3","fast",prepared.bind("fast"),128,
                        {"temperature":0.7},frozenset({"temperature"}),"recipe","demo",
                        prepared.processor),
        ModelDeployment("demo-int6","demo-INT6","strong",prepared.bind("strong"),128,
                        {"temperature":0.7},frozenset({"temperature"}),"recipe","demo",
                        prepared.processor),
    ], owners=[prepared])
    settings = ServerSettings(port=0, api_key="secret")
    with running_server(service, settings) as http:
        yield f"http://127.0.0.1:{http.server_port}", service, execution
    service.close()


def request(url, path, body=None, *, auth=True):
    headers = {"Authorization":"Bearer secret"} if auth else {}
    data = None
    if body is not None:
        data = json.dumps(body).encode(); headers["Content-Type"] = "application/json"
    return urllib.request.urlopen(urllib.request.Request(url+path,data=data,headers=headers),timeout=5)


def test_ctrl_c_cancels_queued_requests_and_stops_after_current_batch(endpoint, monkeypatch, caplog):
    caplog.set_level("INFO", logger="shifter")
    url, service, execution = endpoint
    handlers = {}
    handlers_ready = threading.Event()
    entered = threading.Event()
    release_batch = threading.Event()
    cancelling = threading.Event()
    calls = []
    forward = execution.execute_batch
    cancel_pending = service.scheduler.cancel_pending

    def install_handler(signum, handler):
        previous = handlers.get(signum, signal.SIG_DFL)
        handlers[signum] = handler
        if signum == signal.SIGTERM:
            handlers_ready.set()
        return previous

    def blocked(batch, *, mode):
        calls.append(batch)
        entered.set()
        assert release_batch.wait(4)
        return forward(batch, mode=mode)

    def cancel_requests():
        cancel_pending()
        cancelling.set()

    def complete():
        body = dict(model="demo-int3", prompt=" ".join(["1"] * 40), max_tokens=3)
        with request(url, "/v1/completions", body) as response:
            return json.load(response)["choices"][0]["finish_reason"]

    def interrupt():
        assert handlers_ready.wait(3)
        try:
            assert entered.wait(2)
            deadline = time.monotonic() + 2
            while not service.scheduler.snapshot()["waiting"] and time.monotonic() < deadline:
                time.sleep(.01)
            assert service.scheduler.snapshot()["waiting"] == 1
            handlers[signal.SIGINT](signal.SIGINT, None)
            assert cancelling.wait(2)
            assert execution.resources.live == {0}
        finally:
            handlers[signal.SIGINT](signal.SIGINT, None)
            release_batch.set()

    monkeypatch.setattr(signal, "signal", install_handler)
    monkeypatch.setattr(execution, "execute_batch", blocked)
    monkeypatch.setattr(service.scheduler, "cancel_pending", cancel_requests)
    output = StringIO()
    startup = Startup(Console(output), 2)
    with startup.step("Prepare and load"):
        pass
    with ThreadPoolExecutor(max_workers=3) as threads:
        active = threads.submit(complete)
        assert entered.wait(2)
        queued = threads.submit(complete)
        stopper = threads.submit(interrupt)
        serving_http.serve(service, ServerSettings(port=0), startup=startup, console=startup.console)
        stopper.result()
        assert active.result() == queued.result() == "cancelled"
    assert len(calls) == 1
    assert execution.resources.live == set()
    assert service.server.cancelled_requests_total == 2
    lines = output.getvalue().splitlines()
    started = next(i for i, line in enumerate(lines) if line.startswith("[2/2] Start API server           done"))
    assert re.search(r" INFO ready base_url=http://127\.0\.0\.1:\d+/v1 .* auth=disabled startup_s=", lines[started + 1])
    assert "model_id id=" in lines[started + 2]
    assert sum("status=cancelled" in line for line in lines) == 2 and sum("INFO session complete=true" in line for line in lines) == 1
    assert not any("INFO idle " in line for line in lines) and "cancelled=2" in lines[-1] and "No requests remain. GPU resources released." in caplog.text


def test_discovery_completion_chat_and_statistics(endpoint):
    url, service, _ = endpoint
    with request(url,"/health") as response:
        assert json.load(response) == {"status":"ok"}
    with request(url,"/v1/models") as response:
        assert {row["id"] for row in json.load(response)["data"]} == {"demo-int3","demo-int6"}
    body = dict(model="demo-int3",prompt="1 2",max_tokens=3,temperature=.7,include_performance=True)
    with request(url,"/v1/completions",body) as response:
        result = json.load(response)
    assert result["choices"][0]["text"] == "3,4,5,"
    assert result["usage"] == {"prompt_tokens":2,"completion_tokens":3,"total_tokens":5,"prompt_tokens_details":{"cached_tokens":0}}
    assert result["pquant"]["performance"]["completion_tokens"] == 3
    chat = dict(model="demo-int6",messages=[{"role":"user","content":"1 2"}],max_tokens=2,temperature=.7)
    with request(url,"/v1/chat/completions",chat) as response:
        assert json.load(response)["choices"][0]["message"]["content"] == "4,6,"
    with request(url,"/v1/stats") as response:
        stats = json.load(response)
    assert stats["server"]["succeeded_requests_total"] == 2
    assert stats["server"]["prompt_tokens_total"] == 4
    assert stats["server"]["completion_tokens_total"] == 5


def test_sse_auth_locks_and_errors(endpoint):
    url, _, _ = endpoint
    with pytest.raises(urllib.error.HTTPError) as error:
        request(url,"/v1/models",auth=False)
    assert error.value.code == 401
    with pytest.raises(urllib.error.HTTPError) as error:
        request(url,"/v1/completions",dict(model="demo-int3",prompt="1",max_tokens=1,temperature=.8))
    assert error.value.code == 400
    assert json.load(error.value)["error"]["code"] == "locked_setting"
    body = dict(model="demo-int3",prompt="1",max_tokens=2,temperature=.7,stream=True,
                stream_options={"include_usage":True})
    with request(url,"/v1/completions",body) as response:
        rows = [line[6:].strip() for line in response if line.startswith(b"data: ")]
    assert rows[-1] == b"[DONE]"
    events = [json.loads(row) for row in rows[:-1]]
    assert "".join(event["choices"][0].get("text","") for event in events if event["choices"]) == "2,3,"
    assert events[-1]["usage"]["completion_tokens"] == 2


def test_serving_rejects_benchmark_endpoint(endpoint):
    url, _, _ = endpoint
    with pytest.raises(urllib.error.HTTPError) as error:
        request(url, "/v1/benchmarks", {"model": "demo-int3"})
    assert error.value.code == 404
    assert json.load(error.value)["error"]["code"] == "route_not_found"


def test_request_body_limit_is_checked_before_reading(endpoint, monkeypatch):
    url, _, _ = endpoint
    monkeypatch.setattr(serving_http, "_MAX_REQUEST_BYTES", 128)
    connection = http_client(url)
    try:
        connection.request("POST", "/v1/completions", headers={
            "Authorization": "Bearer secret", "Content-Type": "application/json",
            "Content-Length": "129", "Expect": "100-continue",
        })
        response = connection.getresponse()
        assert response.status == 413
        assert json.load(response)["error"]["code"] == "request_too_large"
    finally:
        connection.close()


def test_request_body_read_timeout(endpoint, monkeypatch):
    url, _, _ = endpoint
    monkeypatch.setattr(serving_http, "_SOCKET_TIMEOUT", 0.2)
    connection = http_client(url)
    try:
        connection.request("POST", "/v1/completions", headers={
            "Authorization": "Bearer secret", "Content-Type": "application/json",
            "Content-Length": "2",
        })
        response = connection.getresponse()
        assert response.status == 408
        assert json.load(response)["error"]["code"] == "request_timeout"
    finally:
        connection.close()


def http_client(url):
    return http.client.HTTPConnection(url.removeprefix("http://"), timeout=2)


def test_http_admission_limits_open_connections(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(serving_http, "_MAX_CONNECTIONS", 1)
    with running_server(SimpleNamespace(status="ok"), ServerSettings(port=0)) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        first, second = http_client(url), http_client(url)
        try:
            first.request("GET", "/health")
            assert json.load(first.getresponse()) == {"status": "ok"}
            with pytest.raises((http.client.RemoteDisconnected, ConnectionResetError)):
                second.request("GET", "/health")
                second.getresponse()
            first.request("GET", "/health")
            assert json.load(first.getresponse()) == {"status": "ok"}
        finally:
            first.close()
            second.close()


def test_stop_is_not_leaked_to_stream_and_draining_rejects_admission(endpoint):
    url, service, _ = endpoint
    body = dict(model="demo-int3",prompt="1",max_tokens=5,temperature=.7,
                stop="3,",stream=True)
    with request(url,"/v1/completions",body) as response:
        rows = [line[6:].strip() for line in response if line.startswith(b"data: ")]
    events = [json.loads(row) for row in rows[:-1]]
    assert "".join(event["choices"][0].get("text","") for event in events if event["choices"]) == "2,"
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    service.begin_draining()
    with pytest.raises(urllib.error.HTTPError) as error:
        request(url,"/v1/completions",dict(model="demo-int3",prompt="1",max_tokens=1,temperature=.7))
    assert error.value.code == 503
    assert json.load(error.value)["error"]["code"] == "server_draining"


def test_matching_variants_must_have_consistent_capabilities():
    execution = Execution()
    execution.capabilities = lambda mode: {"mtp":mode == "fast"}
    prepared = SharedPreparedRecipe(execution, {"fast": 3, "strong": 6})
    with pytest.raises(RuntimeError, match="inconsistent behavior"):
        InferenceService([
            ModelDeployment("a","a","fast",prepared.bind("fast"),10,
                            processor=prepared.processor),
            ModelDeployment("b","b","strong",prepared.bind("strong"),10,
                            processor=prepared.processor),
        ])


def test_stream_validation_errors_use_http_status_before_headers(endpoint):
    url, _, _ = endpoint
    path = "/v1/chat/completions"
    body = dict(model="demo-int3", messages=[{"role": "user", "content": "1"}], stream=True)
    for fields, code in [
        ({"max_tokens": 128}, "context_overflow"),
        ({"temperature": 0}, "locked_setting"),
        ({"n": 2}, "invalid_value"),
        ({"chat_template_kwargs": {"messages": []}}, "invalid_value"),
    ]:
        with pytest.raises(urllib.error.HTTPError) as response:
            request(url, path, body | fields)
        assert response.value.code == 400
        assert json.load(response.value)["error"]["code"] == code


def test_chat_accepts_text_parts_and_sse_matches_ordinary(endpoint, caplog):
    caplog.set_level("DEBUG", logger="shifter.runtime.service")
    url, _, _ = endpoint
    with request(url, "/health", auth=False) as response:
        assert json.load(response) == {"status": "ok"}
    path = "/v1/chat/completions"
    body = dict(model="demo-int3", n=1, shifter={}, max_tokens=3, include_performance=True,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": "1 "}, {"type": "text", "text": "2"},
                ]}])
    with request(url, path, body) as response:
        ordinary = json.load(response)
    with request(url, path, body | {"stream": True,
                                    "stream_options": {"include_usage": True}}) as response:
        rows = [line[6:].strip() for line in response if line.startswith(b"data: ")]
    assert rows[-1] == b"[DONE]"
    events = [json.loads(row) for row in rows[:-1]]
    assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert "".join(event["choices"][0]["delta"].get("content", "")
                   for event in events if event["choices"]) == ordinary["choices"][0]["message"]["content"]
    assert events[-2]["choices"][0]["finish_reason"] == ordinary["choices"][0]["finish_reason"]
    assert events[-1]["choices"] == []
    assert events[-1]["usage"] == ordinary["usage"]
    assert events[-1]["shifter"]["performance"]["completion_tokens"] == 3
    summaries = [record.getMessage() for record in caplog.records
                 if record.name == "shifter.runtime.service"]
    assert len(summaries) == 2
    for summary, identity in zip(summaries, (ordinary["id"], events[0]["id"])):
        assert summary.startswith(f"Request {identity} | ")
        assert "Prompt 2 tok | Cached 0 tok | Output 3 tok" in summary
        assert all(field in summary for field in ("Queue ", "TTFT ", "Prefill ", "Decode "))
        assert "secret" not in summary


def test_stopping_a_request_keeps_transport_open_for_the_response(endpoint):
    url, _, _ = endpoint
    body = dict(model="demo-int3", prompt="1", max_tokens=5, stop=["4,", "3,"])
    with request(url, "/v1/completions", body) as response:
        choice = json.load(response)["choices"][0]
    assert choice["text"] == "2,"
    assert choice["finish_reason"] == "stop"


def test_disconnect_during_prefill_retires_request_as_cancelled(endpoint, monkeypatch):
    url, service, execution = endpoint
    entered = threading.Event()
    finish = threading.Event()
    forward = execution.execute_batch

    def blocked(batch, *, mode):
        entered.set()
        assert finish.wait(3)
        return forward(batch, mode=mode)

    monkeypatch.setattr(execution, "execute_batch", blocked)
    port = int(url.rsplit(":", 1)[1])
    body = json.dumps(dict(model="demo-int3", prompt="1", max_tokens=3, stream=True)).encode()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
            client.sendall(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                b"Authorization: Bearer secret\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
            )
            assert entered.wait(2)
            with service.scheduler._condition:
                active, = service.scheduler._requests.values()
            assert client.recv(512).startswith(b"HTTP/1.1 200")
        assert active.cancellation.wait(2), "the disconnect was not observed during prefill"
        assert execution.resources.live == {0}
    finally:
        finish.set()

    deadline = time.monotonic() + 2
    while (not service.drained() or not service.scheduler.idle()) and time.monotonic() < deadline:
        time.sleep(.01)
    assert service.drained()
    assert service.scheduler.idle()
    assert execution.resources.live == set()
    assert service.server.cancelled_requests_total == 1
    assert service.server.failed_requests_total == 0
    assert active.output_tokens == []


def test_stream_holds_incomplete_utf8_until_the_byte_sequence_is_complete(endpoint, monkeypatch):
    url, _, execution = endpoint
    monkeypatch.setattr(execution, "detokenize",
                        lambda tokens: "" if not tokens else "�" if len(tokens) == 1 else "é")
    body = dict(model="demo-int3", prompt="1", max_tokens=2, stream=True)
    with request(url, "/v1/completions", body) as response:
        events = [json.loads(line[6:]) for line in response
                  if line.startswith(b"data: {")]
    assert "".join(event["choices"][0]["text"] for event in events) == "é"


def test_virtual_stream_and_template_defaults_reach_request_processing(endpoint):
    url, service, execution = endpoint
    binding = service.deployments["demo-int3"]
    binding.defaults.update(max_tokens=2, stream=True, chat_template_kwargs={"prefix": "3 "})
    execution.format_chat = lambda messages, options: options["prefix"] + messages[0]["content"]
    body = dict(model=binding.id, messages=[{"role": "user", "content": "1"}])
    with request(url, "/v1/chat/completions", body) as response:
        assert response.headers.get_content_type() == "text/event-stream"
        assert b"data: [DONE]" in response.read()
    with request(url, "/v1/chat/completions", body | {"stream": False}) as response:
        ordinary = json.load(response)
    assert ordinary["usage"] == {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4, "prompt_tokens_details": {"cached_tokens": 0}}
    assert ordinary["choices"][0]["message"]["content"] == "2,3,"


def test_backend_sampler_uses_the_shared_http_and_scheduler(endpoint, monkeypatch):
    from types import SimpleNamespace

    url, _, execution = endpoint
    policies = []

    def create_sampler(policy):
        policies.append(policy)
        return SimpleNamespace(can_reuse_argmax=False, sample=lambda scores, history: 42)

    monkeypatch.setattr(execution, "create_sampler", create_sampler, raising=False)
    body = dict(model="demo-int3", prompt="1", max_tokens=2)
    with request(url, "/v1/completions", body) as response:
        result = json.load(response)
    assert result["choices"][0]["text"] == "42,42,"
    assert len(policies) == 1 and policies[0].max_tokens == 2
