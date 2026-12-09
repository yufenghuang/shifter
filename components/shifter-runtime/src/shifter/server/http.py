from __future__ import annotations
import os

from contextlib import ExitStack, contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import threading
import time

from shifter.host.sockets import peer_disconnected

_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_SOCKET_TIMEOUT = 15
_MAX_CONNECTIONS = 64


class _BoundedHTTPServer(ThreadingHTTPServer):
    def __init__(self, address, request_handler):
        self._connection_slots = threading.BoundedSemaphore(_MAX_CONNECTIONS)
        super().__init__(address, request_handler)

    def process_request(self, request, client_address):
        if not self._connection_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            request.settimeout(_SOCKET_TIMEOUT)
            super().process_request(request, client_address)
        except BaseException:
            self._connection_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connection_slots.release()


class APIError(Exception):
    def __init__(self, status, message, code, param=None, kind="invalid_request_error"):
        super().__init__(message)
        self.status, self.code, self.param, self.kind = status, code, param, kind


def _error(status, message, code, param=None, kind=None):
    if kind is None:
        kind = {401:"authentication_error",404:"not_found_error",503:"service_unavailable_error",500:"server_error"}.get(status,"invalid_request_error")
    return APIError(status, message, code, param, kind)


def _execution_error(error):
    if isinstance(error, APIError):
        return error
    if isinstance(error, KeyError):
        return _error(404, "model not found", "model_not_found", "model")
    if isinstance(error, PermissionError):
        field = str(error).partition(" ")[0] or None
        return _error(400, f"{field} is fixed by the virtual model", "locked_setting", field)
    if isinstance(error, OverflowError):
        return _error(400, str(error), "context_overflow")
    if isinstance(error, (ValueError, TypeError, NotImplementedError)):
        return _error(400, str(error), "invalid_value")
    if isinstance(error, RuntimeError) and str(error) == "server is draining":
        return _error(503, str(error), "server_draining")
    if isinstance(error, RuntimeError) and str(error) == "server is closed":
        return _error(503, str(error), "model_unavailable")
    if os.environ.get("SHIFTER_DEBUG_ERRORS"):
        import traceback
        traceback.print_exception(error)
    return _error(500, "inference execution failed", "execution_error")


def _request_body_size(request):
    lengths = request.headers.get_all("Content-Length", ())
    if request.headers.get("Transfer-Encoding") is not None or len(lengths) != 1:
        raise _error(400, "a single Content-Length is required", "invalid_content_length")
    length = lengths[0].strip()
    if not (length.isascii() and length.isdecimal()):
        raise _error(400, "invalid Content-Length", "invalid_content_length")
    length = length.lstrip("0")
    if len(length) > len(str(_MAX_REQUEST_BYTES)) or (length and int(length) > _MAX_REQUEST_BYTES):
        raise _error(413, "request body exceeds the size limit", "request_too_large")
    if not length:
        raise _error(400, "empty request body", "invalid_json")
    return int(length)


def _read_json_body(request):
    size = _request_body_size(request)
    body = bytearray()
    deadline = time.monotonic() + _SOCKET_TIMEOUT
    try:
        while len(body) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            request.connection.settimeout(remaining)
            chunk = request.rfile.read1(min(64 * 1024, size - len(body)))
            if not chunk:
                raise _error(400, "incomplete request body", "invalid_json")
            body.extend(chunk)
    except TimeoutError:
        raise _error(408, "request body read timed out", "request_timeout") from None
    finally:
        request.connection.settimeout(_SOCKET_TIMEOUT)
    try:
        return json.loads(body)
    except (ValueError, RecursionError):
        raise _error(400, "invalid JSON body", "invalid_json") from None


def _text_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise _error(400, "messages must be a nonempty array", "invalid_value", "messages")
    normalized = []
    for index, message in enumerate(messages):
        field = f"messages.{index}"
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise _error(400, "text messages require role and content", "invalid_value", field)
        role, content = message["role"], message["content"]
        if role not in ("system", "user", "assistant"):
            raise _error(400, "unsupported message role", "unsupported_setting", f"{field}.role")
        if isinstance(content, list):
            if any(not isinstance(part, dict) or set(part) != {"type", "text"}
                   or part["type"] != "text" or not isinstance(part["text"], str) for part in content):
                raise _error(400, "only text content parts are supported", "unsupported_setting",
                             f"{field}.content")
            content = "".join(part["text"] for part in content)
        if not isinstance(content, str):
            raise _error(400, "message content must be text", "invalid_value", f"{field}.content")
        normalized.append(dict(role=role, content=content))
    return normalized


@contextmanager
def _client_cancellation(connection):
    """Observe disconnects even while a request is queued or prefilling."""
    cancelled = threading.Event()
    finished = threading.Event()

    def observe():
        while not finished.is_set():
            try:
                if peer_disconnected(connection, .05):
                    cancelled.set()
                    return
            except (OSError, ValueError):
                cancelled.set()
                return
            # Avoid spinning if a pipelined request is waiting.
            finished.wait(.01)

    observer = threading.Thread(target=observe, name="shifter-client-watch", daemon=True)
    observer.start()
    try:
        yield cancelled
    finally:
        finished.set()
        observer.join()


def handler(service, api_key=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "Shifter/0.1"

        def log_message(self, format, *args):
            return

        def _send(self, status, data, headers=None):
            payload = json.dumps(data, separators=(",",":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            if self.close_connection:
                self.send_header("Connection", "close")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)

        def _fail(self, error):
            self._send(error.status, {"error":dict(message=str(error), type=error.kind,
                param=error.param, code=error.code)})

        def _auth(self):
            if api_key is None:
                return
            value = self.headers.get("Authorization", "")
            if not value.startswith("Bearer ") or not hmac.compare_digest(value[7:].encode(), api_key.encode()):
                raise _error(401, "missing or invalid API key", "invalid_api_key")

        def do_GET(self):
            try:
                if self.path == "/health":
                    status = service.status
                    self._send(200 if status == "ok" else 503, {"status":status})
                    return
                self._auth()
                if self.path == "/v1/models":
                    self._send(200, {"object":"list", "data":service.models()})
                elif self.path == "/v1/stats":
                    self._send(200, service.statistics())
                else:
                    raise _error(404, "route not found", "route_not_found")
            except APIError as error:
                self._fail(error)
            except Exception:
                self._fail(_error(500, "request execution failed", "execution_error"))

        def handle_expect_100(self):
            if self.command == "POST":
                try:
                    self._auth()
                    _request_body_size(self)
                except APIError as error:
                    self.close_connection = True
                    self._fail(error)
                    return False
            return super().handle_expect_100()

        def do_POST(self):
            try:
                self._auth()
                if self.path not in ("/v1/completions", "/v1/chat/completions"):
                    raise _error(404, "route not found", "route_not_found")
                if self.headers.get_content_type() != "application/json":
                    raise _error(415, "inference requires application/json", "unsupported_media_type")
                body = _read_json_body(self)
                if not isinstance(body, dict):
                    raise _error(400, "request must be an object", "invalid_value")
                chat = self.path.endswith("/chat/completions")
                allowed = {"model","n","shifter","max_tokens","temperature","top_k","top_p","min_p","seed","repeat_penalty","frequency_penalty","presence_penalty","repeat_last_n","stop","stop_token_ids","ignore_eos","stream","stream_options","include_performance"}
                allowed |= {"messages", "chat_template_kwargs", "max_completion_tokens"} if chat else {"prompt"}
                extra = set(body)-allowed
                if extra:
                    raise _error(400, "unknown request field", "unknown_field", sorted(extra)[0])
                if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
                    raise _error(400, "n must equal 1", "invalid_value", "n")
                if "shifter" in body and body["shifter"] != {}:
                    raise _error(400, "no request extensions are supported", "unsupported_setting", "shifter")
                model = body.get("model")
                if not isinstance(model, str):
                    raise _error(400, "model is required", "invalid_value", "model")
                if model not in service.deployments:
                    raise _error(404, "model not found", "model_not_found", "model")
                if chat:
                    messages = _text_messages(body.get("messages"))
                    prompt, raw = "", messages
                else:
                    prompt = body.get("prompt")
                    if not isinstance(prompt, str):
                        raise _error(400, "prompt must be a string", "invalid_value", "prompt")
                    raw = None
                stream = service.request_setting(model, body, "stream", False)
                if not isinstance(stream, bool):
                    raise _error(400, "stream must be boolean", "invalid_value", "stream")
                options = body.get("stream_options")
                if options is not None and (not stream or not isinstance(options, dict)
                        or set(options)-{"include_usage"}
                        or not isinstance(options.get("include_usage", False), bool)):
                    raise _error(400, "invalid stream_options", "invalid_value", "stream_options")
                if not isinstance(body.get("include_performance", False), bool):
                    raise _error(400, "include_performance must be boolean", "invalid_value", "include_performance")
                with _client_cancellation(self.connection) as cancel:
                    prepared = service.prepare_request(model, prompt, body, chat=chat, messages=raw)
                    if cancel.is_set():
                        return
                    if stream:
                        self._stream(model, prompt, body, chat, raw, prepared, cancel)
                    else:
                        self._ordinary(model, prompt, body, chat, raw, prepared, cancel)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True
            except Exception as error:
                self.close_connection = True
                try:
                    self._fail(_execution_error(error))
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass

        def _ordinary(self, model, prompt, body, chat, messages, prepared, cancel):
            result = service.complete(model, prompt, body, chat=chat, messages=messages,
                                      prepared=prepared, cancel=cancel)
            if cancel.is_set():
                return
            usage = dict(prompt_tokens=result.prompt_tokens, completion_tokens=len(result.tokens),
                         total_tokens=result.prompt_tokens+len(result.tokens))
            choice = dict(index=0, finish_reason=result.finish_reason)
            if chat:
                choice["message"] = dict(role="assistant", content=result.text)
            else:
                choice["text"] = result.text
            response = dict(id=result.id, object="chat.completion" if chat else "text_completion",
                created=result.created, model=model, choices=[choice], usage=usage)
            if body.get("include_performance"):
                response["shifter"] = {"performance": result.performance}
                response["pquant"] = response["shifter"]
            self._send(200, response)

        def _stream(self, model, prompt, body, chat, messages, prepared, cancel):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            identity, created = "cmpl-"+str(time.time_ns()), int(time.time())
            def emit(data):
                if cancel.is_set():
                    raise ConnectionResetError("client disconnected")
                try:
                    self.wfile.write(b"data: "+json.dumps(data,separators=(",",":")).encode()+b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    cancel.set()
                    raise
            try:
                kind = "chat.completion.chunk" if chat else "text_completion"
                if chat:
                    emit(dict(id=identity, object=kind, created=created, model=model,
                              choices=[dict(index=0,delta={"role":"assistant"},finish_reason=None)]))
                def output(text):
                    choice = dict(index=0, finish_reason=None)
                    choice["delta" if chat else "text"] = {"content":text} if chat else text
                    emit(dict(id=identity, object=kind, created=created, model=model, choices=[choice]))
                result = service.complete(model, prompt, body, chat=chat, messages=messages,
                                          cancel=cancel, on_text=output, prepared=prepared, completion_id=identity)
                if cancel.is_set():
                    return
                choice = dict(index=0,finish_reason=result.finish_reason)
                choice["delta" if chat else "text"] = {} if chat else ""
                emit(dict(id=identity,object=kind,created=created,model=model,choices=[choice]))
                options = body.get("stream_options") or {}
                if options.get("include_usage") or body.get("include_performance"):
                    final = dict(id=identity,object=kind,created=created,model=model,choices=[])
                    if options.get("include_usage"):
                        final["usage"] = dict(prompt_tokens=result.prompt_tokens,completion_tokens=len(result.tokens),total_tokens=result.prompt_tokens+len(result.tokens))
                    if body.get("include_performance"):
                        final["shifter"] = {"performance": result.performance}
                        final["pquant"] = final["shifter"]
                    emit(final)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                cancel.set()
            except Exception as error:
                try:
                    mapped = _execution_error(error)
                    emit({"error": dict(message=str(mapped), type=mapped.kind,
                                        param=mapped.param, code=mapped.code)})
                except Exception:
                    pass
            finally:
                self.close_connection = True

        def do_PUT(self): self._method()
        def do_DELETE(self): self._method()
        def do_PATCH(self): self._method()
        def _method(self):
            self._send(405,{"error":dict(message="method not allowed",type="invalid_request_error",param=None,code="method_not_allowed")},{"Allow":"GET, POST"})
    return Handler


@contextmanager
def running_server(service, settings):
    api_key = settings.api_key.get_secret_value() if settings.api_key is not None else None
    http = _BoundedHTTPServer((settings.host, settings.port), handler(service, api_key))
    http.daemon_threads = True
    thread = threading.Thread(target=http.serve_forever, name="pq-http", daemon=True)
    thread.start()
    try:
        yield http
    finally:
        http.shutdown(); thread.join(); http.server_close()


def serve(service, settings, *, startup=None, console=None):
    import logging
    import signal
    import sys

    from .console import Console
    from .live import live_status

    console = console if console is not None else Console(sys.stderr)
    stopped = threading.Event()
    previous = {}
    interrupted = False

    def stop(signum, _frame):
        nonlocal interrupted
        if signum == signal.SIGINT:
            interrupted = True
        stopped.set()

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
        with ExitStack() as server:
            with startup.step("Start HTTP server") if startup is not None else nullcontext():
                http = server.enter_context(running_server(service, settings))
                ready = dict(status="ready", host=settings.host, port=http.server_port,
                             models=[m["id"] for m in service.models()])
                if startup is not None:
                    auth = "required" if settings.api_key is not None else "disabled"
                    console.line(f"HTTP auth {auth} | Log level {settings.log_level}")
                    timing = f"Total startup {startup.elapsed:.1f} s"
                    if (preparation := startup.step_seconds.get("Prepare and load")) is not None:
                        timing += f" | Prepare and load {preparation:.1f} s"
                    console.line(timing)
                    startup.complete(f"Ready on {settings.host}:{http.server_port}")
            reporting = logging.getLogger("shifter").isEnabledFor(logging.INFO)
            monitor = live_status(console, service.scheduler.serving_snapshot) if reporting else nullcontext()
            with monitor:
                print(json.dumps(ready), flush=True)
                stopped.wait()
                service.begin_draining()
                while not interrupted and not service.drained():
                    time.sleep(.01)
                if interrupted:
                    service.begin_draining(cancel_pending=True)
                    console.line("Stopping server and cancelling active and queued requests.")
    finally:
        try:
            service.close()
        finally:
            for sig, callback in previous.items():
                signal.signal(sig, callback)
