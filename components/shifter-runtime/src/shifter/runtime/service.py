from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import threading
import time
import uuid
from typing import Any, Iterable, Mapping

from jinja2 import TemplateError

from shifter.processing import resolve_generation
from shifter.processing.generation import ContextOverflow
from shifter.recipes.execution_report import vision_row
from shifter.runtime.allowance import Allowance
from shifter.runtime.cleanup import attempt, raise_first
from shifter.runtime.memory import MemoryLimitError
from shifter.runtime.memory_ledger import REQUEST_IMAGES
from shifter.runtime.requests import RequestCancelled
from shifter.runtime.scheduler import STALL_SECONDS, SchedulerStalled

logger = logging.getLogger(__name__)


def _now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _request_timings(request, received, ended, output_tokens):
    if request is None:
        return {"queue_seconds": ended - received, "prefill_seconds": None,
                "time_to_first_token_seconds": None, "decode_tokens_per_second": None}
    first, last = request.first_token_at, request.last_token_at
    span = last - first if first is not None and last is not None else 0
    started = request.started_at
    prefill_finished = request.prefill_finished_at
    dequeued = started if started is not None else request.completed_at or ended
    return dict(
        queue_seconds=dequeued - request.created_at,
        prefill_seconds=(prefill_finished - started
                         if prefill_finished is not None and started is not None else None),
        time_to_first_token_seconds=first - received if first is not None else None,
        decode_tokens_per_second=(output_tokens - 1) / span if output_tokens > 1 and span > 0 else None,
    )


def _refused(request, error):
    """The request never ran, for a reason of its own: its form, its size, or the memory it needs."""
    return (request is None or request.started_at is None) and isinstance(
        error, (ValueError, LookupError, OverflowError, PermissionError, NotImplementedError, MemoryError, MemoryLimitError))


def _request_record(status, finish, request, received, prompt=0, output=0, error=None):
    """What the console says of a request that has ended. Never its text: of an error, only a reason that the server words itself."""
    timings = _request_timings(request, received, time.monotonic(), output)
    first, last = (request.first_token_at, request.last_token_at) if request is not None else (None, None)
    if error is None:
        reason = None
    elif isinstance(error, (OverflowError, MemoryLimitError, NotImplementedError)):
        reason = str(error)[:160]
    else:
        reason = "invalid request" if status == "refused" and not isinstance(error, MemoryError) else type(error).__name__
    return {"status": status, "finish": finish if status == "completed" else None, "prompt": prompt, "output": output,
            "cached": request.cached_prompt_tokens if request is not None else 0, "queue": timings["queue_seconds"],
            "ttft": timings["time_to_first_token_seconds"], "prefill": timings["prefill_seconds"],
            "decode": last - first if output > 1 and last is not None and first is not None else None,
            "decode_rate": timings["decode_tokens_per_second"], "total": time.monotonic() - received,
            "rounds": request.speculative_rounds if request is not None else 0, "verified": request.speculative_emitted if request is not None else 0,
            "reason": reason, "requested": getattr(error, "requested", None), "limit": getattr(error, "limit", None)}


def _log_request(identity, finish, request, received, prompt, output):
    timings = _request_timings(request, received, time.monotonic(), output)
    cached = request.cached_prompt_tokens if request is not None else 0
    prefill = timings["prefill_seconds"]
    prefill_rate = (prompt - cached) / prefill if prefill else None
    first = timings["time_to_first_token_seconds"]
    decode_rate = timings["decode_tokens_per_second"]
    logger.debug(
        "Request %s | %s | Prompt %s tok | Cached %s tok | Output %s tok"
        " | Queue %.1f ms | TTFT %s | Prefill %s | Decode %s",
        identity, finish, f"{prompt:,}", f"{cached:,}", f"{output:,}",
        timings["queue_seconds"] * 1000,
        f"{first * 1000:.1f} ms" if first is not None else "n/a",
        f"{prefill_rate:,.0f} tok/s" if prefill_rate is not None else "n/a",
        f"{decode_rate:,.0f} tok/s" if decode_rate is not None else "n/a",
    )


@dataclass(frozen=True)
class ModelDeployment:
    id: str
    logical_model: str
    mode: str
    execution: Any
    context_size: int
    defaults: Mapping[str, Any] = field(default_factory=dict)
    locks: frozenset[str] = frozenset()
    recipe_id: str = ""
    physical_model: str = ""
    processor: Any = None
    scheduling: Mapping[str, Any] = field(default_factory=dict)
    recurrent_checkpoints: Mapping[str, Any] = field(default_factory=dict)
    vision: Any = None                  # VisionService of a model that reads images
    text_only: str = ""                 # else why it does not


@dataclass
class _Counters:
    active_requests: int = 0
    queued_requests: int = 0
    succeeded_requests_total: int = 0
    failed_requests_total: int = 0
    cancelled_requests_total: int = 0
    refused_requests_total: int = 0
    prompt_tokens_total: int = 0
    cached_prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    _speculative_enabled: bool = False
    _speculative_rounds: int = 0
    _speculative_proposed: int = 0
    _speculative_accepted: int = 0

    def data(self):
        result = vars(self).copy()
        enabled = result.pop("_speculative_enabled")
        rounds = result.pop("_speculative_rounds")
        proposed = result.pop("_speculative_proposed")
        accepted = result.pop("_speculative_accepted")
        result["speculative"] = (None if not enabled else {
            "proposed_tokens": proposed,
            "accepted_tokens": accepted,
            "verification_rounds": rounds,
            "acceptance_rate": accepted/proposed if proposed else None,
            "accepted_tokens_per_round": accepted/rounds if rounds else None,
        })
        return result

    def record_speculation(self, request):
        self._speculative_rounds += request.speculative_rounds
        self._speculative_proposed += request.speculative_proposed
        self._speculative_accepted += request.speculative_accepted


@dataclass
class Completion:
    id: str
    created: int
    model: str
    prompt_tokens: int
    tokens: list[int]
    text: str
    finish_reason: str
    performance: dict[str, Any]


class AcceptedRequest:
    """One request from its acceptance to its end: counted, cancellable, and the owner of what it holds outside the scheduler."""

    def __init__(self, service, row, counters, cancel):
        self._service, self.row, self.counters, self._cancel = service, row, counters, cancel
        self.active = self.ended = self.reported = False
        self.media_share = None
        self.number, self.received = 0, time.monotonic()        # its short name in the console
        self.images, self.vision_seconds = 0, 0.0

    def is_set(self):
        """As a cancellation event: the client left, or the server stops without finishing its requests."""
        return self._service._cancelling or self._cancel is not None and self._cancel.is_set()

    def check(self):
        if self.is_set():
            raise RequestCancelled("the request was cancelled")
        self._service.scheduler.require_open()      # a dead worker gives no memory back that this one could wait for

    def admit_images(self, size):
        self.media_share = self._service.image_memory.take(size, self.check)

    def saw(self, seconds):
        """An image of it was in the encoder for so long."""
        self.vision_seconds += seconds

    def end(self):
        share, self.media_share = self.media_share, None
        if share is not None:               # the scheduler never got it
            share.release()
        with self._service._lock:
            if not self.ended:
                self.ended = True
                for counter in self.counters:
                    if self.active:
                        counter.active_requests -= 1
                    else:
                        counter.queued_requests -= 1


class InferenceService:
    """Own loaded executions, virtual bindings, lifecycle and public counters."""

    def __init__(self, deployments: Iterable[ModelDeployment], *, resources=(), owners=(), placements=None, bindings=None):
        rows = tuple(deployments)
        if not rows:
            raise ValueError("at least one model deployment is required")
        self.deployments = {row.id: row for row in rows}
        if len(self.deployments) != len(rows):
            raise ValueError("duplicate virtual model name")
        if any(row.processor is None for row in rows):
            raise ValueError("every deployment requires a prepared model processor")
        self.resources = list(resources)
        self.owners = list(owners)
        # The engine's structured placement record per model: resource, binding, reason, bytes.
        self.placements = dict(placements or {})
        self.bindings = dict(bindings or {})
        self.run_id = "run-" + uuid.uuid4().hex
        self.started = time.monotonic()
        self._numbered = 0
        self.on_request = None      # called with the record of each request that has ended, on its own thread (server/live.py)
        self.loaded = ()            # what the console says of the loaded models once the server listens (server/summary.py)
        self.ready_at = self.started
        self.created = int(time.time())
        self._lock = threading.RLock()
        self._draining = False
        self._cancelling = False
        self._closed = False
        self.image_memory = Allowance("images of requests", REQUEST_IMAGES)
        self.server = _Counters()
        self.virtual = {row.id: _Counters() for row in rows}
        self.logical = {row.logical_model: _Counters() for row in rows}
        grouped = {}
        for row in rows:
            identity = getattr(row.execution, "preparation_identity", id(row.execution))
            grouped.setdefault(identity, []).append(row)
        for variants in grouped.values():
            if len(variants) < 2:
                continue
            capability = getattr(variants[0].execution, "capabilities", None)
            if callable(capability):
                baseline = self._capabilities(variants[0])
                for row in variants[1:]:
                    if self._capabilities(row) != baseline:
                        raise RuntimeError("matching progressive precision variants expose inconsistent behavior")
        for row in rows:
            if self._capabilities(row).get("speculative"):
                self.server._speculative_enabled = True
                self.virtual[row.id]._speculative_enabled = True
                self.logical[row.logical_model]._speculative_enabled = True
        from shifter.runtime.scheduler import ContinuousBatchScheduler
        from shifter.runtime.devices import cpus_beside
        cards = [record["device_uuid"] for record in self.placements.values() if isinstance(record, dict) and record.get("device_uuid")]
        self.scheduler = ContinuousBatchScheduler(rows, cpus=cpus_beside(cards))
        for vision in self._vision_services():
            vision.connect(self.owners, self.scheduler.between_steps)

    @staticmethod
    def _capabilities(row):
        capability = getattr(row.execution, "capabilities", None)
        if not callable(capability):
            return {}
        if hasattr(row.execution, "mode"):
            return capability()
        return capability(row.mode)

    def _vision_services(self):
        return tuple({id(row.vision): row.vision for row in self.deployments.values() if row.vision is not None}.values())

    @property
    def reads_images(self):
        return any(row.vision is not None for row in self.deployments.values())

    @property
    def status(self):
        """"ok" as long as some model can answer. The models report their own state (`models`)."""
        if self._closed or self.scheduler.health()["status"] != "ready" or self._stalled_encoder() or all(
                self._health(row)["status"] != "ready" for row in self.deployments.values()):
            return "unavailable"
        return "draining" if self._draining else "ok"

    def _stalled_encoder(self):
        """How long an image has been in an encoder, if that is far beyond any image."""
        for vision in self._vision_services():
            if (beat := vision.beat) is not None and (seconds := time.monotonic() - beat) > STALL_SECONDS:
                return seconds
        return None

    def check_progress(self):
        """For whoever waits for requests to end: raises SchedulerStalled if one never will."""
        self.scheduler.check_progress()
        if seconds := self._stalled_encoder():
            raise SchedulerStalled(f"an image has been in the vision encoder for {seconds:.0f} s and has not returned; its memory stays "
                                   "reserved, end the process")

    @staticmethod
    def _health(row):
        inspect = getattr(row.execution, "health", None)
        return inspect() if callable(inspect) else {"status": "ready"}

    def models(self):
        result = []
        for row in self.deployments.values():
            caps = self._capabilities(row)
            health = self._health(row)
            model_status = self.status if health.get("status") == "ready" else health["status"]
            observe = getattr(row.execution, "observed_bindings", None)
            observed = observe() if callable(observe) and model_status == "ok" else []
            result.append(dict(id=row.id, object="model", created=self.created, owned_by="pquant",
                pquant=dict(logical_model=row.logical_model, physical_model=row.physical_model,
                    recipe=dict(id=row.recipe_id), status=model_status, health=health,
                    context_size=row.context_size,
                    input_modalities=["text", "image"] if row.vision is not None else ["text"],
                    defaults=dict(row.defaults), locked_fields=sorted(row.locks), capabilities=caps,
                    **({"placement": self.placements[row.id]} if row.id in self.placements else {}),
                    **({"binding_observations": observed} if observed else {}),
                    **({"bindings": self.bindings[row.id]} if row.id in self.bindings else {}))))
        return result

    def _tokenize(self, row, prompt, *, chat=False, messages=None, options=None):
        return row.processor.encode(
            prompt,
            messages=messages if chat else None,
            options=options,
        )

    @staticmethod
    def _decode(row, tokens):
        return row.processor.decode(tokens)

    @staticmethod
    def _is_eos(row, token):
        return row.processor.is_eos(token)

    def request_setting(self, model, body, field, default):
        row = self.deployments[model]
        value = row.defaults.get(field, default)
        if field in body:
            if field in row.locks and body[field] != value:
                raise PermissionError(field)
            value = body[field]
        return value

    @contextmanager
    def accept(self, model, cancel=None):
        """A request from here on: a server that shuts down finishes it, or cancels it, and closes nothing before it has ended. Preparing,
        encoding images and waiting for the scheduler are all "queued"."""
        with self._lock:
            if self._draining:
                raise RuntimeError("server is draining")
            if self._closed:
                raise RuntimeError("server is closed")
            row = self.deployments[model]
            accepted = AcceptedRequest(self, row, (self.server, self.virtual[model], self.logical[row.logical_model]), cancel)
            for counter in accepted.counters:
                counter.queued_requests += 1
            self._numbered += 1
            accepted.number = self._numbered
        try:
            yield accepted
        except BaseException as error:      # before the scheduler had it; `complete` counts the others
            if not accepted.reported:
                status = "cancelled" if isinstance(error, RequestCancelled) else "refused" if _refused(None, error) else "failed"
                self._ended(accepted, status, _request_record(status, None, None, accepted.received, error=error))
            raise
        finally:
            accepted.end()

    def _ended(self, accepted, status, record=None):
        """Count a request that has ended, once, and tell the console."""
        total = {"completed": "succeeded"}.get(status, status) + "_requests_total"
        with self._lock:
            accepted.reported = True
            for counter in accepted.counters:
                setattr(counter, total, getattr(counter, total) + 1)
        if record is not None:
            self._tell(accepted, record)

    def _tell(self, accepted, record):
        if self.on_request is None:
            return
        if record["status"] == "cancelled":
            record["reason"] = "Server stopped" if self._cancelling else "Client disconnected"
        self.on_request({**record, "number": accepted.number, "images": accepted.images, "vision": accepted.vision_seconds or None,
                         "serving": self.scheduler.health()["status"] == "ready"})

    def request_counts(self):
        """The requests that have ended since the start, by how."""
        with self._lock:
            return {"completed": self.server.succeeded_requests_total, "failed": self.server.failed_requests_total,
                    "refused": self.server.refused_requests_total, "cancelled": self.server.cancelled_requests_total}

    def prepare_request(self, model, prompt, body, *, chat=False, messages=None, images=(), cancel=None, accepted=None):
        if accepted is None:
            if images:
                raise ValueError("a request with images is prepared inside `accept`, which owns their memory")
            with self.accept(model, cancel) as accepted:
                return self.prepare_request(model, prompt, body, chat=chat, messages=messages, accepted=accepted)
        from shifter.processing.templates import validate_template_options

        received, row = time.monotonic(), accepted.row
        options = self.request_setting(model, body, "chat_template_kwargs", {}) if chat else {}
        if images:
            if row.vision is None:
                raise NotImplementedError("this model serves text only" + (f": {row.text_only}" if row.text_only else ""))
            images = row.vision.read(images, row.context_size, accepted.admit_images, accepted.check)
        try:
            prompt_tokens = self._tokenize(row, prompt, chat=chat, messages=messages,
                                           options=validate_template_options(options))
        except TemplateError as error:
            raise ValueError(f"chat template rejected the request: {error}") from error
        if images:
            prompt = row.vision.expand(prompt_tokens, images)
            prompt_tokens = prompt.tokens
        if not prompt_tokens:
            raise ValueError("generation requires at least one input token")
        remaining = row.context_size - len(prompt_tokens)
        try:
            if remaining <= 0:
                raise ContextOverflow("prompt fills the context")
            policy = resolve_generation(body, row.defaults, set(row.locks), remaining)
        except ContextOverflow as error:
            error.requested, error.limit = len(prompt_tokens) + error.output, row.context_size
            raise
        if images:
            # Last, because it is the expensive part: the request is known to be valid.
            accepted.images = len(images)
            media = row.vision.encode(prompt, accepted, accepted.saw)
            if accepted.media_share is not None:
                accepted.media_share.shrink(2 * sum(span.rows.nbytes for span in media.spans))      # the patches end here
            return received, prompt_tokens, policy, media
        return received, prompt_tokens, policy

    def complete(self, model: str, prompt: str, body: Mapping[str, Any], *, chat=False,
                 messages=None, cancel=None, on_text=None, prepared=None, completion_id=None, accepted=None):
        if accepted is None:
            with self.accept(model, cancel) as accepted:
                return self.complete(model, prompt, body, chat=chat, messages=messages, cancel=cancel, on_text=on_text,
                                     prepared=prepared, completion_id=completion_id, accepted=accepted)
        if prepared is None:
            prepared = self.prepare_request(model, prompt, body, chat=chat, messages=messages, accepted=accepted)
        received, prompt_tokens, policy, *media = prepared
        identity = completion_id or "cmpl-" + uuid.uuid4().hex
        row, counters = accepted.row, accepted.counters
        finish = "failed"
        tokens = []
        stream = None
        speculation_recorded = False
        request = failure = None
        status = "failed"
        try:
            request = self.scheduler.submit(row, prompt_tokens, policy, cancel, *media, media_share=accepted.media_share, number=accepted.number)
            accepted.media_share = None         # the scheduler's now: steps may read the rows after the client has left
            def mark_started(_):
                if accepted.active:
                    return
                with self._lock:
                    accepted.active = True
                    for counter in counters:
                        counter.queued_requests -= 1
                        counter.active_requests += 1
                        counter.prompt_tokens_total += len(prompt_tokens)
                        counter.cached_prompt_tokens_total += request.cached_prompt_tokens
            stream = self.scheduler.generate(request, mark_started)
            finish = "length"
            delivered = ""
            hold = max((len(value)-1 for value in policy.stop), default=0)
            for token in stream:
                if request.cancelled:
                    finish = "cancelled"
                    break
                if isinstance(token, bool) or not isinstance(token, int):
                    raise RuntimeError("recipe emitted an invalid token")
                tokens.append(token)
                with self._lock:
                    for counter in counters:
                        counter.completion_tokens_total += 1
                # Without streaming or text stops, only token boundaries matter
                # until completion. Decode the final text once instead of repeatedly
                # decoding every growing prefix under the interpreter lock.
                if on_text is None and not policy.stop:
                    if token in policy.stop_token_ids or (not policy.ignore_eos
                            and self._is_eos(row, token)):
                        finish = "stop"
                        self.scheduler.cancel(request)
                        break
                    if len(tokens) >= policy.max_tokens:
                        break
                    continue
                current = self._decode(row, tokens)
                stop_at = min((current.find(value) for value in policy.stop
                               if current.find(value) >= 0), default=-1)
                if token in policy.stop_token_ids or (not policy.ignore_eos
                        and self._is_eos(row, token)):
                    finish = "stop"
                    current = self._decode(row, tokens[:-1])
                    stop_at = len(current)
                if stop_at >= 0:
                    current = current[:stop_at]
                    finish = "stop"
                # Some tokenizers replace an incomplete UTF-8 suffix until
                # later tokens supply the remaining bytes.
                stable = current if finish == "stop" else current.rstrip("\ufffd")
                safe = len(current) if finish == "stop" else max(len(delivered), len(stable)-hold)
                if on_text is not None and safe > len(delivered):
                    on_text(current[len(delivered):safe])
                delivered = current[:safe]
                if finish == "stop":
                    self.scheduler.cancel(request)
                    break
                if len(tokens) >= policy.max_tokens:
                    break
            text = self._decode(row, tokens)
            if finish == "stop" and tokens and (tokens[-1] in policy.stop_token_ids or
                    (not policy.ignore_eos and self._is_eos(row, tokens[-1]))):
                text = self._decode(row, tokens[:-1])
            stop_at = min((index for stop in policy.stop
                           if (index := text.find(stop)) >= 0), default=-1)
            if stop_at >= 0:
                text = text[:stop_at]
                finish = "stop"
            if on_text is not None and len(text) > len(delivered):
                on_text(text[len(delivered):])
            ended = time.monotonic()
            if finish != "stop" and request.cancelled:
                finish = "cancelled"
            status = "cancelled" if finish == "cancelled" else "completed"
            self._ended(accepted, status)
            speculative=None
            if request.speculative_method is not None:
                speculative={
                    "method":request.speculative_method,
                    "verification_rounds":request.speculative_rounds,
                    "proposed_tokens":request.speculative_proposed,
                    "accepted_tokens":request.speculative_accepted,
                    "emitted_tokens":request.speculative_emitted,
                }
                if request.lookup is not None:
                    speculative["prompt_lookup"]=request.lookup.record()
                proposed=speculative["proposed_tokens"]
                speculative["acceptance_rate"]=(speculative["accepted_tokens"]/proposed
                                                 if proposed else None)
                rounds=speculative["verification_rounds"]
                speculative["accepted_tokens_per_round"]=(
                    speculative["accepted_tokens"]/rounds if rounds else None)
                with self._lock:
                    for counter in counters:
                        counter.record_speculation(request)
                speculation_recorded = True
            performance = dict(prompt_tokens=len(prompt_tokens),
                cached_prompt_tokens=request.cached_prompt_tokens,
                completion_tokens=len(tokens),
                **_request_timings(request, received, ended, len(tokens)),
                total_seconds=ended-received,
                speculative=speculative)
            return Completion(identity, self.created, model, len(prompt_tokens),
                              tokens, text, finish, performance)
        except BaseException as error:
            cancelled = (request is not None and request.cancelled) or cancel is not None and cancel.is_set()
            finish = "cancelled" if cancelled else "failed"
            if not accepted.reported:
                status = finish if cancelled or not _refused(request, error) else "refused"
                failure = None if cancelled else error
                self._ended(accepted, status)
            raise
        finally:
            if stream is not None:
                stream.close()
            with self._lock:
                if (request is not None and request.speculative_method is not None
                        and not speculation_recorded):
                    for counter in counters:
                        counter.record_speculation(request)
            if self.on_request is not None:         # before it counts as ended: a server that stops waits for that
                self._tell(accepted, _request_record(status, finish, request, received, len(prompt_tokens), len(tokens), failure))
            accepted.end()
            if logger.isEnabledFor(logging.DEBUG):
                _log_request(identity, finish, request, received, len(prompt_tokens), len(tokens))

    def execution_report(self):
        """What effectively runs each role on each GPU (recipes/execution_report.py)."""
        rows = [row for owner in self.owners for row in getattr(owner, "execution_report", list)()]
        return rows + [vision_row(vision.statistics()) for vision in self._vision_services()]

    def statistics(self):
        execution = self.execution_report()         # may wait for the running step, so not under the lock that admits requests
        with self._lock:
            resources = list(self.resources)
            if execution:
                resources.append({"kind": "execution", "roles": execution})
            resources.append({"kind": "runtime", **self.scheduler.snapshot()})
            if self.reads_images:
                resources.append({"kind": "request_images", **self.image_memory.record()})
            # Every physical GPU: the kernels chosen for its weights, those launched so far, and each fallback with its reason.
            for owner in self.owners:
                if devices := getattr(owner, "kernel_report", list)():
                    resources.append({"kind": "kernels", "devices": devices})
            resources.extend(vision.statistics() for vision in self._vision_services())
            return dict(schema_version=1, server_run_id=self.run_id, snapshot_time=_now(),
                uptime_seconds=time.monotonic()-self.started, server=self.server.data(),
                virtual_models=[dict(id=k, logical_model=self.deployments[k].logical_model,
                                     counters=v.data()) for k, v in self.virtual.items()],
                logical_models=[dict(id=k, counters=v.data()) for k, v in self.logical.items()],
                resources=resources)

    def begin_draining(self, *, cancel_pending=False):
        with self._lock:
            self._draining = True
        if cancel_pending:
            self._cancelling = True             # those that are still being prepared
            self.scheduler.cancel_pending()

    def drained(self):
        with self._lock:
            return self.server.active_requests == 0 and self.server.queued_requests == 0

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._draining = True
        while not self.drained():
            self.check_progress()       # a step that never returns: nothing may be released, and nobody waits for it
            time.sleep(.01)
        self.scheduler.close()
        seen, errors = set(), []
        for vision in self._vision_services():
            attempt(errors, vision.close)
        for row in self.deployments.values():
            if id(row.execution) not in seen:
                seen.add(id(row.execution))
                attempt(errors, row.execution.close)
        for owner in {id(item): item for item in self.owners}.values():
            attempt(errors, owner.close)
        raise_first(errors)         # not closed yet: calling this again tries the rest
        with self._lock:
            self._closed = True
