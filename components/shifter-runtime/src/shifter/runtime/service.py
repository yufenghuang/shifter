from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import threading
import time
import uuid
from typing import Any, Iterable, Mapping

from jinja2 import TemplateError

from shifter.processing import resolve_generation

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


@dataclass
class _Counters:
    active_requests: int = 0
    queued_requests: int = 0
    succeeded_requests_total: int = 0
    failed_requests_total: int = 0
    cancelled_requests_total: int = 0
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
        self.created = int(time.time())
        self._lock = threading.RLock()
        self._draining = False
        self._closed = False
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
        self.scheduler = ContinuousBatchScheduler(rows)

    @staticmethod
    def _capabilities(row):
        capability = getattr(row.execution, "capabilities", None)
        if not callable(capability):
            return {}
        if hasattr(row.execution, "mode"):
            return capability()
        return capability(row.mode)

    @property
    def status(self):
        return "draining" if self._draining else "unavailable" if self._closed else "ok"

    def models(self):
        result = []
        for row in self.deployments.values():
            caps = self._capabilities(row)
            inspect_health = getattr(row.execution, "health", None)
            health = inspect_health() if callable(inspect_health) else {"status": "ready"}
            model_status = self.status if health.get("status") == "ready" else health["status"]
            observe = getattr(row.execution, "observed_bindings", None)
            observed = observe() if callable(observe) and model_status == "ok" else []
            result.append(dict(id=row.id, object="model", created=self.created, owned_by="pquant",
                pquant=dict(logical_model=row.logical_model, physical_model=row.physical_model,
                    recipe=dict(id=row.recipe_id), status=model_status, health=health,
                    context_size=row.context_size,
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

    def prepare_request(self, model, prompt, body, *, chat=False, messages=None):
        from shifter.processing.templates import validate_template_options

        received = time.monotonic()
        with self._lock:
            if self._draining:
                raise RuntimeError("server is draining")
            if self._closed:
                raise RuntimeError("server is closed")
            row = self.deployments[model]
        options = self.request_setting(model, body, "chat_template_kwargs", {}) if chat else {}
        try:
            prompt_tokens = self._tokenize(row, prompt, chat=chat, messages=messages,
                                           options=validate_template_options(options))
        except TemplateError as error:
            raise ValueError(f"chat template rejected the request: {error}") from error
        if not prompt_tokens:
            raise ValueError("generation requires at least one input token")
        remaining = row.context_size - len(prompt_tokens)
        if remaining <= 0:
            raise OverflowError("prompt fills the context")
        return received, prompt_tokens, resolve_generation(body, row.defaults, set(row.locks), remaining)

    def complete(self, model: str, prompt: str, body: Mapping[str, Any], *, chat=False,
                 messages=None, cancel=None, on_text=None, prepared=None, completion_id=None):
        if prepared is None:
            prepared = self.prepare_request(model, prompt, body, chat=chat, messages=messages)
        received, prompt_tokens, policy = prepared
        identity = completion_id or "cmpl-" + uuid.uuid4().hex
        with self._lock:
            if self._draining:
                raise RuntimeError("server is draining")
            if self._closed:
                raise RuntimeError("server is closed")
            row = self.deployments.get(model)
            if row is None:
                raise KeyError(model)
            counters = (self.server, self.virtual[model], self.logical[row.logical_model])
            for counter in counters:
                counter.queued_requests += 1
        finish = "failed"
        tokens = []
        admitted = False
        stream = None
        speculation_recorded = False
        request = None
        try:
            request = self.scheduler.submit(row, prompt_tokens, policy, cancel)
            def mark_started(_):
                nonlocal admitted
                if admitted:
                    return
                admitted = True
                with self._lock:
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
            terminal = "cancelled_requests_total" if finish == "cancelled" else "succeeded_requests_total"
            with self._lock:
                for counter in counters:
                    setattr(counter, terminal, getattr(counter, terminal) + 1)
            speculative=None
            if request.speculative_method is not None:
                speculative={
                    "method":request.speculative_method,
                    "verification_rounds":request.speculative_rounds,
                    "proposed_tokens":request.speculative_proposed,
                    "accepted_tokens":request.speculative_accepted,
                    "emitted_tokens":request.speculative_emitted,
                }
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
        except BaseException:
            cancelled = request.cancelled if request is not None else cancel is not None and cancel.is_set()
            finish = "cancelled" if cancelled else "failed"
            terminal = f"{finish}_requests_total"
            with self._lock:
                for counter in counters:
                    setattr(counter, terminal, getattr(counter, terminal) + 1)
            raise
        finally:
            if stream is not None:
                stream.close()
            with self._lock:
                if (request is not None and request.speculative_method is not None
                        and not speculation_recorded):
                    for counter in counters:
                        counter.record_speculation(request)
                if admitted:
                    for counter in counters:
                        counter.active_requests -= 1
                else:
                    for counter in counters:
                        counter.queued_requests -= 1
            if logger.isEnabledFor(logging.DEBUG):
                _log_request(identity, finish, request, received, len(prompt_tokens), len(tokens))

    def statistics(self):
        with self._lock:
            resources = list(self.resources)
            resources.append({"kind": "runtime", **self.scheduler.snapshot()})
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
            time.sleep(.01)
        self.scheduler.close()
        seen = set()
        for row in self.deployments.values():
            if id(row.execution) not in seen:
                seen.add(id(row.execution))
                row.execution.close()
        for owner in {id(item): item for item in self.owners}.values():
            owner.close()
        with self._lock:
            self._closed = True
