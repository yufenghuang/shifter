"""What `shifter serve` says while it serves: progress every two seconds, one record for each request that ends, a summary after a quiet
half minute and another when the server stops.

A terminal gets short records for people; anything else gets one line of `name=value` for each. Both come from the same numbers
(`rates.py`). A thread of its own writes them, so that neither a step nor an answer waits for the console."""

from contextlib import contextmanager
import logging
from queue import Empty, SimpleQueue
from threading import Thread
from time import localtime, monotonic, strftime, time

from .rates import PHASES, QUALIFYING, Meter

logger = logging.getLogger(__name__)
IDLE_DELAY = 30.0
NOTED_QUEUE = .1        # seconds in the queue that a person is told of, if they are also a fifth of the time to the first token
_STOP = object()
_COUNTS = {"completed": "completed", "failed": "failed", "refused": "rejected", "cancelled": "cancelled"}


def rate(value, phase=None):
    """A speed in words. Prompts have no decimals, tokens one."""
    return "—" if value is None else f"{value:,.1f} tok/s" if phase != "prefill" or value < 100 else f"{value:,.0f} tok/s"


def seconds(value):
    return "—" if value is None else f"{value * 1000:,.0f} ms" if value < 1 else f"{value:,.2f} s" if value < 100 else f"{value:,.0f} s"


def _many(count, noun):
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def _counted(counts):
    """The first two always, the others only if there are any."""
    return " · ".join(f"{counts[name]:,} {word}" for name, word in _COUNTS.items() if counts[name] or name in ("completed", "failed"))


def _shares(sample):
    """Of the drafts of a sample: (tokens a round, accepted share), None where nothing was drafted."""
    return (sample["verified"] / sample["rounds"] if sample["rounds"] else None, sample["accepted"] / sample["proposed"] if sample["proposed"] else None)


def speeds_table(paint, averages, peaks, words, gap):
    """Rows of active averages and peaks, aligned at the right. ``words``: of the first, second and third column's heads."""
    phases = [phase for phase in PHASES if averages[phase] is not None]
    if not phases:
        return []
    lifted = any(phase in peaks and averages[phase] > peaks[phase] for phase in phases)
    columns = [(words[1], averages)] + ([(f"{words[2]} (≥{QUALIFYING} s active)" if lifted else words[2], peaks)] if any(phase in peaks for phase in phases) else [])
    cells = [[head, *(rate(values[phase], phase) if phase in values else "" for phase in phases)] for head, values in columns]
    widths = [max(12, *map(len, column)) for column in cells]
    lines = []
    for index, name in enumerate((words[0], *(phase.capitalize() for phase in phases))):
        row = f"{name:<{gap}}"
        for number, (column, width) in enumerate(zip(cells, widths)):
            row += " " * (3 * bool(number)) + (paint(f"{column[index]:>{width}}", phases[index - 1]) if index and column[index] else f"{column[index]:>{width}}")
        lines.append(row.rstrip())
    return lines


class TerminalRecords:
    """Records for people."""

    def __init__(self, console):
        self.console = console

    def _say(self, label, line, *more, style="cyan", at=None):
        paint = self.console.paint
        # What goes on is aligned below, not repeated: a clock on each line would look like two events.
        self.console.line("\n".join((f"{paint(strftime('%H:%M:%S', localtime(at)), 'dim')}  {paint(label, style)}  {line}".rstrip(), *more)))

    def _number(self, number):
        return self.console.paint(f"#{number:04d}", "cyan")

    def _speed(self, phase, value):
        return self.console.paint(rate(value, phase), phase if value is not None else None)

    def _fit(self, needed, wanted, room, gap=" · "):
        """``needed`` is a line without color codes and its colored form. As many of the wanted fields follow as there is room for."""
        plain, line = needed
        for field in wanted:
            if len(plain) + len(gap) + len(field) > room:
                break
            plain, line = plain + gap + field, line + gap + field
        return line

    def prompt(self, request):
        self._say("PREFILL", f"{self._number(request.number)}  Processing {request.prompt:,} tokens")

    def prefill(self, request, sample):
        done, speed = request.position / request.prompt, sample["prefill"]["active"]
        bar = self.console.bar(done) + "  " if self.console.width >= 72 else ""
        left = [f"ETA {(request.prompt - request.position) / speed:,.1f}s"] if speed and sample["prefill"]["seconds"] >= QUALIFYING else []
        plain = f"#{request.number:04d}  {bar}{done:>6.1%}  {rate(speed, 'prefill')}"
        self._say("PREFILL", self._fit((plain, f"{self._number(request.number)}  {self.console.paint(bar, 'cyan')}{done:>6.1%}  {self._speed('prefill', speed)}"),
                                       left, self.console.width - 19, "  "))

    def prefilled(self, request, speed, at):
        bar = self.console.bar(1) + "  " if self.console.width >= 72 else ""
        self._say("PREFILL", f"{self._number(request.number)}  {self.console.paint(bar, 'cyan')}100.0%  {self._speed('prefill', speed)} avg", at=at)

    def decode(self, request, speed, sample):
        self._say("DECODE ", f"{self._number(request.number)}  {request.output:>6,} tokens  {self._speed('decode', speed)}")

    def together(self, now, sample, averages, peaks, counts):
        cells = min(16, now.slots)
        fields = [f"{phase.capitalize()} {self._speed(phase, sample[phase]['rate'])}" for phase in PHASES if sample[phase]["work"]]
        plain = " · ".join(f"{phase.capitalize()} {rate(sample[phase]['rate'], phase)}" for phase in PHASES if sample[phase]["work"])
        tail = f" total ({sample['window']:.0f}s)"
        only = [phase for phase in PHASES if sample[phase]["work"]]
        best = [f"Active peak {rate(peaks[only[0]], only[0])}"] if len(only) == 1 and only[0] in peaks else []
        self._say("LIVE", f"{self.console.paint(self.console.bar(now.running / now.slots, cells), 'cyan')}  {now.running:>{len(str(now.slots))}}/{now.slots} slots · {now.waiting} waiting",
                  *([" " * 16 + self._fit((plain + tail, " · ".join(fields) + tail), best, self.console.width - 16)] if fields else []))

    def done(self, record, others=False):
        status, number = record["status"], self._number(record["number"])
        if status == "cancelled":
            after = f" after {_many(record['output'], 'generated token')}" if record["output"] else " before the first token"
            self._say("CANCEL", f"{number}  {record['reason'] or 'Client disconnected'}{after}", style="yellow")
            return
        if status != "completed":
            reason = record["reason"] or "the request failed"
            if record.get("limit"):
                lines = [f"Requested {record['requested']:,} tokens. Current limit {record['limit']:,}.", "Shorten the prompt or reduce the output limit."]
            elif status == "refused":
                lines = [f"{reason[:1].upper()}{reason[1:]}."]
            else:
                lines = [f"This request ended: {reason}."]
            if status == "failed":
                lines.append("The server continues." if record["serving"] else "The server cannot serve any more.")
            elif others:
                lines.append("Other requests are unaffected.")
            self.console.record(f"{'ERROR' if status == 'failed' else 'REJECTED'}  #{record['number']:04d}", "\n".join(lines), "red")
            return
        tokens = f"{record['prompt']:,} prompt → {record['output']:,} generated"
        if record.get("images"):
            tokens = f"{_many(record['images'], 'image')} · {tokens}"
        head = [tokens] + ([f"{record['cached']:,} cached"] if record["cached"] else []) + [seconds(record["total"])] + (["output limit"] if record["finish"] == "length" else [])
        work = record["prompt"] - record["cached"]
        prompt = "cached" if record["cached"] and not work else self._speed("prefill", work / record["prefill"] if record["prefill"] else None)
        speeds = [f"Prefill {prompt}", f"Decode {self._speed('decode', record['decode_rate'])}", f"First token {seconds(record['ttft'])}"]
        below = [" " * 12 + " · ".join(speeds)] if self.console.width >= 76 else [" " * 12 + " · ".join(speeds[:2]), " " * 12 + speeds[2]]
        if record.get("vision"):
            below.append(" " * 12 + f"Vision processing {seconds(record['vision'])}")
        if record["queue"] >= NOTED_QUEUE and record["ttft"] and record["queue"] >= .2 * record["ttft"]:
            below.append(" " * 12 + f"{seconds(record['queue'])} of first-token time spent in queue")
        clock, gap = self.console.paint(strftime("%H:%M:%S"), "dim"), " " if self.console.shapes else "  "
        self.console.line("\n".join((f"{clock}  {self.console.tick('DONE')}{gap}{number}  {' · '.join(head)}", *below)))

    def idle(self, counts, averages, peaks):
        table = speeds_table(self.console.paint, averages, peaks, ("", "Average", "Peak"), 9)
        self._say("IDLE", _counted(counts), *([""] + [" " * 10 + line for line in table] if table else []))

    def session(self, facts, averages, peaks, drafts):
        """The last words of a server. ``facts``: `session_facts`."""
        counts, paint = facts["counts"], self.console.paint
        minutes, rest = divmod(int(facts["uptime"]), 60)
        hours, minutes = divmod(minutes, 60)
        days, hours = divmod(hours, 24)
        spent = [f"{value}{unit}" for value, unit in ((days, "d"), (hours, "h"), (minutes, "m")) if value] + [f"{rest:02d}s" if minutes or hours or days else f"{rest}s"]
        rows = [("Uptime", " ".join(spent)), ("Requests", " · ".join(f"{counts[name]:,} {word}" for name, word in _COUNTS.items()))]
        tokens = [("Prompt tokens", facts["prompt"]), ("Cached tokens", facts["cached"]), ("Output tokens", facts["output"])]
        width = max(len(f"{value:,}") for _, value in tokens)
        rows += [(name, f"{value:>{width},}") for name, value in tokens]
        held = facts["peaks"]
        rows += [("Peak GPU allocation" if len(held) == 1 else f"Peak on {name}", f"{size / 2**30:.1f} GiB") for name, size in held]
        lines = ["", self.console.rule("Session summary" + ("" if facts["complete"] else " (incomplete)")), *(f"{name:<15} {value}" if len(name) < 15 else f"{name}  {value}" for name, value in rows)]
        if table := speeds_table(paint, averages, peaks, ("Throughput", "Active average", "Active peak"), 21):
            lines += ["", *table]
        accepted, each = drafts
        if each is not None:
            lines += ["", self.console.rule("Speculative decoding"), *([facts["speculation"]] if facts["speculation"] else []),
                      *([f"{'Draft acceptance':<20} {paint(self.console.bar(accepted), 'cyan')}  {accepted:.1%}"] if accepted is not None else []),
                      f"{'Tokens per round':<20} {each:.2f}"]
        self.console.line("\n".join(f"  {line}" if line else "" for line in lines))


class PlainRecords:
    """One line of `name=value` for each record. A value that nobody measured is left out."""

    def __init__(self, console):
        self.console = console

    def _say(self, label, *, at=None, **fields):
        words = []
        for name, value in fields.items():
            if isinstance(value, float):
                whole = name.startswith("prefill") and name.endswith("tok_s")
                value = round(value) if whole else round(value, 2 if name.endswith("per_round") else 1)
            if value is not None:
                words.append(f"{name}={value}")
        self.console.line(f"{strftime('%H:%M:%S', localtime(at))} INFO {label}{' '.join(words)}")

    def prompt(self, request):
        pass

    def prefill(self, request, sample):
        self._say("", request=f"{request.number:04d}", status="prefill", position=request.position, prompt=request.prompt, cached=request.cached,
                  prefill_tok_s=sample["prefill"]["active"])

    def prefilled(self, request, speed, at):
        self._say("", at=at, request=f"{request.number:04d}", status="prefilled", prompt=request.prompt, cached=request.cached, prefill_tok_s=speed)

    def decode(self, request, speed, sample):
        self._say("", request=f"{request.number:04d}", status="decode", output=request.output, limit=request.limit, decode_tok_s=speed, **self._drafts(sample))

    @staticmethod
    def _drafts(sample):
        each, accepted = _shares(sample)
        return {"draft_tok_per_round": each, "accepted_pct": None if accepted is None else 100 * accepted}

    @staticmethod
    def _speeds(averages, peaks):
        return {f"{phase}_active_{name}_tok_s": values.get(phase) for phase in PHASES for name, values in (("avg", averages), ("peak", peaks))}

    def together(self, now, sample, averages, peaks, counts):
        self._say("serving ", window_s=sample["window"], running=now.running, waiting=now.waiting, slots=f"{now.running}/{now.slots}", completed=counts["completed"])
        worked = [phase for phase in PHASES if sample[phase]["work"]]
        if worked:
            speeds = self._speeds(averages, peaks)
            self._say("rates ", **{name: value for phase in worked for name, value in (
                (f"{phase}_tok_s", sample[phase]["rate"]), *((name, value) for name, value in speeds.items() if name.startswith(phase)))})
        usage = {**self._drafts(sample), "cached_tokens": sample["reused"] or None}
        if any(value is not None for value in usage.values()):
            self._say("usage ", **usage)

    def done(self, record, others=False):
        ms = lambda value: None if value is None else 1000 * value
        work = record["prompt"] - record["cached"]
        reason = record["reason"] and '"' + record["reason"].replace('"', "'").replace("\n", " ") + '"'
        self._say("", request=f"{record['number']:04d}", status=record["status"], finish=record["finish"], reason=reason, requested=record.get("requested"),
                  limit=record.get("limit"), images=record.get("images") or None, prompt=record["prompt"], cached=record["cached"], output=record["output"],
                  queue_ms=ms(record["queue"]), vision_ms=ms(record.get("vision")), ttft_ms=ms(record["ttft"]), prefill_ms=ms(record["prefill"]),
                  prefill_tok_s=work / record["prefill"] if work and record["prefill"] else None, decode_ms=ms(record["decode"]), decode_tok_s=record["decode_rate"],
                  draft_tok_per_round=record["verified"] / record["rounds"] if record["rounds"] else None, total_ms=ms(record["total"]))

    def idle(self, counts, averages, peaks):
        self._say("idle ", **counts, **self._speeds(averages, peaks))

    def session(self, facts, averages, peaks, drafts):
        accepted, each = drafts
        self._say("session ", complete=str(facts["complete"]).lower(), uptime_s=float(facts["uptime"]), **facts["counts"], prompt_tokens=facts["prompt"],
                  cached_tokens=facts["cached"], output_tokens=facts["output"], **self._speeds(averages, peaks),
                  accepted_pct=None if accepted is None else 100 * accepted, draft_tok_per_round=each)
        for name, size in facts["peaks"]:
            self._say("session_gpu ", device=f'"{name}"', peak_allocated_gib=size / 2**30)


class Reporter:
    """Decides what is said when. `ended` may be called from any thread; everything else happens on the thread of `run`."""

    def __init__(self, records, snapshot, counts, *, interval=2.0, idle_delay=IDLE_DELAY, clock=monotonic):
        self.records, self.snapshot, self.counts = records, snapshot, counts
        self.interval, self.idle_delay, self.clock = interval, idle_delay, clock
        self.queue = SimpleQueue()
        self.meter = Meter(snapshot(), interval)
        self.quiet_since = None         # when the last request ended; None before the first one and once the summary is out
        self.shown = {}                 # number of the request whose prompt shows progress: its position then

    def ended(self, record):
        self.queue.put(record)

    def run(self):
        refresh = self.clock() + self.interval
        while True:
            wake = refresh if self.quiet_since is None else min(refresh, self.quiet_since + self.idle_delay)
            try:
                record = self.queue.get(timeout=max(0, wake - self.clock()))
            except Empty:
                record = None
            if record is _STOP:
                self.flush()
                return
            if record is not None:
                self.record(record)
                continue
            if self.clock() >= refresh:
                self.refresh()
                refresh = self.clock() + self.interval
            self.rest()

    def record(self, record):
        now = self.snapshot()
        if self.shown.pop(record["number"], None) is not None and record["prefill"]:       # its progress was visible, its end was not
            self.records.prefilled(_Prompt(record), (record["prompt"] - record["cached"]) / record["prefill"], None)
        self.records.done(record, others=bool(now.running or now.waiting))
        self.quiet_since = self.clock()

    def refresh(self):
        now = self.snapshot()
        sample = self.meter.sample(now)
        for request, _ in sample["requests"]:
            if request.number in self.shown and request.prefilled_at is not None:
                del self.shown[request.number]
                took = request.prefilled_at - request.started_at if request.started_at is not None else 0
                self.records.prefilled(request, (request.prompt - request.cached) / took if took else None, time() - (now.at - request.prefilled_at))
        if not (now.running or now.waiting):
            return
        self.quiet_since = self.clock() if self.quiet_since is not None else None
        if now.running == 1 and not now.waiting:
            (request, speed), = sample["requests"]
            if request.prefilled_at is None and request.position < request.prompt:
                if self.shown.get(request.number) != request.position:
                    if request.number not in self.shown:
                        self.records.prompt(request)
                    self.shown = {request.number: request.position}
                    if request.position:
                        self.records.prefill(request, sample)
            elif speed is not None:
                self.records.decode(request, speed, sample)
        elif any(sample[phase]["work"] for phase in PHASES):
            self.records.together(now, sample, self.meter.averages(now), self.meter.peaks, self.counts())
        if logger.isEnabledFor(logging.DEBUG):
            each, accepted = _shares(sample)
            logger.debug("slots | %s%s", " | ".join(f"#{request.number:04d} {request.position:,}/{request.prompt:,} prompt, {request.output:,} output, {rate(speed)}"
                                                    for request, speed in sample["requests"]),
                         f" | {each:.2f} tokens a round" + (f", {accepted:.1%} accepted" if accepted is not None else "") if each is not None else "")

    def rest(self):
        """The summary, once nothing has run for the delay."""
        if self.quiet_since is None or self.clock() - self.quiet_since < self.idle_delay:
            return
        now = self.snapshot()
        if now.running or now.waiting:
            self.quiet_since = self.clock()
            return
        self.quiet_since = None
        self.records.idle(self.counts(), self.meter.averages(now), self.meter.peaks)

    def flush(self):
        while not self.queue.empty():
            if (record := self.queue.get()) is not _STOP:
                self.record(record)
        self.quiet_since = None

    def session(self, facts):
        now = facts["snapshot"]
        self.records.session(facts, self.meter.averages(now), self.meter.peaks, self.meter.drafts(now))


class _Prompt:
    """What `prefilled` reads of a request, from its last record."""

    def __init__(self, record):
        self.number, self.prompt, self.cached = record["number"], record["prompt"], record["cached"]


def session_facts(service, gpus=(), speculation=None):
    """What the last summary tells, read before the engine is torn down. ``gpus``: (name, UUID) in the order of the start-up table."""
    held = {}
    rows = service.execution_report()
    for row in rows:
        if row["role"] == "memory" and row.get("peak_bytes"):
            held[row["device_uuid"]] = held.get(row["device_uuid"], 0) + row["peak_bytes"]
    for row in rows:            # a tower that stays was there at the peak too
        if row["role"] == "vision" and row["loaded"] and row.get("bytes") and row["residency"] == "resident" and row["device_uuid"] in held:
            held[row["device_uuid"]] += row["bytes"]
    total = service.server
    return {"snapshot": service.scheduler.serving_snapshot(), "counts": service.request_counts(), "uptime": monotonic() - service.ready_at, "prompt": total.prompt_tokens_total,
            "cached": total.cached_prompt_tokens_total, "output": total.completion_tokens_total, "complete": True, "speculation": speculation,
            "peaks": [(name, held[uuid]) for name, uuid in gpus if uuid in held]}


@contextmanager
def live_status(console, service, interval=2.0, idle_delay=IDLE_DELAY):
    """The `Reporter` at work. After the block no record is missing, and `session` may be called."""
    records = (TerminalRecords if console.interactive else PlainRecords)(console)
    reporter = Reporter(records, service.scheduler.serving_snapshot, service.request_counts, interval=interval, idle_delay=idle_delay)
    thread = Thread(target=reporter.run, name="shifter-live-status", daemon=True)
    thread.start()
    service.on_request = reporter.ended
    try:
        yield reporter
    finally:
        reporter.queue.put(_STOP)
        thread.join()
        service.on_request = None
