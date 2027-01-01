#!/usr/bin/env python3
"""One prepared model behind the real service: admission, cancellation, sampling switches and failure isolation.

Every greedy request must repeat the tokens of the first, undisturbed one. Requests admitted together may differ from
themselves alone, but only after the shape of their passes has differed (pass_shapes.py). With --with, a second model runs in the
same service while the first one fails; it must keep its own tokens, and the failed model must refuse new work.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import logging
from pathlib import Path
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pass_shapes import Passes, explained  # noqa: E402
from shifter.configuration import load_profile  # noqa: E402
from shifter.processing import resolve_generation  # noqa: E402
from shifter.runtime.devices import discover  # noqa: E402
from shifter.server.launch import prepare_profiles  # noqa: E402

COUNTERS = ("expert_exchanges", "residency_swaps", "kv_cache_hits", "kv_cache_fills", "kv_uncached_reads",
            "uncovered_experts", "expert_file_bytes", "expert_stage_bytes")


def counters(node):
    """Sum the cache counters over all stages. One that no stage reports is absent, not zero."""
    total = {}
    pending = [node]
    while pending:
        item = pending.pop()
        for key, value in item.items():
            if key in COUNTERS and isinstance(value, (int, float)):
                total[key] = total.get(key, 0) + int(value)
            elif isinstance(value, dict):
                pending.append(value)
    return total


class Client:
    def __init__(self, service, model, ids, tokens):
        self.service, self.model, self.ids, self.tokens = service, model, [int(i) for i in ids], tokens

    def ask(self, *, cancel=None, on_text=None, **options):
        body = {"temperature": 0, "max_tokens": self.tokens, "ignore_eos": True, **options}
        row = self.service.deployments[self.model]
        policy = resolve_generation(body, row.defaults, set(row.locks), row.context_size - len(self.ids))
        return self.service.complete(self.model, "", body, cancel=cancel, on_text=on_text,
                                     prepared=(time.monotonic(), self.ids, policy))


def split_at(tokens, reference):
    """The first position where two answers differ, or None."""
    if tokens == reference:
        return None
    return next((i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b), min(len(tokens), len(reference)))


def used_mib():
    """Memory in use on each GPU by every process, from the driver."""
    return {d.key: (d.total_bytes - d.free_bytes) >> 20 for d in discover() if d.free_bytes is not None}


def rss_mib():
    """RAM of this process by kind: private memory, pages of mapped files (which the system can take back), and shared
    memory, where drivers keep pinned buffers."""
    fields = dict(line.split(":", 1) for line in open("/proc/self/status") if line.startswith("Rss"))
    return {name[3:].lower(): int(value.split()[0]) >> 10 for name, value in fields.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--with", dest="other", type=Path, help="a second profile, on other GPUs")
    parser.add_argument("--prompt", type=int, default=2072)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--fail-stage", type=int, default=-1, help="the stage of a layer split that fails")
    parser.add_argument("--debug-log", action="store_true", help="print the engine's debug messages")
    args = parser.parse_args()
    if args.debug_log:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("shifter").setLevel(logging.DEBUG)
    ids = np.fromfile(args.fixture, dtype="<i4", count=args.prompt)
    failed = 0

    def check(name, passed, **detail):
        nonlocal failed
        failed += not passed
        print(json.dumps({"check": name, "passed": bool(passed), **detail}), flush=True)

    paths = [args.profile] + ([args.other] if args.other else [])
    profiles = [load_profile(path).model_copy(update={"served_model_name": f"model{i}", "logical_model_prefix": f"m{i}"})
                for i, path in enumerate(paths)]
    idle, idle_rss = used_mib(), rss_mib()
    service = prepare_profiles(profiles)
    try:
        names = list(service.deployments)
        clients = [Client(service, name, ids, args.tokens) for name in names]
        victim = clients[0]
        execution = service.deployments[victim.model].execution
        owner = getattr(execution, "_owner").execution
        before = counters(execution.memory_statistics())
        references = [client.ask().tokens for client in clients]
        check("reference", all(len(r) == args.tokens for r in references), models=names, tokens=references[0][:32])

        reported = next(m for m in service.models() if m["id"] == victim.model)["pquant"]
        stages = reported.get("bindings", {}).get("stages")
        check("placement_reported", bool(reported.get("bindings") or reported.get("placement")) and
              (stages is None or bool(reported["bindings"].get("transport"))),
              stages=stages and len(stages), transport=reported.get("bindings", {}).get("transport"))

        # Different prompts of different lengths, so that a mixed-up row shows and every request's passes can be told apart.
        together = [victim] + [Client(service, victim.model, ids[13 * i:-13 * i], args.tokens) for i in (1, 2)]
        bridge = getattr(owner, "bridge", None)
        passes = Passes(bridge) if hasattr(bridge, "verify_slots") else None
        alone, by_itself = [], {}
        for client in together:
            alone.append(client.ask().tokens)
            by_itself.update(passes.take() if passes else {})
        with ThreadPoolExecutor(3) as pool:
            results = [f.result() for f in [pool.submit(client.ask) for client in together]]
        shapes = passes.take() if passes else {}
        if passes:
            passes.close()
        found = [explained(len(client.ids), r.tokens, own, shapes, by_itself)
                 for client, r, own in zip(together, results, alone)]
        check("admission", alone[0] == references[0] and all(fine for _, _, fine in found),
              differs_at=[token for token, _, _ in found], passes_differ_at=[shape for _, shape, _ in found],
              passes_seen=len(shapes), queue_ms=[round(1000 * r.performance["queue_seconds"]) for r in results])
        del bridge, passes

        sampled = []
        for _ in range(2):
            sampled.append(victim.ask(temperature=0.8, seed=7).tokens)
            repeat = victim.ask().tokens
            check("greedy_after_full_scores", repeat == references[0], differs_at=split_at(repeat, references[0]))
        check("seeded_sampling_repeats", sampled[0] == sampled[1])

        stop, pieces = threading.Event(), []

        def on_text(piece):
            pieces.append(piece)
            if len(pieces) == 4:
                stop.set()
        cancelled = victim.ask(cancel=stop, on_text=on_text, max_tokens=10 * args.tokens)
        check("cancel_in_decode", cancelled.finish_reason == "cancelled" and len(cancelled.tokens) < 10 * args.tokens,
              tokens=len(cancelled.tokens))
        check("after_cancel_in_decode", victim.ask().tokens == references[0])

        stop = threading.Event()
        entered, run = threading.Event(), owner.execute_batch

        def observed(*a, **k):
            entered.set()
            return run(*a, **k)
        owner.execute_batch = observed
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(victim.ask, cancel=stop)
            started = entered.wait(60)
            stop.set()
            try:
                outcome, tokens = pending.result(60).finish_reason, None
            except Exception as error:
                outcome, tokens = type(error).__name__, None
        del owner.execute_batch
        check("cancel_in_prefill", started and outcome == "cancelled", outcome=outcome)
        check("after_cancel_in_prefill", victim.ask().tokens == references[0])

        after = counters(execution.memory_statistics())
        grants = execution.memory_statistics().get("grants")
        check("caches", after.get("uncovered_experts", 0) == 0 and not (grants or {}).get("disagreements"),
              used={key: value - before.get(key, 0) for key, value in after.items()}, not_reported=[key for key in COUNTERS if key not in after])

        # One stage of a chain, or the whole model, fails in the middle of a decode. Where rounds of several sequences
        # can overlap, several requests are on their way.
        stages = getattr(owner, "stages", None)
        target = stages[-1] if stages else owner
        speculation = getattr(owner, "speculation", None) or getattr(owner, "mtp", None)
        names = ("propose_verify_batch", "greedy", "decode_row", "decode", "execute_token")
        if getattr(owner.bridge if stages else None, "runs_prefill", False):
            target = owner.bridge.stages[args.fail_stage].kernel         # the shared transport calls kernels, not the native stages
            if speculation:
                names = ("verify",)
            elif getattr(owner, "capacity", 1) > 1:
                names = ("run_packed",)
        elif speculation:
            target = speculation
        name = next(n for n in names if hasattr(target, n))
        original, calls = getattr(target, name), []

        def broken(*a, **k):
            calls.append(1)
            if len(calls) == (15 if overlaps else 5):
                raise RuntimeError("injected stage failure")
            return original(*a, **k)
        setattr(target, name, broken)
        program, queued = getattr(owner, "program", None), []
        overlaps = getattr(program, "overlapped", False)
        if overlaps:
            queue = program.verify_async
            program.verify_async = lambda *a: queued.append(1) or queue(*a)
        with ThreadPoolExecutor(5) as pool:
            bad, *others = [pool.submit(victim.ask, max_tokens=4 * args.tokens) for _ in range(4 if overlaps else 1)]
            good = pool.submit(clients[1].ask) if args.other else None
            error = bad.exception(120)
            check("failure_was_injected", len(calls) >= (15 if overlaps else 5), target=f"{type(target).__name__}.{name}", calls=len(calls))
            check("failure_reaches_the_request", "injected" in str(error), error=repr(error))
            if overlaps:
                check("failure_in_overlapped_rounds", queued and all("injected" in str(other.exception(120)) for other in others),
                      rounds=len(queued), errors=[repr(other.exception())[:60] for other in others])
            if good:
                check("other_model_during_failure", good.result(120).tokens == references[1])
        delattr(target, name)
        began = time.monotonic()
        try:
            victim.ask()
            refused = None
        except Exception as refusal:
            refused = repr(refusal)
        check("failed_model_refuses", refused is not None and time.monotonic() - began < 5, error=refused,
              health=execution.health())
        if args.other:
            check("other_model_after_failure", clients[1].ask().tokens == references[1])
        check("nothing_left_running", service.scheduler.idle())
    finally:
        began = time.monotonic()
        service.close()
    check("close_after_failure", time.monotonic() - began < 30)
    # `error` still refers to the failed step here, as a server's log or a client might.
    left = {key: used - idle.get(key, 0) for key, used in used_mib().items()}
    check("vram_returned_after_failure", all(size < 1024 for size in left.values()), left_mib=left, held=repr(error)[:40],
          left_ram_mib={kind: size - idle_rss[kind] for kind, size in rss_mib().items()})

    service = prepare_profiles(profiles[:1])
    try:
        check("prepared_again", Client(service, next(iter(service.deployments)), ids, args.tokens).ask().tokens
              == references[0])
    finally:
        service.close()
        print(json.dumps({"left_ram_mib_again": {kind: size - idle_rss[kind] for kind, size in rss_mib().items()}}), flush=True)
        ctypes.CDLL(None).malloc_trim(0)            # what stays now is in use or belongs to a driver, not free heap
        print(json.dumps({"left_ram_mib_trimmed": {kind: size - idle_rss[kind] for kind, size in rss_mib().items()}}), flush=True)
    print(json.dumps({"failed": failed}), flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
