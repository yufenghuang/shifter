#!/usr/bin/env python3
"""Run the release validation set against one source tree and CUDA build.

Each case loads its profiles in a fresh process through the server's own
``prepare_profiles``, sends a greedy completion per model and records:

* ``run.json``: the artifact identities, CUDA build and request fixture per case;
* ``outputs.jsonl``: one row per case and model with the token hash;
* ``throughput.json``: end-to-end tokens per second (prefill included);
* ``bindings.json``: the ``pquant`` record each model reports on /v1/models
  (placement, and region/kernel bindings where the recipe reports them).

Results accumulate in the output directory, so groups can be run separately
and a case can be rerun on its own. ``--compare REFERENCE`` prints hash,
throughput and binding differences against an earlier result directory.

Example::

    python tools/release_check.py --source . --build /tmp/build \\
        --models ../models --qwen36 /data/Qwen3.6-35B-A3B-SQ4.gguf \\
        --output /tmp/check --group memory
"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

QWEN4 = "Qwen4-35B-A3B-{quant}.gguf"
QUANTS = ("SQ2_K_XL", "SQ3_K_XL", "SQ4_K_S")
MTP3 = {"method": "mtp", "max_tokens": 3, "adaptive_depth": False}
WORDS = ("The history of computing spans mechanical calculators, vacuum tubes, transistors and "
         "integrated circuits; each step reduced cost and raised speed. ")
SHORT_PROMPT = 640    # characters: about 115 tokens
LONG_PROMPT = 8993    # characters: about 1,650 tokens, past the 1,024-token KV window


def qwen4(models: Path, memory: dict, quant: str = "SQ4_K_S", **extra) -> dict:
    return {"model": str(models / QWEN4.format(quant=quant)), "memory": memory,
            "speculative": MTP3, **extra}


def cases(models: Path, qwen36: Path | None) -> dict[str, dict]:
    """Return every case by name. A case is profiles plus request settings."""
    ram = {"ram_limit_gib": 64}
    table = {
        "qwen4-resident": dict(group="memory", profiles=[qwen4(models, ram)]),
        "qwen4-ram12": dict(group="memory", profiles=[qwen4(models, {"vram_limit_gib": 12, **ram})]),
        "qwen4-ram12-long": dict(group="memory", prompt_chars=LONG_PROMPT,
                                 profiles=[qwen4(models, {"vram_limit_gib": 12, **ram})]),
        "qwen4-file8": dict(group="memory", profiles=[qwen4(models, {
            "vram_limit_gib": 8, "experts": "file-slots", "ssd_offload": True, **ram})]),
        "qwen4-file12": dict(group="memory", profiles=[qwen4(models, {
            "vram_limit_gib": 12, "experts": "file-slots", "ssd_offload": True, **ram})]),
        "qwen4-concurrency": dict(group="models", concurrency=(1, 8), profiles=[
            qwen4(models, ram, scheduling={"max_sequences": 8})]),
    }
    if qwen36 is not None:
        table["qwen36"] = dict(group="models", profiles=[{"model": str(qwen36), "memory": {}}])
        table["qwen4-plus-qwen36"] = dict(group="models", profiles=[
            qwen4(models, ram), {"model": str(qwen36), "memory": ram}])
    for quant in QUANTS:
        table[f"quant-{quant}"] = dict(group="quants", tokens=64,
                                       profiles=[qwen4(models, ram, quant)])
    return table


# --------------------------------------------------------------------------- worker


def _hash(tokens) -> str:
    return hashlib.sha1(str(list(tokens)).encode()).hexdigest()[:12]


def _record(pquant: dict) -> dict:
    """Keep the deterministic part of a model's /v1/models record."""
    return {key: value for key, value in pquant.items() if key not in ("health", "status")}


def teacher_forced_nll(execution, count: int) -> float:
    import numpy as np

    ids = execution.tokenize(WORDS * (count // 8 + 1))[:count + 1]
    slot = execution.reserve()
    try:
        total = 0.0
        width = min(execution.batch_size, execution.output_capacity)
        for first in range(0, count, width):
            size = min(width, count - first)
            logits = execution.program.execute(ids[first:first + size], first, list(range(size)), slot=slot)
            target = np.asarray(ids[first + 1:first + size + 1])
            selected = logits[np.arange(size), target]
            peak = logits.max(axis=1)
            logits -= peak[:, None]
            np.exp(logits, out=logits)
            total += np.sum(peak - selected + np.log(logits.sum(axis=1, dtype=np.float64)))
        return total / count
    finally:
        execution.release(slot)


def synchronized_submit(scheduler, concurrency: int):
    """Submit the distinct fixture prompts as one ordered arrival to the live scheduler."""
    original = scheduler.submit
    arrivals, submitted = {}, {}
    lock = threading.Lock()
    ready = threading.Event()

    def submit(deployment, tokens, policy, cancellation=None):
        order = tuple(tokens)
        with lock:
            arrivals[order] = (deployment, tokens, policy, cancellation)
            if len(arrivals) == concurrency:
                # Publish all requests before the scheduler can admit the first one.
                with scheduler._condition:
                    for key in sorted(arrivals):
                        submitted[key] = original(*arrivals[key])
                ready.set()
        if not ready.wait(15):
            raise TimeoutError("concurrent fixture did not submit all requests")
        return submitted[order]

    return submit


def run_worker(spec: dict) -> dict:
    import shifter

    if build := spec.get("build"):
        shifter.__path__.append(build)
    from shifter.configuration import Profile
    from shifter.server.launch import prepare_profiles
    try:
        from shifter.weights.identity import artifact_identity
    except ModuleNotFoundError as error:
        if error.name != "shifter.weights.identity":
            raise
        artifact_identity = None

    profiles = spec["profiles"]
    provenance = {
        "build": spec.get("build") or str(Path(shifter.__file__).resolve().parent),
        "capability_ceiling": spec.get("capability_ceiling"),
        "synchronize_arrivals": bool(spec.get("synchronize_arrivals")),
        "prompt_chars": spec.get("prompt_chars", SHORT_PROMPT),
        "prompt_sha256": hashlib.sha256((WORDS * 400)[:spec.get("prompt_chars", SHORT_PROMPT)].encode()).hexdigest(),
        "nll_tokens": spec.get("nll_tokens"),
        "artifact_identities": ([artifact_identity(Path(profile["model"])) for profile in profiles]
                               if artifact_identity else None),
    }
    if "dev_overrides" in Profile.model_fields:
        # The frozen P0 fixture uses the original public field names.
        for profile in profiles:
            memory = profile["memory"]
            if memory.pop("experts", None) == "file-slots":
                memory["backing"] = {"experts": "file"}
    if spec.get("capability_ceiling"):
        for profile in profiles:
            profile["dev_overrides"] = {"capability_ceiling": spec["capability_ceiling"]}
    started = time.perf_counter()
    service = prepare_profiles([Profile(**profile) for profile in profiles])
    loaded = time.perf_counter() - started
    cuda = sys.modules.get("shifter._cuda")
    if cuda is not None and hasattr(cuda, "__file__"):
        native = Path(cuda.__file__).resolve()
        with native.open("rb") as library:
            provenance["extension_sha256"] = hashlib.file_digest(library, "sha256").hexdigest()
    rows, records, nll = [], {}, {}
    try:
        # Score before submitting any requests. The native slot must not overlap
        # the scheduler's request retirement, which can continue after completion.
        if spec.get("nll_tokens"):
            for name, deployment in service.deployments.items():
                nll[name] = teacher_forced_nll(deployment.execution._execution, spec["nll_tokens"])
        prompt = (WORDS * 400)[: spec.get("prompt_chars", SHORT_PROMPT)]
        tokens = spec.get("tokens", 100)
        body = {"max_tokens": tokens, "temperature": 0, "ignore_eos": True}
        for model in service.models():
            name = model["id"]
            records[name] = _record(model["pquant"])
            if spec.get("capability_ceiling") and records[name].get("bindings", {}).get(
                    "dispatch", {}).get("ceiling") != spec["capability_ceiling"]:
                raise RuntimeError(f"{name}: requested capability ceiling was not applied")
            warmup_tokens = spec.get("warmup_tokens", 8)
            service.complete(name, prompt, {**body, "max_tokens": warmup_tokens})
            for concurrency in spec.get("concurrency", (1,)):
                prompts = [prompt] if concurrency == 1 else [f"Request {i}. {prompt}" for i in range(concurrency)]
                outputs = [None] * concurrency

                def send(index: int) -> None:
                    outputs[index] = service.complete(name, prompts[index], body)

                threads = [threading.Thread(target=send, args=(i,)) for i in range(concurrency)]
                original_submit = service.scheduler.submit
                if concurrency > 1 and spec.get("synchronize_arrivals"):
                    service.scheduler.submit = synchronized_submit(service.scheduler, concurrency)
                begin = time.perf_counter()
                try:
                    for thread in threads:
                        thread.start()
                    for thread in threads:
                        thread.join()
                finally:
                    service.scheduler.submit = original_submit
                seconds = time.perf_counter() - begin
                if any(output is None for output in outputs):
                    raise RuntimeError(f"{name}: a request failed at concurrency {concurrency}")
                generated = sum(len(output.tokens) for output in outputs)
                rows.append(dict(model=name, concurrency=concurrency,
                                 prompt_tokens=outputs[0].prompt_tokens,
                                 tokens=generated, warmup_tokens=warmup_tokens, seconds=round(seconds, 3),
                                 tok_s=round(generated / seconds, 1),
                                 hashes=[_hash(output.tokens) for output in outputs],
                                 token_ids=[list(output.tokens) for output in outputs]))
    finally:
        service.close()
    return dict(load_seconds=round(loaded, 1), rows=rows, records=records, nll=nll, provenance=provenance)


# --------------------------------------------------------------------------- driver


def _load(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _store(output: Path, name: str, result: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rows = [row for row in (json.loads(line) for line in (output / "outputs.jsonl").read_text().splitlines()
                            if line) if row["case"] != name] if (output / "outputs.jsonl").exists() else []
    throughput = _load(output / "throughput.json", {})
    bindings = _load(output / "bindings.json", {})
    throughput.pop(name, None)
    bindings[name] = result["records"]
    manifest = _load(output / "run.json", {})
    if "provenance" in result:
        manifest[name] = result["provenance"]
        (output / "run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    nll_path = output / "nll.json"
    nll = _load(nll_path, {})
    if result["nll"]:
        nll[name] = result["nll"]
    elif name in nll:
        del nll[name]
    if nll or nll_path.exists():
        nll_path.write_text(json.dumps(nll, indent=2, sort_keys=True) + "\n")
    for row in result["rows"]:
        key = f"{row['model']}@C{row['concurrency']}"
        rows.append(dict(case=name, key=key, prompt_tokens=row["prompt_tokens"], tokens=row["tokens"],
                         warmup_tokens=row["warmup_tokens"], hashes=row["hashes"], token_ids=row["token_ids"]))
        throughput.setdefault(name, {})[key] = row["tok_s"]
    rows.sort(key=lambda row: (row["case"], row["key"]))
    (output / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (output / "throughput.json").write_text(json.dumps(throughput, indent=2, sort_keys=True) + "\n")
    (output / "bindings.json").write_text(json.dumps(bindings, indent=2, sort_keys=True) + "\n")


def run_cases(args, selected: dict[str, dict]) -> int:
    source = Path(args.source).resolve()
    runtime_src = source / "components" / "shifter-runtime" / "src"
    env = dict(os.environ) if args.installed else dict(os.environ, PYTHONPATH=str(runtime_src))
    failed = 0
    for name, case in selected.items():
        spec = dict(case, build=None if args.installed else str(Path(args.build).resolve()))
        for setting in ("tokens", "warmup_tokens", "capability_ceiling", "nll_tokens", "synchronize_arrivals"):
            value = getattr(args, setting)
            if value is not None:
                spec[setting] = value
        begin = time.monotonic()
        try:
            process = subprocess.run([sys.executable, __file__, "--worker", json.dumps(spec)],
                                     env=env, capture_output=True, text=True, timeout=args.case_timeout)
        except subprocess.TimeoutExpired:
            print(f"{name}: timed out after {args.case_timeout} s", flush=True)
            failed += 1
            continue
        log = Path(args.output) / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(process.stderr)
        lines = [line for line in process.stdout.splitlines() if line.startswith("RESULT ")]
        if process.returncode or not lines:
            tail = "\n".join((process.stderr or process.stdout).splitlines()[-15:])
            print(f"{name}: failed (exit {process.returncode})\n{tail}", flush=True)
            failed += 1
            continue
        result = json.loads(lines[-1][len("RESULT "):])
        _store(Path(args.output), name, result)
        took = time.monotonic() - begin
        for row in result["rows"]:
            print(f"{name}: {row['model']} C={row['concurrency']} prompt {row['prompt_tokens']} tok, "
                  f"{row['tokens']} tok, {row['tok_s']} tok/s, hash {' '.join(row['hashes'])} "
                  f"(load {result['load_seconds']} s, case {took:.0f} s)", flush=True)
    return failed


def _record_fields_match(expected, actual):
    if expected == actual:
        return True
    if isinstance(expected, dict) and isinstance(actual, dict) and expected:
        return all(k in actual and _record_fields_match(v, actual[k]) for k, v in expected.items())
    return False


def compare(output: Path, reference: Path, noise: float, *, cases=(),
            allow_unmatched=()) -> int:
    def rows(path):
        return {(row["case"], row["key"]): row for row in
                (json.loads(line) for line in (path / "outputs.jsonl").read_text().splitlines() if line)}

    new, old = rows(output), rows(reference)
    new_rate, old_rate = _load(output / "throughput.json", {}), _load(reference / "throughput.json", {})
    new_bind, old_bind = _load(output / "bindings.json", {}), _load(reference / "bindings.json", {})
    selected = set(cases) or {case for case, _ in old.keys() | new.keys()}
    missing_cases = selected - {case for case, _ in old.keys() | new.keys()}
    exceptions = set(allow_unmatched)
    problems = 0
    if not selected:
        print("No timing rows to compare")
        return 1
    for case in sorted(missing_cases):
        print(f"{case}: no candidate or reference row")
        problems += 1
    new_run, old_run = _load(output / "run.json", {}), _load(reference / "run.json", {})
    for case in sorted(selected):
        if case not in old_run:
            continue
        if case not in new_run:
            print(f"{case}: missing candidate run provenance")
            problems += 1
            continue
        for field in ("synchronize_arrivals", "prompt_chars", "prompt_sha256", "artifact_identities"):
            expected = old_run[case].get(field)
            if expected is not None and expected != new_run[case].get(field):
                print(f"{case}: {field} differs")
                problems += 1
    for key in sorted(old.keys() | new.keys()):
        case, model = key
        if case not in selected:
            continue
        if key not in new:
            print(f"{case} {model}: no candidate row")
            problems += 1
            continue
        if key not in old:
            print(f"{case} {model}: no reference row")
            problems += case not in exceptions
            continue
        same = (
            new[key]["hashes"] == old[key]["hashes"]
            and new[key]["tokens"] == old[key]["tokens"]
            and new[key]["prompt_tokens"] == old[key]["prompt_tokens"]
        )
        if new[key].get("warmup_tokens", 8) != old[key].get("warmup_tokens", 8):
            print(f"{case} {model}: warm-up lengths differ")
            problems += 1
        rate, base = new_rate.get(case, {}).get(model), old_rate.get(case, {}).get(model)
        delta = (rate / base - 1) * 100 if rate and base else float("nan")
        qualified = math.isfinite(delta) and (
            delta >= -noise * 100 or math.isclose(delta, -noise * 100, rel_tol=0, abs_tol=1e-12)
        )
        flag = "" if qualified else "  <-- below throughput floor"
        print(f"{case} {model}: hash {'same' if same else 'DIFFERENT'}, "
              f"{rate} vs {base} tok/s ({delta:+.1f}%){flag}")
        problems += not same
        problems += not qualified
    for case in sorted(selected):
        for model, before in old_bind.get(case, {}).items():
            record = new_bind.get(case, {}).get(model)
            if record is None:
                print(f"{case} {model}: no candidate binding record")
                problems += 1
                continue
            keys = ("placements", "bindings") if "bindings" in before else ("placements",)
            if "resolved_placements" in before.get("placement", {}):
                keys = (*keys, "resolved_placements")
            for key in keys:
                if not _record_fields_match(_section(before, key), _section(record, key)):
                    print(f"{case} {model}: {key} differ")
                    problems += 1
    return problems


def compare_nll(output: Path, reference: Path, tolerance: float) -> int:
    new = _load(output / "nll.json", {})
    old = _load(reference / "nll.json", {})
    if not new or not old:
        print("Missing candidate or reference NLL results")
        return 1
    problems = 0
    for case, models in sorted(old.items()):
        for model in sorted(models.keys() - new.get(case, {}).keys()):
            print(f"{case} {model}: no candidate NLL result")
            problems += 1
    for case, models in sorted(new.items()):
        for model, score in sorted(models.items()):
            baseline = old.get(case, {}).get(model)
            if baseline is None:
                print(f"{case} {model}: no NLL reference")
                problems += 1
                continue
            delta = score - baseline
            passed = math.isfinite(delta) and abs(delta) <= tolerance
            print(f"{case} {model}: {score:.6f} vs {baseline:.6f} nat/token "
                  f"({delta:+.6f}), {'pass' if passed else 'outside tolerance'}")
            problems += not passed
    return problems


def _section(record: dict, key: str):
    """A record section that must stay identical: placements and resolved bindings."""
    if key == "placements":
        return [{k: p[k] for k in ("resource", "binding", "backing")}
                for p in record.get("placement", {}).get("placements", [])]
    if key == "resolved_placements":
        return record.get("placement", {}).get(key)
    return record.get(key)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--source", default=str(Path(__file__).resolve().parents[1]),
                        help="repository root whose Python sources are tested (default: this checkout)")
    parser.add_argument("--build", help="CUDA build directory (SHIFTER_CUDA_BUILD)")
    parser.add_argument("--installed", action="store_true", help="qualify the runtime installed in this Python environment")
    parser.add_argument("--models", type=Path, help="directory holding the Qwen4 GGUFs")
    parser.add_argument("--qwen36", type=Path, help="Qwen3.6-35B-A3B SQ4 GGUF (enables the Qwen3.6 cases)")
    parser.add_argument("--output", type=Path, help="result directory")
    parser.add_argument("--group", action="append", choices=("memory", "models", "quants"))
    parser.add_argument("--case", action="append", help="run only this case (repeatable)")
    parser.add_argument("--synchronize-arrivals", action="store_true",
                        help="publish concurrent fixture requests together in the same order")
    parser.add_argument("--tokens", type=int, help="override generated tokens per request")
    parser.add_argument("--warmup-tokens", type=int, help="warm-up request length (default: 8)")
    parser.add_argument("--capability-ceiling", type=int, choices=(86, 89), help="select portable dispatch in a portable build")
    parser.add_argument("--nll-tokens", type=int, choices=(2048,), help="measure Qwen4 teacher-forced NLL on a fixed sample")
    parser.add_argument("--case-timeout", type=int, default=300)
    parser.add_argument("--compare", type=Path, metavar="REFERENCE", help="compare --output against a reference")
    parser.add_argument("--noise", type=float, default=0.05, help="maximum allowed throughput loss (default 5%%)")
    parser.add_argument("--allow-unmatched", action="append", default=[], metavar="CASE",
                        help="allow candidate timing rows without a P0 row for this case")
    parser.add_argument("--compare-nll", type=Path, help="compare NLL against a native reference")
    parser.add_argument("--nll-tolerance", type=float, default=0.01, help="absolute NLL tolerance in nat/token")
    parser.add_argument("--list", action="store_true", help="list the cases and exit")
    args = parser.parse_args()
    if args.worker:
        faulthandler.enable()
        print("RESULT " + json.dumps(run_worker(json.loads(args.worker))), flush=True)
        return 0
    if args.compare_nll:
        if not args.output:
            parser.error("--compare-nll requires --output")
        return 1 if compare_nll(args.output, args.compare_nll, args.nll_tolerance) else 0
    if args.compare:
        if not args.output:
            parser.error("--compare requires --output")
        return 1 if compare(args.output, args.compare, args.noise, cases=args.case or (),
                            allow_unmatched=args.allow_unmatched) else 0
    table = cases(args.models or Path("models"), args.qwen36)
    if args.list:
        for name, case in table.items():
            print(f"{case['group']:8} {name}")
        return 0
    if args.warmup_tokens is not None and args.warmup_tokens < 1:
        parser.error("--warmup-tokens must be positive")
    if (bool(args.build) == args.installed) or not (args.models and args.output):
        parser.error("run cases with --models, --output, and exactly one of --build or --installed")
    selected = {name: case for name, case in table.items()
                if (args.case and name in args.case) or (not args.case and (not args.group or case["group"] in args.group))}
    unknown = set(args.case or ()) - set(table)
    if unknown:
        parser.error("unknown case: " + ", ".join(sorted(unknown)))
    return 1 if run_cases(args, selected) else 0


if __name__ == "__main__":
    sys.exit(main())
