#!/usr/bin/env python3
"""Summarize a Qwen Nsight Systems SQLite export as an elapsed GPU timeline.

The measurement windows are the matched.prefill.early, matched.prefill.late,
and matched.decode.measurement NVTX ranges. Component attribution uses graph
node ancestry or the CUDA launch's enclosing NVTX range.

Elapsed component rows count a physical time interval once. Time used
concurrently by distinct components gets its own row listing those components.
Kernel-duration sums are diagnostics and can include time spent waiting.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from pathlib import Path
import sqlite3

DECODE = "matched.decode.measurement"
PHASES = ("matched.prefill.early", "matched.prefill.late", DECODE)
REFERENCE_SCOPES = {
    "prefill.gdn", "verify.gdn", "prefill.attention", "verify.attention",
    "prefill.post_mixer", "verify.post_mixer",
}
ACTIVITY_TABLES = (
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
)


def classify(label, kernel, grid):
    name = kernel.lower()
    if label == "qwen4.qsa-index":
        return "QSA indexer"
    if label == "qwen4.hyperconnection":
        return "Hyperconnections"
    if label == "qwen4.engram":
        return "Engram"
    if label == "qwen4.embedding" or "embedding" in name:
        return "Embedding and inputs"
    output_names = ("argmax", "vocabulary", "top1", "top_k_tile", "score_rows", "score_head",
                    "sampling_group_finalize_sample", "sampling_partial_topk")
    if label == "qwen4.score" or any(term in name for term in output_names) or (
        not label and "gemv" in name and grid > 10000
    ):
        return "Output head and sampling"
    if "post_mixer" in label or label == "qwen4.moe":
        if any(term in name for term in ("route", "assign")) and not any(
            term in name for term in ("packed", "project", "reduce_assignments")
        ):
            return "MoE routing and grouping"
        return "MoE projections and epilogues"
    if label.endswith(".gdn"):
        recurrence_names = ("gated_delta", "chunk_recurr", "chunk_prepare", "causal_conv",
                            "gdn_control", "rmsnorm", "output_gating", "gdn_")
        if any(term in name for term in recurrence_names):
            return "GDN recurrence and normalization"
        return "GDN projections and preparation"
    if label.endswith(".attention"):
        attention_names = ("attention", "attend_", "kv_cache", "merge_attention", "kv_append",
                           "rope", "gather_indexed", "selected_bitmap", "int8_vector_warp_mma", "kv_grouped", "kv_tiled", "kv_merge", "kv_split")
        if "split_attention_query" not in name and any(term in name for term in attention_names):
            return "Attention and KV"
        return "Attention projections and preparation"
    return "Other or unlabeled"


def scope_lookup(scopes):
    index = {}
    for thread, ranges in scopes.items():
        ranges.sort(key=lambda span: (span[0], -span[1]))
        upper_ends = []
        furthest = 0
        for _, end, _ in ranges:
            furthest = max(furthest, end)
            upper_ends.append(furthest)
        index[thread] = ([start for start, _, _ in ranges], upper_ends)

    def lookup(time, thread):
        starts, upper_ends = index.get(thread, ((), ()))
        position = bisect_right(starts, time) - 1
        while position >= 0 and time < upper_ends[position]:
            _, end, label = scopes[thread][position]
            if time < end:
                return label
            position -= 1
        return ""

    return lookup


def read_attribution(conn, tables, names):
    windows = defaultdict(list)
    scopes = defaultdict(list)
    for start, end, text, text_id, tid in conn.execute(
        "SELECT start,end,text,textId,globalTid FROM NVTX_EVENTS WHERE end > start ORDER BY start"
    ):
        label = text or names.get(text_id, "")
        if label in PHASES:
            windows[label].append((start, end))
        elif label.startswith("qwen4.") or label in REFERENCE_SCOPES:
            scopes[tid].append((start, end, label))
    scope_at = scope_lookup(scopes)

    launches = {}
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            for start, tid, correlation in conn.execute(f"SELECT start,globalTid,correlationId FROM {table}"):
                label = scope_at(start, tid)
                if label:
                    launches[correlation] = label

    graph_nodes = {}
    ancestry = {}
    if "CUDA_GRAPH_NODE_EVENTS" in tables:
        for start, end, tid, node, parent in conn.execute(
            "SELECT start,end,globalTid,graphNodeId,originalGraphNodeId FROM CUDA_GRAPH_NODE_EVENTS"
        ):
            label = scope_at(start, tid) or scope_at(end, tid)
            if label:
                graph_nodes[node] = label
            if parent and parent != node:
                ancestry[node] = parent
        for node in ancestry:
            ancestors = set()
            parent = node
            while parent in ancestry and parent not in ancestors and parent not in graph_nodes:
                ancestors.add(parent)
                parent = ancestry[parent]
            if parent in graph_nodes:
                graph_nodes[node] = graph_nodes[parent]
    return windows, launches, graph_nodes


def elapsed_timeline(intervals):
    """Partition busy time by the set of active components, using integer nanoseconds."""
    events = []
    for start, end, component in intervals:
        events.append((start, 1, component))
        events.append((end, -1, component))
    active = Counter()
    elapsed = Counter()
    previous = None
    simultaneous = 0
    for time, changes in groupby(sorted(events), key=lambda event: event[0]):
        if active and time > previous:
            duration = time - previous
            elapsed[tuple(sorted(active))] += duration
            if active.total() > 1:
                simultaneous += duration
        for _, delta, component in changes:
            active[component] += delta
            if not active[component]:
                del active[component]
        previous = time
    return elapsed, simultaneous


def read_activity(conn, tables, device, window, names, launches, graph_nodes):
    start, end = window
    intervals = []
    details = defaultdict(Counter)
    for table in ACTIVITY_TABLES:
        if table not in tables:
            continue
        kernels = table == ACTIVITY_TABLES[0]
        columns = ",demangledName,correlationId,graphNodeId,gridX" if kernels else ""
        for row in conn.execute(
            f"SELECT start,end{columns} FROM {table} "
            "WHERE deviceId = ? AND start < ? AND end > ? AND end > start",
            (device, end, start),
        ):
            begin, finish = max(row[0], start), min(row[1], end)
            if kernels:
                _, _, name_id, correlation, node, grid = row
                name = names.get(name_id, "")
                label = graph_nodes.get(node) or launches.get(correlation, "")
                component = classify(label, name, grid or 0)
                details[component][name.partition("(")[0]] += finish - begin
            else:
                component = "Copies and memsets"
            intervals.append((begin, finish, component))
    return intervals, details


def report(phase, index, window, intervals, details, tokens, show_kernels):
    elapsed, simultaneous = elapsed_timeline(intervals)
    wall = window[1] - window[0]
    busy = sum(elapsed.values())
    summed = sum(end - start for start, end, _ in intervals)
    print(f"\n{phase} [{index}]")
    headings = ["Timeline", "ms"]
    if tokens:
        headings.append("ms/token")
    print("| " + " | ".join(headings) + " |")
    print("| " + " | ".join(["---", "---:"] + (["---:"] if tokens else [])) + " |")

    def line(label, duration):
        fields = [label, f"{duration / 1e6:.3f}"]
        if tokens:
            fields.append(f"{duration / (tokens * 1e6):.3f}")
        print("| " + " | ".join(fields) + " |")

    for components, duration in elapsed.most_common():
        label = components[0] if len(components) == 1 else "Concurrent: " + " + ".join(components)
        line(label, duration)
    line("GPU busy (component rows above)", busy)
    line("No traced GPU activity", wall - busy)
    line("Wall time (GPU busy + no traced activity)", wall)
    print("\nOverlap diagnostics")
    print(f"- Sum of GPU activity durations: {summed / 1e6:.3f} ms")
    print(f"- Duplicate time in activity sum (sum − GPU busy): {(summed - busy) / 1e6:.3f} ms")
    print(f"- GPU time with at least two active operations: {simultaneous / 1e6:.3f} ms")
    moe = sum(duration for components, duration in elapsed.items()
              if any(component.startswith("MoE ") for component in components))
    if moe:
        amount = f"{moe / 1e6:.3f} ms"
        if tokens:
            amount += f" ({moe / (tokens * 1e6):.3f} ms/token)"
        print(f"- MoE timeline union (counted once): {amount}")
    if tokens:
        print(f"- Profiled decode rate: {tokens * 1e9 / wall:.2f} tok/s")
    if show_kernels:
        print("\nLargest summed kernel durations per component (can overlap)")
        for component in sorted(details):
            for name, duration in details[component].most_common(3):
                print(f"- {component}: {duration / 1e6:.3f} ms  {name or '(unknown kernel)'}")


def summarize(path, phases, device, decode_tokens, show_kernels):
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        needed = {"StringIds", "NVTX_EVENTS", ACTIVITY_TABLES[0]}
        if missing := needed - tables:
            raise ValueError(f"missing trace tables in {path}: {', '.join(sorted(missing))}")
        names = dict(conn.execute("SELECT id,value FROM StringIds"))
        windows, launches, graph_nodes = read_attribution(conn, tables, names)
        if not any(windows.get(phase) for phase in phases):
            raise ValueError(f"no requested measurement windows found in {path}")
        devices = {device} if device is not None else {
            gpu for (gpu,) in conn.execute(f"SELECT DISTINCT deviceId FROM {ACTIVITY_TABLES[0]}")
        }
        if not devices:
            raise ValueError(f"no GPU kernel activity found in {path}")
        for gpu in sorted(devices):
            print(f"\n{path.name} · GPU {gpu}")
            for phase in phases:
                for index, window in enumerate(windows.get(phase, ()), start=1):
                    intervals, details = read_activity(conn, tables, gpu, window, names, launches, graph_nodes)
                    if not intervals:
                        continue
                    report(phase, index, window, intervals, details,
                           decode_tokens if phase == DECODE else None, show_kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+", help="Nsight Systems SQLite export")
    parser.add_argument("--phase", choices=PHASES, action="append", help="measurement window to include")
    parser.add_argument("--device", type=int, help="GPU device ID to include")
    parser.add_argument("--decode-tokens", type=int, help="number of tokens in each reported decode window")
    parser.add_argument("--kernel-details", action="store_true", help="include raw kernel-duration diagnostics")
    args = parser.parse_args()
    if args.decode_tokens is not None and args.decode_tokens <= 0:
        parser.error("--decode-tokens must be positive")
    try:
        for path in args.trace:
            summarize(path, args.phase or PHASES, args.device, args.decode_tokens, args.kernel_details)
    except (ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
