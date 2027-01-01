"""What effectively runs, one row for each role on each physical GPU, assembled from what the parts already report.

    placement                                       of a split: its stages in order with their layers, head rows, drafter and memory
    target prefill, ordinary decode, verification   kernel_report.py of every engine or stage
    drafter                                         the drafter's own record
    expert residency, memory                        the engine's memory statistics; limit, use and peak are its own allocations
    communication                                   the bridge between the stages of a split
    vision                                          the encoder's placement and counts

Nothing here is counted for this report, and no step waits for it. A report may wait for the running step to end.
"""

from .target_head import describe

ROLES = {"prefill": "target prefill", "decode": "ordinary decode", "verify": "verification"}

# Activation arithmetic by kernel path (kernel_report.py). INT8 has one scale a row and INT32 sums.
_INT8 = ("direct grouped int8", "grouped int8", "grouped matrix", "balanced matrix", "int8 matrix", "channel-int8-materialization",
         "narrow pass int8")
_FP16 = ("fp16 matrix",)

# Of memory_statistics(): where the experts are and what the residency policy did.
_RESIDENCY = ("expert_cache_device_bytes", "store_ram_bytes", "residency_hits", "residency_misses", "residency_swaps",
              "expert_stage_bytes", "expert_file_bytes", "cpu_expert_routes")


# Weights are what is allocated for them; the prepared ones, a part of that, are forms made beside the file's tensors and kept.
# Used and peak are what buffers were charged for. By the driver's count come the libraries' own memory, and the peak while loading.
_MEMORY = {"limit_bytes": "device_buffer_limit_bytes", "used_bytes": "device_buffer_live_bytes", "peak_bytes": "device_buffer_peak_bytes",
           "uncharged_bytes": "device_uncharged_bytes", "loading_peak_bytes": "device_loading_peak_bytes",
           "weight_bytes": "resident_weights_bytes", "prepared_weight_bytes": "prepared_weights_bytes"}


def arithmetic(path):
    if path.startswith("native SYCL"):
        return "INT8"
    return "INT8" if path in _INT8 else "FP16" if path in _FP16 else "BF16"


def _kernel_rows(device, stage, phases, widths):
    for phase in phases:
        kernels, formats, kinds = {}, set(), set()
        # A path that was launched is what ran; before the first pass, the one that was chosen.
        for region, by_phase in {**stage["selected"], **stage["launched"]}.items():
            paths = by_phase.get(phase) or stage["selected"].get(region, {}).get(phase, {})
            if paths:
                kernels[region] = sorted(paths)
                kinds.update(map(arithmetic, paths))
                formats.update(codec for codecs in paths.values() for codec in codecs if codec)
        # A reason is given by the launch that fell back; a format with only the general kernel falls back by construction.
        fallbacks = [{key: row[key] for key in ("region", "path", "format", "reason", "launches")}
                     for row in stage["fallbacks"] if row["phase"] == phase]
        known = {row["region"] for row in fallbacks}
        fallbacks += [{"region": row["region"], "path": "general", "format": ", ".join(sorted(row["formats"])),
                       "reason": "no optimized kernel for this format, shape or device", "launches": 0}
                      for row in stage["without_optimized_kernel"] if row["phase"] == phase and row["region"] not in known]
        yield {"role": ROLES[phase], **device, "layers": stage["layers"], "quantization": sorted(formats),
               "arithmetic": sorted(kinds), "kernels": kernels, "width": widths.get(phase), "passes": stage["passes"].get(phase, 0),
               "fallbacks": fallbacks}


def _speculation(execution):
    return getattr(execution, "speculation", None) or getattr(execution, "mtp", None)


def _drafter_row(execution, speculation, last, names):
    depth = int(getattr(speculation, "depth", 0))
    if not depth:
        return None
    record = getattr(execution, "drafter_record", None)
    record = dict(record() if callable(record) else {})
    row = {"role": "drafter", **last, "method": getattr(speculation, "method", "mtp"), "width": depth}
    if "api" in record:
        row["backend"] = record.pop("api")
    if device := record.pop("device_uuid", None):
        vendor = record.pop("device", "")
        row.update(device_uuid=device, device=names.get(device, vendor))
    if (rule := getattr(speculation, "width_rule", None)) is not None:
        row["shared rounds"] = rule.record()
    counted = getattr(speculation, "statistics", None) or {}
    if counted.get("rounds"):               # measured since the start; absent before the first round
        row["rounds"] = {name: counted[name] for name in ("rounds", "drafted", "accepted") if name in counted}
        read = getattr(execution, "speculative_statistics", None)       # what the drafter counted itself
        drafter = ((read() if callable(read) else None) or {}).get("drafter", {})
        if "tree_rounds" in drafter:
            row["rounds"]["tree_rounds"] = drafter["tree_rounds"]
    return {**row, "quantization": record.pop("checkpoint", None), "arithmetic": record.pop("activations", None), **record}


def _memory_rows(devices, memory):
    stages = [({key: device[key] for key in ("device", "device_uuid", "backend")}, stage["layers"])
              for device in devices for stage in device["stages"]]
    for device, layers in stages:
        # A split keys its stages by device, and by first layer too where a device has several (stages.py).
        keys = (device["device_uuid"], f"{device['device_uuid']}:{layers[0]}")
        for stats in [memory[key] for key in keys if key in memory] or ([memory] if len(stages) == 1 else []):
            if found := {key: stats[key] for key in _RESIDENCY if stats.get(key)}:
                yield {"role": "expert residency", **device, "layers": layers, **found}
            if found := {name: stats[key] for name, key in _MEMORY.items() if stats.get(key)}:
                yield {"role": "memory", **device, "layers": layers, **found}


def _placement_rows(execution, devices, memory, drafter):
    """How a split divides the model: one row for each stage in order, then who scores the vocabulary in which steps."""
    from shifter.runtime.devices import device_uuid         # the runtime package itself reads this module

    names = {device_uuid(device["device_uuid"]): device["device"] for device in devices}
    addresses = {device_uuid(uuid): pci for uuid, pci in getattr(execution, "device_addresses", {}).items()}
    stages = [stage.placement for stage in execution.stages]
    bridge = getattr(execution, "bridge", None)
    # Without ranges the last stage has the whole head: up to None.
    ranges = {index: [first, stop] for index, first, stop in getattr(bridge, "head_ranges", None) or ((len(stages) - 1, 0, None),)}
    used = {tuple(row["layers"]): row for row in memory if row["role"] == "memory"}
    for index, stage in enumerate(stages):
        uuid, held = device_uuid(stage.device_uuid), used.get((stage.first_layer, stage.stop_layer), {})
        yield {"role": "placement", "stage": index + 1, "stages": len(stages), "device": names.get(uuid, uuid), "device_uuid": uuid, "address": addresses.get(uuid),
               "backend": stage.backend, "layers": [stage.first_layer, stage.stop_layer], "head_rows": ranges.get(index, [0, 0]),
               "drafter": bool(drafter) and device_uuid(drafter["device_uuid"]) == uuid,
               **{name: held.get(name) for name in ("used_bytes", "limit_bytes")}}
    if drafter and all(device_uuid(stage.device_uuid) != device_uuid(drafter["device_uuid"]) for stage in stages):
        uuid = device_uuid(drafter["device_uuid"])
        yield {"role": "placement", "device": drafter["device"], "device_uuid": uuid, "address": addresses.get(uuid), "backend": drafter["backend"], "drafter": True}
    head = (execution.component_bindings().get("transport") or {}).get("lm_head") if len(ranges) > 1 or len(stages) - 1 not in ranges else None
    if head:
        yield {"role": "head division", "used": [kind for kind, rows in head["effective"].items() if rows == head["requested"]],
               "whole": [kind for kind, rows in head["effective"].items() if rows != head["requested"]]}


def _placement_line(row):
    where = f"{row['device']} ({row['backend']}, {row.get('address') or row['device_uuid']})"
    if "stage" not in row:
        return f"Placement | {where} | drafter"
    first, stop = row["layers"]
    rows, used, limit = row["head_rows"], row.get("used_bytes"), row.get("limit_bytes")
    fields = [f"stage {row['stage']} of {row['stages']}", where, f"layers [{first}, {stop}), {stop - first} of them",
              "the whole output head" if rows[1] is None else f"output head rows [{rows[0]:,}, {rows[1]:,})" if rows[1] > rows[0] else "no output head rows", "drafter" if row["drafter"] else "",
              f"{used / 2**30:.1f} GiB" + (f" of at most {limit / 2**30:.1f}" if limit else "") if used else ""]
    return "Placement | " + " | ".join(filter(None, fields))


def execution_rows(execution):
    """The rows of one prepared execution."""
    report = getattr(execution, "kernel_report", None)
    devices = report() if callable(report) else []
    speculation = _speculation(execution)
    verifier = speculation or getattr(execution, "verifier", None)
    external = getattr(verifier, "external", None)
    rows_verified = max([getattr(speculation, "depth", 0) + 1 if speculation else 0, *(external.greedy_rows if external else ())])
    widths = {"prefill": getattr(execution, "prefill_width", None) or getattr(execution, "batch_size", None),
              "decode": getattr(execution, "capacity", 1), "verify": rows_verified}
    phases = [phase for phase in ROLES if phase != "verify" or verifier is not None]
    rows = []
    for device in devices:
        name = {key: device[key] for key in ("device", "device_uuid", "backend")}
        for stage in device["stages"]:
            rows.extend(_kernel_rows(name, stage, phases, widths))
    head = getattr(execution, "screened_head_state", None)      # of the card with the output head
    if head and verifier is not None and rows:
        max((row for row in rows if row["role"] == ROLES["verify"]), key=lambda row: row["layers"][1])["output head"] = describe(head)
    if speculation is not None and rows:
        last = max(rows, key=lambda row: row["layers"][1])
        if row := _drafter_row(execution, speculation, {key: last[key] for key in ("device", "device_uuid", "backend")},
                                  {device["device_uuid"]: device["device"] for device in devices}):
            rows.append(row)
    memory = getattr(execution, "memory_statistics", None)
    if devices and callable(memory):
        rows.extend(_memory_rows(devices, memory()))
    if len(getattr(execution, "stages", ())) > 1:
        drafter = next((row for row in rows if row["role"] == "drafter" and row.get("device_uuid")), None)
        rows[:0] = _placement_rows(execution, devices, rows, drafter)
        rows.append({"role": "communication", **execution.component_bindings()["transport"]})
    return rows


def vision_row(statistics):
    names = {"device": "device", "device_uuid": "device_uuid", "backend": "backend", "quantization": "projector_quant",
             "arithmetic": "precision", "residency": "residency", "loaded": "loaded", "bytes": "device_bytes", "images": "images_encoded"}
    return {"role": "vision", **{name: statistics.get(key) for name, key in names.items()}}


def lines(rows):
    """One line for each role, for the start-up log."""
    for row in rows:
        if row["role"] == "head division":
            used, whole = ", ".join(row["used"]), ", ".join(row["whole"])
            yield f"Output head | divided in {used}; the last GPU scores all rows in {whole}" if used else (
                "Output head | the division is not used with these settings: it needs greedy steps of one request without drafts. "
                "The last GPU scores the whole vocabulary")
            continue
        if row["role"] == "placement":
            yield _placement_line(row)
            continue
        kernels = "; ".join(f"{region}: {', '.join(paths)}" for region, paths in row.get("kernels", {}).items())
        layers = f"layers {row['layers'][0]}-{row['layers'][1] - 1}" if "layers" in row else ""
        quantization, kinds = row.get("quantization") or "", row.get("arithmetic") or ""
        known = ("role", "device", "device_uuid", "backend", "layers", "quantization", "arithmetic", "kernels", "width", "passes", "fallbacks")
        fields = [f"{row.get('device', '')} ({row['backend']})" if row.get("backend") else "", layers,
                  quantization if isinstance(quantization, str) else ", ".join(quantization),
                  f"{kinds if isinstance(kinds, str) else ' and '.join(kinds)} activations" if kinds else "",
                  f"up to {row['width']:,}" if row.get("width") else "", kernels,
                  *(f"{key} {value}" for key, value in row.items() if key not in known and value not in (None, "", {})),
                  *(f"FALLBACK {item['region']} {item['format']}: {item['reason']}" for item in row.get("fallbacks", ()))]
        yield f"{row['role'].capitalize()} | " + " | ".join(filter(None, fields))


__all__ = ["execution_rows", "lines", "vision_row"]
