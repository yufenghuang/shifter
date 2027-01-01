"""What `shifter serve` says of the loaded models once the server listens: facts from the resolved plan and the execution report, and their
two forms, sections for a terminal and `name=value` lines for anything else. Everything finer is in the debug log and /v1/stats."""

from pathlib import PurePath
import re

GIB = 2**30
_ARITHMETIC = {"a8": "INT8", "a16": "BF16"}
_KV = {"int8": "INT8", "int8-protected": "INT8 (protected)"}
_METHODS = {"dflash2": "DFlash2", "mtp": "MTP"}
_FAMILIES = {"dblaze-v4": "DBlaze-V4", "radixark": "RadixArk"}
_BACKENDS = {"cuda": "CUDA", "hip": "HIP", "sycl": "SYCL"}


def model_name(path):
    """`Qwen4-35B-A3B · SQ3_K_XL` of a file with a usual name; else its name."""
    stem = PurePath(str(path)).stem
    named = re.fullmatch(r"(.+?)[-.]((?:SQ|SHI|SIQ|Q|IQ|BF|FP)\d\w*)", stem)
    return " · ".join(named.groups()) if named else stem


def device_name(name):
    return " ".join(re.sub(r"\((?:R|TM)\)|(?<=\d) Graphics\b|\bGeForce\b|\[SYCL\]", "", str(name)).split())


def banner(console, version):
    if console.interactive:
        console.line(f"Shifter {version}\nNative cross-vendor inference powered by hardware-optimized Shifter Quantization\n")
    else:
        console.record("INFO", f"shifter version={version}")


def _gib(size):
    """A size without its unit; a round one without decimals."""
    return f"{size / GIB:.1f}".removesuffix(".0")


def _precision(config):
    stages = config.get("precision") or ()
    found = {name: list(dict.fromkeys(_ARITHMETIC.get(stage[name][0], stage[name][0]) for stage in ([stages] if isinstance(stages, dict) else stages)
                                      if name in stage)) for name in ("prefill", "decode")}
    return " · ".join(f"{' and '.join(kinds)} {name}" for name, kinds in found.items() if kinds)


def _speculation(execution, row, chosen):
    """In words. "" for a model that has no drafts and was not asked for any."""
    speculation = execution.speculation()
    if not (getattr(speculation, "depth", 0) if speculation is not None else 0):
        return "Off" if chosen else ""
    method = row.get("method") or getattr(speculation, "method", None) or "mtp"
    file = " ".join(filter(None, (_FAMILIES.get(row.get("family"), row.get("family")), row.get("file_quant"))))
    windows = str(row.get("windows", ""))
    return " · ".join(filter(None, (_METHODS.get(method, method), file, "Tree" if "tree" in windows else "Linear" if windows else "")))


def _gpus(rows, cards):
    """One entry for each physical GPU, in the order of the layers. Memory is summed over a card's stages, its total counted once."""
    placed = [row for row in rows if row["role"] == "placement"] or [
        {**row, "head_rows": [0, None]} for row in rows if row["role"] == "target prefill"]
    vocabulary = max((row["head_rows"][1] or 0 for row in placed if "head_rows" in row), default=0)
    used, drafter, vision = {}, next((row for row in rows if row["role"] == "drafter"), {}), next((row for row in rows if row["role"] == "vision"), {})
    for row in rows:
        if row["role"] == "memory" and row.get("used_bytes"):
            used[row["device_uuid"]] = used.get(row["device_uuid"], 0) + row["used_bytes"]
    gpus = {}
    for row in placed:
        uuid = row["device_uuid"]
        card = cards.get(uuid, {})
        gpu = gpus.setdefault(uuid, {"uuid": uuid, "index": card.get("index", len(gpus)), "selector": card.get("selector"), "device": device_name(row["device"]),
                                     "backend": row["backend"], "total": card.get("total"), "layers": [], "head": [], "drafter": None,
                                     "used": (used.get(uuid, 0) + (vision.get("bytes") or 0 if vision.get("device_uuid") == uuid else 0)) or None})
        if row.get("layers"):
            gpu["layers"].append(tuple(row["layers"]))
        if (head := row.get("head_rows")) and (head[1] is None or head[1] > head[0]):
            gpu["head"].append((head[0], head[1] or vocabulary or None))
        if drafter.get("device_uuid") == uuid:
            gpu["drafter"] = drafter.get("file_quant") or "Yes"
    whole = next((row["whole"] for row in rows if row["role"] == "head division" and not row["used"]), None)
    if whole and len(gpus) > 1:                     # requested, but every step here is scored by the last stage
        last = max(gpus.values(), key=lambda gpu: max((stop for _, stop in gpu["layers"]), default=0))
        for gpu in gpus.values():
            gpu["head"] = [(0, vocabulary)] if gpu is last else []
    for gpu in gpus.values():
        shares = [1.0 if stop is None or not vocabulary else (stop - first) / vocabulary for first, stop in gpu["head"]]
        gpu["share"] = sum(shares)
    return list(gpus.values())


def _experts(rows, memory, stages):
    """Where the experts are, by what each card has room for; None for a model without them. ``stages``: of the placement record of a split."""
    if "experts" not in str([list(row.get("kernels", {})) for row in rows]):
        return None
    if stages:
        held, away = (sum(stage["expert_bytes"][name] for stage in stages) for name in ("on_card", "elsewhere"))
    else:
        held = memory.get("expert_device_bytes", 0)
        away = memory.get("expert_total_bytes", 0) - held
    on_disk = any(row.get("expert_file_bytes") for row in rows if row["role"] == "expert residency")
    return {"resident": held / (held + away) if away > 0 else 1.0, "away": max(away, 0), "cached": held, "on_disk": on_disk}


def _vision(rows, deployment, config):
    row = next((row for row in rows if row["role"] == "vision"), None)
    if deployment.vision is not None and row is not None:
        return f"{row['quantization']} · {'On GPU' if row['loaded'] else 'On demand'}"
    asked = config.get("vision_asked")
    return "" if asked is None else "Unavailable" if asked else "Off"


def facts(model, config, deployment, schedule, rows, memory, cards, stages=()):
    """``rows``: of the execution report. ``cards``: UUID -> {index, selector, total}, numbered as `shifter devices` does."""
    execution, chosen = deployment.execution, config.get("speculation_asked", False)
    kv = execution.capabilities().get("kv_cache_dtype")
    backing, granted = (config.get("memory") or {}).get("backing") or {}, config.get("memory") or {}
    return {"name": model_name(model), "context": deployment.context_size, "slots": schedule["slots"], "precision": _precision(config),
            "kv": _KV.get(kv, (kv or "unknown").upper()), "kv_in_ram": backing.get("kv") == "ram",
            "speculation": _speculation(execution, next((row for row in rows if row["role"] == "drafter"), {}), chosen),
            "lookup": "On" if deployment.scheduling.get("prompt_lookup") else "Off" if "prompt_lookup" in deployment.scheduling else "",
            "vision": _vision(rows, deployment, config), "gpus": _gpus(rows, cards), "experts": _experts(rows, memory, stages),
            "offload_asked": bool(granted.get("ram_limit_gib") or granted.get("ssd_offload") or backing.get("experts") not in (None, "auto", "device")),
            "head_unused": any(row["role"] == "head division" and row["whole"] for row in rows),
            "via_ram": any(row["role"] == "communication" and row.get("rows") == "host memory" for row in rows)}


def offload_notice(found):
    """(level, text) where experts are outside the GPU, else None. Only what nobody asked for is a warning."""
    experts = found["experts"]
    if not experts or experts["resident"] >= 1:
        return None
    share, where = f"{1 - experts['resident']:.1%}", "system RAM and the model file" if experts["on_disk"] else "system RAM"
    if found["offload_asked"]:
        return "info", f"Using {where} for {share} of expert weights." + ("\nShifter caches frequently used experts on the GPU." if experts["cached"] else "")
    return "warning", f"{share} of expert weights will reside in {where}.\nDecoding may slow down."


def _layers(gpu):
    return ", ".join(f"{first}–{stop - 1}" for first, stop in gpu["layers"]) or "—"


def _memory(gpu):
    return (_gib(gpu["used"]) if gpu["used"] else "—") + (f" / {_gib(gpu['total'])} GiB" if gpu["total"] else " GiB")


def _measured(console, used, total):
    return console.paint(console.bar(used / total), "cyan") + "  " if used and total and console.width >= 72 else ""


def _hardware(console, gpus):
    lines = [console.rule("Hardware", "Engine / total VRAM")]
    total = max((len(_gib(gpu["total"])) for gpu in gpus if gpu["total"]), default=3)
    sums = sum(gpu["used"] or 0 for gpu in gpus), sum(gpu["total"] or 0 for gpu in gpus)
    total = max(total, len(_gib(sums[1])))
    wide = lambda used, whole: f"{_gib(used) if used else '—':>5} / {_gib(whole) if whole else '—':>{total}} GiB"
    for gpu in gpus:
        lines.append(f"{'GPU ' + str(gpu['index']):<7}{gpu['device'][:20]:<21} {_BACKENDS.get(gpu['backend'], gpu['backend']):<5} "
                     f"{_measured(console, gpu['used'], gpu['total'])}{wide(gpu['used'], gpu['total'])}")
    return lines + [f"{'Total':<35}{_measured(console, *sums)}{wide(*sums)}"]


def _placement(console, found):
    gpus = found["gpus"]
    lines = [console.rule("Placement", f"{len(gpus)} GPUs" + (" · Transfers via system RAM" if found["via_ram"] else ""))]
    drafts = any(gpu["drafter"] for gpu in gpus)
    if 16 + 15 * len(gpus) <= console.width and all(len(_layers(gpu)) < 14 for gpu in gpus):
        row = lambda name, cells: f"{name:<16}{''.join(f'{cell:<15}' for cell in cells)}".rstrip()
        lines += [row("", [f"GPU {gpu['index']}" for gpu in gpus]), row("Layers", map(_layers, gpus)), row("LM head", [f"{gpu['share']:.0%}" for gpu in gpus])]
        return lines + ([row("Drafter", [gpu["drafter"] or "—" for gpu in gpus])] if drafts else [])
    return lines + [f"GPU {gpu['index']}  Layers {_layers(gpu):<7} Head {gpu['share']:.0%}" + (f"  Drafter {gpu['drafter']}" if gpu["drafter"] else "") for gpu in gpus]


def terminal(console, found):
    """The sections of one model."""
    gpus, experts = found["gpus"], found["experts"]
    context, slots = f"{found['context']:,} tokens/request", f"Concurrent requests  {found['slots']}"
    lines = ["", console.rule(found["name"])]
    lines += [f"{'Context':<14}{context:<26}{slots}"] if console.width >= 66 else [f"{'Context':<14}{context}", slots]
    lines += [f"{name:<14}{value}" for name, value in (
        ("Precision", found["precision"]), ("KV cache", f"{found['kv']} · {'history in RAM' if found['kv_in_ram'] else 'GPU memory'}"),
        ("Speculation", found["speculation"]), ("Lookup", found["lookup"]), ("Vision", found["vision"])) if value]
    if len(gpus) == 1:
        gpu, = gpus
        lines += ["", console.rule(f"{gpu['device']} · {_BACKENDS.get(gpu['backend'], gpu['backend'])}"),
                  f"{'GPU memory':<14}{_measured(console, gpu['used'], gpu['total'])}{_memory(gpu)} allocated by Shifter"]
    elif gpus:
        lines += ["", *_hardware(console, gpus), "", *_placement(console, found)]
        lines += [""] if experts else []
    if experts:
        share = experts["resident"]
        bar = console.paint(console.bar(share), "cyan") + "  " if console.width >= 60 else ""
        outside = "" if share >= 1 else f" · {1 - share:.1%} RAM" + (" and disk" if experts["on_disk"] else "")
        lines.append(f"{'Experts':<14}{bar}{'100%' if share >= 1 else f'{share:.1%}'} {'on ' if share >= 1 else ''}GPU{outside}")
    return lines


def plain(found):
    """The same as `name=value` lines."""
    quote = lambda value: f'"{value}"' if re.search(r"[\s=]", str(value)) else str(value)
    say = lambda kind, values: f"{kind} " + " ".join(f"{name}={quote(value)}" for name, value in values.items() if value not in (None, ""))
    lines = [say("model", {"name": found["name"].replace(" · ", "-"), "context": found["context"], "slots": found["slots"], "precision": found["precision"].replace(" · ", ", "),
                           "kv_cache": found["kv"], "kv_history": "ram" if found["kv_in_ram"] else "gpu", "speculation": found["speculation"].replace(" · ", ", "),
                           "lookup": found["lookup"].lower(), "vision": found["vision"].replace(" · ", ", ")})]
    for gpu in found["gpus"]:
        lines.append(say("gpu", {"index": gpu["index"], "device": gpu["selector"], "name": gpu["device"], "backend": gpu["backend"],
                                 "layers": ",".join(f"{first}-{stop - 1}" for first, stop in gpu["layers"]) or "none",
                                 "head_rows": ",".join(f"[{first},{stop})" for first, stop in gpu["head"] if stop) or None, "head_pct": round(100 * gpu["share"], 1),
                                 "drafter": gpu["drafter"], "allocated_gib": round(gpu["used"] / GIB, 1) if gpu["used"] else None,
                                 "total_gib": round(gpu["total"] / GIB, 1) if gpu["total"] else None}))
    if experts := found["experts"]:
        lines.append(say("experts", {"gpu_pct": round(100 * experts["resident"], 1), "away_gib": round(experts["away"] / GIB, 1) if experts["away"] else None}))
    return lines


def _reachable(host):
    """The address a client on this machine uses: a wildcard is not one."""
    host = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"[{host}]" if ":" in host else host


def connection(console, host, port, models, secured, elapsed):
    """How to reach the server, as the last thing of the start."""
    base = f"http://{_reachable(host)}:{port}/v1"
    if not console.interactive:
        return [f"ready base_url={base} listen={host}:{port} auth={'required' if secured else 'disabled'} startup_s={elapsed:.1f}", *(f"model_id id={name}" for name in models)]
    wildcard = host in ("", "0.0.0.0", "::")
    rows = [("Listening", f"{host or '0.0.0.0'}:{port} (all network addresses)")] if wildcard else []
    rows += [("Base URL", base), ("Model ID", models[0] if len(models) == 1 else ", ".join(models) if len(models) <= 3 else f"{len(models)} models, listed by {base}/models"),
             ("API key", "Required" if secured else "Not required")]
    mark = console.paint("✓ Ready" if console.shapes else "Ready", "green")
    took = f"{elapsed:.1f} s" if elapsed < 100 else f"{int(elapsed) // 60}m {int(elapsed) % 60:02d}s"
    return ["", f"{mark} in {took} · Connect your OpenAI-compatible client", *(f"  {name:<12}{value}" for name, value in rows), "  Press Ctrl+C to stop the server.", ""]
