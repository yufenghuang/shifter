#!/usr/bin/env python3
"""Measure how long one layer of a model takes on each card, and record it for automatic placement.

The profile's layer split (explicit, or "auto") runs as it is and with its stages in reverse order. A stage counts
only where it is not the last one, whose time includes the LM head. Its time runs from the moment its input has arrived
until the next stage has its output, so it includes one handoff. Medians over the decode steps, best of the prompts.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from shifter.configuration import load_profile
from shifter.recipes.contracts import ExecutionBatch
from shifter.runtime import calibration
from shifter.runtime.devices import discover
from shifter.server.launch import prepare_profiles
from shifter.weights.inspection import inspect_artifact


def reversed_split(split):
    """The same share of layers on every card, in the opposite order."""
    stops = [stage["stop_layer"] for stage in split["stages"]]
    counts = [b - a for a, b in zip([0, *stops], stops)]
    stages, stop = [], 0
    for stage, count in reversed(list(zip(split["stages"], counts))):
        stop += count
        stages.append({**stage, "stop_layer": stop})
    kept = {key: value for key, value in split.items() if key not in ("head_rows", "head_ratios")}
    return {**kept, "stages": stages, "head_ratios": [0.0] * (len(stages) - 1) + [1.0]}


def watch(bridge):
    """Note when each boundary's payload has arrived. Returns the list of times that the calls append to."""
    seen = []
    for edge in bridge.edges:
        def receive(rows, start=0, original=edge.receive):
            original(rows, start)
            seen.append(perf_counter())
        edge.receive = receive
    return seen


def measure(profile, ids, prompt, chunk, steps):
    service = prepare_profiles([profile])
    try:
        execution = next(iter(service.deployments.values())).execution
        owner = getattr(execution, "_owner").execution
        stages, seen = [stage.placement for stage in owner.stages], watch(owner.bridge)
        (slot,) = execution.state_pool.reserve(1)
        times = {"prefill": [], "decode": []}
        position = 0
        while position < prompt + steps:
            size, kind = (chunk, "prefill") if position < prompt else (1, "decode")
            seen.clear()
            began = perf_counter()
            execution.execute_batch(ExecutionBatch(
                ids[position:position + size], np.arange(position, position + size, dtype=np.int32),
                np.full(size, slot, np.int32), np.ones(size, np.int8) if size == 1 else np.zeros(size, np.int8),
                request_argmax=size == 1, return_scores=False))
            if len(seen) == len(stages) - 1:        # a prompt chunk may still be on its way: not counted then
                times[kind].append([b - a for a, b in zip([began, *seen], seen)])
            position += size
        execution.state_pool.release((slot,))
        layers = [stage.stop_layer - stage.first_layer for stage in stages]
        found = {}
        for index, stage in enumerate(stages[:-1]):
            row = {"decode_layer_s": median(t[index] for t in times["decode"][8:]) / layers[index]}
            if times["prefill"]:
                row["prefill_layer_s_per_1k"] = min(t[index] for t in times["prefill"]) / layers[index] * 1000 / chunk
            found[stage.device_uuid] = {**row, "layers": [stage.first_layer, stage.stop_layer]}
        return found
    finally:
        service.close()


def resolved(profile):
    from shifter.server.launch import _resolve_launches

    return next(iter(_resolve_launches([profile])))[1].configuration["automatic_split"]


def run(order, args):
    """Measure one order of the stages. Returns the rows by device and the backend of each device."""
    ids = np.fromfile(args.fixture, dtype="<i4", count=args.prompt + args.steps)
    profile = load_profile(args.profile)
    if profile.layer_split.stages == "auto":
        chosen = resolved(profile)
        if order:       # layers differ in size, so the planner cuts the opposite order itself: it puts the fastest card last
            cards = [stage["device_uuid"] for stage in chosen["layer_split"]["stages"]]
            offered = {stage["device_uuid"]: stage["vram_limit_gib"] for stage in chosen["layer_split"]["stages"]}
            content = profile.model_dump(exclude_unset=True, mode="json")
            content["layer_split"]["devices"] = [
                {"device_uuid": card, "vram_limit_gib": offered[card], "layer_seconds": 0.001 * (1 + 0.001 * i)}
                for i, card in enumerate(cards)]
            chosen = resolved(type(profile).model_validate(content))
            if [stage["device_uuid"] for stage in chosen["layer_split"]["stages"]] != cards[::-1]:
                raise RuntimeError("the planner did not place the cards in the opposite order")
        content = {**profile.model_dump(exclude_unset=True, mode="json"),
                   "layer_split": chosen["layer_split"], "memory": chosen["memory"]}
    else:
        content = profile.model_dump(exclude_unset=True, mode="json")
    content["speculative"] = {"method": "none"}
    content["scheduling"] = {**content.get("scheduling", {}), "max_sequences": 1, "prefill_chunk_size": args.chunk}
    split = content["layer_split"]
    if order and profile.layer_split.stages != "auto":
        split = reversed_split(split)
    rows = measure(type(profile).model_validate({**content, "layer_split": split}), ids, args.prompt, args.chunk, args.steps)
    return rows, {stage["device_uuid"]: stage["backend"] for stage in split["stages"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("fixture", type=Path, help="little-endian int32 token IDs")
    parser.add_argument("--prompt", type=int, default=2048)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--output", type=Path, help=f"instead of {calibration.default_path()}")
    args = parser.parse_args()
    profile, found, engines_of = load_profile(args.profile), {}, {}
    if profile.layer_split is None:
        parser.error("the profile needs a layer_split over the cards to measure")
    # A process keeps some RAM of its first model (driver and libraries), which can be too much for a second one. This
    # process opens no device before the two are done, because a driver does not survive a fork.
    for order in range(2):
        with ProcessPoolExecutor(1, mp_context=get_context("fork")) as pool:
            rows, engines_of = pool.submit(run, order, args).result()
        for device, row in rows.items():
            if device not in found or row["decode_layer_s"] < found[device]["decode_layer_s"]:
                found[device] = row
            print(json.dumps({"device": device, **row}), flush=True)
    inventory = discover()
    engines = {"cuda": "cuda", "hip": "hip", "sycl": "level_zero"}
    backends = {inventory.resolve(device).key: backend for device, backend in engines_of.items()}
    measured = {}
    for device, row in found.items():
        card = inventory.resolve(device)
        measured[card.view(engines[backends[card.key]]), backends[card.key]] = row
    path = calibration.save(inspect_artifact(Path(profile.model)), measured, args.output)
    print(json.dumps({"saved": str(path), "cards": len(measured)}))


if __name__ == "__main__":
    main()
