#!/usr/bin/env python3
"""Every token a served model draws, checked against the exact probabilities of the row it was drawn from.

Comparing speculation with ordinary decode mixes two things: the sampler, and scores that depend on the shape of a pass.
Here the sampler's own input is read back, so shapes do not matter. Given its row and history, a draw must follow the
request's policy, whatever was drafted. That gives four checks for each policy and each place in a window:
- the draws are uniform on the scale of their row's cumulative probabilities;
- a proposal is kept as often as its probability says;
- no draw lies outside the policy's support;
- requests that agree in every token and in the shape of every pass so far get bit-identical rows, so nothing that was
  drafted later or belongs to a neighbour reaches a row.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import blake2b
import json
from math import erfc, sqrt
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pass_shapes import Passes  # noqa: E402
from serving_probe import Client  # noqa: E402
from shifter.configuration import load_profile  # noqa: E402
from shifter.processing.sampling import CandidateScores, GenerationSampler  # noqa: E402
from shifter.server.launch import prepare_profiles  # noqa: E402

CASES = {
    "temperature 1": {"temperature": 1.0, "top_k": 0, "top_p": 1.0},
    "temperature 0.7, top_p 0.9": {"temperature": 0.7, "top_k": 0, "top_p": 0.9},
    "top_k 20": {"temperature": 0.6, "top_k": 20, "top_p": 0.95},
    "penalties": {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "presence_penalty": 1.0, "frequency_penalty": 0.5},
}
BINS = 20


def probabilities(row, history, policy, penalized=False):
    """The policy written independently of the samplers, in double precision."""
    row = np.array(row, dtype=np.float64)
    window = history if policy.repeat_last_n == -1 else history[-policy.repeat_last_n:] if policy.repeat_last_n else ()
    if len(window) and not penalized:
        ids, counts = np.unique(np.asarray(window, dtype=np.int64), return_counts=True)
        if policy.repeat_penalty != 1:
            row[ids] = np.where(row[ids] < 0, row[ids] * policy.repeat_penalty, row[ids] / policy.repeat_penalty)
        row[ids] -= policy.presence_penalty + policy.frequency_penalty * counts
    row /= policy.temperature
    if 0 < policy.top_k < row.size:
        # Equal scores at the edge: either may be in, so all stay and the support check cannot misfire.
        row[row < np.partition(row, -policy.top_k)[-policy.top_k]] = -np.inf
    p = np.exp(row - row.max())
    p /= p.sum()
    if policy.min_p:
        p[p < p.max() * policy.min_p] = 0
        p /= p.sum()
    if policy.top_p < 1:
        order = np.argsort(-p, kind="stable")
        ordered = p[order]
        p[order[np.cumsum(ordered) - ordered >= policy.top_p]] = 0
        p /= p.sum()
    return p


def upper_tail(statistic, freedom):
    """Probability of a larger chi-square (Wilson-Hilferty)."""
    z = ((statistic / freedom) ** (1 / 3) - (1 - 2 / (9 * freedom))) / sqrt(2 / (9 * freedom))
    return erfc(z / sqrt(2)) / 2


class Calibration:
    """Collects draws by policy and place in the window ("prompt", "step" without a window, 0, 1, ...)."""

    def __init__(self, seed=1):
        self.random = np.random.default_rng(seed)       # splits a token's own share of the scale; not the sampler's
        self.places, self.outside = defaultdict(lambda: [[], [], []]), 0

    def add(self, case, place, p, token, proposal=None):
        scale, kept, chance = self.places[case, place]
        self.outside += not p[token] > 0
        scale.append(p[:token].sum() + self.random.random() * p[token])
        if proposal is not None:
            kept.append(token == proposal)
            chance.append(p[proposal])

    def report(self, least):
        rows = []
        for (case, place), (scale, kept, chance) in sorted(self.places.items(), key=str):
            row = {"case": case, "place": place, "draws": len(scale)}
            if len(scale) >= 10 * BINS:
                counts = np.histogram(scale, BINS, (0, 1 + 1e-9))[0]
                expected = len(scale) / BINS
                row["chi2"] = round(float(((counts - expected) ** 2 / expected).sum()), 1)       # about BINS - 1
                row["p uniform"] = upper_tail(row["chi2"], BINS - 1)
            spread = sqrt(sum(c * (1 - c) for c in chance))
            if spread >= 3:
                z = (sum(kept) - sum(chance)) / spread
                row.update({"kept": sum(kept), "expected": round(float(sum(chance)), 1), "+-": round(spread, 1),
                            "p kept": erfc(abs(z) / sqrt(2))})
            tested = [row[name] for name in ("p uniform", "p kept") if name in row]
            row["passed"] = None if not tested else bool(min(tested) >= least)
            rows.append({key: float(f"{value:.3g}") if key.startswith("p ") else value for key, value in row.items()})
        return rows


class DeviceRows:
    """Score rows of a CUDA stage, read in the order of the stream that writes them."""

    def __init__(self):
        self.cuda, self.contexts = ctypes.CDLL("libcuda.so.1"), {}
        self.call("cuInit", 0)

    def call(self, name, *args):
        status = getattr(self.cuda, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned {status}")

    def __call__(self, scores):
        if scores.device not in self.contexts:
            device, context = ctypes.c_int(), ctypes.c_void_p()
            self.call("cuDeviceGet", ctypes.byref(device), int(scores.device))
            self.call("cuDevicePrimaryCtxRetain", ctypes.byref(context), device)
            self.contexts[scores.device] = context
        rows = np.empty(scores.shape, np.uint16)
        stream = ctypes.c_void_p(scores.producer_stream)
        self.call("cuCtxPushCurrent_v2", self.contexts[scores.device])
        try:
            self.call("cuMemcpyDtoHAsync_v2", ctypes.c_void_p(rows.ctypes.data), ctypes.c_uint64(scores.data_ptr()),
                      ctypes.c_size_t(rows.nbytes), stream)
            self.call("cuStreamSynchronize", stream)
        finally:
            self.call("cuCtxPopCurrent", ctypes.byref(ctypes.c_void_p()))
        return rows


def widened(row):
    """BF16 bits, or FP32, as FP32."""
    return (row.astype(np.uint32) << 16).view(np.float32) if row.dtype == np.uint16 else np.asarray(row, np.float32)


class WholePasses(Passes):
    """Also the size of the whole pass and the request's place in it: every stage groups the windows by its own limit.
    Slots are used again while this watches, so a request is known by its start, which no other request ever reaches."""
    starts = ()

    def note(self, slots, positions, width, count, kind="window"):
        for slot, position in zip(slots, positions):
            if position in self.starts:
                self.at.pop(slot, None)
                self.shapes.pop(position, None)
        super().note(slots, positions, width, count, kind)
        for i, (slot, position) in enumerate(zip(slots, positions)):
            own = self.shapes[self.at[slot][0]]
            for row in range(width):
                own[position + row] += (len(slots), i)


class Watch:
    """Stands between the scheduler and the samplers."""

    def __init__(self, vocabulary):
        from shifter.processing.cuda import native_sampling
        self.vocabulary, self.calibration, self.device = vocabulary, Calibration(), None
        self.case, self.passes, self.prompts = None, None, {}       # prompts: seed -> length of its prompt
        self.first, self.seen, self.compared, self.different, self.examples = {}, {}, 0, 0, []
        native, host = native_sampling.NativeGenerationSampler, GenerationSampler
        sample, verify, many = native.sample, native.verify, native.batch_verify
        host_sample, host_verify = host.sample, host.verify

        def one(original):
            def run(sampler, scores, history):
                rows = self.read(scores)
                rows, before = rows.reshape(1, -1), list(history)
                token = original(sampler, scores, history)
                self.note(sampler, rows, before, (), [token], "step")
                return token
            return run

        def window(original):
            def run(sampler, scores, history, proposals, draft_probabilities=None):
                rows, before = self.read(scores), list(history)
                committed, accepted = original(sampler, scores, history, proposals, draft_probabilities)
                self.note(sampler, rows, before, proposals, committed)
                return committed, accepted
            return run

        def batch(samplers, verifications, histories, proposals):
            rows = [self.read(v.scores) for v in verifications]
            before = [list(history) for history in histories]
            results = many(samplers, verifications, histories, proposals)
            if results is not None:
                for sampler, row, history, proposal, (committed, _) in zip(samplers, rows, before, proposals, results):
                    self.note(sampler, row, history, proposal.tokens, committed)
            return results

        native.sample, native.verify, native.batch_verify = one(sample), window(verify), staticmethod(batch)
        host.sample, host.verify = one(host_sample), window(host_verify)

    def read(self, scores):
        if self.case is None:
            return np.empty((1, 0), np.float32)
        if isinstance(scores, CandidateScores):
            rows = np.full((len(scores), self.vocabulary), -np.inf, np.float32)
            np.put_along_axis(rows, np.asarray(scores.ids, dtype=np.int64), np.asarray(scores.values), axis=1)
            return rows
        if hasattr(scores, "producer_stream"):
            self.device = self.device or DeviceRows()
            return self.device(scores)
        return np.array(scores)

    def note(self, sampler, rows, history, proposals, committed, place=None):
        if self.case is None:
            return
        policy, start = sampler.policy, self.prompts[sampler.policy.seed]
        penalized = rows.dtype == np.float32 and bool(np.isneginf(rows[0]).any())
        shapes = self.passes.shapes.get(start, {}) if self.passes else {}
        for i, token in enumerate(committed):
            context = [*history, *committed[:i]]
            digest = blake2b(rows[i].tobytes(), digest_size=12).digest()
            if len(context) == start:
                self.first[policy.seed] = digest
            if self.passes:
                key = (tuple(context[start:]), self.first.get(policy.seed), start,
                       tuple(shapes.get(position) for position in range(start, len(context))))
                self.compared += key in self.seen
                if self.seen.setdefault(key, digest) != digest:
                    self.different += 1
                    self.examples.append({"tokens": key[0], "shapes": key[3], "prompt": start})
            p = probabilities(widened(rows[i]), context, policy, penalized)
            self.calibration.add(self.case, "prompt" if len(context) == start else place or i, p, token,
                                 proposals[i] if i < len(proposals) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--prompt", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=600, help="requests of each policy")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--least", type=float, default=1e-4, help="smallest accepted probability of one test")
    parser.add_argument("--first-seed", type=int, default=0, help="repeat a run with other random numbers")
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    args = parser.parse_args()
    ids, profile = np.fromfile(args.fixture, dtype="<i4", count=args.prompt), load_profile(args.profile)
    service = prepare_profiles([profile])
    try:
        name, deployment = next(iter(service.deployments.items()))
        width = profile.scheduling.get("max_sequences")
        width = width if isinstance(width, int) else 1
        execution = deployment.execution._owner.execution
        watch = Watch(int(execution.vocabulary))
        bridge = getattr(execution, "bridge", None)
        watch.passes = WholePasses(bridge) if hasattr(bridge, "verify_slots") else None
        apart = args.tokens + 16                        # farther than a request and its last window reach
        clients = [Client(service, name, ids[apart * i:], args.tokens) for i in range(width)]
        if watch.passes:
            watch.passes.starts = {len(client.ids) for client in clients}
        seed = args.first_seed
        for case, options in ((case, CASES[case]) for case in args.cases):
            base, watch.case = seed, case
            watch.prompts = {base + n: len(clients[n % width].ids) for n in range(args.seeds)}

            def ask(i):
                for n in range(i, args.seeds, width):
                    clients[i].ask(seed=base + n, **options)
            with ThreadPoolExecutor(width) as pool:
                list(pool.map(ask, range(width)))
            seed += args.seeds
        watch.case = None
        report = getattr(deployment.execution, "speculative_statistics", None)
        print(json.dumps({"speculation": report() if report else None}, default=str), flush=True)
    finally:
        service.close()
    rows = watch.calibration.report(args.least)
    for row in rows:
        print(json.dumps(row), flush=True)
    tested = [row for row in rows if row["passed"] is not None]
    # A probe that saw no draws or never saw the same context twice proves nothing.
    failed = sum(not row["passed"] for row in tested) + bool(watch.calibration.outside) + bool(watch.different) + (not tested)
    failed += watch.passes is not None and not watch.compared
    print(json.dumps({"outside the support": watch.calibration.outside, "same context and shapes": watch.compared,
                      "of these with other rows": watch.different}), flush=True)
    for example in watch.examples[:12]:
        print(json.dumps({"other row": example}), flush=True)
    print(json.dumps({"failed": int(failed)}), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
