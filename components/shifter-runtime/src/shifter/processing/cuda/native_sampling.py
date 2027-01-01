"""Sampling for recipe-owned CUDA scores."""

import secrets
from collections import deque
from threading import Lock

from shifter.processing.sampling import GenerationSampler, verify_along

from .scores import NativeScores, request_region


class NativeSamplerPool:
    """The native samplers of finished requests, for new requests of the same policy: each has buffers of its own.
    Making them for every request costs time in the thread that launches: on HIP a request waits until those of the one before it are freed, and
    on a 5090 about one request in a hundred waited 0.6 to 3.8 s in the driver. `streams` are the streams that all of them share, if they do.

    A request ends in the thread that drops it last, which may be an HTTP thread. A sampler freed there would submit to the card beside the
    thread that launches. So `recycle` only puts it down, without a lock, since the garbage collector may call it anywhere; `take`, which
    the launching thread calls, sorts the samplers in and frees those beyond the capacity."""

    def __init__(self, capacity, streams=None):
        self.streams = streams
        self._capacity = capacity
        self._returned = deque()
        self._idle = []
        self._lock = Lock()
        self._closed = False

    def take(self, policy):
        with self._lock:
            while self._returned:
                self._idle.append(self._returned.popleft())
            surplus = self._idle[:-self._capacity]          # freed when this call ends
            del self._idle[:-self._capacity]
            for i, (kept, native) in enumerate(self._idle):
                if kept == policy:
                    del self._idle[i]
                    return native
        return None

    def recycle(self, policy, native):
        if not self._closed:
            self._returned.append((policy, native))

    def close(self):
        self._closed = True
        self._returned.clear()
        self._idle.clear()


class NativeGenerationSampler(GenerationSampler):
    uses_packed_history = True
    verify_rows = 16            # the widest window it verifies, the pending token included (binding.cpp, kVerifyRows)
    _pool = _sampler = None

    def __init__(self, policy, cuda_graphs, allocation_budget=None, runtime="cuda", pool=None):
        super().__init__(policy)
        self.cuda_graphs = cuda_graphs
        self.runtime = runtime
        self.allocation_budget = allocation_budget
        self._pool = pool

    def __del__(self):
        if self._pool is not None and self._sampler is not None:
            self._pool.recycle(self._pooled_as, self._sampler)

    def _native_for(self, scores):
        p = self.policy
        if self._sampler is None:
            from shifter.recipes.types.native_runtime import native_module

            module = native_module(self.runtime)
            seed = secrets.randbits(64) if p.seed is None else p.seed
            before = (scores.device, scores.shape[-1], 0.0 if self.greedy else p.temperature,
                      min(p.top_k, scores.shape[-1]), p.top_p, p.min_p, p.presence_penalty, p.frequency_penalty)
            after = (self.cuda_graphs, p.repeat_penalty)
            self._pooled_as = before + after
            native = self._pool.take(self._pooled_as) if self._pool is not None else None
            if native is not None:
                native.restart(seed)
            else:
                args = (*before, seed, *after)
                shared = {} if self._pool is None or self._pool.streams is None else {"streams": self._pool.streams}
                with request_region(self.allocation_budget):
                    native = (module.NativeSampler(*args, self.allocation_budget, **shared) if self.allocation_budget is not None
                              else module.NativeSampler(*args))
            self._sampler = native
        return self._sampler

    def sample(self, scores, history):
        native = self._native_for(scores)
        sample = native.sample_packed if getattr(history, "typecode", None) == "i" else native.sample
        return sample(scores.data_ptr(), scores.shape[-1], history,
                      self.policy.repeat_last_n, scores.producer_stream)

    def verify(self, scores, history, proposals, draft_probabilities=None, follow=None):
        if draft_probabilities is not None:
            raise ValueError("the native recipe requires deterministic MTP proposals")
        if follow is not None:
            return verify_along(lambda row, text, chain: self.verify(scores.rows(row, len(chain) + 1), text, chain), history, proposals, follow)
        native = self._native_for(scores)
        args = (scores.data_ptr(), scores.shape[-1])
        tail = (self.policy.repeat_last_n, scores.producer_stream)
        if not proposals:
            return [native.sample(*args, history, *tail, 1)], 0      # the draw of ordinary decoding
        if getattr(history, "typecode", None) == "i":
            return native.verify_packed(*args, proposals, history, *tail)
        return native.verify(*args, list(proposals), history, *tail)

    @staticmethod
    def batch_sample(samplers, scores, histories):
        rows = [scores[i] for i in range(len(samplers))]
        if (any(not isinstance(s, NativeGenerationSampler) for s in samplers)
                or any(not isinstance(row, NativeScores) or not row.producer_stream for row in rows)):
            return None
        first = rows[0]
        if any((row.device, row.producer_stream, row.shape) != (first.device, first.producer_stream, first.shape) for row in rows):
            return None
        native = [s._native_for(row) for s, row in zip(samplers, rows)]
        draw = getattr(type(native[0]), "sample_many", None)        # HIP has it
        if draw is None:
            return None
        most, tokens = type(native[0]).sampled_requests, []
        for i in range(0, len(rows), most):
            part = slice(i, i + most)
            tokens += draw(native[part], [row.data_ptr() for row in rows[part]], first.shape[-1], histories[part],
                           [s.policy.repeat_last_n for s in samplers[part]], first.producer_stream)
        return tokens

    @staticmethod
    def batch_verify(samplers, verifications, histories, proposals):
        scores = [v.scores for v in verifications]
        if (any(not isinstance(s, NativeGenerationSampler) for s in samplers)
                or any(p.draft_probabilities is not None or not p.tokens for p in proposals)
                or any(not isinstance(v, NativeScores) for v in scores)):
            return None
        first = scores[0]
        if any((v.device, v.producer_stream, v.shape) !=
               (first.device, first.producer_stream, first.shape) for v in scores):
            return None
        native = [s._native_for(v) for s, v in zip(samplers, scores)]
        if any(s.route != native[0].route for s in native):
            return None
        from shifter.recipes.types.native_runtime import native_module

        results = native_module(samplers[0].runtime).NativeSampler.verify_many(
            native, [v.data_ptr() for v in scores], first.shape[-1],
            [list(p.tokens) for p in proposals], histories,
            [s.policy.repeat_last_n for s in samplers], first.producer_stream,
        )
        # Together they were verified as lines. A draft tree goes on where a branch of its own holds the drawn token.
        return [result if not getattr(p, "tree", 0) else
                verify_along(lambda row, text, chain: s.verify(v.rows(row, len(chain) + 1), text, chain), history, list(p.tokens), p.follow, first=result)
                for s, v, history, p, result in zip(samplers, scores, histories, proposals, results, strict=True)]
