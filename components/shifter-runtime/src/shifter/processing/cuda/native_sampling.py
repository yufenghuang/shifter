"""Sampling for recipe-owned CUDA scores."""

import secrets

from shifter.processing.sampling import GenerationSampler

from .scores import NativeScores


class NativeGenerationSampler(GenerationSampler):
    uses_packed_history = True

    def __init__(self, policy, cuda_graphs, allocation_budget=None):
        super().__init__(policy)
        self.cuda_graphs = cuda_graphs
        self._sampler = None
        self.allocation_budget = allocation_budget

    def _native_for(self, scores):
        p = self.policy
        if self._sampler is None:
            from shifter import _cuda

            seed = secrets.randbits(64) if p.seed is None else p.seed
            args = (
                scores.device, scores.shape[-1], 0.0 if self.greedy else p.temperature,
                min(p.top_k, scores.shape[-1]), p.top_p, p.min_p, p.presence_penalty,
                p.frequency_penalty, seed, self.cuda_graphs, p.repeat_penalty,
            )
            self._sampler = (_cuda.NativeSampler(*args, self.allocation_budget) if self.allocation_budget is not None
                             else _cuda.NativeSampler(*args))
        return self._sampler

    def sample(self, scores, history):
        native = self._native_for(scores)
        sample = native.sample_packed if getattr(history, "typecode", None) == "i" else native.sample
        return sample(scores.data_ptr(), scores.shape[-1], history,
                      self.policy.repeat_last_n, scores.producer_stream)

    def verify(self, scores, history, proposals, draft_probabilities=None):
        if draft_probabilities is not None:
            raise ValueError("the native CUDA recipe requires deterministic MTP proposals")
        native = self._native_for(scores)
        args = (scores.data_ptr(), scores.shape[-1])
        tail = (self.policy.repeat_last_n, scores.producer_stream)
        if not proposals:
            return [native.sample(*args, history, *tail, 4)], 0
        if getattr(history, "typecode", None) == "i":
            return native.verify_packed(*args, proposals, history, *tail)
        return native.verify(*args, list(proposals), history, *tail)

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
        from shifter import _cuda

        return _cuda.NativeSampler.verify_many(
            native, [v.data_ptr() for v in scores], first.shape[-1],
            [list(p.tokens) for p in proposals], histories,
            [s.policy.repeat_last_n for s in samplers], first.producer_stream,
        )
