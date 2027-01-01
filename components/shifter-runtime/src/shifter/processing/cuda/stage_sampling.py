"""Sampling for a layer split whose last stage is on CUDA: its scores may be on that GPU or in host memory."""

from shifter.processing.sampling import GenerationSampler

from .native_sampling import NativeGenerationSampler
from .scores import NativeScores


class StageSampler(NativeGenerationSampler):
    def sample(self, scores, history):
        if isinstance(scores, NativeScores):
            return super().sample(scores, history)
        return GenerationSampler.sample(self, scores, history)
