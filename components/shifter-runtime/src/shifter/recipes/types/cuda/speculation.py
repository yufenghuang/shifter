"""The CUDA side of speculative rounds: native calls that draft and verify on one stream and score into device memory."""
from shifter.recipes.speculation import BatchedSpeculation, SerialSpeculation, SpeculationSession, _program

MtpSession = SpeculationSession


class NativeRounds:
    """Mixed in before a class of `shifter.recipes.speculation`, for an execution with ``device_scores``."""

    def _draft_and_verify_one(self, session, count):
        native = getattr(_program(self.backend), "draft_verify", None)
        if not getattr(self.backend, "device_scores", False) or not callable(native):
            return None
        scores = self.backend._score_buffer(count + 1)          # drafting launches verification: no host round trip between them
        tokens = native(session.slot, int(session.pending), count, scores.data_ptr())
        return tokens, scores.prefix(len(tokens) + 1, scores.shape[-1])

    def _draft_and_verify(self, combined, slots, pending, count):
        if not getattr(self.backend, "device_scores", False):
            return super()._draft_and_verify(combined, slots, pending, count)
        scores = self.backend._score_buffer(len(slots) * (count + 1))
        drafts, _ = combined(slots, pending, count, scores.data_ptr(), self.backend.score_consumer_stream(scores))
        return drafts, scores.view(len(slots), count + 1, self.backend.vocabulary)


class SerialMtpExecution(NativeRounds, SerialSpeculation):
    pass


class MtpExecution(NativeRounds, BatchedSpeculation):
    pass
