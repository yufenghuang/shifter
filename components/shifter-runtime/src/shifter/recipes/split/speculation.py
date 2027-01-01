"""Speculation on a layer split: what each engine can verify, and the bound result. The model declares its drafters (`model.Drafting`).

Preparation answers three questions separately: which card drafts (`place_drafter`), whether every stage can verify the
windows (`verifier`), and which stages supply the drafter's features (`FeatureCollector`).
"""
import sys

from shifter.configuration import sycl as sycl_config
from shifter.recipes.drafting import NoDrafter, StagedRoundCost, VerifierCapability
from shifter.recipes.features import FeatureCollector
from shifter.recipes.proposals import measured_width
from shifter.recipes.speculation import AdaptiveDepthSpeculation
from shifter.recipes.staged_speculation import SpeculativeStagedExecution
from shifter.recipes.types.native_runtime import TRAITS, device_uuids
from shifter.runtime.cleanup import Resources

BACKENDS = ("cuda", "hip", "sycl")
MAX_SEQUENCES = 32
VERIFY_ROWS = 8         # of one pass over several sequences where experts are staged; `pass_rows` with all of them on the card


def pass_rows(drafting, backend, resident):
    """Rows of one pass over several sequences on a stage of this engine."""
    return drafting.rounds(backend).pass_rows if resident and drafting is not None else VERIFY_ROWS


def shared_width(drafting, declaration, card, placements, overlapped, resident=True):
    """The rule for the width of a round that several sequences share, on these stages. None without a drafter of this engine's, or without costs
    that hold there (`measured_width`)."""
    method, drafts = declaration.method, drafting.rounds(card.backend).costs
    if method not in drafts:
        return None
    layers = placements[-1].stop_layer
    stages = tuple((drafting.rounds(stage.backend).costs[method], (stage.stop_layer - stage.first_layer) / layers) for stage in placements)
    owner = next((i for i, stage in enumerate(placements) if stage.device_uuid == card.device), None)
    return measured_width(StagedRoundCost(stages, drafts[method], owner, overlapped), resident, may_skip=not overlapped)


def verifier(drafting, backend, share=1.0, resident=False, final=True):
    """What a stage with ``share`` of the layers can verify on this engine. ``resident``: every expert is on the card."""
    rounds = drafting.rounds(backend)
    window = rounds.window if resident else min(rounds.window, VERIFY_ROWS)     # the wide expert kernels read experts on the card
    if final and TRAITS[backend].device_sampling:                             # its scores stay on the device, for the native sampler
        from shifter.processing.cuda.native_sampling import NativeGenerationSampler

        window = min(window, NativeGenerationSampler.verify_rows)
    return VerifierCapability(
        rows=pass_rows(drafting, backend, resident), window=window, sequences=MAX_SEQUENCES, recovery=rounds.recovery,
        sampled_window=drafting.sampled_window if final and not TRAITS[backend].device_sampling else None,         # whole score rows cross to the host
        round_ms={rows: ms * share for rows, ms in rounds.verify_ms.items()} if resident and rounds.verify_ms else None)


def draft_ms(drafting, declaration, card):
    """The draft a round of supplied tokens saves, as the drafter's engine measured it. No measurement gives no credit."""
    return drafting.rounds(card.backend).drafts(declaration.method, declaration.needs.max_window)


def declare_to_cuda(card, ledger):
    """Tell the CUDA ledgers of an NVIDIA card what a SYCL drafter may hold there. They measure the whole card, and would
    otherwise charge the drafter's memory to the CUDA stage as well. The drafter's limit came out of the stage's, and it
    allocates more once several sequences draft, so its limit counts and not what it holds now."""
    if card.backend != "cuda" or ledger is None or "shifter._cuda" not in sys.modules:
        return None
    ordinal = device_uuids("cuda").index(card.device)
    return sys.modules["shifter._cuda"].ExternalDeviceMemory(ordinal, ledger.limit)


class SpeculativeStages(SpeculativeStagedExecution):
    ledger = None       # counts the memory of a drafter with weights of its own

    def __init__(self, *args, speculation, adaptive, account=None, **kwargs):
        super().__init__(*args, **kwargs)
        drafting = speculation["drafting"]
        self.device_scores = hasattr(self.stages[-1].program, "_allocation_budget")     # native; else FP32 rows on the host
        if self.device_scores:
            self.create_sampler = self._device_sampler
            pool = self.stages[-1].prepared.execution._score_pool
            pool.reserve(max(self.capacity * speculation["declaration"].needs.max_window, speculation["supplied"]), 2)    # two rounds overlap
        declaration, card = speculation["declaration"], speculation["card"]
        self.placed_drafter = {"method": declaration.method, "device": card.device, "backend": card.backend}
        needs, depth, supplied = declaration.needs, declaration.needs.max_window - 1, speculation["supplied"]
        window = max(needs.max_window, supplied)        # the widest of one sequence, whoever proposes it
        with Resources() as parts:
            self.reserve_host_scores(account, needs.max_window, supplied)
            parts.callback(self.release_host_scores)
            features = None
            if needs.features is not None:
                features = FeatureCollector(needs.features, [stage.placement for stage in self.stages],
                                            list(self.bridge.stages), self.capacity, window, account)
                parts.callback(features.close)
            if declaration.method == "lookup":
                drafter = NoDrafter()
            else:
                drafter, self.ledger = drafting.drafter(self, declaration, card, features, depth, speculation, window)
            parts.callback(drafter.close)
            if getattr(drafter, "reservation", None) is None:        # the native drafter is on those ledgers
                self._external = declare_to_cuda(card, self.ledger)
            for stage in self.stages:
                prepare = getattr(stage.program, "prepare_windows", None)       # the native engine records a window's rows without it
                if prepare is not None:
                    prepare(max(depth + 2, supplied))
            parts.keep()
        if speculation["rows"]:         # a fixed width holds for a drafter that knows nothing of it too
            depth = min(depth, speculation["rows"] - 1)
        self.speculate(drafter, depth, features=features, overlap=sycl_config.overrides.overlap_rounds,
                       transaction=AdaptiveDepthSpeculation, method=declaration.method, adaptive_depth=adaptive, trial_depths=drafting.trial_depths,
                       external=speculation["external"])
        rule = shared_width(drafting, declaration, card, [stage.placement for stage in self.stages], self.program.overlapped, speculation["resident"])
        if rule is not None and hasattr(drafter, "share"):
            drafter.share(rule)             # it knows more about the coming draft than the rounds before
        elif rule is not None:
            rule.fixed = 0 if declaration.settings["adaptive"] else depth
            self.speculation.width_rule = rule
        if declaration.method == "lookup":      # ordinary steps, with rounds of copies between them
            self.verifier, self.speculation = self.speculation, None

    def _device_sampler(self, policy):
        from shifter.processing.cuda.stage_sampling import StageSampler

        return StageSampler(policy, False, self.stages[-1].program._allocation_budget, self.stages[-1].placement.backend)

    def _score_buffer(self, count):
        return self.stages[-1].prepared.execution._score_buffer(count)

    def capabilities(self, mode):
        return {**super().capabilities(mode), "drafter": self.placed_drafter}

    def drafter_record(self):
        drafter = self.program.drafter
        return {**(drafter.described() if hasattr(drafter, "described") else getattr(drafter, "record", {})), "api": self.placed_drafter["backend"],
                "device_uuid": self.placed_drafter["device"], "device": self.placed_drafter["backend"]}

    def speculative_statistics(self):
        statistics = super().speculative_statistics()
        if self.ledger is not None:
            statistics["drafter_memory"] = {"used": self.ledger.used, "limit": self.ledger.limit}
        return statistics

    def close(self):
        self._external = None
        super().close()
