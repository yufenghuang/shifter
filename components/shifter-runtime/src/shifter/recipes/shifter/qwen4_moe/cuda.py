"""Text recipe and serving adapter of Qwen4 MoE on its native program (CUDA here, HIP in `hip.py`)."""
import json
import logging
from threading import RLock
from time import perf_counter

import numpy as np

from shifter.recipes.draft_head import describe
from shifter.processing.cuda.native_sampling import NativeGenerationSampler, NativeSamplerPool
from shifter.processing.cuda.scores import REQUEST_REGION, NativeScorePool, request_region
from shifter.recipes.contracts import RecipePlan, StepResult, requested_context, requested_sequences, require_shapes
from shifter.recipes.contracts import SequenceCheckpoint
from shifter.recipes.drafting import RoundCost, VerifierCapability, common_verification
from shifter.recipes.kernel_report import KernelReport, by_device
from shifter.recipes.shifter.qwen4_moe.draft_head import DraftHead, base_vocabulary, output_head_bits
from shifter.recipes.shifter.qwen4_moe.precision import Able, resolve as resolve_precision
from shifter.recipes.shifter.qwen4_moe.speculative import TRIAL_DEPTHS, resolve as resolve_speculation
from shifter.recipes.stages import StagePlacement
from shifter.recipes.prepared import SharedPreparedRecipe
from shifter.recipes.proposals import measured_width
from shifter.recipes.types.cuda.execution import SequenceResources
from shifter.recipes.speculation import AdaptiveDepthSpeculation
from shifter.recipes.types.cuda.speculation import MtpExecution, NativeRounds, SerialMtpExecution
from shifter.weights.adapters.ggml_qwen4 import PROFILE
from shifter.recipes.types.host import cpu_team

from shifter.recipes.types.memory.cache_arbitration import NATIVE, RESIDENT, CacheLoans, adapt_rounds
from shifter.recipes.types.memory.offload import configure_cuda_residency, offload_parameters
from shifter.recipes.types.native_runtime import DRIVER_BYTES, VENDORS, device_uuids, native_module, producer_stream
from shifter.runtime.cleanup import or_return
from shifter.runtime.memory import MemoryLimitError


logger = logging.getLogger(__name__)


class Qwen4BatchedMtp(NativeRounds, AdaptiveDepthSpeculation):
    """Choose the draft length from measured token throughput for each batch size."""


def set_media(program, slot, media):
    """Give a native program the images of a slot's prompt (`PromptMedia`), or None to end them."""
    if media is None:
        program.set_media(slot, np.empty((0, 3), np.int32), [])
    else:
        program.set_media(slot, media.positions, [(span.start, np.ascontiguousarray(span.rows)) for span in media.spans])


class Qwen4SequenceResources(SequenceResources):
    """Account for each admitted request's remaining KV demand against the shared pool."""

    def __init__(self, execution, capacity, context_size, batch_size):
        super().__init__(execution, capacity, context_size, batch_size)
        self._page_limits = {}
        self._index_limits = {}

    @property
    def checkpoint_byte_budget(self):
        return self.program.checkpoint_byte_budget

    def checkpoint_bytes(self, slot):
        with self._lock:
            return self.program.program.checkpoint_bytes(slot)

    def snapshot(self, slot):
        with self._lock:
            checkpoint = self.program.program.snapshot(slot, self.checkpoint_byte_budget)
            return SequenceCheckpoint.of(checkpoint, self.program.speculative_program, slot) if checkpoint.position else None

    def restore(self, slot, checkpoint):
        with self._lock:
            self.program.program.restore(slot, checkpoint.target)
            checkpoint.resume(self.program.speculative_program, slot)

    def can_park_for(self, slot, tokens):
        execution = self.program
        if not execution.preempt or slot not in self._page_limits:
            return False
        program = execution.program
        length = min(tokens + execution.mtp_depth, self.context_size)
        needed = program.kv_pages_needed(length)
        with self._lock:
            other = sum(
                max(0, pages - program.slot_kv_pages(current)[0])
                for current, pages in self._page_limits.items() if current != slot
            )
            released = program.slot_kv_pages(slot)[1]
            return (needed + other <= program.free_kv_pages + released
                    and self._index_fits(program.index_bytes_needed(length), exclude=slot))

    def _index_fits(self, needed, exclude=None):
        # A fused sparse verifier can pad every participating lane to its longest
        # row. Reserve that bound across admitted lanes before publishing a lease.
        demands = [needed, *(size for slot, size in self._index_limits.items() if slot != exclude)]
        return not self.program.program.index_shortfall(max(demands), len(demands))

    def attach_media(self, slot, media):
        with self._lock:
            set_media(self.program.program, slot, media)

    def reserve_request(self, tokens):
        execution = self.program
        program = execution.program
        length = min(tokens + execution.mtp_depth, self.context_size)
        limit = program.kv_pages_needed(length)
        index = program.index_bytes_needed(length)
        if limit > program.kv_pages:
            raise ValueError('Qwen4 request exceeds the available KV page pool')
        with self._lock:
            remaining = sum(
                max(0, pages - program.slot_kv_pages(slot)[0])
                for slot, pages in self._page_limits.items()
            )
            if limit + remaining > program.free_kv_pages:
                return []
            if not self._index_fits(index):
                if not self._index_limits:
                    raise ValueError('Qwen4 request exceeds the available resident index budget')
                return []
            slots = super().reserve(1)
            if slots:
                with or_return(self.release, slots):
                    self._page_limits[slots[0]] = limit
                    self._index_limits[slots[0]] = index
                    if execution.arbitration is not None:
                        execution.arbitration.admitted(length)
            return slots

    def release(self, slots):
        slots = tuple(slots)
        with self._lock:
            try:
                super().release(slots)
            finally:
                for slot in slots:          # one that could not be released keeps its pages, so its promise stays too
                    if slot not in self._live:
                        self._page_limits.pop(slot, None)
                        self._index_limits.pop(slot, None)


EXPERT_CACHE = 'expert cache'
# Prompt lookup: the most rows of a window of supplied tokens, with the pending token, and what a round of so many rows takes
# with every expert on the card.
SUPPLIED_ROWS = 32
REQUEST_BUFFERS = 32 << 20  # device memory a first request makes beside the program's: the scores of its windows, a sampler's scratch and controls


def draft_vocabulary(path):
    """The shared draft head's plan and base vocabulary for a model file."""
    from .cuda_block_drafter import HostRows

    rows = HostRows(path)
    plan = DraftHead.resolve(None, rows.config['vocab_size'])
    return plan, base_vocabulary(rows, rows.config['vocab_size'], plan.tokens)


def mtp_head_record(rows, vocabulary):
    """The tokens a draft step scores. The native engine has 0 `rows` where it drafts with the whole output head."""
    rows = int(rows) or int(vocabulary)
    return {'head': 'all tokens' if rows == vocabulary else f'{rows:,} frequent tokens', 'candidates': rows}




def _blocks(size):
    """a multiple of 512"""
    return size > 0 and size % 512 == 0


def _expert_ids(count):
    """at most 256, so that an expert's number fits a byte"""
    return 0 < count <= 256


# The dimensions that the CUDA and HIP kernels take; the program checks what depends on several of them (native/config.cpp). HIP's fused
# pass takes fewer, and leaves other models to the general kernels (hip_native/execution/layers.cpp).
KERNEL_SHAPES = {"hidden_size": _blocks, "moe_intermediate_size": _blocks, "num_experts": _expert_ids, "hc_count": 4, "ngram_size": 3,
                 "linear_conv_kernel_dim": 4, "indexer_head_dim": 128, "indexer_n_heads": 4, "indexer_kv_heads": 1}
VERIFIED_ROWS = 8           # of the window that the native batched verifier is prepared for, whoever proposes it
VERIFY_MS = {1: 7.8, 2: 8.3, 4: 9.9, 8: 11.7, 16: 17.3, 32: 26.8}       # measured 2026-12-26 with every expert on the card
DRAFT_MS = {'dflash2': 1.1}       # not measured for MTP: a copy gets no credit for the draft it saves


def supplied_windows(rows, resident, method=None, verify_ms=VERIFY_MS, draft_ms=DRAFT_MS):
    """The windows of supplied tokens one card takes. Its scores stay on the device, so the native sampler decides every one of
    them, greedy ones too, and its width counts as much as the program's."""
    program = VerifierCapability(rows=rows, window=rows, round_ms=verify_ms if resident else None)
    sampler = VerifierCapability(rows=rows, window=NativeGenerationSampler.verify_rows, round_ms={1: 0.0} if resident else None)
    return common_verification([program, sampler], draft_ms.get(method, 0.0) if resident else 0.0)


def recipe_costs(plan):
    """What verifying rows and drafting cost on the plan's cards: the recipe's own measurements where they hold, those of its narrow pass."""
    if plan.configuration.get('pass_rows'):
        return plan.recipe.verify_ms, plan.recipe.draft_ms
    return VERIFY_MS, DRAFT_MS


class Qwen4Execution:
    def __init__(self, plan, program):
        self.device_input_bytes = 0
        self.strict_partial = False
        self.arbitration = None     # the shared arbiter over the expert tier and the KV cache
        config = plan.configuration
        self._device = config['device']
        self._runtime = plan.runtime_type
        pinned = config['tuning_pins']
        g4 = config['g4_sliced_columns']
        narrow_moe = config['narrow_moe_columns']
        self.dispatch = {
            'ceiling': config['capability_ceiling'] or None,
            'g4_sliced': {
                'binding': 'packed-g4-a16-sliced',
                'layout': 'row-major',
                'phase': ['prefill', 'decode', 'verify'] if config['row_exact'] else ['prefill', 'verify'],
                'columns': [1 if config['row_exact'] else 2, g4] if g4 >= 2 else [],
                'source': 'profile' if 'g4_sliced_columns' in pinned else 'default',
            },
            'narrow_moe': {
                'binding': 'packed-moe-a16',
                'layout': 'packed experts',
                'phase': ['prefill', 'decode', 'verify'],
                'max_columns': narrow_moe,
                'source': 'profile' if 'narrow_moe_columns' in pinned else 'default',
            },
            'expert_adapt_rounds': config['expert_adapt_rounds'],
        }
        if 'submission_used' in config:
            self.dispatch['submission'] = config['submission_used']
        if config.get('qsa_pin_refused'):
            self.dispatch['qsa_pin_refusal'] = {
                'requested': 'shape-flexible-paged', 'effective': 'tuned-paged',
                'reason': 'incompatible-kv-format',
            }
        self.program = program
        self.work_mark = program.work_mark
        self.context_size = plan.configuration['context_size']
        self.checkpoint_byte_budget = plan.configuration.get('prefix_cache_mib', 256) << 20
        self.preempt = plan.configuration.get('preempt', False)
        self.expert_placement = plan.configuration.get('expert_placement')
        self.batch_size = plan.configuration['batch_size']
        self.graphs = plan.configuration['cuda_graphs'] and not program.experts_file_backed
        self.kv_dtype = plan.configuration['kv_dtype']
        self.indexer_dtype = plan.configuration['indexer_dtype']
        self.prefill_arithmetic = plan.configuration['prefill_arithmetic']
        self.decode_arithmetic = plan.configuration['decode_arithmetic']
        self.output_capacity = plan.configuration['output_capacity']
        self.vocabulary = program.vocabulary
        self.directory = plan.configuration['artifact_path']
        from shifter.weights.adapters.ggml_qwen4 import reader_for

        reader = reader_for(self.directory)
        kv = reader.kv
        self.eos = {kv["tokenizer.ggml.eos_token_id"], kv["qwen4exp.ple.eos_token_id"]}
        self._tokenizer = None
        self.capacity = plan.configuration['capacity']
        self.leased = set()
        self._lock = RLock()
        self.resources = Qwen4SequenceResources(self, self.capacity, self.context_size, self.batch_size)
        self.resources._lock = self._lock
        self.resources.prefill_chunk_hint = program.prefill_chunk_hint if plan.configuration.get('auto_prefill') else 0
        self.closed = False
        self.mtp_depth = plan.configuration['mtp_depth']
        rows = program.proposal_rows if self.mtp_depth else 0
        self.head_record = (describe(DraftHead.resolve(rows, self.vocabulary), output_head_bits(reader.config))
                            if rows and plan.configuration['mtp_draft_head'] == 'shared' else mtp_head_record(rows, self.vocabulary))
        # HIP narrow_pass 2: a lone sequence's step takes the batch path, whose kernels overlap as links of a chain.
        self.chained_steps = plan.configuration.get('narrow_pass', 0) > 1 and plan.configuration['row_exact'] and not self.mtp_depth
        # One step of several sequences can return the best token of each.
        self.batch_argmax = not self.mtp_depth and callable(getattr(program, 'execute_decode_batch_argmax', None))
        self._score_pool = NativeScorePool(plan.configuration['device'], producer_stream(program, self._runtime), self.vocabulary,
                                           program._allocation_budget, self._runtime)
        self._sampler_pool = NativeSamplerPool(self.capacity, native_module('hip').SamplerStreams(plan.configuration['device'])
                                               if self._runtime == 'hip' else None)
        # Speculation reads target scores on the device: the native sampler cannot verify host logits.
        self.device_scores = True
        # Several slots verify and commit their windows together.
        batched_mtp = self.capacity > 1 and program.supports_batched_mtp
        self.mtp = None
        if self.mtp_depth:
            self.mtp = (Qwen4BatchedMtp(self, self.mtp_depth, adaptive_depth=plan.configuration['adaptive_depth'],
                                        trial_depths=TRIAL_DEPTHS)
                        if batched_mtp else SerialMtpExecution(self, self.mtp_depth))
            resident = not (program.experts_tiered or program.experts_file_backed)
            costs = getattr(plan.recipe, 'round_costs', {})
            if batched_mtp:
                self.mtp.width_rule = measured_width(costs.get('mtp'), resident, fixed=0 if plan.configuration['adaptive_depth'] else self.mtp_depth)
        self.dflash2 = self.speculative_program = None
        settings, budget = plan.configuration.get('dflash2'), program._allocation_budget
        elastic = program.experts_tiered or program.kv_streamed      # what fills the card gives way: offloaded experts, or the window of a streamed KV
        if settings and elastic:
            with budget.within('drafter'):
                program.make_room(plan.recipe._drafter_bytes(plan.configuration))      # the expert cache holds what was free
        if settings and self.mtp is not None and 'batched' not in settings:
            from .cuda_dflash2 import attach
            round_ms = supplied_windows(VERIFIED_ROWS, resident, 'dflash2', *recipe_costs(plan)).drafted_costs(VERIFIED_ROWS)
            with budget.within('drafter'):
                self.dflash2 = attach(self, settings, round_ms or None)
            budget.settle_region('drafter')
            self.mtp.width_rule = None          # the block drafter has its own estimate of the coming draft
            self.speculative_program = self.dflash2
            if not batched_mtp and callable(getattr(self.dflash2, 'propose_verify_greedy_batch', None)):
                self.mtp = MtpExecution(self, self.mtp_depth)       # whole rounds in one call, also of one sequence
            self.mtp.depth = settings['depth']
            self.mtp.method = 'dflash2'
            self.dflash2.drafter.share(measured_width(costs.get('dflash2'), resident))
        if self.mtp is not None:
            self.mtp.checkpoint_support = True
        if elastic:
            # The program sized its expert cache (or its KV window) by the memory free at its load. What is made since (the drafter's scratch, the samplers'
            # queue) and what the first request makes (scores, a sampler's buffers) comes out of that cache now, not out of the limit.
            with request_region(budget):
                if self._sampler_pool.streams is not None:
                    self._sampler_pool.streams.open()
                program.make_room(REQUEST_BUFFERS)
        self.verifier = None        # without a drafter: verifies copies of earlier text between ordinary steps
        if rows := plan.configuration.get('supplied_rows', 0):
            method = self.mtp.method if self.mtp is not None else None
            resident = not (program.experts_tiered or program.experts_file_backed)
            external = supplied_windows(rows, resident, method, *recipe_costs(plan))
            if self.mtp is None:
                self.verifier = SerialMtpExecution(self, 0, method='lookup', external=external)
            else:
                self.mtp.external = external

    def reclaim_memory(self):
        """Offloaded experts or the window of a streamed KV give way. With everything resident there is nothing to spare."""
        if not (self.program.experts_tiered or self.program.kv_streamed):
            return False
        self.program.make_room(REQUEST_BUFFERS)
        return True

    def cache_targets(self):
        return {EXPERT_CACHE: self.program.cache_target_bytes}

    expert_total_bytes = 0      # of all routed experts of its layers, wherever they are

    def cache_sizes(self):
        """Device bytes of each declared cache, for the placement record."""
        return {EXPERT_CACHE: self.program.cache_bytes}

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from shifter.processing.qwen4 import load_tokenizer
            self._tokenizer = load_tokenizer(self.directory)
        return self._tokenizer

    def _score_buffer(self, count):
        return self._score_pool.allocate(count)

    def score_consumer_stream(self, scores):
        return scores.producer_stream

    def create_sampler(self, policy):
        return NativeGenerationSampler(policy, self.graphs, self.program._allocation_budget, self._runtime, self._sampler_pool)

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def detokenize(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def encode_chat(self, messages, options):
        return self.tokenizer.encode_chat(messages, options)

    def is_eos(self, token):
        return int(token) in self.eos

    def reserve(self):
        free = next((slot for slot in range(self.capacity) if slot not in self.leased), None)
        if free is None:
            return -1
        self.program.reset(slot=free)
        if self.dflash2 is not None:
            self.dflash2.reset_slot(free)
        self.leased.add(free)       # last: a reset that failed leased nothing
        return free

    def release(self, slot):
        if slot in self.leased:
            set_media(self.program, slot, None)
            self.program.release(slot)
            self.leased.discard(slot)       # last: nobody gets a slot whose release failed

    def frontiers(self):
        return [self.program.frontier_of(slot) if slot in self.leased else 0 for slot in range(self.capacity)]

    def _frontier(self, slot):
        return self.program.frontier_of(slot)

    def capabilities(self, mode):
        return {'state_format': f'qwen4-native-{self.kv_dtype}-index-{self.indexer_dtype}', 'kv_cache_dtype': self.kv_dtype,
                'cuda_graphs': self.graphs, 'mtp_depth': self.mtp_depth, 'capacity': self.capacity,
                'vocabulary': self.vocabulary, 'max_batch_size': self.batch_size, 'output_capacity': self.output_capacity}

    def kernel_paths(self):
        """{region: {"prefill" / "decode" / "verify": {kernel path: {weight format: projections}}}}, by the native dispatch's own rules."""
        return json.loads(self.program.kernel_paths())

    def kernel_runs(self):
        return self.program.kernel_runs()

    def kernel_passes(self):
        return self.program.kernel_passes()

    def device_name(self):
        return native_module(self._runtime).device_capabilities(self._device)["name"]

    def kernel_report(self):
        if self._kernel_report is None:
            self._kernel_report = KernelReport(self, StagePlacement(
                self._runtime, device_uuids(self._runtime)[self._device], 0, self.program.layer_count, 0, 0))
        return by_device([self._kernel_report])

    _kernel_report = None

    def resolved_placements(self):
        program = self.program
        experts = ('file' if program.experts_file_backed else
                   'host' if program.experts_tiered else 'device')
        return {
            'trunk experts': {'backing': experts},
            'Engram': {'backing': 'device' if self.device_input_bytes else 'file' if program.engram_file_backed else 'host',
                       'mtp_access': None if not self.mtp else 'mapped-host' if program.resident_mtp_rows else 'staged'},
            'embedding and fixed host weights': {'backing': 'host'},
            'token embedding': {'backing': 'device' if self.device_input_bytes else 'host',
                                'mtp_access': None if not self.mtp else 'device-copy' if program.resident_mtp_rows else 'staged'},
            'sparse KV': {'backing': 'host' if program.kv_streamed else 'device',
                          'binding': 'streamed' if program.kv_streamed else 'resident'},
        }

    def observed_bindings(self):
        return self.program.observed_bindings()

    def component_bindings(self):
        if self.expert_placement in ('slots', 'fixed-slots', 'file-slots'):
            experts = self.expert_placement
        elif self.program.experts_file_backed:
            experts = 'file-slots' if self.expert_placement == 'auto' else 'file-backed'
        elif self.program.experts_tiered:
            experts = 'slots' if self.expert_placement == 'auto' else 'tiered'
        else:
            experts = 'device-packed'
        return {'engine': 'native-cuda',
                'engram': 'device-packed' if self.device_input_bytes else (
                    'file-backed' if self.program.engram_file_backed else 'host-packed'),
                'embedding': 'device-packed' if self.device_input_bytes else 'host-packed',
                'expert_weights': experts,
                'kv_placement': 'streamed' if self.program.kv_streamed else 'device',
                'batched_mtp_inputs': (None if not self.mtp else 'device-embedding / mapped-host-engram'
                                       if self.program.resident_mtp_rows else 'host-staged'),
                'mtp_verification': 'batched-replay' if isinstance(self.mtp, Qwen4BatchedMtp)
                else 'per-sequence' if self.mtp else None,
                'mtp_proposal_rows': self.program.proposal_rows,
                'indexer_dtype': self.indexer_dtype,
                'prefill_arithmetic': self.prefill_arithmetic, 'decode_arithmetic': self.decode_arithmetic,
                'dispatch': self.dispatch,
                'prepared': json.loads(self.program.binding_record())}

    def drafter_record(self):
        if self.dflash2 is not None:
            return {**self.dflash2.drafter.described(), 'api': self._runtime}
        return {'checkpoint': 'the MTP block of the model file', 'activations': 'INT8' if self.decode_arithmetic == 'a8' else 'BF16',
                **self.head_record}

    def speculative_statistics(self):
        if not self.mtp:
            return None
        statistics = dict(self.mtp.statistics)
        if self.dflash2 is not None:
            statistics['drafter'] = {**self.dflash2.drafter.record, 'api': self._runtime, **self.dflash2.drafter.statistics}
        return statistics

    def _kv_cache_statistics(self):
        if not self.program.kv_streamed:
            return {}
        names = ('kv_cache_hits', 'kv_cache_fills', 'kv_uncached_reads', 'kv_resolves')
        return dict(zip(names, self.program._kv_cache_counters()))

    @property
    def screened_head_state(self):
        """What decided whether greedy verification screens the output head (target_head.py)."""
        return getattr(self.program, 'screened_head_state', None)

    def memory_statistics(self):
        stats = {'device_input_bytes': self.device_input_bytes, 'managed_host_bytes': self.program.managed_host_bytes,
                 'host_weights_bytes': self.program.host_weight_bytes,
                 'resident_weights_bytes': self.program.device_weight_bytes,
                 'prepared_weights_bytes': getattr(self.program, 'prepared_weight_bytes', 0),   # of these, made beside the file's banks (HIP)
                 'recurrent_state_bytes': self.program.recurrent_state_bytes[0],
                 'recurrent_undo_bytes': self.program.recurrent_state_bytes[1],
                 'kv_pages': self.program.kv_pages, 'free_kv_pages': self.program.free_kv_pages,
                 **self._kv_cache_statistics()}
        if self.program.experts_tiered or self.program.experts_file_backed:     # the rest is read from RAM or the file
            stats.update(expert_total_bytes=self.expert_total_bytes, expert_device_bytes=min(self.expert_total_bytes, self.program.cache_bytes))
        if (budget := self.program._allocation_budget) is not None:
            stats.update(device_buffer_limit_bytes=budget.device_limit, device_buffer_live_bytes=budget.device_used,
                         device_buffer_peak_bytes=budget.device_peak, device_uncharged_bytes=budget.overhead,
                         device_loading_peak_bytes=getattr(budget, 'loading_peak', 0))     # HIP counts it
        if self.strict_partial:
            labels = ('expert_file_bytes', 'expert_file_experts', 'vram_only_experts',
                      'ram_only_experts', 'duplicated_experts', 'uncovered_experts', 'vram_only_hits', 'expert_exchanges')
            stats.update(zip(labels, self.program._partial_layer_statistics()))
        if self.strict_partial or self.program.experts_tiered:
            swaps, hits, misses = self.program._residency_counters()
            if self.strict_partial or hits or misses:      # the GPU's own replacement of experts (tiered, no host policy) is not counted
                stats.update(residency_swaps=swaps, residency_hits=hits, residency_misses=misses)
        if self.arbitration is not None:
            stats['arbitration'] = self.arbitration.record()
        return stats

    def loan_caches(self):
        """[(device UUID, borrower or None, why not)] for memory that something else on the card leaves unused."""
        borrower = CacheLoans(lambda: self.arbitration, lambda: self._lock) if self.arbitration is not None else None
        reason = '' if borrower else NATIVE if self.program.experts_tiered else RESIDENT
        return [(device_uuids(self._runtime)[self._device], borrower, reason)]

    def close(self):
        self.closed = True
        self.leased = set()
        if getattr(self, 'dflash2', None) is not None:
            self.dflash2.close()
            self.dflash2 = None
        self._score_pool.close()
        self._sampler_pool.close()
        self.arbitration = None
        if self.program is not None:
            self.program.close()        # not left to the last reference: a failed step's traceback may hold one
            self.program = None
        self._tokenizer = None

    def execute_token(self, batch, *, mode):
        with self._lock:
            slot = int(batch.sequence)
            if (mode != 'default' or slot not in self.leased
                    or self._frontier(slot) != batch.position or batch.position >= self.context_size
                    or not 0 <= batch.token < self.vocabulary or self.output_capacity < 1):
                raise ValueError('decode token must extend the leased Qwen4 sequence')
            if self.arbitration is not None:
                self.arbitration.step(1, batch.position + 1)
            start = perf_counter()
            values = None
            greedy = None
            if self.chained_steps:
                if batch.request_argmax and not batch.return_scores:
                    greedy = tuple(self.program.execute_decode_batch_argmax([slot], [batch.token]))
                else:
                    values = self._score_buffer(1)
                    self.program.execute_decode_batch([slot], [batch.token], values.data_ptr())
            elif batch.request_argmax and not batch.return_scores:
                greedy = (self.program.execute_argmax([batch.token], batch.position, 0, slot=slot),)
            else:
                values = self._score_buffer(1)
                self.program.execute_device([batch.token], batch.position, [0], values.data_ptr(), slot=slot)
            if self.dflash2 is not None:
                self.dflash2.processed(slot, [batch.token], batch.position)
            return StepResult((0,), None, perf_counter() - start, values, greedy_tokens=greedy)

    def execute_batch(self, batch, *, mode):
        with self._lock:
            tokens, positions, sequences, outputs = (
                np.asarray(getattr(batch, name)) for name in ('tokens', 'positions', 'sequences', 'outputs'))
            count = tokens.size
            if (not 0 < count <= self.batch_size
                    or any(a.shape != (count,) or a.dtype.kind not in 'iub'
                           for a in (tokens, positions, sequences, outputs))):
                raise ValueError('invalid Qwen4 native batch')
            if mode != 'default':
                raise ValueError('unknown Qwen4 execution mode')
            if np.any(tokens < 0) or np.any(tokens >= self.vocabulary):
                raise ValueError('token outside the Qwen4 vocabulary')
            if batch.token_mask is not None or batch.sampling is not None:
                raise NotImplementedError('Qwen4 native execution supplies unfiltered scores')
            groups = []
            for slot in dict.fromkeys(map(int, sequences)):
                at = np.flatnonzero(sequences == slot)
                frontier = self._frontier(slot) if slot in self.leased else -1
                if (slot not in self.leased or at.size > self.batch_size
                        or frontier + at.size > self.context_size
                        or not np.array_equal(positions[at], np.arange(frontier, frontier + at.size))):
                    raise ValueError('Qwen4 batch must extend each leased sequence inside its context')
                selected = np.flatnonzero(outputs[at]).astype(np.int32)
                if selected.size > self.output_capacity:
                    raise ValueError('too many requested Qwen4 score rows')
                groups.append((slot, at, selected))
            if self.arbitration is not None:
                self.arbitration.step(max(at.size for _, at, _ in groups), int(positions.max()) + 1)
            start = perf_counter()
            if (len(groups) > 1 and not self.mtp_depth
                    and all(at.size == 1 and selected.size == 1 for _, at, selected in groups)):
                slots = [slot for slot, _, _ in groups]
                decode_tokens = [int(tokens[at[0]]) for _, at, _ in groups]
                rows = np.asarray([int(at[0]) for _, at, _ in groups], dtype=np.int32)
                order = np.argsort(rows, kind='stable')
                greedy = (batch.request_argmax and not batch.return_scores
                          and hasattr(self.program, 'execute_decode_batch_argmax'))
                try:
                    if greedy:
                        winners = self.program.execute_decode_batch_argmax(slots, decode_tokens)
                        return StepResult(rows[order], None, perf_counter() - start,
                                          greedy_tokens=tuple(winners[i] for i in order))
                    values = self._score_buffer(len(groups))
                    self.program.execute_decode_batch(slots, decode_tokens, values.data_ptr())
                except Exception as error:
                    raise RuntimeError('Qwen4 native forward failed after sequence admission') from error
                if np.array_equal(order, np.arange(order.size)):
                    return StepResult(rows, None, perf_counter() - start, values)
                return StepResult(rows[order], None, perf_counter() - start, tuple(values[i] for i in order))
            argmax = (len(groups) == 1 and batch.request_argmax and not batch.return_scores
                      and groups[0][2].size == 1)
            greedy = None
            rows, parts = [], []
            try:
                for slot, at, selected in groups:
                    token_ids = tokens[at].tolist()
                    first = int(positions[at][0])
                    if argmax:
                        greedy = (self.program.execute_argmax(token_ids, first, int(selected[0]), slot=slot),)
                    elif selected.size:
                        values = self._score_buffer(selected.size)
                        self.program.execute_device(token_ids, first, selected.tolist(), values.data_ptr(), slot=slot)
                        parts.append(values)
                    else:
                        self.program.enqueue_prefill(token_ids, first, slot=slot)
                    if self.dflash2 is not None:
                        self.dflash2.processed(slot, token_ids, first)
                    rows.extend(at[selected].tolist())
            except Exception as error:
                raise RuntimeError('Qwen4 native forward failed after sequence admission') from error
            order = np.argsort(rows, kind='stable')
            rows = np.asarray(rows, dtype=np.int32)[order]
            values = None
            if len(parts) == 1:
                values = parts[0]
            elif parts:
                views = [part[i] for part in parts for i in range(len(part))]
                values = tuple(views[i] for i in order)
            return StepResult(rows, None, perf_counter() - start, values, greedy_tokens=greedy)



class Qwen4MoeRecipe:
    id = 'shifter/qwen4_moe/cuda'
    architecture = 'qwen4_moe'
    runtime_type = 'cuda'
    priority = 100
    supports_resource_limits = True
    execution_class = Qwen4Execution
    supplied_rows = SUPPLIED_ROWS
    verify_ms, draft_ms = VERIFY_MS, DRAFT_MS
    # Rounds of 1 to 16 sequences with SQ3_K_XL on an RTX A6000, 2026-12-29. Only the ratios count.
    # MTP's include its draft steps, which are too short there to tell apart.
    round_costs = {'dflash2': RoundCost(pass_ms=7.0, sequence_ms=0.28, row_ms=0.53, pass_rows=32, draft_ms=0.7, draft_sequence_ms=0.25,
                                          narrow_rows=8, narrow_ms=2.0),        # two sequences of four rows: 11.0 ms, 2026-12-30
                   'mtp': RoundCost(pass_ms=6.0, sequence_ms=0.35, row_ms=0.55, pass_rows=32)}
    kernel_options = {'g4_sliced': ('auto', 'disabled')}

    def prompt_chunk(self, overrides):
        """Prompt tokens one submission takes when the profile names no width."""
        return 4096

    def supports(self, context):
        return (context.artifact.architecture == self.architecture
                and context.artifact.metadata.get('artifact_format') == PROFILE)

    def resolve(self, context):
        profile = context.profile
        scheduling = profile.get('scheduling', {})
        text = context.artifact.metadata['config']
        require_shapes(self.runtime_type.upper(), text, KERNEL_SHAPES)
        memory = profile.get('memory', {})
        backing = memory.get('backing', {})
        dev = profile.get('dev_overrides', {})
        kernels = profile.get('kernel_bindings', {})
        g4_binding = kernels.get('g4_sliced', 'auto')
        for name, setting in kernels.items():
            if setting not in self.kernel_options.get(name, ()):
                raise ValueError('Qwen4 kernel_bindings accepts ' + '; '.join(
                    f"{option}: {' or '.join(values)}" for option, values in self.kernel_options.items()))
        regions = profile.get('region_bindings', {})
        qsa_binding = regions.get('qsa', 'auto')
        if regions.keys() - {'qsa'} or qsa_binding not in ('auto', 'shape-flexible-paged'):
            raise ValueError('Qwen4 region_bindings.qsa accepts auto or shape-flexible-paged')
        experts = backing.get('experts', 'auto')
        # Prompts run on the INT8 matrix kernels and single tokens on BF16 rows, as on the other backends. BF16 prompts have only
        # the narrow kernels: one GPU then reads a long prompt some sixty times slower, so they run only when asked for.
        precision = resolve_precision(profile, Able(self.runtime_type.upper()))
        prefill, decode, kv_dtype, indexer = (precision[name][0] for name in ('prefill', 'decode', 'kv', 'indexer'))
        # A stage of a layer split verifies windows that somebody else proposes (split/resolve.py): it is prepared for their rows, and no draft layer
        # is needed or loaded.
        windows = profile.get('verification') or {}
        speculation = resolve_speculation(profile, text)
        external = not speculation and windows.get('rows', 0) > 1
        depth, dflash2 = windows['rows'] - 1 if external else speculation.depth, None
        if speculation.method == 'dflash2':
            # The block drafter proposes (cuda_dflash2.py), the native batched verifier verifies.
            dflash2 = {'draft_model': speculation.draft_model, 'depth': depth, 'tree': speculation.tree, 'rows': speculation.rows, 'device': profile.get('device', 0),
                       'overrides': {**dev, **(dev.get('dflash2') or {})}}
            external, depth = True, VERIFIED_ROWS - 1
        if profile.get('sampling_backend', 'auto') != 'auto':
            raise ValueError('Qwen4 samples on the device or the host by itself: sampling_backend must be auto')
        # Batched decode and MTP: up to 32 sequences per step (the native slot limit); RAM
        # offloading keeps their KV in pinned memory when it does not fit.
        capacity = requested_sequences(profile)
        if type(capacity) is not int or not 1 <= capacity <= 32:
            raise ValueError('Qwen4 sequence capacity must be in [1,32]')
        partial = memory.get('expert_store') == 'partial' or 'expert_ram_mib' in memory
        expert_ram_mib = memory.get('expert_ram_mib', dev.get('expert_ram_mib'))
        if partial and (type(expert_ram_mib) is not int or expert_ram_mib <= 256 or
                        experts not in ('slots', 'ram') or (depth and not dev.get('owned_layers'))):
            raise ValueError('Qwen4 strict partial placement needs a bounded expert RAM grant and slots, and speculates only in a layer split')
        device_inputs = backing.get("engram") == "device"
        if device_inputs and (experts != "device" or capacity != 1 or depth or dev.get("owned_layers")):
            raise ValueError("device inputs require standalone resident single-sequence Qwen4")
        limit = context.artifact.metadata['config']['max_position_embeddings']
        context_size = requested_context(profile, limit)
        batch_size = scheduling.get('prefill_chunk_size', scheduling.get('max_batch_tokens', 'auto'))
        config = {
            'artifact_path': context.artifact.path, 'device': profile.get('device', 0),
            'context_size': context_size,
            'batch_size': (1024 if memory.get('elastic_workspace') else self.prompt_chunk(dev)) if batch_size == 'auto' else batch_size,
            'auto_prefill': batch_size == 'auto', 'least_prompt_chunk': profile.get('least_prompt_chunk', 0),
            'shared_prefix_cache': bool(any(profile.get('recurrent_checkpoints', {}).values()) or memory.get('preempt')),
            'output_capacity': scheduling.get('max_output_rows', 128),
            'kv_dtype': kv_dtype, 'precision': precision,
            'flexible_qsa': qsa_binding == 'shape-flexible-paged',
            'attention_geometry': tuple(text.get(name, default) for name, default in (
                ('head_dim', 256), ('num_attention_heads', 16), ('num_key_value_heads', 2),
                ('indexer_n_heads', 4), ('indexer_head_dim', 128))),
            'cuda_graphs': profile.get('cuda_graphs', True), 'capacity': capacity, 'mtp_depth': depth,
            'mtp_draft_head': self.mtp_head(speculation, context.artifact, decode), 'speculation_choice': speculation.record(),
            'prefill_arithmetic': 'protected-a8' if prefill == 'a8' else 'a16',
            'indexer_dtype': indexer,
            'expert_placement': {'ram': 'slots', 'file': 'file-slots'}.get(experts, experts),
            'expert_host_cache_mib': dev.get('expert_host_cache_mib', 0),
            # RAM-limited expert store: a bounded pool of RAM blocks (MiB, or 'auto': what the engine's RAM grant leaves).
            'expert_ram_mib': expert_ram_mib,
            'prepare_partial_pool': partial,
            'expert_offload_policy': offload_parameters(VENDORS[self.runtime_type], profile),
            'direct_expert_io': memory.get('expert_file_io') == 'direct',
            'expert_prefetch': memory.get('expert_prefetch', False),
            'expert_file_graphs': memory.get('expert_file_graphs', False),
            'kv_placement': 'streamed' if backing.get('kv') == 'ram' else backing.get('kv', ''),
            'file_engram': backing.get('engram') == 'file',
            'host_engram_required': device_inputs or backing.get('engram') == 'ram',
            'device_inputs': device_inputs,
            'expert_cache_mib': -1 if dev.get('expert_cache_mib') == 'auto' else dev.get('expert_cache_mib', 0),
            'tier_mtp_experts': backing.get('mtp_experts') == 'ram',
            'prefix_cache_mib': memory.get('prefix_cache_mib', 256),
            'preempt': memory.get('preempt', False),
            'elastic_workspace': memory.get('elastic_workspace', False),
            'decode_arithmetic': 'protected-a8' if decode == 'a8' else 'a16',
            'adaptive_depth': speculation.method == 'mtp' and speculation.adaptive is not False,
            'depth_costs_ms': list(speculation.depth_costs_ms),
            'expert_profile': memory.get('expert_profile', ''),
            'replay_placements': (profile.get('prepared_deployment') or {}).get('placements', {}),
            'replay_cache_targets': (profile.get('prepared_deployment') or {}).get('cache_targets', {}),
            'capability_ceiling': dev.get('capability_ceiling', 0),
            'g4_sliced_columns': 0 if g4_binding == 'disabled' else dev.get('g4_sliced_columns', 32),
            'narrow_moe_columns': dev.get('narrow_moe_columns', 8),
            'verify_moe_a16': dev.get('verify_moe_a16', True),
            # Drafts and supplied tokens must not change a greedy answer, so every width adds in one order (D055). Without either,
            # the fastest kernels of each width run.
            'row_exact': bool(dev.get('row_exact', depth > 0 or scheduling.get('prompt_lookup') or windows.get('supplied', 0) > 1)),
            'screened_head': dev.get('screened_head', 1),
            'verify_hc_a16': dev.get('verify_hc_a16', True),
            'chain_launch': dev.get('chain_launch', 1),
            'narrow_pass': dev.get('narrow_pass', 0),
            'pass_row_scales': dev.get('pass_row_scales', 0),
            'wide_pass': bool(dev.get('wide_pass', True)),
            'expert_adapt_rounds': adapt_rounds(profile),
            'arbitration': memory.get('arbitration', 'native'),
            'multiprocessor_ceiling': dev.get('multiprocessor_ceiling', 0),
            'l2_ceiling_kib': dev.get('l2_ceiling_kib', 0),
            'memory_log': dev.get('memory_log', False),
            'cpu_expert_misses': memory.get('cpu_experts', dev.get('cpu_offload', False)),
            'cpu_team': cpu_team(profile),
            'tuning_pins': (*dev, 'g4_sliced_columns') if g4_binding == 'disabled' else tuple(dev),
            'vram_headroom_mib': dev.get('vram_headroom_mib', 0),
            'kv_resident_tokens': dev.get('kv_resident_tokens', 0),
            'kv_cache_slots': dev.get('kv_cache_slots', 0),
            'owned_layers': tuple(dev.get('owned_layers') or ()),
            'dflash2': dflash2,
            'external_drafter': external and depth > 0,
            # Nothing is reserved for supplied tokens without lookup. A layer split tells its stages the width they all share, a
            # RAM-limited expert store serves only single tokens at full speed, and device inputs keep no host rows to gather from.
            'supplied_rows': windows.get('supplied', 0) if windows else (min(self.supplied_rows, batch_size if type(batch_size) is int else self.supplied_rows)
                              if scheduling.get('prompt_lookup') and not (partial or device_inputs or dev.get('owned_layers')) else 0),
        }
        if (any(type(config[k]) is not int or config[k] < 1
                for k in ('context_size', 'batch_size', 'output_capacity'))
                or config['context_size'] > limit or config['batch_size'] > 8192 or type(config['device']) is not int or config['device'] < 0):
            raise ValueError('invalid Qwen4 native capacities or device')
        return RecipePlan(self.id, self.runtime_type, self.architecture, context.artifact.modes, config, {}, self)

    @staticmethod
    def _drafter_bytes(config):
        """What a block drafter takes on the target's card once the program is built: its weights, and state and feature rings per sequence."""
        if not config['dflash2']:
            return 0
        from .cuda_block_drafter import RING_BYTES, block_drafter_bytes

        overrides = config['dflash2']['overrides']
        form = {name: overrides[f'dflash2_{name}'] for name in ('container', 'chained') if overrides.get(f'dflash2_{name}')}
        return block_drafter_bytes(config['dflash2']['draft_model'], config['capacity'], **form) + config['capacity'] * RING_BYTES

    def declare_resources(self, plan):
        """Movable resources and their supported placements; reads metadata only."""
        from dataclasses import replace

        from shifter.recipes.types.memory.planner import (
            Backing, Bytes, CacheDemand, MovableResource, PlacementOption, ResourceDeclaration,
        )

        c = plan.configuration
        placement, kv = c['expert_placement'], c['kv_placement']
        size = self._sizes(plan)
        experts, engram = size['experts'], size['engram']
        non_experts = max(size['resident'] - experts, 0) + size['workspace']
        device_experts = size['resident'] + size['workspace'] - non_experts
        if c.get('device_inputs'):
            # Keep loader host allocations accounted for throughout preparation.
            non_experts += engram + size['fixed_host']
        drafter = 0
        if c['dflash2']:
            # The drafter is loaded after the program: resident experts must leave it room, offloaded ones make room.
            drafter = self._drafter_bytes(c)
            non_experts += drafter
        offloaded = placement in ('tiered', 'slots', 'fixed-slots')
        file_experts = placement in ('file', 'file-slots')
        expert_options = []
        if placement in ('auto', 'device'):
            expert_options.append(PlacementOption('device', Backing.DEVICE, Bytes(device_experts, 0)))
        if placement == 'auto' or offloaded:
            pool = self._expert_pool(plan, size)
            expert_options.append(PlacementOption('slots' if placement == 'auto' else placement, Backing.HOST,
                                                  Bytes(0, pool or experts), True))
        if placement == 'auto' or file_experts:
            staging = size['file_staging']
            expert_options.append(PlacementOption('file' if placement == 'file' else 'file-slots', Backing.FILE,
                                                  Bytes(staging, staging)))
        # The token tables never go to the card, so they have a place without any setting: RAM, if the profile sets no limits or its RAM limit
        # holds them, else the file, through the page cache.
        engram_options = []
        if not c['file_engram']:
            engram_options.append(PlacementOption('host', Backing.HOST, Bytes(0, engram), engram > 0 and plan.memory_limits.constrained))
        if c['file_engram'] or (engram > 0 and not c['host_engram_required']):
            engram_options.append(PlacementOption('file', Backing.FILE, requires_file_permission=False))
        # The sparse binding sizes its pages and recent window from the budgeted memory; the
        # automatic binding may use either backing, so it needs host permission.
        context = size['kv_context']
        pool_bytes = context * c['capacity']
        kv_options = []
        if kv != 'device':
            kv_options.append(PlacementOption(kv, Backing.HOST, Bytes(0, context if kv == 'streamed' else 0), True))
        if kv != 'streamed':
            kv_options.append(PlacementOption('device', Backing.DEVICE, Bytes(pool_bytes, 0)))
        unit = size['ingress']

        def preparation(bindings):
            """What the engine checks beside a plan's own bytes before it accepts a placement (native/program.cpp)."""
            if c['elastic_workspace'] or c['tier_mtp_experts']:
                return 0
            headroom = c['vram_headroom_mib'] << 20 or size['headroom'] + (size['graph_budget'] if c['cuda_graphs'] else 0)
            if bindings['trunk experts'] in ('tiered', 'slots', 'fixed-slots') and size.get('expert_staging'):
                # Experts in RAM pass through pools on the card. The drafter comes after the check, out of what it leaves free.
                after = headroom if bindings['sparse KV'] else size['request_reserve']
                return size['draft_state'] + size['expert_staging'] + max(after - drafter, 0)
            if bindings['trunk experts'] != 'device':
                return 0
            # Batched drafting keeps the token rows on the card, or stages them when even they do not fit.
            batched = c['mtp_depth'] and c['capacity'] > 1 and bindings['Engram'] == 'host' and not c.get('device_inputs')
            rows = size['fixed_host'] if batched else 0
            if not bindings['sparse KV'] and c['capacity'] > 1:     # several sequences share a pool beside the reserve
                after = size['request_reserve'] + context
            else:
                after = headroom
            needed = after + (pool_bytes if bindings['sparse KV'] == 'device' else 0)
            return size['draft_state'] + after + (rows if rows <= needed else 0)

        declaration = ResourceDeclaration(
            resident=Bytes(non_experts + size['kv_tables'] + size['linear_state'], size['staging_chunk']),
            resources=(
                MovableResource('Engram', engram, unit, False, tuple(engram_options),
                                c['file_engram'] or c['host_engram_required']),
                MovableResource('trunk experts', experts, size['staging_chunk'], False, tuple(expert_options),
                                placement != 'auto'),
                MovableResource('embedding and fixed host weights', size['fixed_host'], unit, False,
                                (PlacementOption('host', Backing.HOST, Bytes(0, size['fixed_host'])),)),
                MovableResource('sparse KV', pool_bytes, size['kv_page'], True, tuple(kv_options),
                                kv in ('device', 'streamed')),
            ),
            # Engram is read on every token and the experts on most: they choose first.
            priority=('Engram', 'trunk experts'),
            # Offloaded experts cache their hottest rows on the device; resident experts leave it idle.
            caches=(CacheDemand(EXPERT_CACHE, 0, experts, resizable=True, serves='trunk experts',
                                idle_bindings=('device',)),),
            preparation=preparation,
        )

        requested = c['replay_placements']
        if not requested:
            return declaration
        if requested.keys() - {resource.id for resource in declaration.resources}:
            raise ValueError("prepared deployment names an unknown Qwen4 resource")
        resources = []
        for resource in declaration.resources:
            if resource.id in requested:
                options = tuple(option for option in resource.options
                                if option.binding == requested[resource.id])
                if not options:
                    raise ValueError(f"prepared deployment placement is unavailable for {resource.id}")
                resource = replace(resource, options=options)
            resources.append(resource)
        return replace(declaration, resources=tuple(resources))

    @staticmethod
    def _expert_pool(plan, size, budget=None):
        """Bytes of the bounded RAM pool of the routed experts (recipes/shared/native/common/host_store.h); 0 when
        every expert is pinned (the pool would hold them all, or none was asked for). The size is the engine's plan
        (`plan_experts`: the RAM the budget grants after the fixed host weights and the file staging buffer); a
        declaration made before the grant is known charges one chunk."""
        from shifter.recipes.types.memory.expert_plan import plan_experts

        c = plan.configuration
        request = c['expert_ram_mib']
        if request is None:
            limits = plan.memory_limits
            available = limits.host_bytes - size['fixed_host'] - (512 << 20)
            if not (limits.file_offload and c['cpu_expert_misses'] and not c['cuda_graphs']
                    and c['capacity'] == 1 and not c['mtp_depth'] and c['expert_placement'] in ('auto', 'slots')
                    and 0 < available < size['experts']):
                return 0
            request = -1
        if not request:
            return 0
        if request > 0:
            grant = request << 20
            if c['prepare_partial_pool'] and grant >= size['experts']:
                raise ValueError('strict partial placement requires less RAM than the whole expert payload')
        elif budget is None:
            return min(256 << 20, size['experts'])
        else:
            grant = max(0, budget.host_limit - size['fixed_host'] - (512 << 20))
        if budget is None:
            return grant if 0 < grant < size['experts'] else 0
        required = (max(size['resident'] - size['experts'], 0) + size['workspace'] + size['kv_tables']
                    + size['linear_state'] + size['staging_chunk'])
        try:
            plan = plan_experts(size['experts'], required, budget.device_available(), grant, 'slots',
                                file_tier=budget.file_offload)
        except ValueError as error:
            raise native_module(plan.runtime_type).CapacityError(str(error)) from error
        return plan.store_bytes

    def _size_options(self, configuration):
        """What only this backend's plan of the workspace depends on."""
        return {}

    draft_head_bits = (4, 5, 6, 8)      # packed output heads that the shared draft head refines with

    def mtp_head(self, speculation, artifact, decode):
        """The head of the native MTP draft. 'shared' is the draft head of every method (draft_head.py), taken where the target's output head has packed
        rows that it can refine with; else the file's short head, or the whole one."""
        if speculation.method != 'mtp' or speculation.head == 'full':
            return speculation.head
        return 'shared' if output_head_bits(artifact.metadata['config']) in self.draft_head_bits and decode != 'a8' else speculation.head

    def _sizes(self, plan):
        c = plan.configuration
        native = native_module(plan.runtime_type)
        sizes = native.qwen4_resource_sizes(str(c['artifact_path']), c['context_size'], c['batch_size'],
                                          c['capacity'], c['mtp_depth'], c['mtp_draft_head'],
                                          c['kv_dtype'], c['elastic_workspace'],
                                          c['direct_expert_io'], c['output_capacity'], list(c['owned_layers']),
                                          c['external_drafter'], c['supplied_rows'], **self._size_options(c))
        if c['mtp_draft_head'] == 'shared' and c['mtp_depth'] and not c['external_drafter']:
            sizes['resident'] += native.qwen4_draft_head_bytes(DraftHead.tokens, c['capacity'])
        return sizes

    def stage_needs(self, plan, geometry, planes):
        """What the stages of a layer split with this plan's settings hold beside their weights, from the sizes that preparation uses
        too. ``planes``: the bytes of each expert plane, layer by layer."""
        from dataclasses import replace

        from shifter.recipes.placement import StageNeeds

        c = plan.configuration
        size, kinds = self._sizes(plan), geometry['layer_types']
        streamed = c['kv_placement'] == 'streamed'
        own = {kind: self._sizes(replace(plan, configuration={**c, 'owned_layers': (kinds.index(kind),)})) for kind in set(kinds)}
        index = c['capacity'] * (c['context_size'] // geometry['indexer_compress_ratio'] * 130)
        history = max(sizes['kv_context'] for sizes in own.values())

        def state(kind):
            sizes = own[kind]
            if kind != 'full_attention':
                return sizes['draft_state'] + sizes['linear_state']
            return sizes['draft_state'] + index + (0 if streamed else c['capacity'] * history)
        # Each plane of a layer's slots takes whole chunks of memory, and all layers have as many slots.
        chunk, experts = size['staging_chunk'], geometry['num_experts']
        return StageNeeds(
            state=tuple(map(state, kinds)),
            # A prompt reads history that is in RAM through a scratch of two layers of one sequence, at most 1 GiB.
            workspace=size['workspace'] + size['kv_tables'] + chunk + DRIVER_BYTES[plan.runtime_type]
            + (c['vram_headroom_mib'] << 20 or size['headroom'] + (size['graph_budget'] if c['cuda_graphs'] else 0))
            + (min(1 << 30, 2 * history) if streamed else 0),
            staging=size['expert_staging'],
            layer_staging=tuple(len(sizes) * chunk + sum(sizes) // experts for sizes in planes),
            pool_blocks=tuple(sum(sizes) // experts for sizes in planes))

    def memory_candidates(self, plan):
        """The plan and its substitutes, in the order to try them. An automatic prompt chunk narrows, to 1,024 at
        most, before the experts leave the GPU. Once they have, it is wide again: every chunk copies the missing experts once, however long it is.
        A pinned chunk keeps its width as long as any placement fits."""
        from dataclasses import replace

        from shifter.recipes.placement import resident_chunks

        config = plan.configuration

        def at(width, **changes):
            return replace(plan, configuration={**config, 'batch_size': width, **changes})

        width = config['batch_size']
        if not config.get('auto_prefill'):
            yield plan
            if width > 1024:
                yield at(1024)
            return
        narrower = [w for w in (4096, 2048, 1024, 128) if config.get('least_prompt_chunk', 0) <= w < width]
        if config['expert_placement'] == 'auto' and not config['replay_placements']:
            yield from (at(w, replay_placements={'trunk experts': 'device'}) for w in resident_chunks(width, config.get('least_prompt_chunk', 0)))
        yield plan
        yield from map(at, narrower)

    def request_reserve(self, plan):
        """Device bytes kept free beyond preparation for request-time growth."""
        return self._sizes(plan)['request_reserve']

    def prepare(self, plan, budget=None):
        from shifter.recipes.types.memory.planner import prepare_first_fitting
        from shifter.runtime.budgets import budget_limits, prepare_standalone

        native = native_module(plan.runtime_type)
        config = plan.configuration
        if not native.device_capabilities(config['device'])['compatible']:
            raise ValueError('installed Shifter ' + plan.runtime_type.upper() + ' binding does not support this device')
        if budget is None:  # direct use: prepared inside a budget as the server would
            return prepare_standalone(native, plan)

        from dataclasses import replace

        kv_format, indexer = native.qwen4_attention_policy(
            config['kv_dtype'], config['indexer_dtype'], *config['attention_geometry'])
        flexible_qsa = config['flexible_qsa']
        if flexible_qsa and kv_format != 'bf16':
            logger.warning("Qwen4 binding fallback | requested shape-flexible-paged, selected tuned-paged "
                           "to preserve %s KV", kv_format)
            flexible_qsa = False
        config = {**config, 'kv_dtype': kv_format, 'indexer_dtype': indexer,
                  'qsa_pin_refused': config['flexible_qsa'] and not flexible_qsa,
                  'flexible_qsa': flexible_qsa}
        plan = replace(plan, configuration=config)
        levels = {
            native.Qwen4LogLevel.DEBUG: logging.DEBUG,
            native.Qwen4LogLevel.INFO: logging.DEBUG,          # kernel choices and byte counts, for whoever looks into a launch
            native.Qwen4LogLevel.WARNING: logging.WARNING,
        }

        def diagnostic(level, message):
            logger.log(levels[level], "%s", message)

        identity = ''
        if config['expert_profile']:
            from shifter.weights.identity import artifact_identity

            identity = artifact_identity(config['artifact_path'])

        execution = native.Qwen4ExecutionOptions()
        execution.context = config['context_size']
        execution.chunk = config['batch_size']
        execution.sequences = config['capacity']
        execution.mtp_depth = config['mtp_depth']
        execution.graphs = config['cuda_graphs']
        execution.a8_prefill = config['prefill_arithmetic'] == 'protected-a8'
        execution.a8_decode = config['decode_arithmetic'] == 'protected-a8'
        execution.protected_index = indexer == 'int8-protected'
        execution.elastic_workspace = config['elastic_workspace']
        execution.shared_prefix_cache = config['shared_prefix_cache']
        execution.kv_format = kv_format
        execution.proposal_head = config['mtp_draft_head']

        placement = native.Qwen4PlacementOptions()
        placement.host_engram_required = config['host_engram_required']
        placement.tier_mtp_experts = config['tier_mtp_experts']
        placement.expert_cache_mib = config['expert_cache_mib']
        placement.expert_host_cache_mib = config['expert_host_cache_mib']
        placement.direct_expert_io = config['direct_expert_io']
        placement.expert_prefetch = config['expert_prefetch']
        placement.expert_file_graphs = config['expert_file_graphs']

        tuning = native.Qwen4Tuning()
        tuning.adaptive_depth = config['adaptive_depth']
        tuning.depth_costs_ms = config['depth_costs_ms']
        tuning.expert_profile = config['expert_profile']
        tuning.capability_ceiling = config['capability_ceiling']
        tuning.g4_sliced_columns = config['g4_sliced_columns']
        tuning.narrow_moe_columns = config['narrow_moe_columns']
        tuning.verify_moe_a16 = config['verify_moe_a16']
        tuning.verify_hc_a16 = config['verify_hc_a16']
        tuning.expert_adapt_rounds = config['expert_adapt_rounds']
        tuning.external_drafter = config['external_drafter']
        tuning.supplied_rows = config['supplied_rows']
        if config['mtp_draft_head'] == 'shared' and config['mtp_depth'] and not config['external_drafter']:
            tuning.draft_ids = draft_vocabulary(config['artifact_path'])[1].tolist()
        tuning.row_exact = config['row_exact']
        tuning.screened_head = config['screened_head']
        if self.runtime_type == 'hip':
            tuning.chain_launch = config['chain_launch']
            tuning.narrow_pass = config['narrow_pass']
            tuning.pass_row_scales = config['pass_row_scales']
            tuning.wide_pass = bool(config['wide_pass'])
        tuning.shared_arbitration = config['arbitration'] == 'shared'
        tuning.multiprocessor_ceiling = config['multiprocessor_ceiling']
        tuning.l2_ceiling_bytes = config['l2_ceiling_kib'] << 10
        tuning.memory_log = config['memory_log']
        # The one-token workspace probe runs before a bounded pool has complete coverage.
        tuning.cpu_expert_misses = config['cpu_expert_misses'] or config['prepare_partial_pool']
        sizes = self._sizes(plan)
        tuning.expert_ram_bytes = self._expert_pool(plan, sizes, budget)
        expert_store = config.get('expert_store_view')
        if expert_store is not None:
            tuning.expert_store = expert_store
        tuning.expert_team_cores, tuning.expert_team_warm, tuning.expert_team_active_us = config['cpu_team']
        tuning.flexible_qsa = config['flexible_qsa']
        tuning.vram_headroom = config['vram_headroom_mib'] << 20
        tuning.kv_resident_tokens = config['kv_resident_tokens']
        tuning.kv_cache_slots = config['kv_cache_slots']
        tuning.owned_layers = list(config['owned_layers'])
        tuning.partial_expert_store = config['prepare_partial_pool']
        tuning.diagnostics = diagnostic
        tuning.artifact_identity = identity
        tuning.workspace_output_rows = config['output_capacity']
        cache_targets = config['replay_cache_targets']
        if cache_targets.keys() - {EXPERT_CACHE} or any(value < 0 for value in cache_targets.values()):
            raise ValueError("invalid Qwen4 prepared cache targets")
        tuning.replay_expert_budget = cache_targets.get(EXPERT_CACHE)

        def attempt(candidate):
            placement.selected = candidate.bindings()
            # What is made beside the program, before the program sizes anything: nothing it allocates can take these bytes.
            budget.declare_region('drafter', 0, self._drafter_bytes(config))
            budget.declare_region(REQUEST_REGION, 0, REQUEST_BUFFERS)
            try:
                program = native.Qwen4Program(str(config['artifact_path']), config['device'],
                                             execution, placement, tuning, budget)
            except native.CapacityError:
                if expert_store is not None:
                    expert_store.clear()
                raise
            try:
                input_bytes = program._place_token_inputs() if config.get('device_inputs') else 0
                loaded = self.execution_class(plan, program)       # with DFlash2 this loads the drafter
            except native.CapacityError:
                program.close()                                    # the next placement needs its memory
                raise
            loaded.device_input_bytes, loaded.expert_total_bytes = input_bytes, sizes['experts']
            if config['arbitration'] == 'shared':
                from shifter.recipes.types.memory.cache_arbitration import CacheArbitration

                def extend(size):
                    if size < 0 and budget.device_available() < -size:
                        raise MemoryLimitError(f'the model still uses part of the {-size} bytes it borrowed')
                    budget.extend(size)

                loaded.arbitration = CacheArbitration(program, budget.device_limit, config['expert_adapt_rounds'], extend,
                                                      config.get('device_account'))
            loaded.shared_expert_residency = bool(tuning.expert_ram_bytes and
                candidate.binding('trunk experts') == 'slots' and config['cpu_expert_misses']
                and not config['cuda_graphs'] and config['capacity'] == 1 and not config['mtp_depth'])
            if config['prepare_partial_pool'] and not config['owned_layers']:
                try:
                    configure_cuda_residency(program, config['expert_offload_policy'], config['cpu_expert_misses'],
                                             vendor=VENDORS[plan.runtime_type], graph=config['cuda_graphs'])
                    program._prepare_partial_layer()
                except BaseException:
                    loaded.close()
                    raise
                loaded.strict_partial = True
            elif loaded.shared_expert_residency:
                configure_cuda_residency(program, config['expert_offload_policy'], True, vendor=VENDORS[plan.runtime_type])
            return SharedPreparedRecipe(loaded, plan.modes)

        prepared, placed = prepare_first_fitting(self.declare_resources(plan), budget_limits(budget), attempt,
                                                 errors=(native.CapacityError,), budget=budget)
        prepared.placement = placed
        return prepared


RECIPE = Qwen4MoeRecipe()
