"""Native CUDA text recipe and serving adapter for Qwen4 MoE."""
import json
import logging
from threading import RLock
from time import perf_counter

import numpy as np

from shifter.processing.cuda.native_sampling import NativeGenerationSampler
from shifter.processing.cuda.scores import NativeScorePool
from shifter.recipes.contracts import RecipePlan, StepResult
from shifter.recipes.prepared import SharedPreparedRecipe
from shifter.recipes.types.cuda.configuration import native_speculation_settings
from shifter.recipes.types.cuda.execution import SequenceResources
from shifter.recipes.types.cuda.speculation import MtpExecution, SerialMtpExecution
from shifter.weights.adapters.ggml_qwen4 import PROFILE
from shifter.startup import startup_detail


logger = logging.getLogger(__name__)


class Qwen4BatchedMtp(MtpExecution):
    """Choose the draft length from measured token throughput for each batch size."""

    def __init__(self, backend, depth, *, adaptive_depth):
        super().__init__(backend, depth)
        self._adaptive_depth = adaptive_depth
        self._round = None
        self._measurements = [
            {depth: [0., 0.] for depth in (2, 3)} for _ in range(self.capacity + 1)
        ]
        self._trials = [0] * (self.capacity + 1)

    def propose_verify_batch(self, sessions, pending, counts, samplers):
        self._round = None
        rows = len(sessions)
        if self._adaptive_depth and 2 <= rows <= self.capacity and self.depth == 3 and tuple(counts) == (3,) * rows:
            # Sample both widths in short blocks. Recheck occasionally so the
            # policy can respond to changing acceptance and context lengths.
            trial = self._trials[rows] % 256
            measurements = self._measurements[rows]
            if trial < 32:
                width = 3 - trial // 16
            else:
                width = max((2, 3), key=lambda depth: measurements[depth][0] /
                            measurements[depth][1] if measurements[depth][1] else 0.)
            self._trials[rows] += 1
            self._round = rows, width, perf_counter(), trial
            counts = (width,) * rows
        return super().propose_verify_batch(sessions, pending, counts, samplers)

    def commit_batch(self, sessions, verifications, decisions):
        super().commit_batch(sessions, verifications, decisions)
        current, self._round = self._round, None
        if current is None or any(decision is None for decision in decisions):
            return
        rows, width, started, trial = current
        if trial in (0, 1, 16, 17):
            return  # Ignore lazy graph creation at the start of each sample block.
        tokens, elapsed = self._measurements[rows][width]
        self._measurements[rows][width] = [
            .98 * tokens + sum(len(decision[0]) for decision in decisions),
            .98 * elapsed + perf_counter() - started,
        ]


class Qwen4SequenceResources(SequenceResources):
    """Account for each admitted request's remaining KV demand against the shared pool."""

    def __init__(self, execution, capacity, context_size, batch_size):
        super().__init__(execution, capacity, context_size, batch_size)
        self._page_limits = {}
        self._index_limits = {}

    @property
    def checkpoint_byte_budget(self):
        return self.program.checkpoint_byte_budget

    def snapshot(self, slot):
        with self._lock:
            checkpoint = self.program.program.snapshot(slot, self.checkpoint_byte_budget)
            return checkpoint if checkpoint.position else None

    def restore(self, slot, checkpoint):
        with self._lock:
            self.program.program.restore(slot, checkpoint)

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
        return max(demands) * len(demands) <= self.program.program.index_budget_bytes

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
                self._page_limits[slots[0]] = limit
                self._index_limits[slots[0]] = index
            return slots

    def release(self, slots):
        slots = tuple(slots)
        with self._lock:
            super().release(slots)
            for slot in slots:
                self._page_limits.pop(slot, None)
                self._index_limits.pop(slot, None)


EXPERT_CACHE = 'expert cache'


class Qwen4Execution:
    def __init__(self, plan, program):
        config = plan.configuration
        pinned = config['tuning_pins']
        g4 = config['g4_sliced_columns']
        narrow_moe = config['narrow_moe_columns']
        self.dispatch = {
            'ceiling': config['capability_ceiling'] or None,
            'g4_sliced': {
                'binding': 'packed-g4-a16-sliced',
                'layout': 'row-major',
                'phase': ['prefill', 'verify'],
                'columns': [2, g4] if g4 >= 2 else [],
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
        if config.get('qsa_pin_refused'):
            self.dispatch['qsa_pin_refusal'] = {
                'requested': 'shape-flexible-paged', 'effective': 'tuned-paged',
                'reason': 'incompatible-kv-format',
            }
        self.program = program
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

        kv = reader_for(self.directory).kv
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
        self._score_pool = NativeScorePool(plan.configuration['device'], program.cuda_stream, self.vocabulary, program._allocation_budget)
        # Speculation reads target scores on the device: the native sampler cannot verify host logits.
        self.device_scores = True
        # Several slots verify and commit their windows together.
        batched_mtp = self.capacity > 1 and program.supports_batched_mtp
        self.mtp = None
        if self.mtp_depth:
            self.mtp = (Qwen4BatchedMtp(self, self.mtp_depth, adaptive_depth=plan.configuration['adaptive_depth'])
                        if batched_mtp else SerialMtpExecution(self, self.mtp_depth))
        if self.mtp is not None:
            self.mtp.checkpoint_support = True

    def cache_targets(self):
        return {EXPERT_CACHE: self.program.cache_target_bytes}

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
        return NativeGenerationSampler(policy, self.graphs, self.program._allocation_budget)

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
        self.leased.add(free)
        return free

    def release(self, slot):
        if slot in self.leased:
            self.leased.discard(slot)
            self.program.release(slot)

    def frontiers(self):
        return [self.program.frontier_of(slot) if slot in self.leased else 0 for slot in range(self.capacity)]

    def _frontier(self, slot):
        return self.program.frontier_of(slot)

    def capabilities(self, mode):
        return {'state_format': f'qwen4-native-{self.kv_dtype}-index-{self.indexer_dtype}', 'kv_cache_dtype': self.kv_dtype,
                'cuda_graphs': self.graphs, 'mtp_depth': self.mtp_depth, 'capacity': self.capacity,
                'vocabulary': self.vocabulary, 'max_batch_size': self.batch_size, 'output_capacity': self.output_capacity}

    def resolved_placements(self):
        program = self.program
        experts = ('file' if program.experts_file_backed else
                   'host' if program.experts_tiered else 'device')
        return {
            'trunk experts': {'backing': experts},
            'Engram': {'backing': 'file' if program.engram_file_backed else 'host',
                       'mtp_access': 'mapped-host' if program.resident_mtp_rows else 'staged'},
            'embedding and fixed host weights': {'backing': 'host'},
            'token embedding': {'backing': 'host',
                                'mtp_access': 'device-copy' if program.resident_mtp_rows else 'staged'},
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
                'engram': 'file-backed' if self.program.engram_file_backed else 'host-packed',
                'embedding': 'host-packed',
                'expert_weights': experts,
                'kv_placement': 'streamed' if self.program.kv_streamed else 'device',
                'batched_mtp_inputs': ('device-embedding / mapped-host-engram'
                                       if self.program.resident_mtp_rows else 'host-staged'),
                'mtp_verification': 'batched-replay' if isinstance(self.mtp, Qwen4BatchedMtp)
                else 'per-sequence' if self.mtp else None,
                'mtp_proposal_rows': self.program.proposal_rows,
                'indexer_dtype': self.indexer_dtype,
                'prefill_arithmetic': self.prefill_arithmetic, 'decode_arithmetic': self.decode_arithmetic,
                'dispatch': self.dispatch,
                'prepared': json.loads(self.program.binding_record())}

    def speculative_statistics(self):
        return dict(self.mtp.statistics) if self.mtp else None

    def memory_statistics(self):
        return {'managed_host_bytes': self.program.managed_host_bytes,
                'host_weights_bytes': self.program.host_weight_bytes,
                'resident_weights_bytes': self.program.device_weight_bytes,
                'kv_pages': self.program.kv_pages, 'free_kv_pages': self.program.free_kv_pages}

    def close(self):
        self.closed = True
        self.leased = set()
        self._score_pool.close()
        self.program = None
        self._tokenizer = None

    def execute_token(self, batch, *, mode):
        with self._lock:
            slot = int(batch.sequence)
            if (mode != 'default' or slot not in self.leased
                    or self._frontier(slot) != batch.position or batch.position >= self.context_size
                    or not 0 <= batch.token < self.vocabulary or self.output_capacity < 1):
                raise ValueError('decode token must extend the leased Qwen4 sequence')
            start = perf_counter()
            values = None
            greedy = None
            if batch.request_argmax and not batch.return_scores:
                greedy = (self.program.execute_argmax([batch.token], batch.position, 0, slot=slot),)
            else:
                values = self._score_buffer(1)
                self.program.execute_device([batch.token], batch.position, [0], values.data_ptr(), slot=slot)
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
            start = perf_counter()
            if (len(groups) > 1 and not self.mtp_depth
                    and all(at.size == 1 and selected.size == 1 for _, at, selected in groups)):
                # Ordinary decode for several sequences: one forward pass.
                values = self._score_buffer(len(groups))
                try:
                    self.program.execute_decode_batch([slot for slot, _, _ in groups],
                                                      [int(tokens[at[0]]) for _, at, _ in groups], values.data_ptr())
                except Exception as error:
                    raise RuntimeError('Qwen4 native forward failed after sequence admission') from error
                rows = np.asarray([int(at[0]) for _, at, _ in groups], dtype=np.int32)
                order = np.argsort(rows, kind='stable')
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

    def supports(self, context):
        return (context.artifact.architecture == self.architecture
                and context.artifact.metadata.get('artifact_format') == PROFILE)

    def resolve(self, context):
        profile = context.profile
        scheduling = profile.get('scheduling', {})
        kv_dtype = profile.get('kv_cache', {}).get('dtype', 'auto')
        text = context.artifact.metadata['config']
        memory = profile.get('memory', {})
        backing = memory.get('backing', {})
        dev = profile.get('dev_overrides', {})
        kernels = profile.get('kernel_bindings', {})
        g4_binding = kernels.get('g4_sliced', 'auto')
        if kernels.keys() - {'g4_sliced'} or g4_binding not in ('auto', 'disabled'):
            raise ValueError('Qwen4 kernel_bindings.g4_sliced accepts auto or disabled')
        regions = profile.get('region_bindings', {})
        qsa_binding = regions.get('qsa', 'auto')
        if regions.keys() - {'qsa'} or qsa_binding not in ('auto', 'shape-flexible-paged'):
            raise ValueError('Qwen4 region_bindings.qsa accepts auto or shape-flexible-paged')
        experts = backing.get('experts', 'auto')
        precision = profile.get('precision', {})
        if precision.keys() - {'activations', 'prefill', 'decode', 'indexer'}:
            raise ValueError('unsupported Qwen4 activation setting')
        indexer = precision.get('indexer', 'auto')
        if indexer not in ('auto', 'bf16', 'int8-protected'):
            raise ValueError('Qwen4 indexer precision requires auto, bf16 or int8-protected')
        activation = precision.get('activations', 'auto')
        if activation not in ('auto', 'bf16', 'a16', 'int8', 'a8'):
            raise ValueError('Qwen4 activation precision requires BF16 or INT8')
        if activation == 'auto':
            activation = 'a16'
        prefill = precision.get('prefill', activation)
        decode = precision.get('decode', activation)
        if any(value not in ('bf16', 'a16', 'int8', 'a8') for value in (prefill, decode)):
            raise ValueError('Qwen4 phase activation precision requires BF16 or INT8')
        spec = native_speculation_settings(profile, supports_recurrent_checkpoints=True,
                                           supports_adaptive_depth=True)
        depth = spec.get('max_tokens', 3) if spec['method'] == 'mtp' else 0
        if spec['method'] == 'mtp' and (type(depth) is not int or not 1 <= depth <= 8):
            raise ValueError('Qwen4 MTP requires a proposal depth of 1 through 8')
        if depth and not text.get('mtp_draft_layers', 0):
            if profile.get('speculative', {}).get('method') == 'mtp':
                logger.warning('MTP unavailable: the GGUF has no MTP draft block. Using standard decode.')
            depth = 0
        if (spec['method'] not in (None, 'none', 'mtp')
                or spec.get('mtp_draft_arithmetic') is not None
                or spec.get('mtp_draft_head') not in (None, 'auto', 'full', 'optimized')
                or kv_dtype not in ('auto', 'bf16', 'bfloat16', 'int8-protected')
                or profile.get('vision')
                or profile.get('sampling_backend', 'auto') != 'auto'):
            raise ValueError('Qwen4 native recipe requires text input, BF16 or protected INT8 KV and ordinary execution')
        # Batched decode and MTP: up to 32 sequences per step (the native slot limit); RAM
        # offloading keeps their KV in pinned memory when it does not fit.
        capacity = scheduling.get('max_sequences', 'auto')
        capacity = 8 if capacity == 'auto' else capacity
        if type(capacity) is not int or not 1 <= capacity <= 32:
            raise ValueError('Qwen4 sequence capacity must be in [1,32]')
        limit = context.artifact.metadata['config']['max_position_embeddings']
        context_size = profile.get('context_size', 'auto')
        batch_size = scheduling.get('prefill_chunk_size', scheduling.get('max_batch_tokens', 'auto'))
        config = {
            'artifact_path': context.artifact.path, 'device': profile.get('device', 0),
            'context_size': min(limit, 8192) if context_size == 'auto' else context_size,
            'batch_size': (1024 if memory.get('elastic_workspace') else 128) if batch_size == 'auto' else batch_size,
            'auto_prefill': batch_size == 'auto',
            'shared_prefix_cache': bool(any(profile.get('recurrent_checkpoints', {}).values()) or memory.get('preempt')),
            'output_capacity': scheduling.get('max_output_rows', 128),
            'kv_dtype': 'bf16' if kv_dtype == 'bfloat16' else kv_dtype,
            'flexible_qsa': qsa_binding == 'shape-flexible-paged',
            'attention_geometry': tuple(text.get(name, default) for name, default in (
                ('head_dim', 256), ('num_attention_heads', 16), ('num_key_value_heads', 2),
                ('indexer_n_heads', 4), ('indexer_head_dim', 128))),
            'cuda_graphs': profile.get('cuda_graphs', True), 'capacity': capacity, 'mtp_depth': depth,
            'mtp_draft_head': spec.get('mtp_draft_head') or 'auto',
            'prefill_arithmetic': 'protected-a8' if prefill in ('a8', 'int8') else 'a16',
            'indexer_dtype': indexer,
            'expert_placement': {'ram': 'slots', 'file': 'file-slots'}.get(experts, experts),
            'expert_host_cache_mib': dev.get('expert_host_cache_mib', 0),
            'direct_expert_io': memory.get('expert_file_io') == 'direct',
            'expert_prefetch': memory.get('expert_prefetch', False),
            'expert_file_graphs': memory.get('expert_file_graphs', False),
            'kv_placement': 'streamed' if backing.get('kv') == 'ram' else backing.get('kv', ''),
            'file_engram': backing.get('engram') == 'file',
            'host_engram_required': backing.get('engram') == 'ram',
            'expert_cache_mib': -1 if dev.get('expert_cache_mib') == 'auto' else dev.get('expert_cache_mib', 0),
            'tier_mtp_experts': backing.get('mtp_experts') == 'ram',
            'prefix_cache_mib': memory.get('prefix_cache_mib', 256),
            'preempt': memory.get('preempt', False),
            'elastic_workspace': memory.get('elastic_workspace', False),
            'decode_arithmetic': 'protected-a8' if decode in ('a8', 'int8') else 'a16',
            'adaptive_depth': spec.get('adaptive_depth', True),
            'depth_costs_ms': [float(value) for value in spec.get('depth_costs_ms') or []],
            'expert_profile': memory.get('expert_profile', ''),
            'replay_placements': (profile.get('prepared_deployment') or {}).get('placements', {}),
            'replay_cache_targets': (profile.get('prepared_deployment') or {}).get('cache_targets', {}),
            'capability_ceiling': dev.get('capability_ceiling', 0),
            'g4_sliced_columns': 0 if g4_binding == 'disabled' else dev.get('g4_sliced_columns', 32),
            'narrow_moe_columns': dev.get('narrow_moe_columns', 8),
            'expert_adapt_rounds': dev.get('expert_adapt_rounds', 512),
            'memory_log': dev.get('memory_log', False),
            'tuning_pins': (*dev, 'g4_sliced_columns') if g4_binding == 'disabled' else tuple(dev),
            'vram_headroom_mib': dev.get('vram_headroom_mib', 0),
        }
        if (any(type(config[k]) is not int or config[k] < 1
                for k in ('context_size', 'batch_size', 'output_capacity'))
                or config['context_size'] > limit or config['batch_size'] > 8192 or type(config['device']) is not int or config['device'] < 0):
            raise ValueError('invalid Qwen4 native capacities or device')
        return RecipePlan(self.id, self.runtime_type, self.architecture, context.artifact.modes, config, {}, self)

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
        offloaded = placement in ('tiered', 'slots', 'fixed-slots')
        file_experts = placement in ('file', 'file-slots')
        expert_options = []
        if placement in ('auto', 'device'):
            expert_options.append(PlacementOption('device', Backing.DEVICE, Bytes(device_experts, 0)))
        if placement == 'auto' or offloaded:
            expert_options.append(PlacementOption('slots' if placement == 'auto' else placement, Backing.HOST,
                                                  Bytes(0, experts), True))
        if placement == 'auto' or file_experts:
            staging = size['file_staging']
            expert_options.append(PlacementOption('file' if placement == 'file' else 'file-slots', Backing.FILE,
                                                  Bytes(staging, staging)))
        engram_options = []
        if not c['file_engram']:
            engram_options.append(PlacementOption('host', Backing.HOST, Bytes(0, engram), engram > 0))
        if c['file_engram'] or (engram > 0 and not c['host_engram_required']):
            engram_options.append(PlacementOption('file', Backing.FILE))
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
        declaration = ResourceDeclaration(
            resident=Bytes(non_experts + size['kv_tables'], size['staging_chunk']),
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
    def _sizes(plan):
        from shifter import _cuda

        c = plan.configuration
        return _cuda.qwen4_resource_sizes(str(c['artifact_path']), c['context_size'], c['batch_size'],
                                          c['capacity'], c['mtp_depth'], c['mtp_draft_head'],
                                          c['kv_dtype'], c['elastic_workspace'],
                                          c['direct_expert_io'], c['output_capacity'])

    def memory_fallbacks(self, plan):
        from dataclasses import replace

        config = plan.configuration
        if config['batch_size'] > 1024:
            yield replace(plan, configuration={**config, 'batch_size': 1024})

    def request_reserve(self, plan):
        """Device bytes kept free beyond preparation for request-time growth."""
        return self._sizes(plan)['request_reserve']

    def prepare(self, plan, budget=None):
        from shifter import _cuda
        from shifter.recipes.types.memory.planner import prepare_first_fitting
        from shifter.runtime.budgets import budget_limits, prepare_standalone

        config = plan.configuration
        if not _cuda.device_capabilities(config['device'])['compatible']:
            raise ValueError('installed Shifter CUDA binding does not support this device')
        if budget is None:  # direct use: prepared inside a budget as the server would
            return prepare_standalone(_cuda, plan)

        from dataclasses import replace

        kv_format, indexer = _cuda.qwen4_attention_policy(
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
            _cuda.Qwen4LogLevel.DEBUG: logging.DEBUG,
            _cuda.Qwen4LogLevel.INFO: logging.INFO,
            _cuda.Qwen4LogLevel.WARNING: logging.WARNING,
        }

        def diagnostic(level, message):
            if level == _cuda.Qwen4LogLevel.INFO:
                startup_detail(message)
            logger.log(levels[level], "%s", message)

        identity = ''
        if config['expert_profile']:
            from shifter.weights.identity import artifact_identity

            identity = artifact_identity(config['artifact_path'])

        execution = _cuda.Qwen4ExecutionOptions()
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

        placement = _cuda.Qwen4PlacementOptions()
        placement.host_engram_required = config['host_engram_required']
        placement.tier_mtp_experts = config['tier_mtp_experts']
        placement.expert_cache_mib = config['expert_cache_mib']
        placement.expert_host_cache_mib = config['expert_host_cache_mib']
        placement.direct_expert_io = config['direct_expert_io']
        placement.expert_prefetch = config['expert_prefetch']
        placement.expert_file_graphs = config['expert_file_graphs']

        tuning = _cuda.Qwen4Tuning()
        tuning.adaptive_depth = config['adaptive_depth']
        tuning.depth_costs_ms = config['depth_costs_ms']
        tuning.expert_profile = config['expert_profile']
        tuning.capability_ceiling = config['capability_ceiling']
        tuning.g4_sliced_columns = config['g4_sliced_columns']
        tuning.narrow_moe_columns = config['narrow_moe_columns']
        tuning.expert_adapt_rounds = config['expert_adapt_rounds']
        tuning.memory_log = config['memory_log']
        tuning.flexible_qsa = config['flexible_qsa']
        tuning.vram_headroom = config['vram_headroom_mib'] << 20
        tuning.diagnostics = diagnostic
        tuning.artifact_identity = identity
        tuning.workspace_output_rows = config['output_capacity']
        cache_targets = config['replay_cache_targets']
        if cache_targets.keys() - {EXPERT_CACHE} or any(value < 0 for value in cache_targets.values()):
            raise ValueError("invalid Qwen4 prepared cache targets")
        tuning.replay_expert_budget = cache_targets.get(EXPERT_CACHE)

        def attempt(candidate):
            placement.selected = candidate.bindings()
            program = _cuda.Qwen4Program(str(config['artifact_path']), config['device'],
                                         execution, placement, tuning, budget)
            return SharedPreparedRecipe(Qwen4Execution(plan, program), plan.modes)

        prepared, placed = prepare_first_fitting(self.declare_resources(plan), budget_limits(budget), attempt,
                                                 errors=(_cuda.CapacityError,))
        prepared.placement = placed
        return prepared


RECIPE = Qwen4MoeRecipe()
