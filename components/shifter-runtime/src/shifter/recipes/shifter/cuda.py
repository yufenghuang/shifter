"""Shifter CUDA component composition and artifact preparation."""
from contextlib import nullcontext
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from shifter.configuration.activation import (
    DEFAULTS as ACTIVATION_DEFAULTS,
    resolve_activation_controls, resolve_projection_precision, resolve_proposal_arithmetic,
)
from shifter.configuration.verifier import a4_verification_enabled
from shifter.recipes.types.cuda.configuration import native_speculation_settings
from shifter.recipes.contracts import RecipePlan
from shifter.recipes.prepared import SharedPreparedRecipe
from shifter.startup import startup_detail, startup_progress, startup_reused

logger = logging.getLogger(__name__)


SLOT_CACHE = 'routed expert slots'
# Floating-point and block-scaled artifact codecs outside Shifter's integer tensor types.
FLOATING_LOW_PRECISION_CODECS = frozenset(
    ('nvfp4', 'fp8_e4m3fn_row_bf16', 'fp8_e4m3fn_block128x128_bf16', 'nf4_g16_e4m3fn'))

class ShifterCudaRecipe:
    supports_resource_limits = True
    explicit_ram_cap_for_experts = True
    runtime_type='cuda'
    priority=100
    provenance={'project':'Shifter Engine','role':'Shifter-format CUDA model programs, regions and kernels'}
    def supports(self,context):
        return context.artifact.architecture==self.architecture and context.artifact.metadata.get('artifact_format')=='shifter'
    def resolve(self,context):
        if not self.supports(context):raise ValueError('incompatible artifact architecture')
        from shifter_quant import Format
        from shifter.weights.shifter_gguf import GROUPED_CODECS, groupwise_conversion_error
        p = context.profile
        if p.get('dev_overrides'):
            raise ValueError('development overrides are supported by the Qwen4 CUDA recipe')
        memory = p.get('memory', {})
        backing = memory.get('backing', {})
        experts = {'ram': 'slots'}.get(backing.get('experts'), backing.get('experts', 'auto'))
        if backing.get('kv') not in (None, 'auto', 'device') or backing.get('engram') not in (None, 'auto'):
            raise ValueError('the selected recipe has no compatible backing for this KV or Engram placement')
        if backing.get('mtp_experts') not in (None, 'auto', 'device') or experts not in ('auto', 'device', 'slots') or (experts == 'slots' and self.architecture != 'qwen3_5_moe'):
            raise ValueError('the selected recipe has no compatible expert placement')

        if p.get('packed_replay_inputs') is False:
            logger.warning("packed_replay_inputs=false is unavailable; the native recipe uses packed replay inputs")
        spec = native_speculation_settings(p)
        method = spec['method']
        if method not in ('none', None, 'mtp'):
            raise ValueError('unsupported speculative method')
        depth = 0
        used_components = {'text'}
        if method == 'mtp':
            requested_depth = spec.get('max_tokens')
            depth = 3 if requested_depth in (None, 'auto') else requested_depth
            if type(depth) is not int or not 1 <= depth <= 5:
                raise ValueError('MTP depth must be in [1,5]')
            if context.artifact.metadata['model_components'].get('mtp'):
                used_components.add('mtp')
            else:
                logger.warning("MTP%d unavailable for %s: the GGUF has no MTP draft block (NextN). "
                               "Using standard decode.", depth, context.artifact.path.name)
                depth = 0
        by_weight = context.artifact.metadata.get('weight_components', {})
        for record in context.artifact.metadata['weights']:
            families = by_weight.get(record.get('name'))
            if families and families <= {'text', 'mtp', 'proposal', 'vision', 'dflash2'} and not families & used_components:
                continue
            codec = record['codec']
            # Shifter computes with INT4, INT8 and BF16 arithmetic only.
            if codec in FLOATING_LOW_PRECISION_CODECS:
                raise ValueError(f'native CUDA serving supports Shifter integer weights and BF16. Convert {codec} before serving.')
            if codec in GROUPED_CODECS:
                raise groupwise_conversion_error(record.get('name', codec), codec)
            if codec.startswith(('sq','shi')):
                Format.parse(codec)
        regions=self.region_type().resolve(p.get('region_bindings'))
        from shifter.kernels.cuda import CudaProjectionKernels
        kernels=CudaProjectionKernels.resolve(p.get('kernel_bindings'))
        shi_profile=p.get('shi_execution','artifact')
        if shi_profile not in ('artifact','three-product-dynamic'):
            raise ValueError('unknown SHI execution profile')
        if shi_profile!='artifact' and not any(r['codec'] == 'balanced-shi4-g8-v1' for r in context.artifact.metadata['weights']):
            raise ValueError('three-product execution requires SHI4 G8 projections')
        uses = context.artifact.metadata.get('projection_uses')
        features = context.artifact.metadata['contract']['required_features']
        static_three = 'static-3p-clipping' in features
        # Balanced SHI4 uses its own activation arithmetic. Protect eligible
        # ancillary INT8 projections in the mixed profile.
        protected_a8 = 'protected-a8' in features or 'balanced-h512-pre-scale' in features
        if shi_profile != 'artifact' or static_three:
            if self.architecture != 'qwen3_5':
                raise ValueError('three-product SHI requires the dense model program')
            for use in uses or ():
                for operand in use.operands:
                    if operand.codec == 'balanced-shi4-g8-v1':
                        rows, columns = operand.shape
                        supported = 0 < columns <= 32768 and columns % 512 == 0 and rows % 128 == 0
                    else:
                        continue
                    if not supported:
                        raise ValueError(f'{use.role} {operand.shape} prefill A4/3P has no compatible kernel')
        kv=p.get('kv_cache',{})
        for key in sorted(kv.keys() - {'dtype', 'rotation', 'group_size', 'scale'}):
            logger.warning("Unknown KV cache setting %r; using supported recipe settings", key)
        kv_dtype=kv.get('dtype','auto')
        if kv_dtype == 'auto':
            kv_dtype = 'bf16' if kv.get('rotation') == 'none' else 'int8-protected'
        if kv_dtype in ('int8', 'int8-protected'):
            if kv.get('rotation','qkv') not in ('qkv','hadamard') or kv.get('group_size') not in (None,'auto','none') or kv.get('scale',1.0)!=1.0:
                raise ValueError('INT8 KV requires full-head Hadamard Q/K/V and one scale per vector; sub-head groups are unsupported')
        elif kv_dtype not in ('bf16','bfloat16') or kv.get('rotation','none')!='none' or kv.get('scale',1.0)!=1.0 or kv.get('group_size','auto')!='auto':
            raise ValueError('unsupported native KV numerical profile')
        precision = p.get('precision', {})
        for key in sorted(precision.keys() - {*ACTIVATION_DEFAULTS, 'activations', 'projections',
                                               'signed_products', 'verifier'}):
            logger.warning("Unknown precision setting %r; using supported recipe settings", key)
        activation_controls, activation_sources = resolve_activation_controls(precision)
        if p.get('linear_backend','native')!='native':raise ValueError('this recipe uses its declared native projection implementations')
        if p.get('vision',{}):raise ValueError('this recipe currently exposes text execution only')
        context_size=p.get('context_size','auto');context_size=8192 if context_size=='auto' else context_size
        s=p.get('scheduling',{});batch=s.get('prefill_chunk_size',s.get('max_batch_tokens',4096))
        if batch=='auto':batch=4096
        if type(batch) is not int or batch<=0 or batch%128:raise ValueError('prefill chunk must be a positive multiple of 128')
        capacity=s.get('max_sequences',1)
        if type(capacity) is not int or not 1<=capacity<=8:raise ValueError('sequence capacity must be in [1,8]')
        output_capacity = s.get('max_output_rows', 256)
        if type(output_capacity) is not int or not capacity * (depth + 1) <= output_capacity <= 256:
            raise ValueError('max_output_rows must cover a full decode batch and be at most 256')
        if type(context_size) is not int or not 1<=context_size<=context.artifact.metadata['config']['max_position_embeddings']:raise ValueError('context exceeds the model position domain')
        head = (spec.get('mtp_draft_head') or 'auto') if depth else 'auto'
        proposal = context.artifact.metadata.get('mtp_proposal')
        proposal_format = None
        if head == 'auto' and proposal and depth:
            from shifter.weights.adapters.sq.proposal_format import shortlist
            shortlist(proposal)
            head = proposal['format']
        if head not in ('auto', 'full'):
            from shifter.weights.adapters.sq.proposal_format import parse_format
            proposal_format, codec, rotation = parse_format(head)
            hidden = context.artifact.metadata['config'].get('hidden_size')
            if hidden and rotation and hidden % rotation:
                raise ValueError('MTP Hadamard size must divide the LM-head input width')
            if hidden and not rotation and hidden % codec.info.block_elements:
                raise ValueError('MTP SQ block size must divide the LM-head input width')
        draft_arithmetic = resolve_proposal_arithmetic(spec, bool(proposal_format)) if depth else None
        sampling = p.get('sampling_backend', 'auto')
        if sampling not in ('auto', 'native'):
            raise ValueError('unknown CUDA sampling backend')
        if sampling == 'auto':
            sampling = 'native'
        configuration=dict(artifact_execution_profile=context.artifact.metadata['contract'].get('execution_profile','portable'),kernel_bindings=dict(kernels.bindings),region_bindings=dict(regions.bindings),shi_execution=shi_profile,sampling_backend=sampling,kv_dtype='bf16' if kv_dtype == 'bfloat16' else kv_dtype,mtp_optimized=bool(depth and proposal_format),mtp_depth=depth,protected_a8=protected_a8,artifact=str(context.artifact.path),device=int(p.get('device',0)),context_size=int(context_size),
            vocabulary=int(context.artifact.metadata["config"]["vocab_size"]),batch_size=int(batch),capacity=capacity,output_capacity=output_capacity,
            cuda_graphs=bool(p.get('cuda_graphs',True)),cache=str(p.get('cache_dir') or Path.home()/'.cache/shifter-runtime'),
            prepared_cache=p.get('prepared_cache', False))
        if depth and proposal_format:
            configuration['mtp_proposal_format'] = proposal_format
            configuration['mtp_draft_arithmetic'] = draft_arithmetic
            configuration['mtp_proposal'] = proposal
        configuration.update(resolve_projection_precision(
            precision, uses, prepare_a4_verifier=a4_verification_enabled({
                **configuration, 'verifier_activation': precision.get('verifier', 'auto'),
            }),
        ))
        configuration.update(
            expert_placement=experts,
        )
        configuration["activation_controls"] = activation_controls
        configuration["activation_control_sources"] = activation_sources
        configuration["gguf_format_version"] = context.artifact.metadata['contract'].get('format_version')
        configuration["gguf_context_limit"] = context.artifact.metadata['config']['max_position_embeddings']
        configuration["gguf_mtp_proposal_format"] = proposal.get('format') if proposal else None
        return RecipePlan(self.id,self.runtime_type,self.architecture,context.artifact.modes,configuration,self.provenance,self)
    def declare_resources(self, plan):
        """Weights from the artifact's tensor sizes; routed experts are movable on MoE models.

        The sizes are those of the stored tensors, an estimate of the prepared layout. The
        native preparation checks the granted budget and reports any shortfall.
        """
        from shifter.recipes.types.memory.planner import (
            Backing, Bytes, CacheDemand, MovableResource, PlacementOption, ResourceDeclaration,
        )
        from shifter.weights.inspection import reader_for

        c = plan.configuration
        reader = reader_for(Path(c['artifact']))
        try:
            tensors = reader.tensors
            weights = {name: info['bytes'] for name, info in tensors.items() if not name.startswith(('resources.', 'text/resources/'))}
            expert_bytes = sum(size for name, size in weights.items() if '.experts.' in name)
            weight_bytes = sum(weights.values())
        finally:
            reader.close()
        placement = c.get('expert_placement', 'auto')
        if self.architecture != 'qwen3_5_moe' or not expert_bytes:
            return ResourceDeclaration(Bytes(weight_bytes, 0))
        options = []
        if placement != 'slots':
            options.append(PlacementOption('resident', Backing.DEVICE, Bytes(expert_bytes, 0)))
        if placement != 'device':
            options.append(PlacementOption('slots', Backing.HOST, Bytes(0, expert_bytes), True))
        experts = MovableResource('routed weights', expert_bytes, 0, False, tuple(options), placement != 'auto')
        # RAM slots keep a device cache of routed weights, sized once at preparation.
        slots = CacheDemand(SLOT_CACHE, 0, expert_bytes, serves='routed weights', idle_bindings=('resident',))
        return ResourceDeclaration(Bytes(weight_bytes - expert_bytes, 0), (experts,), caches=(slots,))

    def prepare(self, plan, budget=None):
        if budget is None:
            if plan.memory_limits.constrained or plan.configuration['expert_placement'] == 'slots':
                # Direct use with memory settings: prepared inside a budget as the server would.
                from shifter import _cuda
                from shifter.runtime.budgets import prepare_standalone
                return prepare_standalone(_cuda, plan)
            return self._prepare_with_cache(plan)
        from dataclasses import replace

        from shifter import _cuda
        from shifter.recipes.types.memory.planner import prepare_first_fitting
        from shifter.runtime.budgets import budget_limits

        def attempt(candidate):
            configured = replace(plan, configuration={**plan.configuration, 'memory_budget': budget,
                                                      'placements': candidate.bindings()})
            return self._prepare_with_cache(configured)

        prepared, placed = prepare_first_fitting(self.declare_resources(plan), budget_limits(budget), attempt,
                                                 errors=(_cuda.CapacityError,), budget=budget)
        prepared.placement = placed
        return prepared

    def _prepare_with_cache(self, plan):
        if plan.configuration.get('prepared_cache', False):
            return self._prepare(plan, Path(plan.configuration['cache']), persistent=True)
        with TemporaryDirectory(prefix='shifter-weights-') as directory:
            return self._prepare(plan, Path(directory), persistent=False)

    def _prepare(self, plan, cache, *, persistent):
        startup_progress('Inspecting model')
        from shifter.installation.native_components import activate_cuda_backend, active_cuda_availability
        activate_cuda_backend([plan.configuration['device']])
        available=active_cuda_availability(plan.configuration['device'])
        if available['status'] in ('incompatible','unavailable'):
            raise RuntimeError(available['reason'])
        try:
            from shifter import _cuda
        except ImportError as error:
            raise RuntimeError('CUDA model execution requires a native Shifter Engine CUDA build') from error
        capabilities=_cuda.device_capabilities(plan.configuration['device'])
        startup_detail(
            f"GPU {plan.configuration['device']} {capabilities['name']} ({capabilities['architecture']})"
            f" | CUDA build {capabilities['compiled_architecture']}"
        )
        if not capabilities['compatible']:
            raise RuntimeError('native recipe build '+capabilities['compiled_architecture']+' is incompatible with '+capabilities['architecture'])
        if not persistent:
            logger.info("Add --prepared-cache to keep the prepared weights and start faster next time.")
        from shifter.weights.inspection import reader_for
        p=Path(plan.configuration['artifact']);r=reader_for(p)
        try:
            m=r.meta;records={v['name']:v for v in m['weights']}
            data={role:r.read(records[name]['core']) for role,name in m['model_components']['text']['resources'].items()}
            schema=m['contract']['format_version']
            three_clips = getattr(r, "three_product_clipping", [])
            if plan.configuration["shi_execution"] != "artifact":
                three_clips = []
        finally:r.close()
        from shifter.weights.adapters.ggml_qwen35 import VERSION as ggml_version
        from shifter.weights.adapters.ggml_mapped import SQ_VERSION as mapped_version
        from shifter.weights.adapters.ggml_shi4 import VERSION as mapped_shi4
        sq_schema = schema in (ggml_version, mapped_version)
        if schema == mapped_shi4:
            from shifter.weights.adapters.ggml_shi4 import prepare
        elif sq_schema:
            from shifter.weights.adapters.sq.prepare import prepare
        else:
            raise ValueError(f'unsupported serving artifact version: {schema}')
        def cache_status(hit):
            if persistent:
                startup_progress("Validating cache" if hit else "Preparing weights")
                startup_reused("Prepared weights reused" if hit else "")

        prepare_options = dict(on_cache=cache_status)
        if sq_schema:
            from shifter.kernels.cuda import prefer_compact_signed_products, prefer_interleaved_packed_a8

            conf = plan.configuration
            products = conf.get('signed_product_operands', {})
            architecture = capabilities['architecture']
            interleave_packed = prefer_interleaved_packed_a8(
                architecture, conf['capacity'], conf['mtp_depth'], conf['kernel_bindings'])
            prepare_options = dict(compact_products=prefer_compact_signed_products(architecture),
                                   product_roles=products, interleave_packed=interleave_packed)
            budget = conf.get('memory_budget')
            prepare_options['defer_sq'] = hasattr(_cuda, 'DirectSqUnavailable') and not (
                budget is not None and budget.host_offload
            )
            prepare_options['reader_factory'] = type(r)
        from shifter.weights.adapters.native_artifact.cache import prepared_artifact
        from shifter.recipes.shifter.qwen3_5.cuda_program import prepare_program
        def load(weights, pending=None, write_sq=None, *, cached=False):
            proposal = nullcontext()
            if plan.configuration.get('mtp_proposal_format'):
                from shifter.weights.adapters.native_artifact.derived_proposal import prepare_proposal
                startup_progress('Preparing speculative weights')
                proposal = prepare_proposal(
                    weights, p, cache, plan.configuration['mtp_proposal_format'],
                    plan.configuration.get('mtp_proposal'), plan.configuration['device'],
                    arithmetic=plan.configuration['mtp_draft_arithmetic'])
            with proposal as proposal_path:
                return prepare_program(
                    plan, weights, proposal_path=proposal_path, three_product_clipping=three_clips,
                    source_gguf=p if pending else "", direct_sq=pending.direct_inputs if pending else None,
                    write_sq=write_sq, load_label='Uploading prepared weights' if cached else 'Loading model weights')

        entry = prepare(p, cache, **prepare_options)
        if isinstance(entry, Path):
            program = load(prepared_artifact(entry), cached=persistent)
            return self._finish_preparation(plan, data, program)

        pending = entry
        program = None
        try:
            capture = pending.capture() if persistent else nullcontext(None)
            with capture as write_sq:
                program = load(pending.path, pending, write_sq)
            pending.validate_source()
            if persistent:
                startup_progress('Publishing prepared cache')
                pending.publish()
                pending = None
        except _cuda.DirectSqUnavailable as error:
            logger.warning("GPU SQ preparation unavailable; preparing weights on CPU: %s", error)
        except BaseException:
            if program is not None:
                program.close()
            raise
        else:
            return self._finish_preparation(plan, data, program)
        finally:
            if pending is not None:
                pending.abort()

        entry = prepare(p, cache, **dict(prepare_options, defer_sq=False))
        program = load(prepared_artifact(entry), cached=persistent)
        return self._finish_preparation(plan, data, program)

    @staticmethod
    def _finish_preparation(plan, data, program):
        from shifter.recipes.types.cuda.execution import CudaExecution
        from shifter.recipes.shifter.qwen3_5.mtp import MtpExecution
        try:
            execution = CudaExecution(plan, program, data, speculative_factory=MtpExecution)
            return SharedPreparedRecipe(execution, plan.modes)
        except BaseException:
            program.close()
            raise
