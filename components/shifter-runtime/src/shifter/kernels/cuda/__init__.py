"""Prepared narrow CUDA projection operations used by native fused regions."""
from dataclasses import dataclass
from types import MappingProxyType

KERNEL_BINDINGS = MappingProxyType({
    'linear': 'shifter/kernels/cuda/linear-v1',
    'linear_add': 'shifter/kernels/cuda/linear-add-v1',
    'swiglu': 'shifter/kernels/cuda/swiglu-v1',
    'norm_swiglu': 'shifter/kernels/cuda/norm-swiglu-v1',
})


SHI4_3P_ROLES = ('shi4_3p_gate_up', 'shi4_3p_down')
SHI4_3P_THREE_STAGE_WIDE = 'shifter/kernels/cuda/shi4-3p-wide-3stage-v1'
SHI4_3P_IMPLEMENTATIONS = (
    'shifter/kernels/cuda/shi4-3p-general-v1',
    'shifter/kernels/cuda/shi4-3p-rtx5090-v1',
    'shifter/kernels/cuda/shi4-3p-rtx5090-tiled-v1',
    SHI4_3P_THREE_STAGE_WIDE,
)

PACKED_WEIGHTS_ROLE = 'packed_weights'
PACKED_TILED = 'shifter/kernels/cuda/packed-tiled-v1'
PACKED_ROW_MAJOR = 'shifter/kernels/cuda/packed-row-major-v1'

SIGNED_PRODUCTS_ROLE = 'signed_products'
SIGNED_PRODUCTS_E0M3 = 'shifter/kernels/cuda/signed-products-e0m3-v1'
SIGNED_PRODUCTS_GENERAL = 'shifter/kernels/cuda/signed-products-general-v1'
SIGNED_PRODUCTS_RTX4090 = 'shifter/kernels/cuda/signed-products-rtx4090-v1'
SIGNED_PRODUCTS_CUTLASS_SM8X = 'shifter/kernels/cuda/signed-products-cutlass-sm8x-v1'

MOE_EXPERTS_ROLE = 'moe_experts'
MOE_PER_TOKEN = 'shifter/kernels/cuda/moe-expert-per-token-v1'
SQ_WIDE_TILED = 'shifter/kernels/cuda/sq-a8-register-tiled-v1'
SIGNED_PRODUCT_VERIFIER_ROLE = 'signed_product_verifier'
SIGNED_PRODUCT_VERIFIER_REGISTER = 'shifter/kernels/cuda/signed-product-a8-register-v1'
QKV_VERIFIER_ROLE = 'qkv_verifier'
SQ_QKV_JOINT = 'shifter/kernels/cuda/sq-qkv-joint-v1'
GDN_REPLAY_ROLE = 'gdn_replay'
GDN_FUSED_REPLAY = 'shifter/kernels/cuda/gdn-fused-replay-v1'
GDN_RECORD_ROLE = 'gdn_record'
GDN_RECORD_SHARED_QK = 'shifter/kernels/cuda/gdn-record-shared-qk-v1'
VERIFIER_SCHEDULES = MappingProxyType({
    'sq_verifier': ('shifter/kernels/cuda/sq-a8-register-v1', SQ_WIDE_TILED),
    SIGNED_PRODUCT_VERIFIER_ROLE: (SIGNED_PRODUCT_VERIFIER_REGISTER,),
    'moe_verifier_gate': ('shifter/kernels/cuda/moe-sparse-gate-v1',),
    QKV_VERIFIER_ROLE: (SQ_QKV_JOINT,),
    GDN_REPLAY_ROLE: (GDN_FUSED_REPLAY,),
    GDN_RECORD_ROLE: (GDN_RECORD_SHARED_QK,),
    'vocabulary_projection': ('shifter/kernels/cuda/vocabulary-transposed-blas-v1',),
})


def prefer_compact_signed_products(architecture):
    """Whether a CUDA binding can consume compact multi-product storage."""
    return architecture.startswith('sm_8')


def prefer_interleaved_packed_a8(architecture, capacity, draft_depth, bindings):
    pin = bindings.get(PACKED_WEIGHTS_ROLE)
    if pin is not None:
        return pin == PACKED_TILED
    # Qualified on SM86 and SM89 at four verifier columns. Other compatible builds
    # can replay the same layout via the existing packed-weights pin.
    return architecture in ('sm_86', 'sm_89') and draft_depth > 0 and capacity * (draft_depth + 1) == 4


@dataclass(frozen=True)
class CudaProjectionKernels:
    """Immutable kernel closure; codec/shape dispatch stays in each operation."""
    bindings: tuple[tuple[str, str], ...]

    @classmethod
    def resolve(cls, pins=None):
        pins = {} if pins is None else pins
        if not isinstance(pins, dict):
            raise ValueError('kernel bindings must be a mapping')
        bindings = dict(KERNEL_BINDINGS)
        for role, implementation in pins.items():
            if role in SHI4_3P_ROLES and implementation in SHI4_3P_IMPLEMENTATIONS:
                bindings[role] = implementation
            elif role == PACKED_WEIGHTS_ROLE and implementation in (PACKED_TILED, PACKED_ROW_MAJOR):
                bindings[role] = implementation
            elif role == SIGNED_PRODUCTS_ROLE and implementation in (SIGNED_PRODUCTS_GENERAL, SIGNED_PRODUCTS_RTX4090, SIGNED_PRODUCTS_E0M3):
                bindings[role] = implementation
            elif role == MOE_EXPERTS_ROLE and implementation == MOE_PER_TOKEN:
                bindings[role] = implementation
            elif role in VERIFIER_SCHEDULES and implementation in VERIFIER_SCHEDULES[role]:
                bindings[role] = implementation
            elif role not in KERNEL_BINDINGS or implementation != KERNEL_BINDINGS[role]:
                raise ValueError(f'unsupported CUDA kernel binding: {role}={implementation}')
        if bindings.get('sq_verifier') == SQ_WIDE_TILED and bindings.get(PACKED_WEIGHTS_ROLE) != PACKED_TILED:
            raise ValueError('wide tiled SQ verification requires the packed-tiled-v1 binding')
        if bindings.get(QKV_VERIFIER_ROLE) == SQ_QKV_JOINT and bindings.get(PACKED_WEIGHTS_ROLE) != PACKED_TILED:
            raise ValueError('joint SQ QKV verification requires the packed-tiled-v1 binding')
        return cls(tuple(bindings.items()))

    def prepare(self, program):
        expected = dict(self.bindings)
        program.bind_kernels(expected)
        if dict(program.kernel_bindings()) != expected:
            raise RuntimeError('prepared native kernels differ from the resolved composition')


def prepared_projection_bindings(program):
    """Describe effective layouts and dispatch from materialized weights."""
    requested = dict(program.kernel_bindings())
    memory = program.memory()
    interleaved = memory.get('interleaved_packed_weights', 0)
    tiled = memory.get('tiled_append_shift_weights', 0) + memory.get('tiled_expert_weights', 0) + interleaved
    budget_limited = memory.get('packed_tiling_budget_limited', 0)
    packed = PACKED_TILED if tiled else PACKED_ROW_MAJOR
    pin = requested.get(PACKED_WEIGHTS_ROLE)
    automatic = memory.get('packed_tiling_automatic', False)
    reason = 'Tiled where prepared; row-major for remaining weights' if tiled else (
        'Insufficient memory for tiling' if budget_limited and (pin == PACKED_TILED or automatic) else
        'No compatible packed tiling prepared' if pin == PACKED_TILED or automatic else
        'Row-major covers the configured widths without repacking'
    )
    source = ('user specification' if pin == packed else
              'workload heuristic' if automatic and tiled else 'general backend default')
    result = {PACKED_WEIGHTS_ROLE: dict(
        binding=packed, layout='mixed tiled and row-major' if tiled else 'row-major',
        source=source, requested=pin, reason=reason, tiled_weights=tiled, interleaved_packed_weights=interleaved,
    )}

    vocabulary_role = 'vocabulary_projection'
    vocabulary_pin = requested.get(vocabulary_role)
    if vocabulary_pin:
        transpose_bytes = memory.get('vocabulary_transpose_bytes', 0)
        result[vocabulary_role] = dict(
            binding=vocabulary_pin if transpose_bytes else KERNEL_BINDINGS['linear'],
            requested=vocabulary_pin,
            source='user specification' if transpose_bytes else 'general backend default',
            reason=('Prepared vocabulary transpose for 32 output rows' if transpose_bytes else
                    'Vocabulary geometry, output rows or available memory do not support the transpose'),
            persistent_bytes=transpose_bytes,
        )

    product_count = memory.get('signed_product_slices', 0)
    requested_products = requested.get(SIGNED_PRODUCTS_ROLE)
    if product_count or requested_products:
        compact = memory.get('compact_sq2_product_slices', 0)
        tuned = memory.get('wide_tile_product_slices', 0)
        shared = memory.get('sm8x_cutlass_product_slices', 0)
        e0m3 = memory.get('e0m3_one_product_slices', 0)
        if e0m3:
            binding = SIGNED_PRODUCTS_E0M3
            reason = 'G4 one-product projections use symmetric E0M3 with the declared clipping factor'
            default_source = 'E0M3 backend'
        elif tuned:
            binding = SIGNED_PRODUCTS_RTX4090
            reason = 'Wide Ada tiles use shared CUTLASS and signed MMA fallbacks'
            default_source = 'Ada engine default'
        elif shared:
            binding = SIGNED_PRODUCTS_CUTLASS_SM8X
            reason = 'Compatible full-prefill tiles use shared CUTLASS schedules with signed MMA fallback'
            default_source = 'SM8x engine default'
        else:
            binding = SIGNED_PRODUCTS_GENERAL
            reason = 'General signed-product execution'
            default_source = 'general backend default'
        if requested_products == SIGNED_PRODUCTS_RTX4090 and not tuned:
            reason = 'Wide Ada tile binding is unavailable; using a compatible signed-product binding'
        if requested_products == SIGNED_PRODUCTS_E0M3 and not e0m3:
            binding = KERNEL_BINDINGS['linear']
            reason = 'E0M3 one-product binding is unavailable for the prepared projections; using packed A8'
        result[SIGNED_PRODUCTS_ROLE] = dict(
            binding=binding, requested=requested_products,
            source='user specification' if requested_products == binding else default_source,
            reason=reason, compact_sq2_slices=compact, product_slices=product_count,
        )

    general, tuned, tuned_tiled, three_stage = SHI4_3P_IMPLEMENTATIONS
    for role in SHI4_3P_ROLES:
        part = role.removeprefix('shi4_3p_')
        count = memory.get(role, 0)
        pin = requested.get(role)
        if not count and pin is None:
            continue
        tuned_count = memory.get(f'shi4_three_plane_{part}', 0)
        tiled_count = memory.get(f'shi4_tiled_{part}', 0)
        three_stage_count = memory.get(f'shi4_3p_three_stage_wide_{part}', 0)
        # For SM8x the general binding can use balanced tiles too.
        tuned_tiles = min(tiled_count, tuned_count)
        implementations = {general: count - tuned_count - three_stage_count, tuned: tuned_count - tuned_tiles,
                           tuned_tiled: tuned_tiles, three_stage: three_stage_count}
        effective = {key: n for key, n in implementations.items() if n}
        source = 'user specification' if pin and effective == {pin: count} else (
            'SM120 engine default' if tuned_count else
            'SM8x engine default' if tiled_count and memory.get('device_compute_capability', 0) // 10 == 8 else
            'general backend default'
        )
        if pin and effective != {pin: count}:
            reason = ('No 3P projections are active' if not count else
                      'Insufficient memory for tiling' if budget_limited and pin in (tuned_tiled, three_stage) else
                      'Requested binding does not cover all active 3P projections on this build and device')
        elif three_stage_count:
            reason = 'Prepared balanced tiles for full 512-column groups from 2048 columns; general 3P at other widths'
        else:
            reason = 'Prepared for the configured workload'
        result[role] = dict(bindings=effective, requested=pin, source=source, reason=reason,
                            tiled_projections=tiled_count, row_major_projections=count - tiled_count)
    return result
