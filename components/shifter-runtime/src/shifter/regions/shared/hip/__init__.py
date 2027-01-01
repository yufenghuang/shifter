"""Bindings for the jointly compiled CUDA regions.

These IDs name real native call tables, not Python copies of fused operations.
The native program validates the complete table and uses it in target and MTP
execution. Each implementation retains its numerical/workspace validation.
"""
from dataclasses import dataclass
from types import MappingProxyType

SHARED_MLP_BINDINGS = MappingProxyType({
    'dense_mlp': 'shifter/regions/cuda/swiglu-v1',
    'routed_mlp': 'shifter/regions/cuda/routed-swiglu-v1',
})


@dataclass(frozen=True)
class CudaRegions:
    """Immutable region closure selected during recipe resolution."""
    bindings: tuple[tuple[str, str], ...]
    implementations = MappingProxyType({})

    @classmethod
    def resolve(cls, pins=None):
        pins = {} if pins is None else pins
        if not isinstance(pins, dict):
            raise ValueError('region bindings must be a mapping')
        for role, implementation in pins.items():
            if role not in cls.implementations or implementation != cls.implementations[role]:
                raise ValueError(f'unsupported CUDA region binding: {role}={implementation}')
        return cls(tuple(cls.implementations.items()))

    def prepare(self, program):
        expected = dict(self.bindings)
        program.bind_regions(expected)
        if dict(program.component_bindings()) != expected:
            raise RuntimeError('prepared native regions differ from the resolved composition')
