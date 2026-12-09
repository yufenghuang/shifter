"""Inspect Shifter model metadata without materializing device weights."""
from collections import defaultdict
from pathlib import Path
from shifter.recipes.contracts import Artifact
from .projection_views import projection_views

from .gguf import artifact_schema as _artifact_schema
from .shifter_gguf import INT_PROFILE, PROFILE, SCHEMA


def reader_for(path):
    path = Path(path)
    schema = _artifact_schema(path)
    if schema != SCHEMA:
        raise ValueError('unsupported Shifter artifact schema: ' + schema)
    profile = _artifact_schema(path, key="shifter.profile")
    if profile == "qwen35-mapped-sq":
        from .adapters.ggml_mapped import Reader
    elif profile == "qwen35-mapped-shi4":
        from .adapters.ggml_shi4 import Reader
    elif profile in (PROFILE, INT_PROFILE):
        from .adapters.ggml_qwen35 import Reader
    else:
        raise ValueError('unsupported Shifter GGUF profile: ' + profile)
    return Reader(path)


def architecture_identity(config):
    """Preserve declared model identity; expert count is not an architecture ID."""
    types = {
        'qwen3_5': 'qwen3_5', 'qwen3_5_text': 'qwen3_5',
        'qwen3_5_moe': 'qwen3_5_moe', 'qwen3_5_moe_text': 'qwen3_5_moe',
    }
    classes = {
        'Qwen3_5ForCausalLM': 'qwen3_5',
        'Qwen3_5ForConditionalGeneration': 'qwen3_5',
        'Qwen3_5MoeForCausalLM': 'qwen3_5_moe',
        'Qwen3_5MoeForConditionalGeneration': 'qwen3_5_moe',
    }
    model_type = config.get('model_type')
    declared = config.get('architectures', [])
    if not isinstance(declared, list) or any(not isinstance(v, str) or not v for v in declared):
        raise ValueError('invalid architecture metadata')
    known = {classes[v] for v in declared if v in classes}
    if len(known) > 1:
        raise ValueError('conflicting architecture metadata')
    if model_type is not None:
        if not isinstance(model_type, str) or not model_type:
            raise ValueError('invalid model_type metadata')
        identity = types.get(model_type, model_type)
        if known and identity not in known:
            raise ValueError('conflicting architecture metadata')
        return identity
    if known:
        return known.pop()
    if len(declared) == 1:
        return declared[0]
    raise ValueError('artifact must declare its model architecture')


def _weight_components(meta):
    components = defaultdict(set)
    for role, binding in meta.get('parameters', {}).items():
        family = role.split('/', 1)[0]
        for part in binding.get('parts', [binding]):
            components[part.get('tensor', part.get('object'))].add(family)
    for family, component in meta['model_components'].items():
        for tensor in component.get('resources', {}).values():
            components[tensor].add(family)
    return {tensor: frozenset(families) for tensor, families in components.items()}


def inspect_artifact(path):
    path=Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("expected a Shifter GGUF file")
    if _artifact_schema(path, key="shifter.profile") == "qwen4exp-mapped-sq":
        from .adapters.ggml_qwen4 import PROFILE as qwen4_profile, reader_for as qwen4_reader

        reader = qwen4_reader(path)
        name = reader.kv.get("general.name", path.stem)
        return Artifact(path, "qwen4_moe", False, {"default": None},
                        {"artifact_format": qwen4_profile, "name": name, "serving_name": name,
                         "config": reader.config})
    with_reader=reader_for(path)
    try:
        m=with_reader.meta
        config=m['model_components']['text']['config']
        arch=architecture_identity(config)
        metadata = {
          'name':m.get('name',path.stem),'serving_name':m.get('name',path.stem),'artifact_format':'shifter',
          'config':config,'contract':m['contract'],'weights':m['weights'],
          'model_components':m['model_components'],'preset':m.get('preset','SHI4'),
          'projection_uses':projection_views(with_reader),
          'weight_components':_weight_components(m),
          'parameters':frozenset(m.get('parameters', {}))}
        if 'mtp_proposal' in m:
            metadata['mtp_proposal'] = m['mtp_proposal']
        return Artifact(path, arch, False, {'default': None}, metadata)
    finally:with_reader.close()
