"""Numerical and structural validation for the mapped SQ GGUF profile."""

import re
from math import prod

from shifter.weights.shifter_gguf import GROUP_TYPES, GROUPED_CODECS, SQ_TYPE_IDS
from .packed_balanced import FEATURE as PACKED_BALANCED_FEATURE, PACKED_ENCODINGS, segment_bytes

COMPACT_TRANSFORMS = 'compact-transform-scales'
PRODUCT_FEATURE = "signed-g8-product-operands"
FORMAT_VERSION = 'ggml-qwen35-mapped-0.1'
EXECUTION_PROFILE = 'protected-a8'
PRESET = 'SQ4'
BALANCED_PRESETS = frozenset({'SQ2-calibrated', 'SHI2-calibrated'})
BALANCED_CODEC = 'int8-channel-balanced-h512-v1'
BALANCED_PROFILE = 'balanced-h512-a8'
BALANCED_LAYOUT = 'pq_channel_m128_balanced_h512_v1'
H512_INT8_PRESET = 'INT8-H512'
H512_INT8_CODEC = 'int8-channel-h512-v1'
H512_INT8_PROFILE = 'h512-a8'
H512_INT8_LAYOUT = 'pq_channel_m128_h512_v1'
CHANNEL_CODECS = frozenset({'int8-channel-v1', BALANCED_CODEC, H512_INT8_CODEC})
SQ_TYPES = SQ_TYPE_IDS
SQ_CODECS = {f'sq{b}-g8-a1s1-v1': b for b in SQ_TYPES}
SQ_PARAMETERS = {'group':8,'append_bits':1,'shift_bits':1,'base_signed':True,'correction':'unsigned_append','order':'append_then_shift','drop_lsb_bits':0,'saturation':'none'}
FEATURES = frozenset({'typed-cores', 'channel-scales', 'logical-slices',
                      'signed-hadamard-512', 'protected-a8', 'embedded-resources'})
SHI4 = 0x7f010001
SIZES = {0: (1, 4), 30: (1, 2), 26: (1, 4), 24: (1, 1), SHI4: (32, 18),
         GROUP_TYPES[4]: (64, 34), GROUP_TYPES[5]: (64, 42),
         GROUP_TYPES[6]: (64, 50), GROUP_TYPES[8]: (32, 34)}
SIZES.update({SQ_TYPES[b]: (32, 4*b+1) for b in SQ_TYPES})
ROTATION = {'kind': 'normalized_signed_hadamard', 'block': 512,
            'order': 'signs_then_hadamard_then_input_scale'}


def release_contract(preset=PRESET):
    if preset in BALANCED_PRESETS:
        features = (FEATURES - {'protected-a8'}) | {'pre-rotation-scales'}
        profile = BALANCED_PROFILE
    elif preset == H512_INT8_PRESET:
        features = FEATURES - {'protected-a8'}
        profile = H512_INT8_PROFILE
    elif preset == PRESET:
        features = FEATURES
        profile = EXECUTION_PROFILE
    else:
        raise ValueError('unsupported model preset: ' + str(preset))
    return {'format_version': FORMAT_VERSION,
            'required_features': sorted(features), 'execution_profile': profile}


def require(ok, message):
    if not ok:
        raise ValueError('Shifter mapped GGUF: ' + message)


def fields(value, required, optional=()):
    require(isinstance(value, dict), 'expected object')
    require(set(required) <= value.keys(), 'missing fields: ' + str(set(required) - value.keys()))
    require(value.keys() <= set(required) | set(optional),
            'unsupported fields: ' + str(value.keys() - set(required) - set(optional)))


def integer(x, minimum=0):
    return type(x) is int and minimum <= x < 2**64


def identifier(x):
    return isinstance(x, str) and bool(x) and '\0' not in x


def shape(x):
    require(isinstance(x, list) and len(x) <= 4 and all(integer(d, 1) for d in x), 'invalid shape')
    return x


def resolve_product_operand(weight, begin, end, product):
    """Resolve omitted counts without changing explicit checkpoint arithmetic."""
    columns = weight['shape'][-1]
    segments = (segment for segment in weight.get('packed_segments', ())
                if segment['begin'] * columns < end and segment['end'] * columns > begin)
    segments = tuple(segments)
    g4 = bool(segments) and all(segment['encoding'] == 'sq2-g4-a1s1' for segment in segments)
    radix = product.get('radix', 1 if g4 else None)
    require(type(radix) is int, 'unsupported signed product radix')
    count = product.get('products', {1: 1, 8: 2, 16: 3}.get(radix))
    planes = product.get('planes', weight['core'] if count == 1 else None)
    require(type(count) is int and (count, radix) in {(1, 1), (2, 8), (3, 8), (3, 16)}
            and type(product['clip']) in (float, int) and 0 < product['clip'] <= 1,
            'unsupported signed product arithmetic')
    if count != 1 and planes == weight['core']:
        expected = {(2, 8): 'sq3-g8-a3s1', (3, 16): 'shi4-g8-a4s0'}.get((count, radix))
        require(expected and segments and all(s['encoding'] == expected for s in segments),
                'derived products require matching canonical packed rows')
    if count == 1:
        require(g4 and planes == weight['core'], '1P requires canonical packed SQ2-G4A1S1')
        domains = {segment['scale_index'] for segment in weight['input_scale_segments']
                   if segment['begin'] * columns < end and segment['end'] * columns > begin}
        require(len(domains) == 1, '1P requires a single input-scale domain per projection')
    return dict(planes=planes, products=count, radix=radix, clip=product['clip'])


def validate(meta, tensors):
    fields(meta, {'version', 'contract', 'model_components', 'parameters', 'projection_uses',
                  'weights', 'storage', 'name', 'preset', 'model_metadata', 'scope', 'unsupported_components'}, {'provenance', 'product_operands', 'optional_proposal', 'mtp_proposal'})
    require(type(meta['version']) is int and meta['version'] == 1, 'unsupported descriptor version')
    require(identifier(meta['name']) and meta['preset'] in (BALANCED_PRESETS | {PRESET, H512_INT8_PRESET}) and isinstance(meta['model_metadata'],dict), 'unsupported model preset/metadata')
    c = meta['contract']
    fields(c, {'format_version', 'required_features', 'execution_profile'})
    require(c['format_version'] == FORMAT_VERSION, 'unsupported format version')
    expected = release_contract(meta['preset'])
    balanced = meta['preset'] in BALANCED_PRESETS
    require(c['execution_profile'] == expected['execution_profile'], 'unsupported execution profile')
    fs = c['required_features']
    require(isinstance(fs, list) and all(isinstance(f, str) for f in fs), 'invalid required features')
    require(len(set(fs)) == len(fs), 'duplicate required feature')
    packed = PACKED_BALANCED_FEATURE in fs
    compact_transforms = COMPACT_TRANSFORMS in fs
    require(not compact_transforms or balanced, 'compact transforms require balanced H512')
    require(not packed or balanced, 'packed balanced weight storage requires the balanced profile')
    products = meta.get('product_operands', {})
    require(isinstance(products, dict) and bool(products) == (PRODUCT_FEATURE in fs),
            'missing signed product operands or required feature')
    require(not products or balanced, 'signed products require balanced H512 scales')
    extensions = {feature for feature, present in
                  ((PACKED_BALANCED_FEATURE, packed), (PRODUCT_FEATURE, bool(products)),
                   (COMPACT_TRANSFORMS, compact_transforms)) if present}
    require(set(fs) == set(expected['required_features']) | extensions,
            'unsupported or missing required features')
    require(isinstance(meta['weights'], list) and bool(meta['weights']), 'missing weights')
    require(isinstance(meta['storage'], list), 'invalid storage')
    require(len(meta['storage']) == len(tensors), 'storage inventory mismatch')
    storage = {}
    for t in meta['storage']:
        fields(t, {'name', 'shape', 'type', 'offset', 'bytes', 'sha256'})
        name = t['name']
        require(identifier(name) and name not in storage, 'invalid or duplicate storage name')
        require(isinstance(t['sha256'], str) and re.fullmatch('[0-9a-f]{64}', t['sha256']) is not None, 'invalid SHA256')
        require(integer(t['type']) and t['type'] in SIZES, 'unsupported tensor type')
        dims = shape(t['shape'])
        block, size = SIZES[t['type']]
        require((dims[-1] if dims else 1) % block == 0, 'invalid block extent')
        require(integer(t['bytes'], 1) and t['bytes'] == prod(dims) // block * size, 'invalid payload size')
        require(integer(t['offset']) and t['offset'] % 32 == 0, 'invalid payload offset')
        require(name in tensors and all(t[k] == tensors[name][k] for k in ('shape', 'type', 'offset', 'bytes')), 'storage descriptor mismatch')
        storage[name] = t
    used = set()
    weights = {}

    def tensor(name, dims, typ):
        require(identifier(name) and name in storage, 'missing companion/core: ' + str(name))
        require(storage[name]['shape'] == dims and storage[name]['type'] == typ, 'companion/core shape or type mismatch: ' + name)
        used.add(name)

    common = {'name', 'shape', 'codec', 'core'}
    for w in meta['weights']:
        require(isinstance(w, dict), 'invalid weight record')
        codec = w.get('codec')
        extra = set()
        if codec in SQ_CODECS or codec in CHANNEL_CODECS:
            extra = {'input_scale', 'output_scale', 'input_scale_segments'}
            if codec in SQ_CODECS:
                extra |= {'signs', 'rotation', 'quantization'}
            if codec == H512_INT8_CODEC:
                extra |= {'signs', 'rotation'}
            if codec == BALANCED_CODEC:
                require(balanced, 'balanced codec requires flat-A8 profile')
                extra |= {'signs', 'rotation', 'pre_rotation_scale'}
        elif codec in GROUPED_CODECS:
            extra = {'bits', 'group'}
        else:
            require(codec in ('bf16', 'fp32', 'int32', 'resource'), 'unsupported codec: ' + str(codec))
        fields(w, common | extra, {"packed_segments"} if packed and codec in (BALANCED_CODEC, "int8-channel-v1") else ())
        name, dims = w['name'], shape(w['shape'])
        require(identifier(name) and name not in weights, 'invalid or duplicate weight name')
        weights[name] = w
        if codec in SQ_CODECS or codec in CHANNEL_CODECS:
            require(len(dims) == 2, 'channel weight must be a matrix')
            n, k = dims
            require(w['core'] == name + '.weight' and w['input_scale'] == name + '.scale_in'
                    and w['output_scale'] == name + '.scale_out', 'noncanonical companion names')
            if 'packed_segments' in w:
                require(n % 128 == 0 and k % 512 == 0, 'packed channel weights require M128/K512 alignment')
                segments = w['packed_segments']
                require(isinstance(segments, list) and bool(segments), 'invalid packed balanced segments')
                row = size = 0
                compressed = False
                for segment in segments:
                    fields(segment, {'begin', 'end', 'encoding'})
                    begin, end, encoding = (segment[key] for key in ('begin', 'end', 'encoding'))
                    require(integer(begin) and integer(end) and begin == row and begin < end <= n
                            and isinstance(encoding, str)
                            and (encoding == 'int8' or encoding in PACKED_ENCODINGS)
                            and begin % 128 == end % 128 == 0
                            and (codec == BALANCED_CODEC or encoding == 'sq3-g8-a2s2'),
                            'invalid packed balanced row segment')
                    compressed |= encoding != 'int8'
                    row = end
                    size += segment_bytes(segment, k)
                require(compressed and row == n, 'incomplete or uncompressed packed balanced core')
                tensor(w['core'], [size], 24)
            else:
                tensor(w['core'], dims, SQ_TYPES[SQ_CODECS[codec]] if codec in SQ_CODECS else 24)
            tensor(w['output_scale'], [n], 30)
            segs = w['input_scale_segments']
            require(isinstance(segs, list) and bool(segs), 'missing input-scale segments')
            end = 0
            indices = set()
            for seg in segs:
                fields(seg, {'begin', 'end', 'scale_index'})
                require(all(integer(seg[x]) for x in seg) and seg['scale_index'] < len(segs), 'invalid input-scale segment')
                require(seg['begin'] == end and end < seg['end'] <= n, 'noncontiguous input-scale coverage')
                end = seg['end']
                indices.add(seg['scale_index'])
            require(end == n and indices == set(range(max(indices) + 1)), 'incomplete input-scale coverage')
            tensor(w['input_scale'], [len(indices), k], 30)
            if codec == BALANCED_CODEC:
                require(n % 128 == 0 and k % 512 == 0, 'invalid balanced projection geometry')
                signs = w['signs']
                tensor(signs, [k], 30)
                expected_signs = (f"shared.h512.{k}.{storage[signs]['sha256']}" if compact_transforms
                                  else name + '.signs')
                require(signs == expected_signs and w['pre_rotation_scale'] == name + '.scale_pre',
                        'noncanonical balance names')
                tensor(w['pre_rotation_scale'], [len(indices) if compact_transforms else n // 128, k], 30)
                require(w['rotation'] == dict(ROTATION, order='pre_scale_then_signs_then_hadamard_then_input_scale'),
                        'unsupported balanced transform')
            if codec in SQ_CODECS or codec == H512_INT8_CODEC:
                require(w['signs'] == name + '.signs', 'noncanonical signs name')
                tensor(w['signs'], [k], 30)
                require(w['rotation'] == ROTATION and k % 512 == 0, 'unsupported transform')
            if codec in SQ_CODECS:
                require(w['quantization'] == dict(SQ_PARAMETERS, bits=SQ_CODECS[codec]), 'codec parameters differ from registry')
                require(all(type(w['quantization'][k]) is type(v) for k,v in dict(SQ_PARAMETERS,bits=SQ_CODECS[codec]).items()), 'invalid codec parameter types')
        elif extra:
            bits, group = w['bits'], w['group']
            require(type(bits) is int and bits in GROUP_TYPES and type(group) is int
                    and group == (32 if bits == 8 else 64)
                    and codec == f'int{bits}-g{group}-fp16-v1', 'group codec mismatch')
            require(len(dims) == 2 and dims[1] % group == 0, 'invalid grouped matrix')
            require(w['core'] == name + '.weight', 'noncanonical core name')
            tensor(w['core'], dims, GROUP_TYPES[bits])
        else:
            require(w['core'] == name, 'noncanonical plain tensor name')
            require(codec != 'resource' or len(dims) == 1, 'resource must be bytes')
            tensor(w['core'], dims, {'bf16': 30, 'fp32': 0, 'int32': 26, 'resource': 24}[codec])
    require(not packed or any('packed_segments' in w for w in weights.values()), 'missing packed balanced core')
    require(not balanced or any(w['codec'] == BALANCED_CODEC for w in weights.values()), 'missing balanced projections')
    require(meta['preset'] != H512_INT8_PRESET or any(w['codec'] == H512_INT8_CODEC for w in weights.values()), 'missing signed H512 INT8 projections')

    def binding(b):
        require(isinstance(b, dict), 'invalid logical binding')
        if 'tensor' in b:
            fields(b, {'tensor'})
            require(b['tensor'] in weights and weights[b['tensor']]['codec'] != 'resource', 'unknown logical weight')
        else:
            fields(b, {'parts'})
            require(isinstance(b['parts'], list) and bool(b['parts']), 'empty logical slice list')
            for part in b['parts']:
                fields(part, {'tensor', 'range'})
                require(part['tensor'] in weights and weights[part['tensor']]['codec'] != 'resource', 'unknown slice parent')
                span = part['range']
                require(isinstance(span, list) and len(span) == 2 and all(integer(x) for x in span)
                        and span[0] < span[1] <= prod(weights[part['tensor']]['shape']), 'invalid logical slice range')

    require(isinstance(meta['parameters'], dict) and bool(meta['parameters']), 'missing parameters')
    for name, b in meta['parameters'].items():
        require(identifier(name), 'invalid parameter name')
        binding(b)
    packed_embedding = {w['name'] for w in weights.values()
                        if w['codec'] == 'int8-channel-v1' and 'packed_segments' in w}
    if packed_embedding:
        require(packed_embedding == {meta['parameters'].get('text/token_embedding', {}).get('tensor')},
                'unrotated packed channels require a complete embedding binding')
        require(not any(
            part['tensor'] in packed_embedding
            for role, descriptor in meta['parameters'].items() if role != 'text/token_embedding'
            for part in descriptor.get('parts', [descriptor])), 'packed embedding has a projection binding')
    for role, product in products.items():
        fields(product, {'clip'}, {'planes', 'products', 'radix'})
        require(role in meta['parameters'], 'product operand has no projection')
        parts = meta['parameters'][role].get('parts', [meta['parameters'][role]])
        require(len(parts) == 1, 'product operands require one contiguous projection')
        part, = parts
        w = weights[part['tensor']]
        require(w['codec'] == BALANCED_CODEC, 'product operands require balanced H512')
        rows, columns = w['shape']
        begin, end = part.get('range', (0, rows * columns))
        require(begin % (128 * columns) == end % (128 * columns) == 0,
                'product operands require aligned row panels')
        product = resolve_product_operand(w, begin, end, product)
        if product['planes'] == w['core']:
            continue
        require(identifier(product['planes']) and product['planes'] not in used,
                'signed product plane must be a dedicated storage tensor')
        tensor(product['planes'], [(end - begin) * 9 // 16], 24)
    require(used == storage.keys(), 'unowned storage tensor')

    require(isinstance(meta['projection_uses'], list), 'invalid projection uses')
    for u in meta['projection_uses']:
        fields(u, {'parameter', 'input', 'activation_policy', 'auxiliaries'})
        require(u['parameter'] in meta['parameters'] and identifier(u['input']), 'invalid projection reference')
        require(u['activation_policy'] in ('a8', 'a16'), 'unsupported activation policy')
        require(isinstance(u['auxiliaries'], dict), 'invalid auxiliaries')
        for b in u['auxiliaries'].values():
            binding(b)
    require(isinstance(meta['model_components'], dict) and bool(meta['model_components']), 'missing model components')
    for name, component in meta['model_components'].items():
        require(identifier(name) and isinstance(component, dict) and isinstance(component.get('config'), dict), 'invalid component')
        resources = component.get('resources', {})
        require(isinstance(resources, dict), 'invalid resources')
        for resource in resources.values():
            require(resource in weights and weights[resource]['codec'] == 'resource', 'missing component resource')
    require(isinstance(meta['scope'], list) and isinstance(meta['unsupported_components'], list)
            and all(identifier(x) for x in meta['scope'] + meta['unsupported_components'])
            and not set(meta['scope']) & set(meta['unsupported_components']), 'invalid component scope')
