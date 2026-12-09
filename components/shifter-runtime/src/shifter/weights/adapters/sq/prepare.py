"""Materialize canonical SQ GGUF projections into an owned native dense/MoE cache."""
from pathlib import Path
import copy,hashlib,json,os,shutil,tempfile,time
from shifter.startup import startup_progress
from .deferred_cache import DeferredSqCache, fingerprint_file
from collections import defaultdict
import numpy as np
from shifter.weights.adapters.native_artifact.writer import ArtifactWriter
from shifter.weights.adapters.native_artifact.cache import CACHE_NAME, prepared_artifact
from shifter.weights.adapters.native_artifact.schema import TensorSpec,ResourceSpec
from shifter.weights.adapters.native_artifact.layouts import (
    COMPACT_PRODUCTS_H512, PACKED_BALANCED_H512, PACKED_PRODUCTS_H512, packed_balanced_geometry,
    pquant_geometry, signed_product_panel_bytes, signed_product_prepared_panel_bytes,
)
from shifter.weights.shifter_gguf import GROUPED_CODECS, groupwise_conversion_error
from .contract import (BALANCED_CODEC, BALANCED_LAYOUT, CHANNEL_CODECS, COMPACT_TRANSFORMS,
                       H512_INT8_CODEC, H512_INT8_LAYOUT, SQ_CODECS, resolve_product_operand)
from .codecs import unpack_sq
from .packed_balanced import EXTENDED_FORMATS, FEATURE, expand, segment_bytes, unpack_fields
ADAPTER_VERSION=4

def validate_adapter(meta):
    for r in meta['weights']:
        if r['codec'] in SQ_CODECS or r['codec'] in CHANNEL_CODECS:
            n,k=r['shape']
            boundaries = r['input_scale_segments'] + r.get('packed_segments', [])
            if n % 128 or k % 512 or any(s['begin'] % 128 or s['end'] % 128 for s in boundaries):
                raise ValueError('native adapter requires complete M128 channel panels')

def product_rows(meta, roles=None):
    weights = {r['name']: r for r in meta['weights']}
    spans = defaultdict(list)
    for role, product in meta.get('product_operands', {}).items():
        if roles is not None and role not in roles:
            continue
        binding = meta['parameters'][role]
        part = binding.get('parts', [binding])[0]
        record = weights[part['tensor']]
        n, k = record['shape']
        begin, end = part.get('range', (0, n*k))
        product = resolve_product_operand(record, begin, end, product)
        product['from_core'] = product['planes'] == record['core']
        spans[record['name']].append((begin//128//k, end//128//k, product))
    for name, records in spans.items():
        records.sort(key=lambda row: row[0])
        if any(a[1] > b[0] for a,b in zip(records, records[1:])):
            raise ValueError(f'overlapping signed product rows for {name}')
    return spans

def balanced_panels(r, spans):
    """Describe each final device panel using the checkpoint's row coverage."""
    n, k = r['shape']
    panels = [(0, i*128*k, 128*k) for i in range(n//128)]
    tags = {'int8': 0, 'sq2-g4-a1s1': 1, 'sq2-g8-a3s1': 2}
    tags.update({encoding: spec[0] + 3 for encoding, spec in EXTENDED_FORMATS.items()})
    offset = 0
    for segment in r.get('packed_segments', []):
        lo, hi = segment['begin']//128, segment['end']//128
        stride = segment_bytes(segment, k) // (hi-lo)
        for i in range(lo, hi):
            panels[i] = (tags[segment['encoding']], offset, stride)
            offset += stride
    for lo, hi, product in spans:
        if product['products'] == 1 or product.get('compact') or product.get('from_core'):
            continue
        stride = signed_product_panel_bytes(k, product['products'])
        for i in range(lo, hi):
            panels[i] = (3, 0, stride)
    return panels

def uses_compact_product_panels(spans):
    return any(product['products'] == 1 or product.get('compact') for _, _, product in spans)


def has_interleavable_panels(record):
    return any(seg['encoding'] in ('sq2-g4-a1s1', 'sq2-g8-a3s1')
               for seg in record.get('packed_segments', ()))


COALESCED_G4_PANEL_IDS = {'sq4-g4-a1s1': 7, 'shi4-g8-a4s0': 8}
COALESCED_G4_HEADER_BYTES = 16


def has_coalescible_g4_panels(record):
    return (any(seg['encoding'] in COALESCED_G4_PANEL_IDS
                for seg in record.get('packed_segments', ()))
            and max(record['shape']) <= 8192)


def native_spec(r, oid, reader, spans=(), *, interleave_packed=False):
    codec=r['codec']
    if codec=='resource':return ResourceSpec(oid,reader.tensors[r['core']]['bytes'])
    if codec in SQ_CODECS:fmt=f'pq_int{SQ_CODECS[codec]}_g8_a1s1_bf16';layout='pq_channel_m128_h512_v1'
    elif codec in CHANNEL_CODECS:
        fmt='pq_int8_channel_bf16'
        layout={BALANCED_CODEC:BALANCED_LAYOUT,H512_INT8_CODEC:H512_INT8_LAYOUT}.get(codec,'pq_channel_m128_v1')
    elif codec in GROUPED_CODECS:raise groupwise_conversion_error(r['name'],codec)
    else:fmt=codec;layout='contiguous_le_v1'
    if 'packed_segments' in r or spans:
        code_bytes = sum((size + 4 + 255) // 256 * 256 if tag > 3 else size
                         for tag, _, size in balanced_panels(r, spans))
        size = packed_balanced_geometry(r['shape'], code_bytes=code_bytes)['payload_bytes']
        if uses_compact_product_panels(spans) or (interleave_packed and has_interleavable_panels(r)):
            layout = COMPACT_PRODUCTS_H512
        else:
            layout = PACKED_PRODUCTS_H512 if spans else PACKED_BALANCED_H512
        return TensorSpec(oid, tuple(r['shape']), fmt, layout.name, size)
    return TensorSpec(oid,tuple(r['shape']),fmt,layout)

def signed_nibbles(rows):
    lo = (rows & 15).astype(np.int8)
    hi = (rows >> 4).astype(np.int8)
    return np.stack(((lo ^ 8) - 8, (hi ^ 8) - 8), axis=-1).reshape(rows.shape[0], -1)

def interleave_sq2_panel(data, k):
    """Place each K256 tile's code and state planes in vector load order."""
    blocks = np.frombuffer(data, np.uint8).reshape(128, k // 256, 8, 10)
    words = np.ascontiguousarray(blocks[..., :8]).view('<u4')

    def spread(values):
        values = (values | values << 8) & 0x00ff00ff
        values = (values | values << 4) & 0x0f0f0f0f
        return (values | values << 2) & 0x33333333

    codes = spread(words & 65535) | (spread(words >> 16) << 2)
    return codes.transpose(1, 0, 2, 3).tobytes() + blocks[..., 8:].transpose(1, 0, 2, 3).tobytes()


def coalesce_g4_panel(data, k):
    """Transpose K32 and row order, then store the code and state planes."""
    blocks = np.frombuffer(data, np.uint8).reshape(128, k // 32, 18).transpose(1, 0, 2)
    return blocks[..., :16].tobytes() + blocks[..., 16:].tobytes()


def select_compact_products(meta, reader, spans):
    """A radix-8 decomposition with a nonnegative correction is unique."""
    for record in meta['weights']:
        name = record['name']
        if name not in spans:
            continue
        canonical = balanced_panels(record, ())
        for i, (lo, hi, product) in enumerate(spans[name]):
            if product['products'] != 2 or product['radix'] != 8:
                continue
            if product.get('from_core') or any(canonical[p][0] != 2 for p in range(lo, hi)):
                continue
            main_bytes = (hi - lo) * 128 * record['shape'][-1] // 2
            correction = np.frombuffer(reader.read(product['planes']), 'u1', offset=main_bytes)
            if not np.any(correction & 0x88):
                spans[name][i] = lo, hi, {**product, 'compact': True}


def compact_panel_payload(encoding, data, k, products):
    main, states = unpack_fields(encoding, data, 128, k)
    if products['radix'] == 8:
        shift = states >> 3
        main = (main << np.repeat(shift, 8, axis=1)) + np.repeat(shift, 8, axis=1)
        states = ((states & 7) << shift) - 8 * shift

    def nibbles(values):
        unsigned = values.astype(np.uint8) & 15
        return unsigned[:, ::2] | (unsigned[:, 1::2] << 4)

    return nibbles(main), nibbles(states)


def pack_balanced_panels(reader, r, data, destination, spans, *,
                         interleaved=False, coalesce_g4=False):
    n, k = r['shape']
    panels = balanced_panels(r, spans)
    extension = {values[0] + 3: encoding for encoding, values in EXTENDED_FORMATS.items()}
    interleaved = interleaved or uses_compact_product_panels(spans)
    table = np.empty(n//128, '<u4')
    offset = 0
    for i,(tag,source,stride) in enumerate(panels):
        table[i] = (offset << 2) | min(tag, 3)
        if tag in extension:
            panel = data[source:source+stride]
            codec, header_bytes = tag-3, 4
            if coalesce_g4 and (mode := COALESCED_G4_PANEL_IDS.get(extension[tag])):
                codec, header_bytes = mode, COALESCED_G4_HEADER_BYTES
                panel = coalesce_g4_panel(panel, k)
            destination[offset:offset+4] = (codec << 16).to_bytes(4, 'little')
            begin = offset + header_bytes
            destination[begin:begin+stride] = panel
            stride = (stride + header_bytes + 255) // 256 * 256
        elif tag != 3:
            panel = data[source:source+stride]
            if tag in (1, 2) and interleaved:
                panel = interleave_sq2_panel(panel, k)
            destination[offset:offset+stride] = panel
        offset += stride
    sidecars = [(lo, hi, product) for lo, hi, product in spans
                if product['products'] != 1 and not product.get('from_core')]
    if sidecars:
        original = (expand(r, data) if 'packed_segments' in r
                    else np.frombuffer(data, 'i1').reshape(n, k))
        for lo, hi, product in sidecars:
            rows = (hi-lo)*128
            radix, count = product['radix'], product['products']
            raw = np.frombuffer(reader.read(product['planes']), 'u1')
            split = rows*k//2
            main = raw[:split].reshape(rows,k//2)
            correction = raw[split:].reshape(rows,k//16)
            for panel in range(lo, hi):
                first = (panel-lo)*128
                m = main[first:first+128]
                c = correction[first:first+128]
                reconstructed = radix * signed_nibbles(m).astype(np.int16)
                reconstructed += np.repeat(signed_nibbles(c), 8, axis=1)
                if not np.array_equal(reconstructed.clip(-128,127),
                                      original[panel*128:(panel+1)*128]):
                    raise ValueError(f"signed product codes differ from {r['name']}")
                if product.get('compact'):
                    continue
                point = int(table[panel]) >> 2
                destination[point:point+4] = (radix | (count << 8)).to_bytes(4, 'little')
                data_start = point+4
                data_end = data_start+128*k*9//16
                destination[data_start:data_end] = np.concatenate((m,c),axis=1).tobytes()
    return table

def reconstruct(reader, r, spec, spans=(), *, coalesce_g4=False, sq_tail_only=False):
    data = None if sq_tail_only else reader.read(r['core'])
    codec=r['codec']
    if codec in SQ_CODECS or codec in CHANNEL_CODECS:
        n,k=r['shape'];sq=codec in SQ_CODECS
        packed = spec.layout in (PACKED_BALANCED_H512.name, PACKED_PRODUCTS_H512.name, COMPACT_PRODUCTS_H512.name)
        g = (packed_balanced_geometry(r['shape'], spec.encoded_bytes) if packed
             else pquant_geometry(spec.format,r['shape']))
        start = g['scale_offset'] if sq_tail_only else 0
        raw=bytearray((g['scale_offset'] + g['scale_bytes'] if packed else g['payload_bytes'])+(k*2 if sq else 0)-start)
        if sq:
            if not sq_tail_only:
                q,states=unpack_sq(data,SQ_CODECS[codec]);raw[:len(q)]=q;raw[g['high_offset']:g['high_offset']+len(states)]=states
            raw[-k*2:]=reader.read(r['signs'])
        elif packed:
            table = pack_balanced_panels(reader, r, data, raw, spans,
                                         interleaved=spec.layout == COMPACT_PRODUCTS_H512.name,
                                         coalesce_g4=coalesce_g4)
        else:raw[:len(data)]=data
        co=np.frombuffer(reader.read(r['output_scale']),'<u2').reshape(n//128,128);ci=np.frombuffer(reader.read(r['input_scale']),'<u2').reshape(-1,k);sc=np.empty((n//128,128+k),'<u2');sc[:,:128]=co
        for seg in r['input_scale_segments']:sc[seg['begin']//128:seg['end']//128,128:]=ci[seg['scale_index']]
        scale = g['scale_offset'] - start
        raw[scale:scale+g['scale_bytes']]=sc.tobytes()
        if codec in (BALANCED_CODEC, H512_INT8_CODEC):
            raw.extend(reader.read(r['signs']))
        if codec == BALANCED_CODEC:
            pre = reader.read(r['pre_rotation_scale'])
            if COMPACT_TRANSFORMS in reader.meta['contract']['required_features']:
                domains = np.frombuffer(pre, '<u2').reshape(-1, k)
                expanded = np.empty((n//128,k), dtype='<u2')
                for segment in r['input_scale_segments']:
                    expanded[segment['begin']//128:segment['end']//128] = domains[segment['scale_index']]
                pre = expanded.tobytes()
            if any(product['products'] == 1 for _, _, product in spans):
                panels = np.frombuffer(pre, '<u2').reshape(-1, k)
                for lo, hi, product in spans:
                    if product['products'] == 1 and np.any(panels[lo:hi] != panels[lo]):
                        raise ValueError(f"1P requires a single pre-rotation scale for {r['name']}")
            raw.extend(pre)
        if packed:
            if codec != BALANCED_CODEC:
                # Embedding lookup uses the packed code panel and channel scales.
                # Keep the shared native panel geometry for its unused transform slots.
                raw.extend(bytes(2*k*(1+n//128)))
            raw.extend(table.tobytes())
        return raw
    return data

def prepare(path, cache, *, reader_factory, compact_products=False, product_roles=None,
            interleave_packed=False, defer_sq=False, on_cache=None):
    path=Path(path);reader=reader_factory(path)
    try:
        validate_adapter(reader.meta)
        for name in reader.companions:reader.read(name)
        meta=reader.meta
        base_metadata = {key: value for key, value in meta.items() if key != 'mtp_proposal'}
        identity_input=f'shifter-cache-v{ADAPTER_VERSION}:'.encode() + json.dumps(base_metadata,sort_keys=True,separators=(',',':')).encode()
        if FEATURE in meta['contract']['required_features']:
            identity_input += b':packed-balanced-device-v1'
            if any(s['encoding'] in EXTENDED_FORMATS for r in meta['weights']
                   for s in r.get('packed_segments', ())):
                identity_input += b':extended-packed-channel-panels-v1'
        declared_roles = meta.get('product_operands', {})
        roles = frozenset(product_roles) if product_roles is not None else declared_roles.keys()
        if unknown := roles - declared_roles.keys():
            raise ValueError(f'unknown signed-product roles: {", ".join(sorted(unknown))}')
        product_spans = product_rows(meta, roles)
        if len(roles) != len(declared_roles):
            identity_input += b':selected-signed-product-roles-v1:'
            identity_input += json.dumps(sorted(roles), separators=(',', ':')).encode()
        if product_spans:
            identity_input += b':packed-signed-products-v2'
            if compact_products:
                identity_input += b':compact-sq2-product-panels-v1'
            if any(record['name'] in product_spans and
                   any(seg['encoding'] == 'sq2-g4-a1s1' for seg in record.get('packed_segments', ()))
                   for record in meta['weights']):
                identity_input += b':interleaved-g4-product-panels-v1'
            for record in meta['weights']:
                if record['name'] not in product_spans:
                    continue
                k = record['shape'][-1]
                if any(signed_product_prepared_panel_bytes(k, product['products']) >= 128*k
                       for _, _, product in product_spans[record['name']]):
                    identity_input += b':raw-product-panels-v1'
                    break
        if interleave_packed and any(has_interleavable_panels(r) for r in meta['weights']):
            identity_input += b':interleaved-canonical-sq2-v1'
        if interleave_packed and any(has_coalescible_g4_panels(r) for r in meta['weights']):
            identity_input += b':coalesced-g4-channel-panels-v1'
        identity=hashlib.sha256(identity_input).hexdigest();dest=Path(cache).resolve()/identity
        fingerprint = fingerprint_file(reader.f)
        if dest.exists():
            if on_cache is not None:
                on_cache(True)
            receipt=json.loads((dest/'receipt.json').read_text());native=prepared_artifact(dest)
            if receipt.get('adapter_version')!=ADAPTER_VERSION or not receipt.get('complete') or receipt.get('identity')!=identity:raise ValueError('incomplete/mismatched cache')
            st=native.stat()
            if receipt.get('native_stat')!=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,inode=st.st_ino):raise ValueError('prepared native cache changed; remove/rebuild this cache explicitly')
            if receipt['validated_input_stat']!=fingerprint:
                for name in reader.tensors:reader.read(name)
                receipt['validated_input_stat']=fingerprint;(dest/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
            return dest
        if on_cache is not None:
            on_cache(False)
        if compact_products and product_spans:
            select_compact_products(meta, reader, product_spans)
        dest.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix=identity+'.',dir=dest.parent));records=meta['weights'];objects={r['name']:f'tensor/{i:06d}' for i,r in enumerate(records)}
        product_planes = sorted({product['planes'] for spans in product_spans.values()
                                 for _, _, product in spans if not product['from_core'] and not product.get('compact')})
        product_specs = [ResourceSpec(name, reader.tensors[name]['bytes']) for name in product_planes]
        specs = [native_spec(r, objects[r['name']], reader, product_spans.get(r['name'], ()),
                             interleave_packed=interleave_packed) for r in records] + product_specs
        def binding(b):return {'object':objects[b['tensor']]} if 'tensor' in b else {'parts':[{'object':objects[p['tensor']],'range':p['range']} for p in b['parts']]}
        components=copy.deepcopy(meta['model_components'])
        for c in components.values():c['resources']={k:objects[v] for k,v in c.get('resources',{}).items()}
        uses=copy.deepcopy(meta['projection_uses'])
        for u in uses:u['activation_policy']={'a8':'AllowA8','a16':'A16Only'}[u['activation_policy']];u['auxiliaries']={k:binding(v) for k,v in u['auxiliaries'].items()}
        checks=[];started=time.monotonic()
        pending = []
        total = len(records) + len(product_planes)
        startup_progress('Preparing GGUF tensors', 0, total)
        writer = None
        try:
            writer = ArtifactWriter(
                stage/CACHE_NAME, specs, components=components,
                bindings={k: binding(v) for k, v in meta['parameters'].items()},
                uses=uses, metadata=meta['model_metadata'],
                provenance={'shifter_gguf': identity,
                            'execution_profile': meta['contract']['execution_profile']})
            for i, (r, spec) in enumerate(zip(records, specs)):
                name = r['name']
                oid = objects[name]
                bits = SQ_CODECS.get(r['codec']) if defer_sq else None
                extents = None
                if bits and spec.layout == 'pq_channel_m128_h512_v1':
                    core = r['core']
                    extents = reader.direct_tensor_extents(core)
                if extents:
                    scale = pquant_geometry(spec.format, r['shape'])['scale_offset']
                    tail = reconstruct(reader, r, spec, sq_tail_only=True)
                    writer.write_region(oid, scale, tail)
                    pending.append((i, oid, extents, bits * 4, scale, len(tail)))
                    checks.append(dict(tensor=name))
                else:
                    data = reconstruct(reader, r, spec, product_spans.get(name, ()),
                                       coalesce_g4=interleave_packed and has_coalescible_g4_panels(r))
                    writer.write_object(oid, data)
                    checks.append(dict(tensor=name, prepared_sha256=hashlib.sha256(data).hexdigest()))
                startup_progress('Preparing GGUF tensors', i + 1, total)
            for i, name in enumerate(product_planes, len(records) + 1):
                writer.write_object(name, reader.read(name))
                startup_progress('Preparing GGUF tensors', i, total)
            result = DeferredSqCache(path, fingerprint, dest, writer, pending, checks,
                                     ADAPTER_VERSION, started)
            result.validate_source()
            if pending:
                writer.preview_private()
                return result
            result.publish()
            return dest
        except BaseException:
            if writer is not None:
                writer.abort()
            shutil.rmtree(stage)
            raise
    finally:reader.close()
