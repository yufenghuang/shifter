"""Qwen4 GGUF geometry and source-bank views for native CUDA preparation."""

from functools import lru_cache
from pathlib import Path
from math import prod

from shifter.weights.ggml_codecs import codec_for
from shifter.weights.gguf import Directory
from shifter.weights.shifter_gguf import read_json_object, read_metadata

PROFILE = "qwen4exp-mapped-sq"
FEATURES = ("channel-scales-v1", "packed-projection-v1", "row-domains-v1",
            "signed-h512-v1", "siq-codebooks-v1")
TYPES = {0: (1, 4), 1: (1, 2), 24: (1, 1), 26: (1, 4), 30: (1, 2),
         0x7F050005: (32, 12), 0x7F050006: (32, 14), 0x7F050007: (32, 17)}
RAW_TYPES = {"F32": (0, "F32"), "F16": (1, "F16"), "BF16": (30, "BF16"), "I32": (26, "I32")}
PACKED = {"SQ4-G4A1S1": (0x7F030494, "sq4-g4a1s1"), "SQ5-G4A1S1": (0x7F030495, "sq5-g4a1s1"),
          "SQ6-G4A1S1": (0x7F030496, "sq6-g4a1s1"), "SQ8": (0x7F040008, "int8"), "SQ9": (0x7F040009, "int9"),
          "SIQ3.00": (0x7F050005, "siq3.00"), "SIQ3.50": (0x7F050006, "siq3.50"),
          "SIQ4.25": (0x7F050007, "siq4.25")}

PLAIN = ("SQ8", "SQ9")     # signed integers without group states


def codec_layout(type_id):
    codec = codec_for(type_id)
    return codec.layout if codec else None


def _geometry(kv, source):
    def value(name):
        return kv["qwen4exp." + name]

    layers = value("attention.recurrent_layers")
    ratios = value("attention.compress_ratios")
    draft_layers = kv.get("qwen4exp.nextn_predict_layers", 0)
    if type(draft_layers) is not int or draft_layers not in (0, 1):
        raise ValueError("unsupported Qwen4 MTP draft layer count")
    target_layers = layers[:-draft_layers] if draft_layers else layers
    target_ratios = ratios[:-draft_layers] if draft_layers else ratios
    attention_ratios = [ratio for recurrent, ratio in zip(target_layers, target_ratios) if not recurrent]
    if (len(layers) != value("block_count") or len(layers) != len(ratios)
            or not target_layers or not attention_ratios or not attention_ratios[-1]
            or (draft_layers and (layers[-1] or ratios[-1] != attention_ratios[-1]))
            or any(ratio != (0 if recurrent else attention_ratios[-1]) for recurrent, ratio in zip(layers, ratios))):
        raise ValueError("unsupported Qwen4 GGUF mixer layout")
    if kv.get("shifter.qwen4.gdn_output_input_order") != "grouped":
        raise ValueError("Qwen4 GGUF requires grouped GDN value inputs")
    ple = value("ple.layers")
    shards = [source[name]["shape"] for name in source if ".ngram_embedding.shard_" in name]
    if len(ple) != 1 or not shards or any(shape != shards[0] for shape in shards):
        raise ValueError("unsupported Qwen4 GGUF Engram layout")
    head = source.get("lm_head.weight", {}).get("codec", "")
    return {
        "max_position_embeddings": value("context_length"), "hidden_size": value("embedding_length"),
        "hc_count": value("hyper_connection.count"), "hc_lowrank": value("hyper_connection.low_rank"),
        "vocab_size": len(kv["tokenizer.ggml.tokens"]),
        "linear_num_key_heads": value("ssm.group_count"), "linear_num_value_heads": value("ssm.time_step_rank"),
        "linear_key_head_dim": value("ssm.state_size"),
        "linear_value_head_dim": value("ssm.inner_size") // value("ssm.time_step_rank"),
        "linear_conv_kernel_dim": value("ssm.conv_kernel"), "output_gate_type": "sigmoid",
        "num_attention_heads": value("attention.head_count"), "num_key_value_heads": value("attention.head_count_kv"),
        "head_dim": value("attention.key_length"), "moe_intermediate_size": value("expert_feed_forward_length"),
        "shared_expert_intermediate_size": value("expert_shared_feed_forward_length"),
        "num_experts": value("expert_count"), "num_experts_per_tok": value("expert_used_count"),
        "ple_embed_dim": value("embedding_length_per_layer_input") * (value("ple.ngram_size")-1) * value("ple.heads_per_ngram"),
        "ngram_size": value("ple.ngram_size"), "heads_per_ngram": value("ple.heads_per_ngram"),
        "ple_conv_kernel_size": value("ple.conv_kernel"), "split_ngram_parts": len(shards),
        "indexer_budget": value("attention.indexer.top_k"), "indexer_compress_ratio": attention_ratios[-1],
        "indexer_head_dim": value("attention.indexer.key_length"), "indexer_n_heads": value("attention.indexer.head_count"),
        "indexer_kv_heads": 1,
        "rms_norm_eps": value("attention.layer_norm_rms_epsilon"), "eos_token_id": value("ple.eos_token_id"),
        "rope_parameters": {"rope_theta": value("rope.freq_base"),
                            "partial_rotary_factor": value("rope.dimension_count") / value("attention.key_length")},
        "ple_layer_ids": [ple[0]+1], "num_hidden_layers": len(target_layers),
        "mtp_draft_layers": draft_layers,
        "output_head_bits": int(head.split("-")[0][2:]) if head.startswith("SQ") else 0,      # packed rows of the output head, else 0
        "layer_types": ["linear_attention" if r else "full_attention" for r in target_layers],
    }


class Reader:
    def __init__(self, path):
        with Path(path).open("rb") as f:
            directory = Directory(f)
            self.kv = read_metadata(directory, PROFILE, required=FEATURES)
            if self.kv.get("general.architecture") != "qwen4exp":
                raise ValueError("invalid Qwen4 GGUF architecture")
            self.tensors = directory.tensors(TYPES, 32, codec_layout=codec_layout)
            source = read_json_object(self.kv["shifter.qwen4.source_bindings"])
            self.projections = read_json_object(self.kv["shifter.projection_bank_map"])
            self.config = _geometry(self.kv, source)
            self.banks = self._banks(f, source)

    def _banks(self, f, sources):
        def tensor(name, dtype):
            value = self.tensors[name]
            if value.type != dtype:
                raise ValueError(f"unexpected Qwen4 tensor type: {name}")
            return value

        def field(shape, dtype, rows, segments, *, block=None, transform=None):
            elements = prod(shape)
            unit = {"F32": 4, "I64": 8, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "I32": 4}[dtype]
            size = elements * unit
            if rows <= 0 or size % rows:
                raise ValueError("invalid Qwen4 operand row extent")
            return dict(shape=shape, dtype=dtype, bytes=size, row_bytes=size//rows,
                        segments=segments, block=block, transform=transform)

        def physical(t, rows, row_bytes, start=0):
            if (start + rows) * row_bytes > t.nbytes:
                raise ValueError("Qwen4 GGUF operand exceeds its tensor")
            return [t.offset + start * row_bytes, rows, row_bytes]

        key_heads = self.config["linear_num_key_heads"]
        value_heads = self.config["linear_num_value_heads"]
        value_width = self.config["linear_value_head_dim"]
        if key_heads <= 0 or value_heads <= 0 or value_heads % key_heads:
            raise ValueError("invalid Qwen4 GDN value-head grouping")
        heads_per_key = value_heads // key_heads
        qk_rows = 2 * key_heads * self.config["linear_key_head_dim"]

        def gdn_segments(t, rows, stride, head_width, prefix=0):
            # The GGML converter tiles value heads for broadcast. Native GDN
            # groups them by key head, including the input to its folded output projection.
            if rows != prefix + value_heads * head_width or t.nbytes != rows * stride:
                raise ValueError("invalid Qwen4 GDN head extent")
            if heads_per_key == 1:
                return [physical(t, rows, stride)]
            result = [physical(t, prefix, stride)] if prefix else []
            for key in range(key_heads):
                for value in range(heads_per_key):
                    tiled = value * key_heads + key
                    result.append(physical(t, head_width, stride, prefix + tiled * head_width))
            return result

        offsets = {}
        banks = {}
        for name, source in sources.items():
            if "metadata" in source:
                key = source["metadata"]
                if key not in ("qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets",
                               "qwen4exp.ple.head_vocab_sizes"):
                    raise ValueError(f"unsupported inline Qwen4 operand: {key}")
                values = self.kv[key]
                if not isinstance(values, list) or not values or any(type(x) is not int or not 0 <= x < 2**63 for x in values):
                    raise ValueError(f"invalid inline Qwen4 operand: {key}")
                banks[name] = dict(shape=[len(values)], residency="device", fields={
                    "weight": {**field([len(values)], "I64", 1, []), "values": values}})
                continue
            codec, shape, parts = source["codec"], source["shape"], source["tensors"]
            residency = source["residency"]
            if (residency not in ("host", "device") or not 1 <= len(shape) <= 3
                    or any(type(x) is not int or not 1 <= x < 2**31 for x in shape) or not 1 <= len(parts) <= 2):
                raise ValueError(f"invalid Qwen4 bank descriptor: {name}")
            weights = [part["name"] for part in parts]
            width, rows = shape[-1], prod(shape[:-1])
            fields = {}
            if codec in RAW_TYPES:
                type_id, dtype = RAW_TYPES[codec]
                ts = [tensor(weight,type_id) for weight in weights]
                t = ts[0]
                raw_rows = [p["rows"] for p in parts]
                if len(ts) == 1 and prod(t.shape) == prod(shape):
                    extent = [physical(t,1,t.nbytes)]
                    count = 1
                elif (len(shape)==2 and sum(raw_rows)==rows and
                      all(value.shape==tuple(shape) for value in ts)):
                    # Split logical index projections may point into full
                    # stored copies of the joined QK tensor.
                    extent = []
                    origin = 0
                    for value,n in zip(ts,raw_rows):
                        extent.append(physical(value,n,value.nbytes//rows,origin))
                        origin+=n
                    count = rows
                else:
                    raise ValueError(f"invalid raw Qwen4 bank: {name}")
                transform = None
                if name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias", ".linear_attn.conv1d.weight")):
                    convolution = name.endswith(".conv1d.weight")
                    count = shape[0]
                    extent = gdn_segments(t, count, t.nbytes // count,
                                          value_width if convolution else 1, qk_rows if convolution else 0)
                    if name.endswith(".A_log"):
                        transform = "negative_log"
                elif (name.endswith(("norm.weight", ".ple.norm_key.weight", ".ple.norm_query.weight",
                                     ".ple.norm_conv.weight"))
                      and not name.endswith(".linear_attn.norm.weight")):
                    # GGML folds the unit offset into the stored RMS gain.
                    transform = "minus_one"
                if transform is not None and dtype != "F32":
                    raise ValueError(f"expected F32 for Qwen4 GGUF normalization or decay: {name}")
                fields["weight"] = field(shape,dtype,count,extent,transform=transform)
            else:
                type_id, disk_codec = PACKED[codec]
                weights_t = [tensor(weight, type_id) for weight in weights]
                per_expert = shape[-2]
                part_rows = [part["rows"] for part in parts]
                repeats = shape[0] if len(shape)==3 else 1
                if sum(part_rows) != per_expert or any(type(x) is not int or x<=0 for x in part_rows):
                    raise ValueError(f"invalid packed Qwen4 slices: {name}")
                rotations = [self.projections[n]["rotation"] for n in weights]
                if (len(set(rotations)) != 1 or rotations[0] not in ("identity","signed-h512")
                        or any(self.projections[n] != dict(codec=disk_codec, rotation=r, a4_products=0)
                               for n,r in zip(weights,rotations))):
                    raise ValueError(f"unsupported Qwen4 projection metadata: {name}")
                if codec.startswith("SQ") and codec not in PLAIN and any(
                    self.kv.get(f"shifter.projection.{weight}.arithmetic") != [0, 0, 0, 0, 0]
                    for weight in weights
                ):
                    raise ValueError(f"unsupported Qwen4 SQ reconstruction: {name}")
                bases = [n.removesuffix(".weight") for n in weights]
                block, block_bytes = TYPES.get(type_id) or codec_layout(type_id)
                row_bytes = width//block * block_bytes
                if width % block or (rotations[0]=="signed-h512" and width%512):
                    raise ValueError(f"unaligned Qwen4 packed row: {name}")
                starts = [0]*len(parts)
                if name.find(".ngram_embedding.shard_") >= 0:
                    index = int(name.split(".ngram_embedding.shard_",1)[1].split(".",1)[0])
                    start = index*rows
                    offsets[weights[0]]=offsets.get(weights[0],0)+rows
                    starts = [start]
                elif any(t.shape != ((repeats,n,width) if len(shape)==3 else (n,width))
                         for t,n in zip(weights_t,part_rows)):
                    raise ValueError(f"Qwen4 tensor shape disagrees with projection: {name}")
                if any(t.shape[-1] != width for t in weights_t):
                    raise ValueError(f"Qwen4 projection width differs: {name}")
                def segments(tensors, stride):
                    if name.endswith((".linear_attn.in_proj_a.weight", ".linear_attn.in_proj_b.weight",
                                      ".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_qkv.weight")):
                        if repeats != 1 or len(tensors) != 1:
                            raise ValueError(f"invalid Qwen4 GDN packed slices: {name}")
                        qkv = name.endswith(".in_proj_qkv.weight")
                        head_width = value_width if qkv or name.endswith(".in_proj_z.weight") else 1
                        return gdn_segments(tensors[0], rows, stride, head_width, qk_rows if qkv else 0)
                    return [physical(t, r*repeats, stride, start) for t,r,start in zip(tensors,part_rows,starts)]
                coeffs = [tensor(base+".scale_out",30) for base in bases]
                if any(t.shape != w.shape[:-1] for t,w in zip(coeffs,weights_t)):
                    raise ValueError(f"invalid Qwen4 output scales: {name}")
                fields["co"] = field([rows],"BF16",rows,segments(coeffs,2))
                def same_companion(suffix, type_, dtype, expected):
                    ts = [tensor(base+suffix,type_) for base in bases]
                    values=[]
                    for t in ts:
                        if t.shape != expected:
                            raise ValueError(f"invalid Qwen4 {suffix}: {name}")
                        f.seek(t.offset)
                        content = f.read(t.nbytes)
                        if len(content)!=t.nbytes:
                            raise ValueError(f"truncated Qwen4 {suffix}: {name}")
                        values.append(content)
                    if any(v!=values[0] for v in values[1:]):
                        raise ValueError(f"Qwen4 split {suffix} differs: {name}")
                    return field(list(expected),dtype,1,[physical(ts[0],1,ts[0].nbytes)]), values[0]
                _, scales = same_companion(".scale_in",30,"BF16",(width,))
                if scales != b"\x80\x3f" * width:
                    raise ValueError(f"Qwen4 requires unit input scales: {name}")
                if rotations[0]=="signed-h512":
                    fields["signs"], signs = same_companion(".h512_signs",24,"I8",(width,))
                    if set(signs) - {1,255}:
                        raise ValueError(f"bad Qwen4 rotation signs: {name}")
                if codec.startswith("SIQ"):
                    fields["fields"] = field([rows*row_bytes],"U8",rows,segments(weights_t,row_bytes))
                    entries, lane = {"SIQ3.00":(256,4),"SIQ3.50":(1024,4),"SIQ4.25":(256,2)}[codec]
                    fields["book"], book = same_companion(".codebook",24,"I8",(entries,lane))
                    # SIQ3 books hold magnitudes; the routed decode negates them without borrows.
                    if lane == 4 and max(book) > 127:
                        raise ValueError(f"Qwen4 SIQ magnitude book has a negative entry: {name}")
                    if lane == 2:
                        fields["book1"], _ = same_companion(".codebook_alt",24,"I8",(512,2))
                    fields["layout"] = {**field([4],"I32",1,[]),
                                        "values": [entries,512,2,8] if lane==2 else [entries,lane,0,8]}
                elif codec in PLAIN:
                    fields["q"] = field([rows,row_bytes],"U8",rows,segments(weights_t,row_bytes))
                else:
                    base_size = block_bytes - 2
                    payload = segments(weights_t,row_bytes)
                    fields["q"] = field([rows,width//block*base_size],"U8",rows,payload,block=[block_bytes,0,base_size])
                    fields["r"] = field([rows,width//16],"U8",rows,payload,block=[block_bytes,base_size,2])
            banks[name] = dict(shape=shape, codec=codec, residency=residency, fields=fields)
        for name, rows in offsets.items():
            if rows != self.tensors[name].shape[-2]:
                raise ValueError(f"unclaimed Qwen4 Engram rows: {name}")
        return banks


@lru_cache(maxsize=2)
def _reader(path, identity):
    return Reader(path)


def reader_for(path):
    path = Path(path).resolve(strict=True)
    st = path.stat()
    return _reader(path,(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns))


def native_inventory(path, owned_layers=None):
    """The native programs' bank manifest. `owned_layers`: the layers one GPU executes as a stage of a layer split; the
    banks of the other layers (dense weights and routed experts) are left out; the PLE layer's host rows stay."""
    import json
    import re

    reader = reader_for(path)
    banks = reader.banks
    if owned_layers:
        owned = set(owned_layers)
        layer = re.compile(r"model\.language_model\.layers\.(\d+)\.")

        def kept(name):
            found = layer.match(name)
            return not found or int(found.group(1)) in owned or ".ple." in name
        banks = {name: bank for name, bank in banks.items() if kept(name)}
    return json.dumps({"text_config": reader.config, "banks": banks}, separators=(",", ":"))
