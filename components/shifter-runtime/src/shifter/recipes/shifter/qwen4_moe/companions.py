"""Which separate files fit a Qwen4 target: DFlash2 drafters and the vision projector."""
from __future__ import annotations

from shifter.recipes.companions import CompanionSupport
from shifter.weights.companions import PROJECTOR, DrafterFamily

# What the drafter's code is written for (sycl_dflash2.py). `target_layers` count from one: layer 20 is the read of the
# residual streams that enters block 20.
DRAFTER_LAYERS = (20, 24, 28, 32, 36)
_DRAFTER_GEOMETRY = {
    "block_count": 5, "feed_forward_length": 6144, "attention.head_count": 16, "attention.head_count_kv": 2,
    "attention.key_length": 128, "attention.value_length": 128, "block_size": 8, "conv_kernel_size": 2,
    "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16, "attention.sliding_window": 2048,
    "target_feature_tap": "attn_input", "logit_scale": 1.0,
}


def _same(metadata, prefix, expected, what):
    for name, value in expected.items():
        if (actual := metadata.get(prefix + name)) != value:
            raise ValueError(f"the {what} has {name} {actual}, and this recipe needs {value}")


def check_drafter(artifact, companion):
    from shifter.weights.adapters.ggml_qwen4 import reader_for

    from .dflash2_weights import drafter_banks, original_name

    metadata, config = companion.metadata, artifact.metadata["config"]
    name = companion.path.name
    if metadata.get("dflash.embedding_length") != config["hidden_size"]:
        raise ValueError(f"{name} was made for a target of width {metadata.get('dflash.embedding_length')}, "
                         f"not {config['hidden_size']}")
    _same(metadata, "dflash.", _DRAFTER_GEOMETRY, "drafter")
    layers = tuple(metadata.get("dflash.target_layers", ()))
    if layers != DRAFTER_LAYERS or layers[-1] >= config["num_hidden_layers"]:
        raise ValueError(f"{name} reads target layers {layers}, and this recipe supplies {DRAFTER_LAYERS}")
    if metadata.get("tokenizer.ggml.tokens") != reader_for(artifact.path).kv["tokenizer.ggml.tokens"]:
        raise ValueError(f"{name} has another vocabulary than {artifact.path.name}")
    shapes = {name: bank.shape for name, bank in drafter_banks(companion).items()}
    shapes.update({original_name(key): tensor.shape for key, tensor in companion.tensors.items() if ".shifter." not in key})
    expected = drafter_shapes(config["hidden_size"], config["vocab_size"])
    if shapes != expected:
        wrong = sorted(key for key in shapes.keys() | expected.keys() if shapes.get(key) != expected.get(key))
        raise ValueError(f"{name} has missing or misshapen tensors: {', '.join(wrong[:4])}")


def drafter_shapes(width, vocabulary):
    shapes = {"fc.weight": (width, 5 * width), "hidden_norm.weight": (width,), "norm.weight": (width,),
              "candidate_selector.hidden_projection.weight": (256, width),
              "candidate_selector.predecessor_codebook": (vocabulary, 256),
              "candidate_selector.successor_codebook": (vocabulary, 256)}
    for layer in range(5):
        shapes.update({f"layers.{layer}.{key}": shape for key, shape in {
            "input_layernorm.weight": (width,), "post_attention_layernorm.weight": (width,),
            "self_attn.q_proj.weight": (2048, width), "self_attn.k_proj.weight": (256, width),
            "self_attn.v_proj.weight": (256, width), "self_attn.o_proj.weight": (width, 2048),
            "self_attn.q_norm.weight": (128,), "self_attn.k_norm.weight": (128,),
            "mlp.gate_proj.weight": (6144, width), "mlp.up_proj.weight": (6144, width), "mlp.down_proj.weight": (width, 6144),
            "attention_conv.base_kernel": (2, 2, width), "attention_conv.kernel_projection.weight": (512, width),
            "mlp_conv.base_kernel": (2, 2, width), "mlp_conv.kernel_projection.weight": (512, width),
        }.items()})
    return shapes


def check_companion(artifact, companion):
    if companion.role == PROJECTOR:
        from .vision import check_projector

        check_projector(artifact, companion)
    else:
        check_drafter(artifact, companion)


def embedded_methods(artifact):
    return frozenset({"mtp"} if artifact.metadata["config"].get("mtp_draft_layers") else ())


def vision_tower(max_rows):
    from .vision import tower

    return tower(max_rows)


# The preferred one first. DBlaze-V4 is RadixArk's drafter trained further.
FAMILIES = (DrafterFamily("dblaze-v4", ("SQ4", "SQ8"), ("DBlaze-V4",)), DrafterFamily("radixark", ("SQ4", "SQ8"), ("Radix Source",)))

MTP_ONLY = {"mtp_draft_head", "mtp_draft_arithmetic", "depth_costs_ms"}


def automatic_methods(settings):
    """Without a method in the profile: DFlash2 with the preferred drafter, else the target's MTP weights. Settings that only MTP reads mean MTP."""
    from .speculative import MOST

    tokens = settings.get("max_tokens")
    if tokens == 0:
        return ()
    if settings.keys() & MTP_ONLY or isinstance(tokens, int) and tokens > MOST["dflash2"]:
        return ("mtp",)
    return ("dflash2", "mtp")


def automatic_contexts(artifact):
    """The longest is what every engine takes."""
    limit = artifact.metadata["config"].get("max_position_embeddings", 8192)
    return tuple(sorted({min(size, limit) for size in (262144, 131072, 65536, 32768, 16384, 8192)}, reverse=True))


COMPANIONS = CompanionSupport(check_companion, drafters=frozenset({"dflash2"}), embedded=embedded_methods, families={"dflash2": FAMILIES},
                              tower=vision_tower, automatic=automatic_methods,
                              contexts=automatic_contexts)
