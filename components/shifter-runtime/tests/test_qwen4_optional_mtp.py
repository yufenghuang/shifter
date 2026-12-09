"""Qwen4 GGUF geometry supports models with and without a draft layer."""
import pytest

from shifter.weights.adapters.ggml_qwen4 import _geometry


def geometry_metadata(draft_layers):
    layers = [True, False, True] + ([False] if draft_layers else [])
    ratios = [0, 4, 0] + ([4] if draft_layers else [])
    values = {
        'attention.recurrent_layers': layers, 'attention.compress_ratios': ratios,
        'block_count': len(layers), 'nextn_predict_layers': draft_layers,
        'ple.layers': [0], 'context_length': 1024, 'embedding_length': 512,
        'hyper_connection.count': 4, 'hyper_connection.low_rank': 32,
        'ssm.group_count': 4, 'ssm.time_step_rank': 8, 'ssm.state_size': 128,
        'ssm.inner_size': 1024, 'ssm.conv_kernel': 4, 'attention.head_count': 16,
        'attention.head_count_kv': 2, 'attention.key_length': 128,
        'expert_feed_forward_length': 256, 'expert_shared_feed_forward_length': 256,
        'expert_count': 16, 'expert_used_count': 2, 'embedding_length_per_layer_input': 128,
        'ple.ngram_size': 2, 'ple.heads_per_ngram': 1, 'ple.conv_kernel': 4,
        'attention.indexer.top_k': 64, 'attention.indexer.key_length': 128,
        'attention.indexer.head_count': 4, 'attention.layer_norm_rms_epsilon': 1e-6,
        'ple.eos_token_id': 0, 'rope.freq_base': 10000., 'rope.dimension_count': 64,
    }
    kv = {'qwen4exp.' + key: value for key, value in values.items()}
    kv['tokenizer.ggml.tokens'] = ['a', 'b']
    kv['shifter.qwen4.gdn_output_input_order'] = 'grouped'
    return kv, {'model.ngram_embedding.shard_0': {'shape': [2, 2]}}


@pytest.mark.parametrize('draft_layers', [0, 1])
def test_geometry_preserves_target_layers_and_records_draft(draft_layers):
    kv, source = geometry_metadata(draft_layers)
    config = _geometry(kv, source)
    assert config['mtp_draft_layers'] == draft_layers
    assert config['num_hidden_layers'] == 3
    assert config['layer_types'] == ['linear_attention', 'full_attention', 'linear_attention']
    assert config['indexer_compress_ratio'] == 4


def test_geometry_rejects_unsupported_draft_count():
    kv, source = geometry_metadata(1)
    kv['qwen4exp.nextn_predict_layers'] = 2
    with pytest.raises(ValueError, match='draft layer count'):
        _geometry(kv, source)
