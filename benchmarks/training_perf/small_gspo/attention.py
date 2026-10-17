"""Six-rank Gemma E2B D512 routing; only explicitly qualified architectures."""
import hashlib
import json
from pathlib import Path


def check_proof(path):
    record = json.loads(Path(path).read_text())
    assert record['passed'] is True and record['closed'] is True
    architecture = tuple(record['actual_architecture'])
    if architecture == (8, 9):
        assert record['schema'] == 'fresh_Small_D512_SM89_operation_v1'
        assert [c['name'] for c in record['cases']] == ['causal_flag', 'boolean_PAD_causal', 'near32k_boolean_PAD_causal']
        for case in record['cases']:
            assert case['passed'] and case['finite'] and case['PAD_gradients_exact_zero'] and case['gradients_nonzero']
            if case['sequence'] == 128:
                assert len(case['against_FP64']) == 4 and all(v['passed'] for v in case['against_FP64'])
    else:
        assert architecture == (12, 0) and record['schema'] == 'Small_native_PAD_tail_attention_operation_v2'
        selected = [c for c in record['cases'] if c['window'] is None]
        assert [c['name'] for c in selected] == ['short_full', 'long_full_actual_Small_geometry']
        for case in selected:
            row = case['original']
            assert case['passed'] and row['finite_full_output'] and row['finite_all_gradients'] and row['discarded_PAD_gradients_exact_zero']
            if case['sequence'] == 128:
                assert len(row['against_FP64']) == 4 and all(v['passed'] for v in row['against_FP64'])
    return architecture


def install(torch, result, proofs):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    qualified = set()
    for path in proofs:
        qualified.add(check_proof(path))
    assert qualified == {(12, 0), (8, 9)}
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    status = dict(calls=0, deferred_calls=0, restored=False,
                  architecture_proof_SHA256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in proofs})
    result['six_rank_D512_attention'] = status

    def routed(module, query, key, value, attention_mask, dropout=0., scaling=None, is_causal=None, **kwargs):
        if not (type(module).__name__.startswith('Gemma4TextAttention')
                and getattr(module, 'is_sliding', None) is False and query.shape[-1] == 512):
            status['deferred_calls'] += 1
            return original(module, query, key, value, attention_mask,
                            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
        properties = torch.cuda.get_device_properties(query.device)
        assert (properties.major, properties.minor) in qualified
        assert query.dtype == key.dtype == value.dtype == torch.bfloat16
        assert query.shape[1] == 8 and key.shape[1] == value.shape[1] == 1
        assert key.shape == value.shape and key.shape[0] == query.shape[0]
        assert query.is_cuda and query.device == key.device == value.device
        assert query.stride(-1) == key.stride(-1) == value.stride(-1) == 1
        assert scaling == 1. and dropout == 0.
        causal = is_causal if is_causal is not None else getattr(module, 'is_causal', True)
        causal = query.shape[2] > 1 and attention_mask is None and causal
        status['calls'] += 1
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            output = torch.nn.functional.scaled_dot_product_attention(
                query, key.repeat_interleave(8, dim=1), value.repeat_interleave(8, dim=1),
                attn_mask=attention_mask, dropout_p=dropout, is_causal=causal,
                scale=scaling, enable_gqa=False)
        return output.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS['sdpa'] = routed

    def restore():
        assert ALL_ATTENTION_FUNCTIONS['sdpa'] is routed
        ALL_ATTENTION_FUNCTIONS['sdpa'] = original
        status['restored'] = True
    return restore
