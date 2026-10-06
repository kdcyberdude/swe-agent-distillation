"""Local GQA2 head8 only through 16384 tokens; original V8 for every fallback."""
import os
import torch

import gemma_local_head8_attention_v1 as local
import gemma_tiled_efficient_training_v8 as baseline

NAME = 'gemma_short_local_head8_attention_v1'
MAX_HEAD8_CONTEXT = 16384
TrainingMask, training_mask = baseline.TrainingMask, baseline.training_mask


def require_common_determinism():
    if (not torch.are_deterministic_algorithms_enabled()
        or torch.is_deterministic_algorithms_warn_only_enabled()
        or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8'):
        raise ValueError('Short local head8 requires strict COMMON determinism and workspace :4096:8')


def eligible(module, query, key):
    return (query.ndim == key.ndim == 4 and module.sliding_window is not None
        and key.shape[1] > 0 and query.shape[1] == 2 * key.shape[1]
        and max(query.shape[2], key.shape[2]) <= MAX_HEAD8_CONTEXT)


class _GuardedLocalHead8Backward(local._LocalHead8Backward):
    @staticmethod
    def backward(ctx, grad_output):
        require_common_determinism()
        return local._LocalHead8Backward.backward(ctx, grad_output)


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    if eligible(module, query, key):
        require_common_determinism()
        return _GuardedLocalHead8Backward.apply(query, key, value, module, attention_mask,
            dropout, scaling, is_causal, position_bias, kwargs), None
    return baseline.tiled_attention_forward(module, query, key, value, attention_mask,
        dropout=dropout, scaling=scaling, is_causal=is_causal, position_bias=position_bias, **kwargs)


def register_training_backend():
    require_common_determinism()
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
