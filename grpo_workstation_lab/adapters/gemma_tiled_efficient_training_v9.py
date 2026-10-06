"""BF16 efficient attention candidate; native Triton parity remains unqualified.

Keep attention8 query tiles, masks, four-query-head backward accumulation and
CPU gradient release. Torch's BF16 efficient forward/VJP is a distinct backend,
not the finite-precision derivative of vLLM's online Triton attention.
"""
import inspect
from types import FunctionType, SimpleNamespace

import torch
from torch.autograd.function import once_differentiable
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.integrations.sdpa_attention import repeat_kv

import gemma_tiled_efficient_training_v8 as previous
import gemma_tiled_efficient_training_v6 as streamed

NAME = 'gemma_tiled_efficient_training_v9'
QUERY_CHUNK = previous.QUERY_CHUNK
QUERY_HEAD_CHUNK = 8
TrainingMask, training_mask = previous.TrainingMask, previous.training_mask


def _attend(query, key, value, q_start, k_start, window, scaling):
    if query.dtype != torch.bfloat16:
        raise ValueError('BF16 efficient candidate requires BF16 query')
    qp = torch.arange(q_start, q_start + query.shape[2], device=query.device)[:, None]
    kp = torch.arange(k_start, k_start + key.shape[2], device=query.device)[None, :]
    allowed = kp <= qp
    if window is not None:
        allowed &= kp > qp - window
    groups = query.shape[1] // key.shape[1]
    kv_chunk = min(4, max(1, QUERY_HEAD_CHUNK // groups))
    pieces = []
    for start in range(0, key.shape[1], kv_chunk):
        end = min(start + kv_chunk, key.shape[1])
        q = query[:, start*groups:end*groups]
        k = repeat_kv(key[:, start:end].to(query.dtype), groups)
        v = repeat_kv(value[:, start:end].to(query.dtype), groups)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v,
                attn_mask=allowed[None, None], dropout_p=0.0, scale=scaling, is_causal=False)
        pieces.append(out)
    return torch.cat(pieces, dim=1)


# Rebind only the primitive used by existing forward and backward bytecode.
# Preserve all guards, saved tensors, CPU accumulation and input-release logic.
_primitive = SimpleNamespace(_attend=_attend)
_forward = streamed._StreamedBackward.forward
_backward = inspect.unwrap(previous._ReleasedInputsBackward.backward)


class _BF16ReleasedInputsBackward(previous._ReleasedInputsBackward):
    forward = staticmethod(FunctionType(_forward.__code__,
        {**_forward.__globals__, 'previous': SimpleNamespace(prior=_primitive)}))
    backward = staticmethod(once_differentiable(FunctionType(_backward.__code__,
        {**_backward.__globals__, 'kernel': _primitive})))


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    return _BF16ReleasedInputsBackward.apply(query, key, value, module, attention_mask,
        dropout, scaling, is_causal, position_bias, kwargs), None


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
