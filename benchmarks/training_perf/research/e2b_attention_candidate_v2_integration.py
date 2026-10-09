"""Prospective FP32 E2B attention with shared-KV gradient reduction in FP32.

Caller must hold CUDA allow_tf32=False and the installation context for the
entire forward AND backward, including any checkpoint recomputation.
K/V cast BEFORE head expansion; its reverse sums shared-head gradients in FP32
before one BF16 cast at the original leaf. Projection/norm/RoPE/PLE/head unchanged.
This operation changes score/P/AV precision and is not legacy admission.
"""
from contextlib import contextmanager
import torch

_active_calls = None


def require_gradient_precision(incoming):
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError('FP32 attention requires TF32 disabled throughout backward')
    return incoming


def attention_forward(module, query, key, value, attention_mask, dropout=0., scaling=None, softcap=None, **kwargs):
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    if torch.backends.cuda.matmul.allow_tf32:
        raise ValueError('FP32 attention requires TF32 disabled throughout forward/backward')
    if dropout != 0 or softcap is not None or scaling != 1.:
        raise ValueError('This E2B probe binds dropout0/scale1/no-attention-softcap')
    if attention_mask is not None and not attention_mask.is_floating_point():
        raise ValueError('Preserve native additive floating attention mask')
    if _active_calls is not None:
        _active_calls.append({'layer_idx':getattr(module,'layer_idx',None),'Q_shape':list(query.shape),
            'K_shape':list(key.shape),'V_shape':list(value.shape),'head_dim':query.shape[-1],
            'GQA_groups':module.num_key_value_groups,'scale':scaling,'dropout':dropout,
            'mask_shape':None if attention_mask is None else list(attention_mask.shape),
            'mask_dtype':None if attention_mask is None else str(attention_mask.dtype),
            'sliding_window':kwargs.get('sliding_window')})
    keys = repeat_kv(key.float(), module.num_key_value_groups)
    values = repeat_kv(value.float(), module.num_key_value_groups)
    scores = torch.matmul(query.float(), keys.transpose(2,3)) * scaling
    if attention_mask is not None: scores = scores + attention_mask.float()
    probabilities = torch.nn.functional.softmax(scores,dim=-1,dtype=torch.float32)
    output = torch.matmul(probabilities, values).to(query.dtype).transpose(1,2).contiguous()
    if output.requires_grad: output.register_hook(require_gradient_precision)
    return output, probabilities


@contextmanager
def installed_attention():
    global _active_calls
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    original = gemma.eager_attention_forward; previous_calls = _active_calls; calls=[]
    try:
        _active_calls = calls
        gemma.eager_attention_forward = attention_forward
        yield calls
    finally:
        gemma.eager_attention_forward = original
        _active_calls = previous_calls
