"""Accuracy control: complete F64 query tiles and shared accumulation before BF16 leaves."""
import math
import torch
from torch.utils.checkpoint import checkpoint
import e2b_attention_candidate_v2_integration as native

QUERY_TILE = 512


def _tile(query64, keys64, values64, mask, output_dtype):
    scores = torch.matmul(query64, keys64.transpose(2, 3))
    if mask is not None:
        scores = scores + mask.double()
    probabilities = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float64)
    return torch.matmul(probabilities, values64).to(output_dtype)


def attention_forward(module, query, key, value, attention_mask, dropout=0., scaling=None, softcap=None, **kwargs):
    """Current score-only objective; expensive F64 precision control, unqualified CUDA."""
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    if torch.backends.cuda.matmul.allow_tf32 or dropout != 0 or softcap is not None or scaling != 1.:
        raise ValueError('Native TF32-off/dropout0/scale1/no-softcap context required')
    if kwargs.get('output_attentions', False):
        raise ValueError('Query tiling binds the original score-only caller')
    if (query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != query.dtype
        or query.ndim != 4 or key.ndim != 4 or value.shape != key.shape
        or query.shape[:2] != (1, 8) or key.shape[:2] != (1, 1)
        or query.shape[2:] != key.shape[2:] or query.shape[-1] not in (256, 512)
        or not 0 < query.shape[2] <= 32768 or module.num_key_value_groups != 8):
        raise ValueError('Original B1/GQA8/full-key/BF16/D256-or512 geometry required')
    if attention_mask is not None and (not attention_mask.is_floating_point()
        or attention_mask.shape != (1, 1, query.shape[2], key.shape[2])):
        raise ValueError('Original complete additive floating mask required')
    if query.device != key.device or query.device != value.device:
        raise ValueError('One shared operand device required')
    if native._active_calls is not None:
        native._active_calls.append({'layer_idx':getattr(module,'layer_idx',None),'Q_shape':list(query.shape),
            'K_shape':list(key.shape),'V_shape':list(value.shape),'head_dim':query.shape[-1],
            'GQA_groups':module.num_key_value_groups,'scale':scaling,'dropout':dropout,
            'mask_shape':None if attention_mask is None else list(attention_mask.shape),
            'mask_dtype':None if attention_mask is None else str(attention_mask.dtype),
            'sliding_window':kwargs.get('sliding_window'), 'query_tile':QUERY_TILE,
            'planned_query_tiles':math.ceil(query.shape[2]/QUERY_TILE),
            'F64_shared_casts_outside_tiles':True,'probability_exported':False,
            'nested_nonreentrant_tile_checkpoint':torch.is_grad_enabled()})
    # One cast node each: every tile/head contribution accumulates in F64 before BF16 leaf gradients.
    query64 = query.double()
    keys64 = repeat_kv(key.double(), module.num_key_value_groups)
    values64 = repeat_kv(value.double(), module.num_key_value_groups)
    outputs = []
    for start in range(0, query.shape[2], QUERY_TILE):
        stop = min(start + QUERY_TILE, query.shape[2])
        mask = None if attention_mask is None else attention_mask[:, :, start:stop, :]
        args = (query64[:, :, start:stop, :], keys64, values64, mask, query.dtype)
        output = checkpoint(_tile, *args, use_reentrant=False, preserve_rng_state=True) if torch.is_grad_enabled() else _tile(*args)
        outputs.append(output)
    output = torch.cat(outputs, dim=2).transpose(1, 2).contiguous()
    if output.requires_grad:
        output.register_hook(native.require_gradient_precision)
    return output, None
