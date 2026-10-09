"""F64 query tiles with proved zero-weight local-key crops; unqualified CUDA."""
import math
import weakref
import torch
from torch.utils.checkpoint import checkpoint
import e2b_attention_candidate_v2_integration as native

QUERY_TILE = 512
WINDOW = 512
MAX_ABS_QK = 65536.
MASKED_EXP_UPPER_BOUND = -800.
_MASK_CACHE = []


def key_ranges(tokens, window):
    if window not in (None, WINDOW):
        raise ValueError('Only original global or local512 attention supported')
    return [[start, min(start + QUERY_TILE, tokens),
             max(0, start - WINDOW + 1) if window is not None else 0,
             min(start + QUERY_TILE, tokens) if window is not None else tokens]
            for start in range(0, tokens, QUERY_TILE)]


def _verified_mask(mask, tokens, window):
    """Full supplied mask checked once per unchanged live tensor/version; two entries."""
    if (mask is None or mask.dtype != torch.bfloat16 or mask.requires_grad
        or mask.shape != (1, 1, tokens, tokens)):
        raise ValueError('Original complete constant BF16 causal/window mask required')
    identity = (mask._version, mask.shape, mask.stride(), mask.storage_offset(), window)
    for ref, key in _MASK_CACHE:
        if ref() is mask and key == identity:
            return {'full_canonical_mask_verified': True, 'mask_identity_cache_hit': True,
                    'new_mask_elements_checked': 0, 'mask_tensor_version': mask._version}
    with torch.no_grad():
        columns = torch.arange(tokens, device=mask.device)[None, :]
        checks = []
        for start in range(0, tokens, QUERY_TILE):
            rows = torch.arange(start, min(start + QUERY_TILE, tokens), device=mask.device)[:, None]
            allowed = columns <= rows
            if window is not None:
                allowed = allowed & ((rows - columns) < window)
            supplied = mask[0, 0, start:start + QUERY_TILE]
            checks.append(torch.where(allowed, supplied == 0,
                                      supplied == torch.finfo(torch.bfloat16).min).all())
        if not bool(torch.stack(checks).all()):
            raise ValueError('Supplied full mask differs from original BF16 causal/window zeros/minimum')
    _MASK_CACHE[:] = [(ref, key) for ref, key in _MASK_CACHE if ref() is not None][-1:]
    _MASK_CACHE.append((weakref.ref(mask), identity))
    return {'full_canonical_mask_verified': True, 'mask_identity_cache_hit': False,
            'new_mask_elements_checked': tokens * tokens, 'mask_tensor_version': mask._version}


def _zero_weight_domain(query, key, value):
    # BF16 products bounded by 2^32, D<=512, generous factor2 includes F64 dot rounding.
    # Each row has its unmasked diagonal. Even the largest masked-minus-rowmax is
    # <= BF16min + 2*score_bound << -800; exp(-800) rounds to exact F64 zero.
    with torch.no_grad():
        maxima = torch.stack((query.detach().abs().amax(), key.detach().abs().amax()))
        finite_values = torch.isfinite(value).all()
        observed = maxima.float().cpu().tolist()
        if not all(math.isfinite(x) and x <= MAX_ABS_QK for x in observed) or not bool(finite_values):
            raise ValueError('Finite original BF16 Q/K magnitude<=65536 and finite V required')
    score_bound = 2 * query.shape[-1] * MAX_ABS_QK ** 2
    masked_minus_max_bound = float(torch.finfo(torch.bfloat16).min) + 2 * score_bound
    if masked_minus_max_bound > MASKED_EXP_UPPER_BOUND:
        raise ValueError('Removed masked keys are not proved exact-zero F64 exponentials')
    return {'Q_abs_max': observed[0], 'K_abs_max': observed[1], 'V_finite': True,
            'declared_QK_abs_max': MAX_ABS_QK, 'conservative_F64_score_abs_bound': score_bound,
            'mask_minimum': float(torch.finfo(torch.bfloat16).min),
            'masked_minus_rowmax_upper_bound': masked_minus_max_bound,
            'F64_exp_exact_zero_below': MASKED_EXP_UPPER_BOUND,
            'removed_probabilities_exact_zero_under_declared_domain': True}


def _tile(query64, keys64, values64, mask, output_dtype):
    scores = torch.matmul(query64, keys64.transpose(2, 3))
    if mask is not None:
        scores = scores + mask.double()
    probabilities = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float64)
    return torch.matmul(probabilities, values64).to(output_dtype)


def attention_forward(module, query, key, value, attention_mask, dropout=0., scaling=None, softcap=None, **kwargs):
    """Original represented ideal objective; window removes only proved zero-weight keys."""
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    if torch.backends.cuda.matmul.allow_tf32 or dropout != 0 or softcap is not None or scaling != 1.:
        raise ValueError('Native TF32-off/dropout0/scale1/no-softcap context required')
    if kwargs.get('output_attentions', False):
        raise ValueError('Query tiling binds the original score-only caller')
    if (query.dtype != torch.bfloat16 or key.dtype != query.dtype or value.dtype != key.dtype
        or query.ndim != 4 or key.ndim != 4 or value.shape != key.shape
        or query.shape[:2] != (1, 8) or key.shape[:2] != (1, 1)
        or query.shape[2:] != key.shape[2:] or query.shape[-1] not in (256, 512)
        or not 0 < query.shape[2] <= 32768 or module.num_key_value_groups != 8):
        raise ValueError('Original B1/GQA8/full-input/BF16/D256-or512 geometry required')
    if attention_mask is None or query.device != key.device or query.device != value.device or attention_mask.device != query.device:
        raise ValueError('One shared operand/mask device required')
    window = kwargs.get('sliding_window')
    ranges = key_ranges(query.shape[2], window)
    if (window is None and query.shape[-1] != 512) or (window == WINDOW and query.shape[-1] != 256):
        raise ValueError('Original localD256/globalD512 attention contract required')
    mask_witness = _verified_mask(attention_mask, query.shape[2], window)
    domain_witness = _zero_weight_domain(query, key, value)
    if native._active_calls is not None:
        native._active_calls.append({'layer_idx':getattr(module,'layer_idx',None),'Q_shape':list(query.shape),
            'K_shape':list(key.shape),'V_shape':list(value.shape),'head_dim':query.shape[-1],
            'GQA_groups':module.num_key_value_groups,'scale':scaling,'dropout':dropout,
            'mask_shape':list(attention_mask.shape), 'mask_dtype':str(attention_mask.dtype),
            'sliding_window':window, 'query_tile':QUERY_TILE,
            'planned_query_tiles':math.ceil(query.shape[2]/QUERY_TILE),
            'F64_shared_casts_outside_tiles':True,'probability_exported':False,
            'nested_nonreentrant_tile_checkpoint':torch.is_grad_enabled(),
            'tile_query_and_key_ranges':ranges,'supplied_mask_sliced_not_replaced':True,
            'global_full_key_set_unchanged':window is None,
            'mask_witness':mask_witness,'zero_weight_domain':domain_witness})
    # Shared outer cast/repeat nodes retain F64 tile/head accumulation before BF16 leaves.
    query64 = query.double()
    keys64 = repeat_kv(key.double(), module.num_key_value_groups)
    values64 = repeat_kv(value.double(), module.num_key_value_groups)
    outputs = []
    for start, stop, key_start, key_stop in ranges:
        mask = attention_mask[:, :, start:stop, key_start:key_stop]
        args = (query64[:, :, start:stop, :], keys64[:, :, key_start:key_stop, :],
                values64[:, :, key_start:key_stop, :], mask, query.dtype)
        output = checkpoint(_tile, *args, use_reentrant=False, preserve_rng_state=True) if torch.is_grad_enabled() else _tile(*args)
        outputs.append(output)
    output = torch.cat(outputs, dim=2).transpose(1, 2).contiguous()
    if output.requires_grad:
        output.register_hook(native.require_gradient_precision)
    return output, None
