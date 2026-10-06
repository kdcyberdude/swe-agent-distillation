"""Frozen eager norm math with native packed GPU cache released at memory peaks."""
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint

import qat_actor_eager_native_norm_forward_v1 as previous
from qat_actor_native_marlin_linear_v4 import clear_native_marlin_gpu_cache

TOKEN_CHUNK = previous.TOKEN_CHUNK
_RELEASES = {'before_multi_piece_cat': 0, 'before_local_VJP': 0}


class EagerNormReleasedCacheVJP(torch.autograd.Function):
    forward = staticmethod(previous.EagerNormPreviousVJP.forward)

    @staticmethod
    def backward(ctx, grad_output):
        clear_native_marlin_gpu_cache()
        _RELEASES['before_local_VJP'] += 1
        return previous.EagerNormPreviousVJP.backward(ctx, grad_output)


def eager_norm_fixed(inputs, weight, stem, eps):
    return EagerNormReleasedCacheVJP.apply(inputs, weight, stem, eps)


def chunked_forward(module, inputs):
    weight = module.weight if module.with_scale else None
    pieces = []
    for part in inputs.split(TOKEN_CHUNK, dim=1):
        value = checkpoint(eager_norm_fixed, part, weight, module._actor_eager_norm_stem, module.eps,
            use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() and part.requires_grad \
            else eager_norm_fixed(part, weight, module._actor_eager_norm_stem, module.eps)
        pieces.append(value)
    if len(pieces) == 1: return pieces[0]
    clear_native_marlin_gpu_cache()
    _RELEASES['before_multi_piece_cat'] += 1
    return torch.cat(pieces, dim=1)


def norm_readout():
    return {**previous.norm_readout(), 'native_GPU_cache_release_calls': dict(_RELEASES),
        'native_GPU_cache_release_scope': 'before_multi_piece_norm_cat_and_previous_local_VJP',
        'forward_and_local_VJP_arithmetic_changed': False}


def select_actor_eager_native_norms(policy):
    previous.select_actor_eager_native_norms(policy)
    selected = [module for module in policy.modules() if hasattr(module, '_actor_eager_norm_stem')]
    for module in selected: module.forward = MethodType(chunked_forward, module)
    return policy
