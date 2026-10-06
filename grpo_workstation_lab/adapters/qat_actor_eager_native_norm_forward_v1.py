"""Actual eager vllm_c RMS forward with the retained factory22 local VJP.

The installed CUDA operation supplies the value. Its finite-precision
derivative is not asserted to equal the previous Torch backward calculation.
"""
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint

from qat_actor_literal_norm_forward_v1 import LiteralNormPreviousVJP
from qat_actor_matched_cast_rmsnorm_v1 import chunked_forward as previous_weighted
from qat_actor_matched_cast_v_rsqrt_v1 import chunked_forward as previous_unweighted
from qat_bf16_recomputed_policy_v5 import RecomputedRMSNorm
from qat_recomputed_qv_norm_policy_v1 import RecomputedQNorm

TOKEN_CHUNK = 1024
_READOUT = {'native_forward_calls': 0, 'weighted_calls': 0, 'unweighted_calls': 0, 'maximum_token_chunk': 0}


def native_reference(inputs, weight, eps):
    if not inputs.is_cuda:
        raise RuntimeError('Actual installed vllm_c RMS requires CUDA inputs')
    # The same loader is used by the frozen native Marlin base forward.
    # Import remains lazy: CPU/meta construction never imports CUDA kernels.
    from vllm import _custom_ops  # noqa: F401
    output = torch.empty(inputs.shape, device=inputs.device, dtype=inputs.dtype)
    torch.ops._C.rms_norm(output, inputs, weight, eps)
    return output


def norm_readout():
    return {**_READOUT, 'forward_backend': 'installed_torch.ops._C.rms_norm',
        'actor_eager_IR_priority': ['vllm_c', 'native'],
        'token_chunk_limit': TOKEN_CHUNK, 'norm_hooks': 421,
        'backward_scope': 'unchanged previous local Torch preweight_round/native_rsqrt VJP',
        'finite_precision_native_derivative_identity_proved': False}


class EagerNormPreviousVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, stem, eps):
        if inputs.dtype != torch.bfloat16 or float(eps) != 1e-6 or not 0 < inputs.shape[1] <= TOKEN_CHUNK:
            raise RuntimeError('Exact BF16 norm/epsilon1e-6/bounded1024 chunk required')
        if weight is not None and (weight.dtype != torch.bfloat16 or tuple(weight.shape) != (inputs.shape[-1],)):
            raise RuntimeError('Exact own direct BF16 norm scale required')
        ctx.has_weight, ctx.eps = weight is not None, eps
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(inputs, weight) if ctx.has_weight else ctx.save_for_backward(inputs)
        value = native_reference(inputs, weight, eps)
        _READOUT['native_forward_calls'] += 1
        _READOUT['weighted_calls' if ctx.has_weight else 'unweighted_calls'] += 1
        _READOUT['maximum_token_chunk'] = max(_READOUT['maximum_token_chunk'], inputs.shape[1])
        return value

    # Exact frozen23 backward, including one saved_tensors unpack for checkpoint.
    backward = staticmethod(LiteralNormPreviousVJP.backward)


def eager_norm_fixed(inputs, weight, stem, eps):
    return EagerNormPreviousVJP.apply(inputs, weight, stem, eps)


def chunked_forward(module, inputs):
    weight = module.weight if module.with_scale else None
    pieces = []
    for part in inputs.split(TOKEN_CHUNK, dim=1):
        value = checkpoint(eager_norm_fixed, part, weight, module._actor_eager_norm_stem, module.eps,
            use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() and part.requires_grad \
            else eager_norm_fixed(part, weight, module._actor_eager_norm_stem, module.eps)
        pieces.append(value)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def select_actor_eager_native_norms(policy):
    if not all(p.is_meta for p in policy.parameters()): raise RuntimeError('Norm selector must precede FSDP')
    keys = tuple(policy.state_dict()); parameters = {n: id(p) for n, p in policy.named_parameters()}
    modules = {n: id(m) for n, m in policy.named_modules()}
    selected = [(name, module) for name, module in policy.text_model.named_modules()
        if type(module) in (RecomputedRMSNorm, RecomputedQNorm)]
    if len(selected) != 421 or sum(module.with_scale for _, module in selected) != 361:
        raise RuntimeError('Exact421/361weighted/60V norm topology required')
    for name, module in selected:
        expected = previous_weighted if module.with_scale else previous_unweighted
        if module.forward.__func__ is not expected or float(module.eps) != 1e-6:
            raise RuntimeError('Only unchanged factory22 norm methods/epsilon accepted: ' + name)
        if module.with_scale and module.weight.dtype != torch.bfloat16:
            raise RuntimeError('Exact BF16 direct norm weight required')
    for name, module in selected:
        module._actor_eager_norm_stem = name
        module.forward = MethodType(chunked_forward, module)
    if keys != tuple(policy.state_dict()) or parameters != {n: id(p) for n, p in policy.named_parameters()} \
            or modules != {n: id(m) for n, m in policy.named_modules()}:
        raise RuntimeError('Norm selection changed parameter/module/state identities')
    return policy
