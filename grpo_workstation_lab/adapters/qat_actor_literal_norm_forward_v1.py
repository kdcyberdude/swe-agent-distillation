"""Literal actor93 norm forward with the unchanged previous local Torch VJP.

The backward recomputes factory22 preweight_round/native_rsqrt on the original
inputs. Equality to the finite-precision Triton derivative is not claimed.
"""
from types import MethodType, SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from actor93_actual_norm_audit_capture_v1 import native_reference
from qat_actor_matched_cast_rmsnorm_v1 import preweight_round, chunked_forward as previous_weighted
from qat_actor_matched_cast_v_rsqrt_v1 import native_rsqrt, chunked_forward as previous_unweighted
from qat_bf16_recomputed_policy_v5 import RecomputedRMSNorm
from qat_recomputed_qv_norm_policy_v1 import RecomputedQNorm

TOKEN_CHUNK = 1024
CONFIGURATION = {'R0_BLOCK': 1024, 'num_warps': 8, 'scope': 'actual93_decoder_and_terminal_kernel0_2'}
_READOUT = {'native_forward_calls': 0, 'weighted_calls': 0, 'unweighted_calls': 0, 'maximum_token_chunk': 0}


def norm_readout():
    return {**_READOUT, 'width5376_R0_BLOCK': 1024, 'width5376_num_warps': 8,
        'token_chunk_limit': TOKEN_CHUNK, 'norm_hooks': 421,
        'backward_scope': 'unchanged previous local Torch preweight_round/native_rsqrt VJP',
        'finite_precision_Triton_derivative_identity_proved': False}


class LiteralNormPreviousVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, stem, eps):
        if inputs.dtype != torch.bfloat16 or float(eps) != 1e-6 or not 0 < inputs.shape[1] <= TOKEN_CHUNK:
            raise RuntimeError('Exact BF16 norm/epsilon1e-6/bounded1024 chunk required')
        if weight is not None and (weight.dtype != torch.bfloat16 or tuple(weight.shape) != (inputs.shape[-1],)):
            raise RuntimeError('Exact own direct BF16 norm scale required')
        ctx.has_weight, ctx.eps = weight is not None, eps
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(inputs, weight) if ctx.has_weight else ctx.save_for_backward(inputs)
        value = native_reference(inputs, weight, CONFIGURATION, stem)
        _READOUT['native_forward_calls'] += 1
        _READOUT['weighted_calls' if ctx.has_weight else 'unweighted_calls'] += 1
        _READOUT['maximum_token_chunk'] = max(_READOUT['maximum_token_chunk'], inputs.shape[1])
        return value  # Direct literal native BF16 value, no proxy add/sub.

    @staticmethod
    def backward(ctx, grad_output):
        needs_input, needs_weight = ctx.needs_input_grad[:2]
        if not needs_input and not needs_weight: return None, None, None, None
        saved = ctx.saved_tensors  # Nonreentrant checkpoint permits one unpack.
        inputs = saved[0].detach().requires_grad_(needs_input)
        weight = saved[1].detach().requires_grad_(needs_weight) if ctx.has_weight else None
        targets = ([inputs] if needs_input else []) + ([weight] if needs_weight else [])
        with torch.enable_grad():
            module = SimpleNamespace(eps=ctx.eps, weight=weight) if ctx.has_weight else SimpleNamespace(eps=ctx.eps)
            value = preweight_round(module, inputs) if ctx.has_weight else native_rsqrt(module, inputs)
            gradients = torch.autograd.grad(value, targets, grad_output, create_graph=False)
        index = 0
        input_grad = gradients[index] if needs_input else None
        if needs_input: index += 1
        weight_grad = gradients[index] if needs_weight else None
        return input_grad, weight_grad, None, None


def literal_norm_fixed(inputs, weight, stem, eps):
    return LiteralNormPreviousVJP.apply(inputs, weight, stem, eps)


def chunked_forward(module, inputs):
    weight = module.weight if module.with_scale else None
    pieces = []
    for part in inputs.split(TOKEN_CHUNK, dim=1):
        value = checkpoint(literal_norm_fixed, part, weight, module._actor_literal_norm_stem, module.eps,
            use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() and part.requires_grad \
            else literal_norm_fixed(part, weight, module._actor_literal_norm_stem, module.eps)
        pieces.append(value)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def select_actor_literal_norms(policy):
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
        module._actor_literal_norm_stem = name
        module.forward = MethodType(chunked_forward, module)
    if keys != tuple(policy.state_dict()) or parameters != {n: id(p) for n, p in policy.named_parameters()} \
            or modules != {n: id(m) for n, m in policy.named_modules()}:
        raise RuntimeError('Norm selection changed parameter/module/state identities')
    return policy
