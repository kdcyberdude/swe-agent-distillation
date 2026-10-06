"""Native actor93 unweighted V RMS rsqrt in existing 1024-token chunks."""
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from qat_bf16_recomputed_policy_v5 import RecomputedRMSNorm

TOKEN_CHUNK=1024


def native_rsqrt(module,inputs):
    values=inputs.float()
    return (values*torch.rsqrt(values.square().mean(-1,keepdim=True)+module.eps)).to(inputs.dtype)


def chunked_forward(module,inputs):
    function=native_rsqrt if module._grpo_actor_v_rsqrt else Gemma4RMSNorm.forward
    pieces=[]
    for part in inputs.split(TOKEN_CHUNK,dim=1):
        value=checkpoint(function,module,part,use_reentrant=False,preserve_rng_state=False) \
            if torch.is_grad_enabled() and part.requires_grad else function(module,part)
        pieces.append(value)
    return pieces[0] if len(pieces)==1 else torch.cat(pieces,dim=1)


def select_actor_matched_cast_v_rsqrt(policy):
    parameters={name:id(value) for name,value in policy.named_parameters()}
    selected=[]
    for name,module in policy.text_model.named_modules():
        if name.endswith('.v_norm'):
            if type(module) is not RecomputedRMSNorm or module.with_scale or hasattr(module,'weight') \
                    or module.forward.__func__ is not RecomputedRMSNorm.forward:
                raise ValueError('Exact factory17 unweighted V norm topology required: '+name)
            selected.append(module)
    if len(selected)!=60:raise ValueError('Exact60 unweighted Gemma4 V norms required')
    for module in selected:
        module._grpo_actor_v_rsqrt=True
        module.forward=MethodType(chunked_forward,module)
    if parameters!={name:id(value) for name,value in policy.named_parameters()}:
        raise ValueError('V norm selection changed parameter identities')
    return policy


def set_actor_v_rsqrt_phase(policy,enabled):
    if type(enabled) is not bool:raise ValueError('Exact V rsqrt selection required')
    parameters={name:id(value) for name,value in policy.named_parameters()}
    selected=[module for name,module in policy.text_model.named_modules() if name.endswith('.v_norm')]
    if len(selected)!=60 or any(type(module) is not RecomputedRMSNorm or module.with_scale \
        or module.forward.__func__ is not chunked_forward for module in selected):
        raise ValueError('Exact60 already installed unweighted V hooks required')
    for module in selected:module._grpo_actor_v_rsqrt=enabled
    if parameters!={name:id(value) for name,value in policy.named_parameters()}:
        raise ValueError('V phase switch changed parameter identities')
    return policy
