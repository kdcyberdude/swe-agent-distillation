"""Actual actor93 native weighted RMS rounding in the existing 1024 chunks."""
from types import MethodType
import torch
from torch.utils.checkpoint import checkpoint

from qat_bf16_recomputed_policy_v5 import RecomputedRMSNorm
from qat_recomputed_qv_norm_policy_v1 import RecomputedQNorm

TOKEN_CHUNK=1024


def single_round(module,inputs):
    values=inputs.float()
    normalized=values*torch.rsqrt(values.square().mean(-1,keepdim=True)+module.eps)
    return (normalized*module.weight.float()).to(inputs.dtype)


def preweight_round(module,inputs):
    values=inputs.float()
    normalized=values*torch.rsqrt(values.square().mean(-1,keepdim=True)+module.eps)
    # Literal installed vLLM rms_norm: normalizeFP32, cast to weightdtype, weight product, inputdtype.
    return (normalized.to(module.weight.dtype)*module.weight).to(inputs.dtype)


def chunked_forward(module,inputs):
    function=preweight_round if module._grpo_actor_preweight_bf16 else single_round
    pieces=[]
    for part in inputs.split(TOKEN_CHUNK,dim=1):
        value=checkpoint(function,module,part,use_reentrant=False,preserve_rng_state=False) \
            if torch.is_grad_enabled() and part.requires_grad else function(module,part)
        pieces.append(value)
    return pieces[0] if len(pieces)==1 else torch.cat(pieces,dim=1)


def select_actor_matched_cast_rmsnorm(policy,preweight_bf16=True):
    if type(preweight_bf16) is not bool:raise ValueError('Exact preweight BF16 selection required')
    parameters={name:id(value) for name,value in policy.named_parameters()}
    keys=tuple(policy.state_dict())
    selected=[]
    for name,module in policy.text_model.named_modules():
        if getattr(module,'with_scale',False):
            if type(module) not in (RecomputedQNorm,RecomputedRMSNorm) or module.weight.dtype!=torch.bfloat16:
                raise ValueError('Exact factory9 weighted BF16 norm topology required: '+name)
            original=RecomputedQNorm.forward if type(module) is RecomputedQNorm else RecomputedRMSNorm.forward
            if module.forward.__func__ not in (original,chunked_forward):raise ValueError('Unqualified weighted norm overlay: '+name)
            selected.append(module)
    if len(selected)!=361:raise ValueError('Exact361 weighted Gemma4 textnorms required')
    for module in selected:
        module._grpo_actor_preweight_bf16=preweight_bf16
        module.forward=MethodType(chunked_forward,module)
    if parameters!={name:id(value) for name,value in policy.named_parameters()} or keys!=tuple(policy.state_dict()):
        raise ValueError('Norm selection changed parameter/state identities')
    return policy
