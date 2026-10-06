"""Bounded CPU evidence for the optional initial embedding-stat overlay."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextScaledWordEmbedding, Gemma4RMSNorm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'grpo_workstation_lab/adapters'))
import qat_actor_initial_embedding_variance_v1 as candidate
import qat_actor_fused_norm_carry_v1 as carry
import qat_bf16_recomputed_policy_v9 as factory

torch.manual_seed(77)
embedding = Gemma4TextScaledWordEmbedding(32,8,0,embed_scale=5376**.5).to(torch.bfloat16)
embedding.weight.requires_grad_(False)
model = SimpleNamespace(embed_tokens=embedding)
ids = torch.arange(37)[None]%32
before, weight_before = embedding(ids).clone(), embedding.weight.detach().clone()
wide = []
class StorageProbe(TorchDispatchMode):
    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        result = operation(*args,**(kwargs or {}))
        for value in result if isinstance(result,(tuple,list)) else (result,):
            if isinstance(value,torch.Tensor) and value.ndim==3 and value.dtype==torch.float32 and value.shape[-1]==8:
                wide.append(tuple(value.shape))
        return result
with patch.object(candidate,'TOKEN_CHUNK',17), StorageProbe():
    stat = candidate.initial_embedding_variance(model,ids)
unrounded = torch.nn.functional.embedding(ids,embedding.weight,embedding.padding_idx).float()*embedding.embed_scale.to(embedding.weight.dtype).float()
expected = unrounded.square().sum(-1,keepdim=True)/8
torch.testing.assert_close(stat,expected,rtol=0,atol=0)
assert wide and max(s[1]for s in wide)<=17
assert torch.equal(before,embedding(ids)) and torch.equal(weight_before,embedding.weight)
assert not stat.requires_grad and candidate.initial_embedding_variance(model,None) is None
assert float(embedding.embed_scale.to(embedding.weight.dtype))==73.5
assert not torch.equal(stat,before.float().square().mean(-1,keepdim=True))

layer = SimpleNamespace(layer_idx=0,input_layernorm=Gemma4RMSNorm(8).to(torch.bfloat16))
hidden, var = before.detach().requires_grad_(), stat.clone().requires_grad_()
with patch.object(candidate,'TOKEN_CHUNK',17):
    got = candidate.initial_input_norm(layer,hidden,var)
ref_hidden, ref_var = hidden.detach().clone().requires_grad_(), var.detach().clone().requires_grad_()
reference = (ref_hidden.float()*(ref_var+1e-6).pow(-.5)*layer.input_layernorm.weight.float()).to(torch.bfloat16)
assert torch.equal(got,reference)
got.sum().backward();reference.sum().backward()
torch.testing.assert_close(hidden.grad,ref_hidden.grad,rtol=0,atol=0)
torch.testing.assert_close(var.grad,ref_var.grad,rtol=3e-5,atol=3e-5)

policy = factory.make_policy(ROOT/'models/gemma-4-31b-it-qat-w4a16-ct')
carry.select_actor_fused_norm_carry(policy)
parameters = {n:id(p)for n,p in policy.named_parameters()}
modules = {n:id(m)for n,m in policy.named_modules()}
keys, decoder = tuple(policy.state_dict()), [l.forward.__func__ for l in policy.text_model.layers]
assert candidate.select_actor_initial_embedding_variance(policy) is policy
assert parameters=={n:id(p)for n,p in policy.named_parameters()}
assert modules=={n:id(m)for n,m in policy.named_modules()} and keys==tuple(policy.state_dict())
assert all(l.forward.__func__ is old for l,old in zip(policy.text_model.layers[1:],decoder[1:]))
assert policy.text_model.layers[0].forward.__func__.__code__ is decoder[0].__code__
assert sum(p.requires_grad for p in policy.parameters())==220
assert not torch.cuda.is_initialized()
print(json.dumps({'CPU_controls_passed':4,'effective_BF16_scale':73.5,'tails':[17,17,3],
    'max_FP32_dense_tokens':max(s[1]for s in wide),'precast_variance_exact':True,
    'original_BF16_embedding_output_unchanged':True,'inputs_embeds_fallback_None':True,
    'BF16_normalized_output_and_hidden_gradient_exact':True,'FP32_stat_gradient_tolerance':3e-5,
    'only_model_and_layer0_forward_globals_changed':True,
    'all_parameter_module_state_keys_220trainable_unchanged':True,'CUDA_initialized':False}))
