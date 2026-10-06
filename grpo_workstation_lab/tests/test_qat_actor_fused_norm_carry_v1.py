"""Independent carry gradients, both HF checkpoint modes, boundaries and storage."""

import copy
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextModel

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_actor_fused_norm_carry_v1 as candidate
import qat_actor_fused_norm_residual_v1 as frozen_norm
import qat_bf16_recomputed_policy_v9 as factory9
WITNESSES = []


def rms(value, norm):
    x = value.float()
    return x * (x.square().sum(-1, keepdim=True)/x.shape[-1]+norm.eps).pow(-.5) * norm.weight.float()


def layer_fixture(dtype):
    layer = torch.nn.Module()
    layer.layer_idx = 1
    for name in ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'):
        norm = Gemma4RMSNorm(8).to(dtype)
        with torch.no_grad(): norm.weight.copy_(torch.randn_like(norm.weight)*.2+1)
        setattr(layer, name, norm)
    layer.register_buffer('layer_scalar', torch.tensor([.875], dtype=dtype, requires_grad=True))
    return layer


def reference_post(layer, attention, residual, mlp):
    return (rms(mlp, layer.post_feedforward_layernorm)
            + (rms(attention, layer.post_attention_layernorm)+residual.float())) * layer.layer_scalar.float()


def reference_model(model, hidden):
    stat = None
    for i, layer in enumerate(model.layers):
        if i in (0, 20, 40):
            normalized = layer.input_layernorm(hidden)
        else:
            normalized = (hidden.float()*(stat+1e-6).pow(-.5)*layer.input_layernorm.weight.float()).to(hidden.dtype)
        attention = normalized*.25
        combined = rms(attention, layer.post_attention_layernorm)+hidden.float()
        mlp = (rms(combined, layer.pre_feedforward_layernorm).to(hidden.dtype))*.2
        result = reference_post(layer, attention, hidden, mlp)
        hidden = (rms(result, model.norm) if i == 59 else result).to(hidden.dtype)
        stat = result.square().sum(-1, keepdim=True)/result.shape[-1] if i not in (19, 39, 59) else None
    return hidden


def tiny_model():
    config = Gemma4TextConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=60,
        num_attention_heads=2, num_key_value_heads=1, head_dim=4, global_head_dim=4,
        num_global_key_value_heads=1, hidden_size_per_layer_input=0, vocab_size=32,
        layer_types=['sliding_attention']*59+['full_attention'], num_kv_shared_layers=0)
    model = Gemma4TextModel(config)
    class Attention(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            return hidden_states*.25, None
    class MLP(torch.nn.Module):
        def forward(self, inputs): return inputs*.2
    class Rotary(torch.nn.Module):
        def forward(self, hidden, positions, layer_type):
            shape = hidden.shape[:2]+(4,)
            return torch.ones(shape, dtype=hidden.dtype), torch.zeros(shape, dtype=hidden.dtype)
    for layer in model.layers:
        layer.self_attn, layer.mlp = Attention(), MLP()
    model.rotary_emb = Rotary()
    return model


class CarryTests(unittest.TestCase):
    def test_strict_FP32_independent_input_stat_and_all_weight_gradients(self):
        torch.manual_seed(72)
        layer, final_norm = layer_fixture(torch.float32), Gemma4RMSNorm(8)
        reference, final_reference = copy.deepcopy(layer), copy.deepcopy(final_norm)
        values = [torch.randn(2, 37, 16)[..., ::2].requires_grad_() for _ in range(3)]
        copies = [x.detach().clone().requires_grad_() for x in values]
        weights = [torch.randn_like(values[0]) for _ in range(3)]
        with patch.object(candidate, 'TOKEN_CHUNK', 17), patch.object(frozen_norm, 'TOKEN_CHUNK', 17):
            before = frozen_norm.pre_ff_fused(layer, *values[:2])
            hidden, stat, done = candidate.post_ff_with_carry(layer, *values, emit_stat=True)
            stat.retain_grad()
            normalized = candidate.input_norm_with_carry(layer, hidden, stat)
            terminal, none, final_done = candidate.post_ff_with_carry(layer, *values, emit_stat=False, final_norm=final_norm)
            combined = rms(copies[0], reference.post_attention_layernorm)+copies[1].float()
            expected_before = rms(combined, reference.pre_feedforward_layernorm)
            result = reference_post(reference, *copies)
            expected_stat = result.square().sum(-1, keepdim=True)/result.shape[-1]
            expected_stat.retain_grad()
            expected_normalized = result*(expected_stat+1e-6).pow(-.5)*reference.input_layernorm.weight
            expected_terminal = rms(result, final_reference)
            got, expected = (before, normalized, terminal), (expected_before, expected_normalized, expected_terminal)
            sum((x*w).sum() for x,w in zip(got, weights)).backward()
            sum((x*w).sum() for x,w in zip(expected, weights)).backward()
        self.assertFalse(done); self.assertIsNone(none); self.assertTrue(final_done)
        for a,b in zip(got,expected): torch.testing.assert_close(a,b,rtol=3e-6,atol=3e-6)
        errors = {}
        pairs = [('input'+str(i),a,b) for i,(a,b) in enumerate(zip(values,copies))]
        pairs += [(n,a,b) for (n,a),(_,b) in zip(layer.named_parameters(), reference.named_parameters())]
        pairs += [('stat',stat,expected_stat), ('layer_scalar',layer.layer_scalar,reference.layer_scalar),
                  ('final_norm.weight',final_norm.weight,final_reference.weight)]
        for name,a,b in pairs:
            torch.testing.assert_close(a.grad,b.grad,rtol=3e-5,atol=3e-5)
            errors[name] = float((a.grad-b.grad).abs().max())
        self.assertGreater(float(stat.grad.abs().max()),0)
        WITNESSES.append({'case':'strict_independent_FP32_all_inputs_stat_four_decoder_norm_weights_scalar_final_norm',
                          'gradient_max_errors':errors,'stat_gradient_nonzero':True})

    def test_actual57_boundaries_resets_and_BF16_precast_stat_sentinels(self):
        torch.manual_seed(73)
        layer, final_norm = layer_fixture(torch.bfloat16), Gemma4RMSNorm(8).to(torch.bfloat16)
        values = [torch.randn(1,37,16,dtype=torch.bfloat16)[...,::2].requires_grad_() for _ in range(3)]
        with patch.object(candidate,'TOKEN_CHUNK',17):
            hidden,stat,done = candidate.post_ff_with_carry(layer,*values,emit_stat=True)
            result = reference_post(layer,*values)
            self.assertTrue(torch.equal(hidden,result.to(torch.bfloat16)))
            torch.testing.assert_close(stat,result.square().mean(-1,keepdim=True),rtol=2e-6,atol=2e-6)
            self.assertGreater(float((stat-hidden.float().square().mean(-1,keepdim=True)).abs().max()),1e-4)
            self.assertEqual(stat.dtype,torch.float32); self.assertTrue(stat.requires_grad)
            self.assertEqual(len(candidate.CARRY_PRODUCERS),57)
            self.assertEqual(candidate.CARRY_PRODUCERS,tuple(list(range(19))+list(range(20,39))+list(range(40,59))))
            for i in range(60):
                layer.layer_idx=i
                finish=candidate.finish_binding(i,final_norm if i==59 else None)
                h,v,final_done=finish(layer,*values)
                self.assertEqual(v is not None,i in candidate.CARRY_PRODUCERS)
                self.assertEqual(final_done,i==59)
                if i in candidate.PP_STARTS:
                    with self.assertRaises(ValueError): candidate.input_norm_with_carry(layer,h,stat)
                    self.assertTrue(torch.equal(candidate.input_norm_with_carry(layer,h,None),layer.input_layernorm(h)))
            layer.layer_idx=1
            for wrong in (None,stat.to(torch.bfloat16),stat[:,:-1]):
                with self.assertRaises(ValueError): candidate.input_norm_with_carry(layer,hidden,wrong)
            normalized=candidate.input_norm_with_carry(layer,hidden,stat)
            (normalized.sum()+stat.sum()).backward()
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in values))
        WITNESSES.append({'case':'BF16_noncontiguous17_17_3_precast_stat_and_all60_boundary_sentinels',
                          'carry_boundaries':57,'reset_producers':[19,39],'terminal_FP32_norm':59,
                          'BF16_hidden_exact':True,'precast_stat_differs_from_BF16_reduction':True})

    def test_HF60_loop_both_checkpoint_modes_nested_interleaved_and_kwargs(self):
        torch.manual_seed(74)
        for reentrant in (False,True):
            model=tiny_model(); reference=copy.deepcopy(model)
            candidate.select_actor_fused_norm_carry(SimpleNamespace(text_model=model))
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':reentrant})
            model.train()
            values=[torch.randn(1,5,8,requires_grad=True) for _ in range(2)]
            copies=[x.detach().clone().requires_grad_() for x in values]
            marker=object(); observed=[]
            hooks=[layer.self_attn.register_forward_pre_hook(
                lambda module,args,kwargs: observed.append(kwargs['custom_marker'] is marker),with_kwargs=True)
                   for layer in model.layers]
            def forward(x):
                return model(inputs_embeds=x,attention_mask={'full_attention':None,'sliding_attention':None},
                             use_cache=False,custom_marker=marker).last_hidden_state
            with patch.object(candidate,'TOKEN_CHUNK',3),patch.object(frozen_norm,'TOKEN_CHUNK',3):
                got=[checkpoint(forward,x,use_reentrant=reentrant) for x in values]
                expected=[reference_model(reference,x) for x in copies]
                upstream=[torch.randn_like(x) for x in got]
                for i in (1,0):
                    torch.testing.assert_close(got[i],expected[i],rtol=3e-5,atol=3e-5)
                    got[i].backward(upstream[i]);expected[i].backward(upstream[i])
            for hook in hooks: hook.remove()
            self.assertTrue(observed and all(observed))
            errors=[]
            for a,b in zip(values,copies):
                torch.testing.assert_close(a.grad,b.grad,rtol=3e-5,atol=3e-5)
                errors.append(float((a.grad-b.grad).abs().max()))
            for (name,a),(_,b) in zip(model.named_parameters(),reference.named_parameters()):
                if a.grad is None or b.grad is None: self.assertIs(a.grad,b.grad,name)
                else: torch.testing.assert_close(a.grad,b.grad,rtol=3e-5,atol=3e-5,msg=name)
            WITNESSES.append({'case':'actual_HF60_loop_nested_interleaved','HF_use_reentrant':reentrant,
                'outer_use_reentrant':reentrant,'strict_FP32_reference_gradients':True,
                'input_gradient_max_errors':errors,'custom_kwargs_preserved':True})

    def test_real60_meta_topology_finalnorm_closure_assign_and_prevalidation(self):
        policy=factory9.make_policy(LAB.parent/'models/gemma-4-31b-it-qat-w4a16-ct')
        params={n:id(p)for n,p in policy.named_parameters()}; modules={n:id(m)for n,m in policy.named_modules()}
        keys=tuple(policy.state_dict()); norms={n:m.forward.__func__ for n,m in policy.named_modules()if isinstance(m,Gemma4RMSNorm)}
        attention=[(l.self_attn.forward.__func__,id(l.mlp),l.mlp._original_forward)for l in policy.text_model.layers]
        rng=torch.get_rng_state().clone()
        policy.text_model.layers[39].layer_idx=40
        with self.assertRaises(ValueError): candidate.select_actor_fused_norm_carry(policy)
        self.assertIs(policy.text_model.forward.__func__,Gemma4TextModel.forward)
        policy.text_model.layers[39].layer_idx=39
        candidate.select_actor_fused_norm_carry(policy)
        self.assertEqual(params,{n:id(p)for n,p in policy.named_parameters()})
        self.assertEqual(modules,{n:id(m)for n,m in policy.named_modules()})
        self.assertEqual(keys,tuple(policy.state_dict()))
        self.assertEqual(norms,{n:m.forward.__func__ for n,m in policy.named_modules()if isinstance(m,Gemma4RMSNorm)})
        self.assertEqual(attention,[(l.self_attn.forward.__func__,id(l.mlp),l.mlp._original_forward)for l in policy.text_model.layers])
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()),220)
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(inspect.signature(policy.text_model.forward.__func__),inspect.signature(Gemma4TextModel.forward))
        finish=policy.text_model.layers[59].forward.__func__.__globals__['_actor_finish']
        self.assertIs(inspect.getclosurevars(finish).nonlocals['final_norm'],policy.text_model.norm)
        replacement=torch.nn.Parameter(torch.empty_like(policy.text_model.norm.weight),requires_grad=False)
        policy.text_model.norm.load_state_dict({'weight':replacement},assign=True)
        self.assertIs(inspect.getclosurevars(finish).nonlocals['final_norm'].weight,replacement)
        self.assertFalse(torch.cuda.is_initialized())
        WITNESSES.append({'case':'real60_meta_all_parameter_module_keys_norm_attention_MLP_rng_unchanged',
                          'trainable_parameter_tensors':220,'finalnorm_closure_tracks_assign_true':True,
                          'prevalidation_rejects_wrong_global_index_before_mutation':True})

    def test_storage_only_BF16_dense_and_FP32_scalar_carry_is_saved(self):
        for length in (65,129):
            layer=layer_fixture(torch.bfloat16)
            layer.layer_scalar.requires_grad_(False)
            final_norm=Gemma4RMSNorm(8).to(torch.bfloat16)
            for p in (*layer.parameters(),*final_norm.parameters()): p.requires_grad_(False)
            inputs=[torch.randn(1,length,8,dtype=torch.bfloat16,requires_grad=True)for _ in range(3)]
            excluded={v.untyped_storage()._cdata for v in (*inputs,*layer.parameters(),*final_norm.parameters(),layer.layer_scalar)}
            refs,wide,saved=[],[],[]
            class Ledger(TorchDispatchMode):
                def __init__(self): super().__init__();self.peak=0
                def __torch_dispatch__(self,operation,types,args=(),kwargs=None):
                    result=operation(*args,**(kwargs or {}))
                    for v in result if isinstance(result,(tuple,list))else(result,):
                        if isinstance(v,torch.Tensor):
                            refs.append(weakref.ref(v))
                            if v.dtype==torch.float32 and v.ndim==3 and v.shape[-1]==8:wide.append(tuple(v.shape))
                    alive={}
                    for ref in refs:
                        v=ref()
                        if v is not None and v.untyped_storage()._cdata not in excluded:
                            alive[v.untyped_storage()._cdata]=v.untyped_storage().nbytes()
                    self.peak=max(self.peak,sum(alive.values()));return result
            def pack(v):saved.append((tuple(v.shape),str(v.dtype)));return v
            ledger=Ledger()
            with patch.object(candidate,'TOKEN_CHUNK',16),ledger:
                with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
                    h,v,_=candidate.post_ff_with_carry(layer,*inputs,emit_stat=True)
                    n=candidate.input_norm_with_carry(layer,h,v)
                    final,none,done=candidate.post_ff_with_carry(layer,*inputs,emit_stat=False,final_norm=final_norm)
                (n.sum()+v.sum()+final.sum()).backward()
            self.assertTrue(wide and max(s[1]for s in wide)<=16)
            self.assertTrue(all(dtype=='torch.bfloat16' or shape==(0,) or shape[-1:]==(1,)for shape,dtype in saved))
            bound=16*length*8*2+64*16*8*4+8*length*4
            self.assertLessEqual(ledger.peak,bound)
            WITNESSES.append({'case':'bounded_FP32_dense_and_saved_row_stat_storage','sequence':length,'chunk':16,
                'max_FP32_dense_tokens':max(s[1]for s in wide),'peak_extra_bytes':ledger.peak,'asserted_bound_bytes':bound,
                'only_BF16_dense_or_FP32_per_row_saved':True,'row_stat_full32k_bytes':32768*4})


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False)
    print(json.dumps({'CPU_witnesses':WITNESSES,'CUDA_initialized':torch.cuda.is_initialized()}))
    raise SystemExit(0 if result.result.wasSuccessful()else 1)
