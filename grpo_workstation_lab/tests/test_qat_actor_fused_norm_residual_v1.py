"""Independent analytic gradients, BF16 tails/checkpoints/storage, and real meta topology."""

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
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextDecoderLayer

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_actor_fused_norm_residual_v1 as candidate
import qat_bf16_recomputed_policy_v9 as factory9
BASE = LAB.parent / 'models/gemma-4-31b-it-qat-w4a16-ct'
WITNESSES = []


def tiny_layer(dtype):
    layer = torch.nn.Module()
    for name in ('post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'):
        norm = Gemma4RMSNorm(8).to(dtype)
        with torch.no_grad(): norm.weight.copy_(torch.randn_like(norm.weight))
        setattr(layer, name, norm)
    layer.register_buffer('layer_scalar', torch.tensor([.875], dtype=dtype))
    return layer


def analytic_rms(inputs, weight):
    value = inputs.float()
    inverse = (value.square().sum(-1, keepdim=True)/value.shape[-1]+1e-6).pow(-.5)
    return (value*inverse)*weight.float()


def analytic(layer, attention, residual, mlp):
    combined = analytic_rms(attention, layer.post_attention_layernorm.weight)+residual.float()
    before = analytic_rms(combined, layer.pre_feedforward_layernorm.weight).to(attention.dtype)
    after = ((analytic_rms(mlp, layer.post_feedforward_layernorm.weight)+combined)*layer.layer_scalar.float()).to(mlp.dtype)
    return before, after


class FusedNormTests(unittest.TestCase):
    def test_FP32_forward_and_all_input_weight_gradients(self):
        torch.manual_seed(55)
        layer, reference = tiny_layer(torch.float32), None
        reference = copy.deepcopy(layer)
        values = [torch.randn(2, 37, 16)[..., ::2].requires_grad_() for _ in range(3)]
        copies = [value.detach().clone().requires_grad_() for value in values]
        upstream = [torch.randn_like(values[0]) for _ in range(2)]
        with patch.object(candidate, 'TOKEN_CHUNK', 17):
            got = candidate.pre_ff_fused(layer, *values[:2]), candidate.post_ff_fused(layer, *values)
            expected = analytic(reference, *copies)
            sum((a*b).sum() for a, b in zip(got, upstream)).backward()
            sum((a*b).sum() for a, b in zip(expected, upstream)).backward()
        for a, b in zip(got, expected): torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)
        errors = {}
        for index, (a, b) in enumerate(zip(values, copies)):
            torch.testing.assert_close(a.grad, b.grad, rtol=3e-5, atol=3e-5)
            errors['input'+str(index)] = float((a.grad-b.grad).abs().max())
        for (name, a), (_, b) in zip(layer.named_parameters(), reference.named_parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=3e-5, atol=3e-5)
            errors[name] = float((a.grad-b.grad).abs().max())
        WITNESSES.append({'case':'independent_FP32_analytic_forward_all_input_weight_gradients', 'gradient_max_errors':errors})

    def test_BF16_noncontiguous_tail_and_nested_checkpoint_gradients(self):
        torch.manual_seed(56)
        layer = tiny_layer(torch.bfloat16)
        reference = copy.deepcopy(layer)
        values = [torch.randn(1, 37, 16, dtype=torch.bfloat16)[..., ::2].requires_grad_() for _ in range(3)]
        copies = [value.detach().clone().requires_grad_() for value in values]
        with patch.object(candidate, 'TOKEN_CHUNK', 17):
            def outer(a, r, m): return candidate.pre_ff_fused(layer, a, r)+candidate.post_ff_fused(layer, a, r, m)
            got = checkpoint(outer, *values, use_reentrant=False)
            pre, post = analytic(reference, *copies)
            expected = pre+post
            upstream = torch.randn_like(got)
            got.backward(upstream); expected.backward(upstream)
        self.assertTrue(torch.equal(got, expected))
        errors = {}
        for index, (a, b) in enumerate(zip(values, copies)):
            torch.testing.assert_close(a.grad, b.grad, rtol=.03, atol=.125)
            errors['input'+str(index)] = float((a.grad-b.grad).abs().max())
        for (name, a), (_, b) in zip(layer.named_parameters(), reference.named_parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=.03, atol=.125)
            errors[name] = float((a.grad-b.grad).abs().max())
        WITNESSES.append({'case':'BF16_noncontiguous17_17_3_nested_checkpoint','outputs_exact':True,
            'independent_pow_reference':True,'gradient_max_errors':errors,
            'gradient_note':'BF16 split accumulation may round differently; tested rtol.03/atol.125, independent FP32 gradients are strict.'})

    def test_saved_hooks_and_transient_FP32_storage_are_chunk_bounded(self):
        for length in (65, 129):
            layer = tiny_layer(torch.bfloat16)
            for parameter in layer.parameters(): parameter.requires_grad_(False)
            inputs = [torch.randn(1, length, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
            excluded = {t.untyped_storage()._cdata for t in (*inputs, *layer.parameters(), layer.layer_scalar)}
            refs, fp32_shapes, saved = [], [], []
            class Ledger(TorchDispatchMode):
                def __init__(self): super().__init__(); self.peak = 0
                def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
                    result = operation(*args, **(kwargs or {}))
                    for tensor in result if isinstance(result, (tuple,list)) else (result,):
                        if isinstance(tensor, torch.Tensor):
                            refs.append(weakref.ref(tensor))
                            if tensor.dtype == torch.float32 and tensor.ndim == 3 and tensor.shape[-1] == 8:
                                fp32_shapes.append(tuple(tensor.shape))
                    alive = {}
                    for ref in refs:
                        tensor = ref()
                        if tensor is not None and tensor.untyped_storage()._cdata not in excluded:
                            alive[tensor.untyped_storage()._cdata] = tensor.untyped_storage().nbytes()
                    self.peak = max(self.peak, sum(alive.values())); return result
            def pack(tensor): saved.append((tuple(tensor.shape), str(tensor.dtype))); return tensor
            ledger = Ledger()
            with patch.object(candidate,'TOKEN_CHUNK',16), ledger:
                with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor:tensor):
                    pre = candidate.pre_ff_fused(layer, inputs[0], inputs[1])
                    post = candidate.post_ff_fused(layer, *inputs)
                (pre.sum()+post.sum()).backward()
            self.assertTrue(fp32_shapes and all(s[1] <=16 for s in fp32_shapes))
            self.assertTrue(all(dtype=='torch.bfloat16' or shape==(0,) for shape,dtype in saved))
            bound = 16*length*8*2 + 32*16*8*4
            self.assertLessEqual(ledger.peak, bound)
            WITNESSES.append({'case':'bounded_FP32_and_saved_hook_storage','sequence':length,'chunk':16,
                'max_observed_helper_FP32_tokens':max(s[1]for s in fp32_shapes),'peak_noninput_nonparameter_bytes':ledger.peak,
                'asserted_bound_bytes':bound,'saved_hooks':saved})

    def test_decoder_AST_execution_keeps_inputnorm_attention_MLP_and_kwargs(self):
        torch.manual_seed(57)
        layer = Gemma4TextDecoderLayer.__new__(Gemma4TextDecoderLayer)
        torch.nn.Module.__init__(layer)
        source = tiny_layer(torch.bfloat16)
        for name in ('post_attention_layernorm','pre_feedforward_layernorm','post_feedforward_layernorm'):
            setattr(layer,name,getattr(source,name))
        layer.register_buffer('layer_scalar',source.layer_scalar)
        layer.input_layernorm = Gemma4RMSNorm(8).to(torch.bfloat16)
        layer.mlp = torch.nn.Linear(8,8,bias=False).to(torch.bfloat16)
        layer.enable_moe_block = False
        layer.hidden_size_per_layer_input = 0
        class Attention(torch.nn.Module):
            def forward(self,hidden_states,**kwargs):
                self.observed = kwargs
                return hidden_states*.5,None
        layer.self_attn = Attention()
        policy = SimpleNamespace(text_model=SimpleNamespace(layers=[layer]))
        candidate.select_actor_fused_norm_residual(policy)
        inputs = torch.randn(1,37,8,dtype=torch.bfloat16)
        marker = object()
        with torch.no_grad(),patch.object(candidate,'TOKEN_CHUNK',17):
            a = layer.input_layernorm(inputs)*.5
            combined = analytic_rms(a,layer.post_attention_layernorm.weight)+inputs.float()
            pre = analytic_rms(combined,layer.pre_feedforward_layernorm.weight).to(inputs.dtype)
            m = layer.mlp(pre)
            expected = ((analytic_rms(m,layer.post_feedforward_layernorm.weight)+combined)*layer.layer_scalar.float()).to(inputs.dtype)
            got = layer.forward(inputs,custom_marker=marker)
        self.assertTrue(torch.equal(got,expected))
        self.assertIs(layer.self_attn.observed['custom_marker'],marker)
        WITNESSES.append({'case':'tiny_decoder_AST_execution','independent_FP32_equations_BF16_output_exact':True,
            'inputnorm_attention_MLP_and_kwargs_preserved':True})

    def test_actual60_meta_only_decoder_forward_changes(self):
        policy = factory9.make_policy(BASE)
        parameters = {name:id(p) for name,p in policy.named_parameters()}
        keys = tuple(policy.state_dict())
        trainable = {name for name,p in policy.named_parameters() if p.requires_grad}
        modules = {name:id(m) for name,m in policy.named_modules()}
        norms = {name:m.forward.__func__ for name,m in policy.named_modules() if isinstance(m,Gemma4RMSNorm)}
        attention = [(layer.self_attn.forward.__func__,id(layer.mlp),layer.mlp._original_forward) for layer in policy.text_model.layers]
        rng = torch.get_rng_state().clone()
        self.assertIs(candidate.select_actor_fused_norm_residual(policy), policy)
        self.assertEqual(len(policy.text_model.layers),60)
        self.assertEqual(parameters,{name:id(p)for name,p in policy.named_parameters()})
        self.assertEqual(keys,tuple(policy.state_dict()))
        self.assertEqual(trainable,{name for name,p in policy.named_parameters()if p.requires_grad})
        self.assertEqual(modules,{name:id(m)for name,m in policy.named_modules()})
        self.assertEqual(norms,{name:m.forward.__func__ for name,m in policy.named_modules()if isinstance(m,Gemma4RMSNorm)})
        self.assertEqual(attention,[(layer.self_attn.forward.__func__,id(layer.mlp),layer.mlp._original_forward)for layer in policy.text_model.layers])
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(layer.forward.__func__ is candidate.actor_fused_decoder_forward for layer in policy.text_model.layers))
        self.assertEqual(inspect.signature(candidate.actor_fused_decoder_forward),inspect.signature(Gemma4TextDecoderLayer.forward))
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertTrue(all(p.is_meta and p.dtype==torch.bfloat16 for p in policy.parameters()))
        self.assertFalse(torch.cuda.is_initialized())
        WITNESSES.append({'case':'real60_layer_meta','only_specific_decoder_forward_changed':True,
            'all_parameters_modules_state_keys_norm_forwards_attention_MLP_trainable_set_RNG_unchanged':True})


if __name__ == '__main__':
    program = unittest.main(exit=False)
    print(json.dumps({'CPU_witnesses':WITNESSES,'CUDA_initialized':torch.cuda.is_initialized()}))
    raise SystemExit(0 if program.result.wasSuccessful() else 1)
