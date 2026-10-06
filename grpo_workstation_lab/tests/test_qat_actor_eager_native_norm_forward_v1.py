from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer, Gemma4TextMLP, Gemma4TextAttention

LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB / 'adapters'))
import qat_actor_eager_native_norm_forward_v1 as eager
import qat_bf16_recomputed_policy_v24 as factory
import qat_actor_native_marlin_linear_v4 as native
import qat_actor_literal_norm_forward_v1 as literal


class EagerNormCPUChecks(unittest.TestCase):
    def test_meta421_native410_and_original_decoder_MLP_attention_keep_all_state(self):
        policy = factory.previous.make_policy(native.BASE)
        keys = tuple(policy.state_dict()); params = {n: id(p) for n,p in policy.named_parameters()}
        modules = {n: id(m) for n,m in policy.named_modules()}
        eager.select_actor_eager_native_norms(policy)
        selected = [(n,m) for n,m in policy.text_model.named_modules() if hasattr(m,'_actor_eager_norm_stem')]
        self.assertEqual(len(selected),421); self.assertEqual(sum(m.with_scale for _,m in selected),361)
        self.assertTrue(all(m.forward.__func__ is eager.chunked_forward for _,m in selected))
        self.assertEqual(sum(m.forward.__func__ is native._native_linear_forward for m in policy.modules()),410)
        self.assertEqual(keys,tuple(policy.state_dict())); self.assertEqual(len(keys),1053)
        self.assertEqual(params,{n:id(p) for n,p in policy.named_parameters()})
        self.assertEqual(modules,{n:id(m) for n,m in policy.named_modules()})
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()),220)
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertIs(factory.init_policy,factory.previous.init_policy)
        for layer in policy.text_model.layers:
            self.assertIs(layer.forward.__func__,Gemma4TextDecoderLayer.forward)
            self.assertIs(layer.mlp._original_forward,Gemma4TextMLP.forward)
            self.assertIs(layer.self_attn.forward.__func__.__code__,Gemma4TextAttention.forward.__code__)
        self.assertIs(eager.EagerNormPreviousVJP.backward,literal.LiteralNormPreviousVJP.backward)
        self.assertFalse(torch.cuda.is_initialized())

    def test_two_forward_nested_checkpoints_pageable_hooks_direct_value_and_previous_VJP(self):
        generator = torch.Generator().manual_seed(24)
        for weighted, needs_input, needs_weight in ((True,True,False),(True,True,True),(True,False,True),(False,True,False)):
            xs = [torch.randn(1,1031,32,generator=generator).to(torch.bfloat16).requires_grad_(needs_input) for _ in range(2)]
            weight = torch.randn(32,generator=generator).to(torch.bfloat16).requires_grad_(needs_weight) if weighted else None
            module = SimpleNamespace(with_scale=weighted,eps=1e-6,weight=weight,_actor_eager_norm_stem='CPU_mock')
            previous = literal.preweight_round if weighted else literal.native_rsqrt
            def native_value(inputs,scale,eps):
                self.assertLessEqual(inputs.shape[1],1024); self.assertEqual(eps,1e-6)
                value = previous(SimpleNamespace(eps=eps,weight=scale),inputs).clone()
                value[:,0,0] += .125
                return value
            def layer(inputs): return eager.chunked_forward(module,inputs)
            gos = [torch.randn(x.shape,generator=generator).to(torch.bfloat16) for x in xs]
            with patch.object(eager,'native_reference',side_effect=native_value):
                with torch.autograd.graph.save_on_cpu(pin_memory=False):
                    outputs = [checkpoint(layer,x,use_reentrant=False) for x in xs]
                    for x,value in zip(xs,outputs):
                        expected = torch.cat([native_value(part,weight,1e-6) for part in x.split(1024,dim=1)],dim=1)
                        self.assertTrue(torch.equal(value,expected))
                for output,go in zip(outputs,gos): output.backward(go)
            rxs = [x.detach().clone().requires_grad_(needs_input) for x in xs]
            rw = weight.detach().clone().requires_grad_(needs_weight) if weighted else None
            rm = SimpleNamespace(eps=1e-6,weight=rw)
            for rx,go in zip(rxs,gos):
                torch.cat([previous(rm,part) for part in rx.split(1024,dim=1)],dim=1).backward(go)
            if needs_input:
                for x,rx in zip(xs,rxs): self.assertTrue(torch.equal(x.grad,rx.grad)); self.assertTrue(torch.isfinite(x.grad).all())
            else: self.assertTrue(all(x.grad is None for x in xs))
            if needs_weight: self.assertTrue(torch.equal(weight.grad,rw.grad))
            elif weighted: self.assertIsNone(weight.grad)
        with self.assertRaisesRegex(RuntimeError,'requires CUDA'):
            eager.native_reference(torch.zeros(1,2,32,dtype=torch.bfloat16),None,1e-6)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
