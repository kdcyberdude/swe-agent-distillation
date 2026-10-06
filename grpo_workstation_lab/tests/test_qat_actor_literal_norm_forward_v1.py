from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB / 'adapters'))
import qat_actor_literal_norm_forward_v1 as literal
import qat_bf16_recomputed_policy_v23 as factory
import qat_actor_native_marlin_linear_v4 as native


class LiteralNormCPUChecks(unittest.TestCase):
    def test_meta421_norms_and410_native_bases_keep_state_and_zero_LoRA_identity(self):
        policy = factory.previous.make_policy(native.BASE)
        keys = tuple(policy.state_dict()); params = {n: id(p) for n, p in policy.named_parameters()}
        modules = {n: id(m) for n, m in policy.named_modules()}
        literal.select_actor_literal_norms(policy)
        selected = [(n,m) for n,m in policy.text_model.named_modules() if hasattr(m, '_actor_literal_norm_stem')]
        self.assertEqual(len(selected), 421); self.assertEqual(sum(m.with_scale for _,m in selected), 361)
        self.assertTrue(all(m.forward.__func__ is literal.chunked_forward for _,m in selected))
        self.assertEqual(sum(m.forward.__func__ is native._native_linear_forward for m in policy.modules()), 410)
        self.assertEqual(keys, tuple(policy.state_dict())); self.assertEqual(len(keys), 1053)
        self.assertEqual(params, {n:id(p) for n,p in policy.named_parameters()})
        self.assertEqual(modules, {n:id(m) for n,m in policy.named_modules()})
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()), 220)
        self.assertIs(factory.init_policy, factory.previous.init_policy)
        self.assertFalse(torch.cuda.is_initialized())

    def test_direct_native_value_and_previous_input_weight_VJP_for_tail_checkpoint(self):
        generator = torch.Generator().manual_seed(23)
        for weighted, trainable_weight in ((True, True), (True, False), (False, False)):
            x = torch.randn(1,1031,32,generator=generator).to(torch.bfloat16).requires_grad_()
            weight = torch.randn(32,generator=generator).to(torch.bfloat16).requires_grad_(trainable_weight) if weighted else None
            module = SimpleNamespace(with_scale=weighted, eps=1e-6, _actor_literal_norm_stem='CPU_mock', weight=weight)
            previous = literal.preweight_round if weighted else literal.native_rsqrt
            def native_value(inputs, scale, configuration, stem):
                self.assertLessEqual(inputs.shape[1],1024); self.assertEqual(configuration['R0_BLOCK'],1024)
                stub = SimpleNamespace(eps=1e-6,weight=scale)
                value = previous(stub,inputs); value = value.clone(); value[:,0,0] += .125
                return value
            go = torch.randn(x.shape,generator=generator).to(torch.bfloat16)
            with patch.object(literal,'native_reference',side_effect=native_value):
                with torch.autograd.graph.save_on_cpu(pin_memory=False):
                    actual = literal.chunked_forward(module,x)
                    with torch.no_grad(): expected = torch.cat([native_value(part,weight,literal.CONFIGURATION,'CPU_mock') for part in x.split(1024,dim=1)],dim=1)
                    self.assertTrue(torch.equal(actual,expected)); actual.backward(go)
            rx = x.detach().clone().requires_grad_(); rw = weight.detach().clone().requires_grad_(trainable_weight) if weighted else None
            rm = SimpleNamespace(eps=1e-6,weight=rw)
            reference = torch.cat([previous(rm,part) for part in rx.split(1024,dim=1)],dim=1); reference.backward(go)
            self.assertTrue(torch.equal(x.grad,rx.grad)); self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.float().abs().sum().item(),0)
            if trainable_weight: self.assertTrue(torch.equal(weight.grad,rw.grad))
            elif weighted: self.assertIsNone(weight.grad); self.assertIsNone(rw.grad)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
