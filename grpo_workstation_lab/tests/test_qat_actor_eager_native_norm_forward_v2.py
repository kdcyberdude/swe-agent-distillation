from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB / 'adapters'))
import qat_actor_eager_native_norm_forward_v2 as eager
import qat_bf16_recomputed_policy_v25 as factory
import qat_actor_native_marlin_linear_v4 as native
import qat_actor_literal_norm_forward_v1 as literal


class EagerNormCacheLifetimeCPUChecks(unittest.TestCase):
    def test_meta_state_and_frozen_native_forward_function_identity(self):
        policy = factory.previous.make_policy(native.BASE)
        keys = tuple(policy.state_dict()); params = {n:id(p) for n,p in policy.named_parameters()}
        modules = {n:id(m) for n,m in policy.named_modules()}
        eager.select_actor_eager_native_norms(policy)
        selected = [m for m in policy.modules() if hasattr(m,'_actor_eager_norm_stem')]
        self.assertEqual(len(selected),421); self.assertEqual(sum(m.with_scale for m in selected),361)
        self.assertTrue(all(m.forward.__func__ is eager.chunked_forward for m in selected))
        self.assertEqual(sum(m.forward.__func__ is native._native_linear_forward for m in policy.modules()),410)
        self.assertEqual(keys,tuple(policy.state_dict())); self.assertEqual(len(keys),1053)
        self.assertEqual(params,{n:id(p) for n,p in policy.named_parameters()})
        self.assertEqual(modules,{n:id(m) for n,m in policy.named_modules()})
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()),220)
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertIs(eager.EagerNormReleasedCacheVJP.forward,eager.previous.EagerNormPreviousVJP.forward)
        self.assertFalse(torch.cuda.is_initialized())

    def test_release_before_cat_and_VJP_keeps_exact_values_nested_checkpoint_gradients(self):
        generator = torch.Generator().manual_seed(25)
        for weighted in (True,False):
            x = torch.randn(1,1031,32,generator=generator).to(torch.bfloat16).requires_grad_()
            weight = torch.randn(32,generator=generator).to(torch.bfloat16) if weighted else None
            module = SimpleNamespace(with_scale=weighted,weight=weight,eps=1e-6,_actor_eager_norm_stem='CPU_mock')
            old = literal.preweight_round if weighted else literal.native_rsqrt
            events = []; original_cat=torch.cat
            def native_value(inputs,scale,eps):
                events.append('native'); value=old(SimpleNamespace(eps=eps,weight=scale),inputs).clone(); value[:,0,0]+=.125; return value
            def released(): events.append('release')
            def concatenate(*args,**kwargs):
                self.assertEqual(events[-1],'release'); events.append('cat'); return original_cat(*args,**kwargs)
            def layer(inputs): return eager.chunked_forward(module,inputs)
            go=torch.randn(x.shape,generator=generator).to(torch.bfloat16)
            with patch.object(eager.previous,'native_reference',side_effect=native_value), patch.object(eager,'clear_native_marlin_gpu_cache',side_effect=released):
                with torch.autograd.graph.save_on_cpu(pin_memory=False), patch.object(eager.torch,'cat',side_effect=concatenate):
                    actual=checkpoint(layer,x,use_reentrant=False)
                with torch.no_grad(): expected=original_cat([native_value(part,weight,1e-6) for part in x.split(1024,dim=1)],dim=1)
                self.assertTrue(torch.equal(actual,expected)); actual.backward(go)
                self.assertGreaterEqual(events.count('release'),3)
            rx=x.detach().clone().requires_grad_(); rm=SimpleNamespace(eps=1e-6,weight=weight)
            original_cat([old(rm,part) for part in rx.split(1024,dim=1)],dim=1).backward(go)
            self.assertTrue(torch.equal(x.grad,rx.grad)); self.assertTrue(torch.isfinite(x.grad).all())
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
