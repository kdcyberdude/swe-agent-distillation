import ast
from pathlib import Path
from types import SimpleNamespace as N
import sys
import unittest

import torch

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import qat_actor_matched_cast_rmsnorm_v1 as candidate
import qat_bf16_recomputed_policy_v9 as factory9
import qat_bf16_recomputed_policy_v17 as factory17
import natural17_operation_trace_world3_v1 as controls


class RMSChecks(unittest.TestCase):
    def test_literal_installed_IR_BF16_values_exact_and_cast_effect_real(self):
        path=LAB.parent/'benchmarks/.venv/lib/python3.12/site-packages/vllm/ir/ops/layernorm.py'
        function=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='rms_norm')
        function.decorator_list=[];namespace={'torch':torch,'Tensor':torch.Tensor}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(path),'exec'),namespace)
        torch.manual_seed(71)
        for shape in ((1,1025,19),(1,1031,3,17)):
            x=torch.randn(shape).to(torch.bfloat16);weight=(1+.125*torch.randn(shape[-1])).to(torch.bfloat16)
            module=N(weight=weight,eps=1e-6)
            expected=namespace['rms_norm'](x,weight,1e-6)
            self.assertTrue(torch.equal(candidate.preweight_round(module,x),expected))
            self.assertGreater(int(torch.count_nonzero(expected!=candidate.single_round(module,x))),0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_FP32_analytic_input_and_weight_gradients(self):
        torch.manual_seed(17);x=torch.randn(1,7,13,requires_grad=True);weight=torch.randn(13,requires_grad=True);cot=torch.randn_like(x)
        module=N(weight=weight,eps=1e-6);out=candidate.preweight_round(module,x)
        gx,gw=torch.autograd.grad((out*cot).sum(),(x,weight))
        r=torch.rsqrt(x.detach().square().mean(-1,keepdim=True)+module.eps);u=cot*weight.detach()
        expected=r*u-x.detach()*r.pow(3)*(u*x.detach()).mean(-1,keepdim=True)
        torch.testing.assert_close(gx,expected,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(gw,(cot*x.detach()*r).sum((0,1)),atol=2e-6,rtol=2e-6)
        self.assertTrue(torch.isfinite(gx).all() and torch.count_nonzero(gx)>0)

    def test_BF16_tail_checkpoint_values_and_gradients_exact(self):
        torch.manual_seed(18);x=torch.randn(1,1031,17,dtype=torch.bfloat16,requires_grad=True)
        weight=torch.randn(17,dtype=torch.bfloat16,requires_grad=True);cot=torch.randn_like(x)
        module=N(weight=weight,eps=1e-6,_grpo_actor_preweight_bf16=True)
        actual=candidate.chunked_forward(module,x);ga=torch.autograd.grad((actual*cot).sum(),(x,weight))
        reference=candidate.preweight_round(module,x);gr=torch.autograd.grad((reference*cot).sum(),(x,weight))
        self.assertTrue(torch.equal(actual,reference))
        self.assertTrue(torch.equal(ga[0],gr[0]))
        # Parameter accumulation over two chunks may sum BF16 gradients in a different order.
        self.assertLessEqual(float((ga[1].float()-gr[1].float()).abs().max()),.5)
        self.assertTrue(all(torch.isfinite(g).all() and torch.count_nonzero(g)>0 for g in ga))

    def test_exact_361_meta_bindings_unweighted_and_all_identities(self):
        policy=factory9.make_policy(controls.previous.prior.controls.BASE)
        parameters={n:id(p) for n,p in policy.named_parameters()};keys=tuple(policy.state_dict());v=[m.self_attn.v_norm.forward.__func__ for m in policy.text_model.layers]
        candidate.select_actor_matched_cast_rmsnorm(policy)
        weighted=[m for m in policy.text_model.modules() if getattr(m,'with_scale',False)]
        self.assertEqual(len(weighted),361);self.assertTrue(all(m.forward.__func__ is candidate.chunked_forward for m in weighted))
        self.assertEqual(parameters,{n:id(p) for n,p in policy.named_parameters()});self.assertEqual(keys,tuple(policy.state_dict()))
        self.assertEqual(v,[m.self_attn.v_norm.forward.__func__ for m in policy.text_model.layers])
        self.assertIs(factory17.init_policy,factory9.init_policy)
        candidate.select_actor_matched_cast_rmsnorm(policy,preweight_bf16=False)
        self.assertTrue(all(m._grpo_actor_preweight_bf16 is False for m in weighted))
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
