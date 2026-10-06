import ast
from pathlib import Path
from types import SimpleNamespace as N
import sys
import unittest

import torch

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import qat_actor_matched_cast_v_rsqrt_v1 as candidate
import qat_actor_matched_cast_rmsnorm_v1 as weighted
import qat_bf16_recomputed_policy_v17 as factory17
import qat_bf16_recomputed_policy_v18 as factory18
import natural17_operation_trace_world3_v1 as controls


class VNormChecks(unittest.TestCase):
    def test_literal_installed_unweighted_IR_exact(self):
        path=LAB.parent/'benchmarks/.venv/lib/python3.12/site-packages/vllm/ir/ops/layernorm.py'
        function=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='rms_norm')
        function.decorator_list=[];namespace={'torch':torch,'Tensor':torch.Tensor}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(path),'exec'),namespace)
        torch.manual_seed(181)
        for shape in ((1,1031,3,256),(1,1031,2,512)):
            x=torch.randn(shape).to(torch.bfloat16);module=N(eps=1e-6)
            self.assertTrue(torch.equal(candidate.native_rsqrt(module,x),namespace['rms_norm'](x,None,1e-6)))
        self.assertFalse(torch.cuda.is_initialized())

    def test_FP32_analytic_input_gradient(self):
        torch.manual_seed(182);x=torch.randn(1,7,3,13,requires_grad=True);cot=torch.randn_like(x);module=N(eps=1e-6)
        out=candidate.native_rsqrt(module,x);gx,=torch.autograd.grad((out*cot).sum(),(x,))
        r=torch.rsqrt(x.detach().square().mean(-1,keepdim=True)+module.eps)
        expected=r*cot-x.detach()*r.pow(3)*(cot*x.detach()).mean(-1,keepdim=True)
        torch.testing.assert_close(gx,expected,atol=2e-6,rtol=2e-6)

    def test_BF16_tail_checkpoint_values_and_gradients_exact(self):
        torch.manual_seed(183);x=torch.randn(1,1031,3,17,dtype=torch.bfloat16,requires_grad=True);cot=torch.randn_like(x)
        module=N(eps=1e-6,_grpo_actor_v_rsqrt=True)
        actual=candidate.chunked_forward(module,x);ga,=torch.autograd.grad((actual*cot).sum(),(x,))
        reference=candidate.native_rsqrt(module,x);gr,=torch.autograd.grad((reference*cot).sum(),(x,))
        self.assertTrue(torch.equal(actual,reference) and torch.equal(ga,gr))
        self.assertTrue(torch.isfinite(ga).all() and torch.count_nonzero(ga)>0)

    def test_exact421_scope_keys_parameters_and_no_state_dict_switch(self):
        policy=factory17.make_policy(controls.previous.prior.controls.BASE)
        parameters={n:id(p) for n,p in policy.named_parameters()};keys=tuple(policy.state_dict())
        candidate.select_actor_matched_cast_v_rsqrt(policy)
        self.assertEqual(parameters,{n:id(p) for n,p in policy.named_parameters()});self.assertEqual(keys,tuple(policy.state_dict()))
        self.assertEqual(sum(m.forward.__func__ is weighted.chunked_forward for m in policy.text_model.modules() if getattr(m,'with_scale',False)),361)
        self.assertEqual(sum(m.forward.__func__ is candidate.chunked_forward for m in policy.text_model.modules() if not getattr(m,'with_scale',True)),60)
        policy.state_dict=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('No state_dict phase switch'))
        for flag in (False,True):
            candidate.set_actor_v_rsqrt_phase(policy,flag)
            self.assertTrue(all(layer.self_attn.v_norm._grpo_actor_v_rsqrt is flag for layer in policy.text_model.layers))
            self.assertEqual(parameters,{n:id(p) for n,p in policy.named_parameters()})
        self.assertIs(factory18.init_policy,factory17.init_policy)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
